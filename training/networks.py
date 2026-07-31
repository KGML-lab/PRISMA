# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Model architectures and preconditioning schemes used in the paper
"Elucidating the Design Space of Diffusion-Based Generative Models"."""

import numpy as np
import torch
import torch.nn as nn
from torch_utils import persistence
import torch.nn.functional as F
from torch.nn.functional import silu
from neuralop.layers.spectral_convolution import SpectralConv

#----------------------------------------------------------------------------
# Unified routine for initializing weights and biases.

def weight_init(shape, mode, fan_in, fan_out):
    if mode == 'xavier_uniform': return np.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
    if mode == 'xavier_normal':  return np.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == 'kaiming_uniform': return np.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
    if mode == 'kaiming_normal':  return np.sqrt(1 / fan_in) * torch.randn(*shape)
    raise ValueError(f'Invalid init mode "{mode}"')

#----------------------------------------------------------------------------
# Fully-connected layer.

@persistence.persistent_class
class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, init_mode='kaiming_normal', init_weight=1, init_bias=0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        init_kwargs = dict(mode=init_mode, fan_in=in_features, fan_out=out_features)
        self.weight = torch.nn.Parameter(weight_init([out_features, in_features], **init_kwargs) * init_weight)
        self.bias = torch.nn.Parameter(weight_init([out_features], **init_kwargs) * init_bias) if bias else None

    def forward(self, x):
        x = x @ self.weight.to(x.dtype).t()
        if self.bias is not None:
            x = x.add_(self.bias.to(x.dtype))
        return x

#----------------------------------------------------------------------------
# Convolutional layer with optional up/downsampling.

@persistence.persistent_class
class Conv2d(torch.nn.Module):
    def __init__(self,
        in_channels, out_channels, kernel, bias=True, up=False, down=False,
        resample_filter=[1,1], fused_resample=False, init_mode='kaiming_normal', init_weight=1, init_bias=0,
    ):
        assert not (up and down)
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.up = up
        self.down = down
        self.fused_resample = fused_resample
        init_kwargs = dict(mode=init_mode, fan_in=in_channels*kernel*kernel, fan_out=out_channels*kernel*kernel)
        self.weight = torch.nn.Parameter(weight_init([out_channels, in_channels, kernel, kernel], **init_kwargs) * init_weight) if kernel else None
        self.bias = torch.nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias) if kernel and bias else None
        f = torch.as_tensor(resample_filter, dtype=torch.float32)
        f = f.ger(f).unsqueeze(0).unsqueeze(1) / f.sum().square()
        self.register_buffer('resample_filter', f if up or down else None)

    def forward(self, x):
        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None
        f = self.resample_filter.to(x.dtype) if self.resample_filter is not None else None
        w_pad = w.shape[-1] // 2 if w is not None else 0
        f_pad = (f.shape[-1] - 1) // 2 if f is not None else 0

        if self.fused_resample and self.up and w is not None:
            x = torch.nn.functional.conv_transpose2d(x, f.mul(4).tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=2, padding=max(f_pad - w_pad, 0))
            x = torch.nn.functional.conv2d(x, w, padding=max(w_pad - f_pad, 0))
        elif self.fused_resample and self.down and w is not None:
            x = torch.nn.functional.conv2d(x, w, padding=w_pad+f_pad)
            x = torch.nn.functional.conv2d(x, f.tile([self.out_channels, 1, 1, 1]), groups=self.out_channels, stride=2)
        else:
            if self.up:
                x = torch.nn.functional.conv_transpose2d(x, f.mul(4).tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=2, padding=f_pad)
            if self.down:
                x = torch.nn.functional.conv2d(x, f.tile([self.in_channels, 1, 1, 1]), groups=self.in_channels, stride=2, padding=f_pad)
            if w is not None:
                x = torch.nn.functional.conv2d(x, w, padding=w_pad)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1, 1))
        return x

#----------------------------------------------------------------------------
# Group normalization.

@persistence.persistent_class
class GroupNorm(torch.nn.Module):
    def __init__(self, num_channels, num_groups=32, min_channels_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(num_channels))
        self.bias = torch.nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = torch.nn.functional.group_norm(x, num_groups=self.num_groups, weight=self.weight.to(x.dtype), bias=self.bias.to(x.dtype), eps=self.eps)
        return x

#----------------------------------------------------------------------------
# Attention weight computation, i.e., softmax(Q^T * K).
# Performs all computation using FP32, but uses the original datatype for
# inputs/outputs/gradients to conserve memory.

class AttentionOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k):
        w = torch.einsum('ncq,nck->nqk', q.to(torch.float32), (k / np.sqrt(k.shape[1])).to(torch.float32)).softmax(dim=2).to(q.dtype)
        ctx.save_for_backward(q, k, w)
        return w

    @staticmethod
    def backward(ctx, dw):
        q, k, w = ctx.saved_tensors
        db = torch._softmax_backward_data(grad_output=dw.to(torch.float32), output=w.to(torch.float32), dim=2, input_dtype=torch.float32)
        dq = torch.einsum('nck,nqk->ncq', k.to(torch.float32), db).to(q.dtype) / np.sqrt(k.shape[1])
        dk = torch.einsum('ncq,nqk->nck', q.to(torch.float32), db).to(k.dtype) / np.sqrt(k.shape[1])
        return dq, dk

#----------------------------------------------------------------------------
# Unified U-Net block with optional up/downsampling and self-attention.
# Represents the union of all features employed by the DDPM++, NCSN++, and
# ADM architectures.

@persistence.persistent_class
class UNetBlock(torch.nn.Module):
    def __init__(self,
        in_channels, out_channels, emb_channels, up=False, down=False, attention=False,
        num_heads=None, channels_per_head=64, dropout=0, skip_scale=1, eps=1e-5,
        resample_filter=[1,1], resample_proj=False, adaptive_scale=True,
        init=dict(), init_zero=dict(init_weight=0), init_attn=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = 0 if not attention else num_heads if num_heads is not None else out_channels // channels_per_head
        self.dropout = dropout
        self.skip_scale = skip_scale
        self.adaptive_scale = adaptive_scale

        self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        self.conv0 = Conv2d(in_channels=in_channels, out_channels=out_channels, kernel=3, up=up, down=down, resample_filter=resample_filter, **init)
        self.affine = Linear(in_features=emb_channels, out_features=out_channels*(2 if adaptive_scale else 1), **init)
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=3, **init_zero)

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels!= in_channels else 0
            self.skip = Conv2d(in_channels=in_channels, out_channels=out_channels, kernel=kernel, up=up, down=down, resample_filter=resample_filter, **init)

        if self.num_heads:
            self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
            self.qkv = Conv2d(in_channels=out_channels, out_channels=out_channels*3, kernel=1, **(init_attn if init_attn is not None else init))
            self.proj = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=1, **init_zero)

    def forward(self, x, emb):
        orig = x
        x = self.conv0(silu(self.norm0(x)))

        params = self.affine(emb).unsqueeze(2).unsqueeze(3).to(x.dtype)
        if self.adaptive_scale:
            scale, shift = params.chunk(chunks=2, dim=1)
            x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))
        else:
            x = silu(self.norm1(x.add_(params)))

        x = self.conv1(torch.nn.functional.dropout(x, p=self.dropout, training=self.training))
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.num_heads:
            q, k, v = self.qkv(self.norm2(x)).reshape(x.shape[0] * self.num_heads, x.shape[1] // self.num_heads, 3, -1).unbind(2)
            w = AttentionOp.apply(q, k)
            a = torch.einsum('nqk,nck->ncq', w, v)
            x = self.proj(a.reshape(*x.shape)).add_(x)
            x = x * self.skip_scale
        return x

#----------------------------------------------------------------------------
# Timestep embedding used in the DDPM++ and ADM architectures.

@persistence.persistent_class
class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x

#----------------------------------------------------------------------------
# Timestep embedding used in the NCSN++ architecture.

@persistence.persistent_class
class FourierEmbedding(torch.nn.Module):
    def __init__(self, num_channels, scale=16):
        super().__init__()
        self.register_buffer('freqs', torch.randn(num_channels // 2) * scale)

    def forward(self, x):
        x = x.ger((2 * np.pi * self.freqs).to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x

#----------------------------------------------------------------------------
# Reimplementation of the DDPM++ and NCSN++ architectures from the paper
# "Score-Based Generative Modeling through Stochastic Differential
# Equations". Equivalent to the original implementation by Song et al.,
# available at https://github.com/yang-song/score_sde_pytorch

@persistence.persistent_class
class SongUNet(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution at input/output.
        in_channels,                        # Number of color channels at input.
        out_channels,                       # Number of color channels at output.
        label_dim           = 0,            # Number of class labels, 0 = unconditional.
        augment_dim         = 0,            # Augmentation label dimensionality, 0 = no augmentation.

        model_channels      = 128,          # Base multiplier for the number of channels.
        channel_mult        = [1,2,2,2],    # Per-resolution multipliers for the number of channels.
        channel_mult_emb    = 4,            # Multiplier for the dimensionality of the embedding vector.
        num_blocks          = 4,            # Number of residual blocks per resolution.
        attn_resolutions    = [16],         # List of resolutions with self-attention.
        dropout             = 0.10,         # Dropout probability of intermediate activations.
        label_dropout       = 0,            # Dropout probability of class labels for classifier-free guidance.

        embedding_type      = 'positional', # Timestep embedding type: 'positional' for DDPM++, 'fourier' for NCSN++.
        channel_mult_noise  = 1,            # Timestep embedding size: 1 for DDPM++, 2 for NCSN++.
        encoder_type        = 'standard',   # Encoder architecture: 'standard' for DDPM++, 'residual' for NCSN++.
        decoder_type        = 'standard',   # Decoder architecture: 'standard' for both DDPM++ and NCSN++.
        resample_filter     = [1,1],        # Resampling filter: [1,1] for DDPM++, [1,3,3,1] for NCSN++.
        debug              = False,         # Print debug information.
    ):
        assert embedding_type in ['fourier', 'positional']
        assert encoder_type in ['standard', 'skip', 'residual']
        assert decoder_type in ['standard', 'skip']

        self.debug = debug

        super().__init__()
        self.label_dropout = label_dropout
        emb_channels = model_channels * channel_mult_emb
        noise_channels = model_channels * channel_mult_noise
        init = dict(init_mode='xavier_uniform')
        init_zero = dict(init_mode='xavier_uniform', init_weight=1e-5)
        init_attn = dict(init_mode='xavier_uniform', init_weight=np.sqrt(0.2))
        block_kwargs = dict(
            emb_channels=emb_channels, num_heads=1, dropout=dropout, skip_scale=np.sqrt(0.5), eps=1e-6,
            resample_filter=resample_filter, resample_proj=True, adaptive_scale=False,
            init=init, init_zero=init_zero, init_attn=init_attn,
        )

        # Mapping.
        self.map_noise = PositionalEmbedding(num_channels=noise_channels, endpoint=True) if embedding_type == 'positional' else FourierEmbedding(num_channels=noise_channels)
        # self.map_label = Linear(in_features=label_dim, out_features=noise_channels, **init) if label_dim else None
        self.map_augment = Linear(in_features=augment_dim, out_features=noise_channels, bias=False, **init) if augment_dim else None
        self.map_layer0 = Linear(in_features=noise_channels, out_features=emb_channels, **init)
        self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)

        # Encoder.
        self.enc = torch.nn.ModuleDict()
        cout = in_channels
        caux = in_channels
        for level, mult in enumerate(channel_mult):
            res = img_resolution >> level
            if level == 0:
                cin = cout
                cout = model_channels
                cy = label_dim
                #adding condition to unet
                self.enc[f'{res}x{res}_conv'] = Conv2d(in_channels=cin+cy, out_channels=cout, kernel=3, **init)
            else:
                self.enc[f'{res}x{res}_down'] = UNetBlock(in_channels=cout, out_channels=cout, down=True, **block_kwargs)
                if encoder_type == 'skip':
                    self.enc[f'{res}x{res}_aux_down'] = Conv2d(in_channels=caux, out_channels=caux, kernel=0, down=True, resample_filter=resample_filter)
                    self.enc[f'{res}x{res}_aux_skip'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, **init)
                if encoder_type == 'residual':
                    self.enc[f'{res}x{res}_aux_residual'] = Conv2d(in_channels=caux, out_channels=cout, kernel=3, down=True, resample_filter=resample_filter, fused_resample=True, **init)
                    caux = cout
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = (res in attn_resolutions)
                self.enc[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels=cin, out_channels=cout, attention=attn, **block_kwargs)
        skips = [block.out_channels for name, block in self.enc.items() if 'aux' not in name]

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = img_resolution >> level
            if level == len(channel_mult) - 1:
                self.dec[f'{res}x{res}_in0'] = UNetBlock(in_channels=cout, out_channels=cout, attention=True, **block_kwargs)
                self.dec[f'{res}x{res}_in1'] = UNetBlock(in_channels=cout, out_channels=cout, **block_kwargs)
            else:
                self.dec[f'{res}x{res}_up'] = UNetBlock(in_channels=cout, out_channels=cout, up=True, **block_kwargs)
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = (idx == num_blocks and res in attn_resolutions)
                self.dec[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels=cin, out_channels=cout, attention=attn, **block_kwargs)
            if decoder_type == 'skip' or level == 0:
                if decoder_type == 'skip' and level < len(channel_mult) - 1:
                    self.dec[f'{res}x{res}_aux_up'] = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=0, up=True, resample_filter=resample_filter)
                self.dec[f'{res}x{res}_aux_norm'] = GroupNorm(num_channels=cout, eps=1e-6)
                self.dec[f'{res}x{res}_aux_conv'] = Conv2d(in_channels=cout, out_channels=out_channels, kernel=3, **init_zero)

    def forward(self, x, noise_labels, class_labels, augment_labels=None):
        if self.debug:
            print("x shape: ", x.shape)
            print("noise_labels shape: ", noise_labels.shape)
            print("class_labels shape: ", class_labels.shape)
            # Mapping.
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
        # if self.map_label is not None:
        #     tmp = class_labels
        #     if self.training and self.label_dropout:
        #         tmp = tmp * (torch.rand([x.shape[0], 1], device=x.device) >= self.label_dropout).to(tmp.dtype)
        #     emb = emb + self.map_label(tmp * np.sqrt(self.map_label.in_features))
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))

        # Encoder.
        skips = []
        aux = x
        if self.debug:
            print(x.shape)
            print(class_labels.shape)
        x = torch.cat((x, class_labels), dim=1)

        for name, block in self.enc.items():
            if 'aux_down' in name:
                aux = block(aux)
            elif 'aux_skip' in name:
                x = skips[-1] = x + block(aux)
            elif 'aux_residual' in name:
                x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
            else:
                x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
                skips.append(x)
                if self.debug:
                    print(name, x.shape)
                    print("Skipssss: ", name)
        # Decoder.
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if 'aux_up' in name:
                aux = block(aux)
            elif 'aux_norm' in name:
                tmp = block(x)
            elif 'aux_conv' in name:
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    ### include this to support odd dimensioned resolutions
                    if x.shape[-2:] != skips[-1].shape[-2:]:
                        # Resize the skip to match x
                        skip_aligned = F.interpolate(skips.pop(), size=x.shape[-2:], mode='nearest')
                    else:
                        skip_aligned = skips.pop()
                    x = torch.cat([x, skip_aligned], dim=1)
                x = block(x, emb)
        return aux

#----------------------------------------------------------------------------
# Reimplementation of the ADM architecture from the paper
# "Diffusion Models Beat GANS on Image Synthesis". Equivalent to the
# original implementation by Dhariwal and Nichol, available at
# https://github.com/openai/guided-diffusion

@persistence.persistent_class
class DhariwalUNet(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution at input/output.
        in_channels,                        # Number of color channels at input.
        out_channels,                       # Number of color channels at output.
        label_dim           = 0,            # Number of class labels, 0 = unconditional.
        augment_dim         = 0,            # Augmentation label dimensionality, 0 = no augmentation.

        model_channels      = 192,          # Base multiplier for the number of channels.
        channel_mult        = [1,2,3,4],    # Per-resolution multipliers for the number of channels.
        channel_mult_emb    = 4,            # Multiplier for the dimensionality of the embedding vector.
        num_blocks          = 3,            # Number of residual blocks per resolution.
        attn_resolutions    = [32,16,8],    # List of resolutions with self-attention.
        dropout             = 0.10,         # List of resolutions with self-attention.
        label_dropout       = 0,            # Dropout probability of class labels for classifier-free guidance.
    ):
        super().__init__()
        self.label_dropout = label_dropout
        emb_channels = model_channels * channel_mult_emb
        init = dict(init_mode='kaiming_uniform', init_weight=np.sqrt(1/3), init_bias=np.sqrt(1/3))
        init_zero = dict(init_mode='kaiming_uniform', init_weight=0, init_bias=0)
        block_kwargs = dict(emb_channels=emb_channels, channels_per_head=64, dropout=dropout, init=init, init_zero=init_zero)

        # Mapping.
        self.map_noise = PositionalEmbedding(num_channels=model_channels)
        self.map_augment = Linear(in_features=augment_dim, out_features=model_channels, bias=False, **init_zero) if augment_dim else None
        self.map_layer0 = Linear(in_features=model_channels, out_features=emb_channels, **init)
        self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)
        self.map_label = Linear(in_features=label_dim, out_features=emb_channels, bias=False, init_mode='kaiming_normal', init_weight=np.sqrt(label_dim)) if label_dim else None

        # Encoder.
        self.enc = torch.nn.ModuleDict()
        cout = in_channels
        for level, mult in enumerate(channel_mult):
            res = img_resolution >> level
            if level == 0:
                cin = cout
                cout = model_channels * mult
                self.enc[f'{res}x{res}_conv'] = Conv2d(in_channels=cin, out_channels=cout, kernel=3, **init)
            else:
                self.enc[f'{res}x{res}_down'] = UNetBlock(in_channels=cout, out_channels=cout, down=True, **block_kwargs)
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                self.enc[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels=cin, out_channels=cout, attention=(res in attn_resolutions), **block_kwargs)
        skips = [block.out_channels for block in self.enc.values()]

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = img_resolution >> level
            if level == len(channel_mult) - 1:
                self.dec[f'{res}x{res}_in0'] = UNetBlock(in_channels=cout, out_channels=cout, attention=True, **block_kwargs)
                self.dec[f'{res}x{res}_in1'] = UNetBlock(in_channels=cout, out_channels=cout, **block_kwargs)
            else:
                self.dec[f'{res}x{res}_up'] = UNetBlock(in_channels=cout, out_channels=cout, up=True, **block_kwargs)
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                self.dec[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels=cin, out_channels=cout, attention=(res in attn_resolutions), **block_kwargs)
        self.out_norm = GroupNorm(num_channels=cout)
        self.out_conv = Conv2d(in_channels=cout, out_channels=out_channels, kernel=3, **init_zero)

    def forward(self, x, noise_labels, class_labels, augment_labels=None):
        # Mapping.
        emb = self.map_noise(noise_labels)
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
        emb = silu(self.map_layer0(emb))
        emb = self.map_layer1(emb)
        if self.map_label is not None:
            tmp = class_labels
            if self.training and self.label_dropout:
                tmp = tmp * (torch.rand([x.shape[0], 1], device=x.device) >= self.label_dropout).to(tmp.dtype)
            emb = emb + self.map_label(tmp)
        emb = silu(emb)

        # Encoder.
        skips = []
        for block in self.enc.values():
            x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
            skips.append(x)

        # Decoder.
        for block in self.dec.values():
            if x.shape[1] != block.in_channels:
                x = torch.cat([x, skips.pop()], dim=1)
            x = block(x, emb)
        x = self.out_conv(silu(self.out_norm(x)))
        return x

#----------------------------------------------------------------------------
# Preconditioning corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPPrecond(torch.nn.Module):
    def __init__(self,
        img_resolution,                 # Image resolution.
        img_channels,                   # Number of color channels.
        label_dim       = 0,            # Number of class labels, 0 = unconditional.
        use_fp16        = False,        # Execute the underlying model at FP16 precision?
        beta_d          = 19.9,         # Extent of the noise level schedule.
        beta_min        = 0.1,          # Initial slope of the noise level schedule.
        M               = 1000,         # Original number of timesteps in the DDPM formulation.
        epsilon_t       = 1e-5,         # Minimum t-value used during training.
        model_type      = 'SongUNet',   # Class name of the underlying model.
        **model_kwargs,                 # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.M = M
        self.epsilon_t = epsilon_t
        self.sigma_min = float(self.sigma(epsilon_t))
        self.sigma_max = float(self.sigma(1))
        self.model = globals()[model_type](img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels, label_dim=label_dim, **model_kwargs)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = 1
        c_out = -sigma
        c_in = 1 / (sigma ** 2 + 1).sqrt()
        c_noise = (self.M - 1) * self.sigma_inv(sigma)

        F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

    def sigma_inv(self, sigma):
        sigma = torch.as_tensor(sigma)
        return ((self.beta_min ** 2 + 2 * self.beta_d * (1 + sigma ** 2).log()).sqrt() - self.beta_min) / self.beta_d

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

#----------------------------------------------------------------------------
# Preconditioning corresponding to the variance exploding (VE) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VEPrecond(torch.nn.Module):
    def __init__(self,
        img_resolution,                 # Image resolution.
        img_channels,                   # Number of color channels.
        label_dim       = 0,            # Number of class labels, 0 = unconditional.
        use_fp16        = False,        # Execute the underlying model at FP16 precision?
        sigma_min       = 0.02,         # Minimum supported noise level.
        sigma_max       = 100,          # Maximum supported noise level.
        model_type      = 'SongUNet',   # Class name of the underlying model.
        **model_kwargs,                 # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.model = globals()[model_type](img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels, label_dim=label_dim, **model_kwargs)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = 1
        c_out = sigma
        c_in = 1
        c_noise = (0.5 * sigma).log()

        F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

#----------------------------------------------------------------------------
# Preconditioning corresponding to improved DDPM (iDDPM) formulation from
# the paper "Improved Denoising Diffusion Probabilistic Models".

@persistence.persistent_class
class iDDPMPrecond(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution.
        img_channels,                       # Number of color channels.
        label_dim       = 0,                # Number of class labels, 0 = unconditional.
        use_fp16        = False,            # Execute the underlying model at FP16 precision?
        C_1             = 0.001,            # Timestep adjustment at low noise levels.
        C_2             = 0.008,            # Timestep adjustment at high noise levels.
        M               = 1000,             # Original number of timesteps in the DDPM formulation.
        model_type      = 'DhariwalUNet',   # Class name of the underlying model.
        **model_kwargs,                     # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.C_1 = C_1
        self.C_2 = C_2
        self.M = M
        self.model = globals()[model_type](img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels*2, label_dim=label_dim, **model_kwargs)

        u = torch.zeros(M + 1)
        for j in range(M, 0, -1): # M, ..., 1
            u[j - 1] = ((u[j] ** 2 + 1) / (self.alpha_bar(j - 1) / self.alpha_bar(j)).clip(min=C_1) - 1).sqrt()
        self.register_buffer('u', u)
        self.sigma_min = float(u[M - 1])
        self.sigma_max = float(u[0])

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = 1
        c_out = -sigma
        c_in = 1 / (sigma ** 2 + 1).sqrt()
        c_noise = self.M - 1 - self.round_sigma(sigma, return_index=True).to(torch.float32)

        F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x[:, :self.img_channels].to(torch.float32)
        return D_x

    def alpha_bar(self, j):
        j = torch.as_tensor(j)
        return (0.5 * np.pi * j / self.M / (self.C_2 + 1)).sin() ** 2

    def round_sigma(self, sigma, return_index=False):
        sigma = torch.as_tensor(sigma)
        index = torch.cdist(sigma.to(self.u.device).to(torch.float32).reshape(1, -1, 1), self.u.reshape(1, -1, 1)).argmin(2)
        result = index if return_index else self.u[index.flatten()].to(sigma.dtype)
        return result.reshape(sigma.shape).to(sigma.device)

#----------------------------------------------------------------------------
# Improved preconditioning proposed in the paper "Elucidating the Design
# Space of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMPrecond(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution.
        img_channels,                       # Number of color channels.
        label_dim       = 0,                # Number of class labels, 0 = unconditional.
        use_fp16        = False,            # Execute the underlying model at FP16 precision?
        sigma_min       = 0,                # Minimum supported noise level.
        sigma_max       = float('inf'),     # Maximum supported noise level.
        sigma_data      = 0.5,              # Expected standard deviation of the training data.
        model_type      = 'DhariwalUNet',   # Class name of the underlying model.
        **model_kwargs,                     # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.model_type = model_type
        self.model = globals()[model_type](img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels, label_dim=label_dim, **model_kwargs)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        # print("EDMPrecond forward input x.requires_grad:", x.requires_grad)
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        # updating to support labels conditioning --> rename to condition?
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

#----------------------------------------------------------------------------



def get_max_modes(res, output_scale_factor):
    max_modes_total = (res**2) / 2
    max_mode_per_res = int(np.sqrt(max_modes_total))
    return max_mode_per_res

def calculate_available_fft_dims(res):
    """Calculate actual dimensions available after rfft2: (res, res//2 + 1)"""
    return res, res // 2 + 1

def get_opt_modes(res, fmult, min_safe_modes=2):
    """
    Try modes in order of preference:
    1. linear_scaling: Direct proportional scaling (res * fmult) - maximizes frequency coverage
    2. sqrt_based: Square-root based scaling using available Fourier budget
    3. next_level_fallback: Use next resolution level calculation
    4. minimum_safe: Absolute minimum (2)

    Returns the largest n_modes that fits within actual FFT dimensions.
    """
    # Get actual available dimensions after FFT
    max_h, max_w = calculate_available_fft_dims(res)
    # print(f"Available FFT dims for res {res}: ({max_h}, {max_w})")
    # breakpoint()
    # Direct linear scaling (usually maximum)
    linear_scaling = int(res * fmult)
    
    # Fourier budget based on sqrt(total_modes/2) approach
    sqrt_based = int(get_max_modes(res, 1.0) * fmult)
    
    # Conservative fallback using half resolution
    next_res = max(res // 2, 4)  # Don't go below 4
    next_level_fallback = int(get_max_modes(next_res, 1.0) * fmult)
    # min_n_modes = int(get_max_modes(img_resolution >> (level+1), 1.)*fmult)
    
    # Minimum safe for Tucker factorization
    # minimum_safe = int(get_max_modes(res >> (level+1), 1.)*fmult)
    minimum_safe = min_safe_modes
    
    # Try each method in order, pick first that fits
    candidates = [
        ("linear_scaling", linear_scaling),
        ("sqrt_based", sqrt_based), 
        ("next_level_fallback", next_level_fallback),
        ("emergency_min", minimum_safe)
    ]
    
    # Sort candidates by mode count (descending)
    candidates = sorted(candidates, key=lambda x: x[1], reverse=True)

    for method_name, modes in candidates:
        if modes <= max_h and modes <= max_w and modes >= min_safe_modes:
            return modes
    
    # Should never reach here, but just in case
    return minimum_safe




class SongUNO(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution at input/output.
        in_channels,                        # Number of color channels at input.
        out_channels,                       # Number of color channels at output.
        label_dim           = 0,            # Number of color channels at y.
        augment_dim         = 0,            # Augmentation label dimensionality, 0 = no augmentation.

        rank                = 1.0,
        fmult               = 1.0,

        model_channels      = 128,          # Base multiplier for the number of channels.
        channel_mult        = [1,2,2,2],    # Per-resolution multipliers for the number of channels.
        channel_mult_emb    = 4,            # Multiplier for the dimensionality of the embedding vector.
        num_blocks          = 4,            # Number of residual blocks per resolution.
        attn_resolutions    = [8],         # List of resolutions with self-attention.
        dropout             = 0.10,         # Dropout probability of intermediate activations.
        label_dropout       = 0,            # Dropout probability of class labels for classifier-free guidance.

        embedding_type      = 'positional', # Timestep embedding type: 'positional' for DDPM++, 'fourier' for NCSN++.
        channel_mult_noise  = 1,            # Timestep embedding size: 1 for DDPM++, 2 for NCSN++.
        encoder_type        = 'standard',   # Encoder architecture: 'standard' for DDPM++, 'residual' for NCSN++.
        decoder_type        = 'standard',   # Decoder architecture: 'standard' for both DDPM++ and NCSN++.
        resample_filter     = [1,1],        # Resampling filter: [1,1] for DDPM++, [1,3,3,1] for NCSN++.
        disable_skip        = False,        # Disable skip connections?
        spectral_conv       = 'standard',    # standard from functions in this file or tucker or tucker factorisation form thye nerualoperator libarry 
        debug               = False,        # Debug mode
    ):
        assert embedding_type in ['fourier', 'positional']
        assert encoder_type in ['standard', 'skip', 'residual']
        assert decoder_type in ['standard', 'skip']
        assert spectral_conv in ['standard', 'tucker']

        assert augment_dim == 0, "Augmentation regularisation is not implemented"

        super().__init__()
        
        self.label_dropout = label_dropout
        self.disable_skip = disable_skip
        self.spectral_conv = spectral_conv
        self.debug = debug
        
        emb_channels = model_channels * channel_mult_emb
        noise_channels = model_channels * channel_mult_noise
        init = dict(init_mode='xavier_uniform')
        init_zero = dict(init_mode='xavier_uniform', init_weight=1e-5)
        init_attn = dict(init_mode='xavier_uniform', init_weight=np.sqrt(0.2))
        block_kwargs = dict(
            emb_channels=emb_channels, 
            num_heads=1, 
            dropout=dropout, 
            skip_scale=np.sqrt(0.5), 
            eps=1e-6,
            resample_filter=resample_filter, resample_proj=True, 
            #adaptive_scale=False,
            init=init, 
            init_zero=init_zero, 
            init_attn=init_attn,
            spectral_conv=self.spectral_conv
        )

        # Mapping.
        self.map_noise = PositionalEmbedding(num_channels=noise_channels, endpoint=True) if embedding_type == 'positional' else FourierEmbedding(num_channels=noise_channels)
        #self.map_label = Linear(in_features=label_dim, out_features=noise_channels, **init) if label_dim else None
        self.map_augment = Linear(in_features=augment_dim, out_features=noise_channels, bias=False, **init) if augment_dim else None
        self.map_layer0 = Linear(in_features=noise_channels, out_features=emb_channels, **init)
        self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)

        #self.map_label = Conv2d(in_channels=label_dim, out_channels=label_dim, kernel=1)

        # Encoder.
        self.enc = torch.nn.ModuleDict()
        cout = in_channels
        caux = in_channels
        for level, mult in enumerate(channel_mult):
            res = img_resolution >> level
            n_modes = int(get_max_modes(res, 1.)*fmult)
            n_modes_max = int(get_max_modes(res, 1))
            # print("n_modes:  ", n_modes)
            if level == 0:
                cin = cout
                cout = model_channels
                cy = label_dim
                # lifting channel, make kernel 1x1
                self.enc[f'{res}x{res}_conv'] = Conv2d(in_channels=cin+cy+2, out_channels=cout, kernel=1, **init) #kernel=3
                #self.enc[f'{res}x{res}_conv'] = UNOBlock(in_channels=cin+cy, out_channels=cout, n_modes=(n_modes_max, n_modes_max), rank=rank, group_norm=False, **block_kwargs)
            else:
                self.enc[f'{res}x{res}_down'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes, n_modes), rank=rank, down=True, **block_kwargs)
                if encoder_type == 'skip':
                    self.enc[f'{res}x{res}_aux_down'] = Conv2d(in_channels=caux, out_channels=caux, kernel=0, down=True, resample_filter=resample_filter)
                    self.enc[f'{res}x{res}_aux_skip'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, **init)
                if encoder_type == 'residual':
                    #raise NotImplementedError()
                    self.enc[f'{res}x{res}_aux_residual'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, down=True, resample_filter=resample_filter, fused_resample=True, **init) #kernel=3
                    #self.enc[f'{res}x{res}_aux_residual'] = UNOBlock(in_channels=caux, out_channels=cout, n_modes=(n_modes,n_modes), down=True, **block_kwargs)
                    caux = cout
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = (res in attn_resolutions)
                self.enc[f'{res}x{res}_block{idx}'] = UNOBlock(in_channels=cin, out_channels=cout, n_modes=(n_modes, n_modes), rank=rank, attention=attn, **block_kwargs)
        if not self.disable_skip:
            skips = [block.out_channels for name, block in self.enc.items() if 'aux' not in name]
        else:
            skips = [0 for name, block in self.enc.items() if 'aux' not in name]

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = img_resolution >> level
            n_modes = int(get_max_modes(res, 1.)*fmult)
            min_n_modes = int(get_max_modes(img_resolution >> level+1, 1.)*fmult)
            if level == len(channel_mult) - 1:
                self.dec[f'{res}x{res}_in0'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes,n_modes), rank=rank, attention=True, **block_kwargs)
                self.dec[f'{res}x{res}_in1'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes,n_modes), rank=rank, **block_kwargs)
            else:
                self.dec[f'{res}x{res}_up'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes, n_modes), min_n_modes=(min_n_modes, min_n_modes), rank=rank, up=True, **block_kwargs)
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = (idx == num_blocks and res in attn_resolutions)
                self.dec[f'{res}x{res}_block{idx}'] = UNOBlock(in_channels=cin, out_channels=cout, n_modes=(n_modes, n_modes), rank=rank, attention=attn, **block_kwargs)
            if decoder_type == 'skip' or level == 0:
                if decoder_type == 'skip' and level < len(channel_mult) - 1:
                    self.dec[f'{res}x{res}_aux_up'] = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=0, up=True, resample_filter=resample_filter)
                self.dec[f'{res}x{res}_aux_norm'] = GroupNorm(num_channels=cout, eps=1e-6)
                # Had issus when making this a spectralconv, just make it a 1x1 kernel.
                self.dec[f'{res}x{res}_aux_conv'] = Conv2d(in_channels=cout, out_channels=out_channels, kernel=1, **init_zero) #kernel=3

    def forward(self, x, noise_labels, class_labels, augment_labels=None, grid=None):
        if self.debug:
            print("x shape: ", x.shape)
            print("noise_labels shape: ", noise_labels.shape)
            print("class_labels shape: ", class_labels.shape)
        # Mapping.
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
            
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))

        # Encoder.
        skips = []
        aux = x

        if grid is None:
            grid = self.get_grid(x.shape, x.device)
        if self.debug:    
            print("grid shape: ", grid.shape)

        # no-op
        #class_labels = self.map_label(class_labels)
        x = torch.cat((x, class_labels, grid), dim=1)
        if self.debug:
            print("concatenated x shape: ", x.shape)
        
        for b, (name, block) in enumerate(self.enc.items()):            
            if 'aux_down' in name:
                aux = block(aux)
            elif 'aux_skip' in name:
                x = skips[-1] = x + block(aux)
                if self.disable_skip:
                    skips[-1] = torch.ones_like(skips[-1]) # todo: make cleaner
            elif 'aux_residual' in name:
                x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
                if self.disable_skip:
                    skips[-1] = torch.ones_like(skips[-1]) # todo: make cleaner
            else:
                # breakpoint()
                x = block(x, emb) if isinstance(block, UNOBlock) else block(x)
                if not self.disable_skip:
                    skips.append(x)
                    if self.debug:
                        print("Skipssss: ", name)
                else:
                    skips.append(torch.ones_like(x))
                    if self.debug:
                        print("disabled Skipssss: ", name)

        # Decoder.
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if 'aux_up' in name:
                aux = block(aux)
            elif 'aux_norm' in name:
                tmp = block(x)
            elif 'aux_conv' in name:
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    # x = torch.cat([x, skips.pop()], dim=1)
                    ### include this to support odd dimensioned resolutions
                    if x.shape[-2:] != skips[-1].shape[-2:]:
                        # Resize the skip to match x
                        skip_aligned = F.interpolate(skips.pop(), size=x.shape[-2:], mode='nearest')
                    else:
                        skip_aligned = skips.pop()
                    x = torch.cat([x, skip_aligned], dim=1)
                # breakpoint()
                x = block(x, emb)
        return aux

    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).\
            transpose(-1,-2).transpose(-2,-3).to(device)

#----------------------------------------------------------------------------
class SongUNOResidual(torch.nn.Module): #TODO is the name meaningful or do we change it?
    def __init__(self,
        img_resolution,                     # Image resolution at input/output.
        in_channels,                        # Number of color channels at input.
        out_channels,                       # Number of color channels at output.
        label_dim           = 0,            # Number of color channels at y.
        augment_dim         = 0,            # Augmentation label dimensionality, 0 = no augmentation.

        rank                = 1.0,
        fmult               = 1.0,

        model_channels      = 128,          # Base multiplier for the number of channels.
        channel_mult        = [1,2,2,2],    # Per-resolution multipliers for the number of channels.
        channel_mult_emb    = 4,            # Multiplier for the dimensionality of the embedding vector.
        num_blocks          = 4,            # Number of residual blocks per resolution.
        attn_resolutions    = [8],         # List of resolutions with self-attention.
        dropout             = 0.10,         # Dropout probability of intermediate activations.
        label_dropout       = 0,            # Dropout probability of class labels for classifier-free guidance.

        embedding_type      = 'positional', # Timestep embedding type: 'positional' for DDPM++, 'fourier' for NCSN++.
        channel_mult_noise  = 1,            # Timestep embedding size: 1 for DDPM++, 2 for NCSN++.
        encoder_type        = 'standard',   # Encoder architecture: 'standard' for DDPM++, 'residual' for NCSN++.
        decoder_type        = 'standard',   # Decoder architecture: 'standard' for both DDPM++ and NCSN++.
        resample_filter     = [1,1],        # Resampling filter: [1,1] for DDPM++, [1,3,3,1] for NCSN++.
        disable_skip        = False,        # Disable skip connections?
        spectral_conv       = 'standard',    # standard from functions in this file or tucker or tucker factorisation form thye nerualoperator libarry   
        use_sparse_conditioning = False,     # Whether to expect mask inputs
        pde_residual_mode   = 'concat',      # 'concat' or 'freq_attn', or 'hybrid'
        pde_residual_mode_secondary = 'concat', # 'concat' or 'freq_attn', or 'hybrid'
        residual_gate_type  = 'scalar',      # 'scalar' or 'spatial'
        use_alpha            = True,          # Whether to use learnable alpha for PDE residual attention
        gating_mode          = 1,              # Gating mode for PDE residual: 1|2|3|4|5
        use_gating          = True,          # Whether to use gating in the residual block
        do_conjugate        = True,        # Whether to use conjugate symmetry in the fourier features
        debug               = False,        # Debug mode
        **kwargs
    ):
        assert embedding_type in ['fourier', 'positional']
        assert encoder_type in ['standard', 'skip', 'residual']
        assert decoder_type in ['standard', 'skip']
        assert spectral_conv == 'tucker', "'standard' spectral_conv (SpectralConv2d_opscaling) was removed; only 'tucker' is supported"
        assert pde_residual_mode in ["concat", "freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex", "hybrid", "no_pde_res"]
        assert pde_residual_mode_secondary in ["concat", "freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex"]
        if pde_residual_mode!="concat":
            assert residual_gate_type in ['scalar','spatial', 'none']
        if pde_residual_mode != "hybrid":
            pde_residual_mode_secondary = pde_residual_mode
        assert augment_dim == 0, "Augmentation regularisation is not implemented"

        super().__init__()
        
        self.label_dropout = label_dropout
        self.disable_skip = disable_skip
        self.channel_mult = channel_mult
        self.img_resolution = img_resolution
        self.spectral_conv = spectral_conv
        self.use_sparse_conditioning = use_sparse_conditioning
        self.pde_residual_mode = pde_residual_mode
        self.pde_residual_mode_secondary = pde_residual_mode_secondary
        self.residual_gate_type = residual_gate_type
        self.debug = debug
        
        emb_channels = model_channels * channel_mult_emb
        noise_channels = model_channels * channel_mult_noise
        init = dict(init_mode='xavier_uniform')
        init_zero = dict(init_mode='xavier_uniform', init_weight=1e-5)
        init_attn = dict(init_mode='xavier_uniform', init_weight=np.sqrt(0.2))
        block_kwargs = dict(
            emb_channels=emb_channels, 
            num_heads=1, 
            dropout=dropout, 
            skip_scale=np.sqrt(0.5), 
            eps=1e-6,
            resample_filter=resample_filter, resample_proj=True, 
            #adaptive_scale=False,
            init=init, 
            init_zero=init_zero, 
            init_attn=init_attn,
            spectral_conv=self.spectral_conv,
            debug=self.debug,
            pde_residual_mode = pde_residual_mode,
            pde_residual_mode_secondary = self.pde_residual_mode_secondary,  
            residual_gate_type = residual_gate_type,
            use_gating = use_gating,
            use_alpha = use_alpha,
            gating_mode = gating_mode,
            do_conjugate=do_conjugate
        )

        # Mapping.
        self.map_noise = PositionalEmbedding(num_channels=noise_channels, endpoint=True) if embedding_type == 'positional' else FourierEmbedding(num_channels=noise_channels)
        #self.map_label = Linear(in_features=label_dim, out_features=noise_channels, **init) if label_dim else None
        self.map_augment = Linear(in_features=augment_dim, out_features=noise_channels, bias=False, **init) if augment_dim else None
        self.map_layer0 = Linear(in_features=noise_channels, out_features=emb_channels, **init)
        self.map_layer1 = Linear(in_features=emb_channels, out_features=emb_channels, **init)

        #self.map_label = Conv2d(in_channels=label_dim, out_channels=label_dim, kernel=1)

        # Encoder.
        self.enc = torch.nn.ModuleDict()
        cout = in_channels
        caux = in_channels
        for level, mult in enumerate(channel_mult):
            res = img_resolution >> level
            ### old hacky method
            n_modes = max(int(get_max_modes(res, 1.)*fmult), 2)
            n_modes_max = max(int(get_max_modes(res, 1)), 2)
            min_n_modes = max(int(get_max_modes(img_resolution >> level+1, 1)*fmult),2)#hack #TODO checkk
            ### optimised method
            n_modes_opt = get_opt_modes(res, fmult, min_safe_modes=2)
            # n_modes_opt = n_modes
            min_n_modes = n_modes_opt
            self.debug and print("res:  ", res)
            self.debug and print("n_modes:  ", n_modes)
            self.debug and print("n_modes max:  ", get_max_modes(res, 2.))
            self.debug and print("fmult: ", fmult)
            self.debug and print("min_n_modes :  ", min_n_modes)
            self.debug and print("n_modes_opt: ", n_modes_opt)
            
            if level == 0:
                cin = cout
                cout = model_channels
                cy = label_dim
                input_channels = cin+cy+2+2 # 2 for grid and 2 for mask (cin cy are 2 each as well)

                # lifting channel, make kernel 1x1
                if pde_residual_mode in ['concat', "hybrid"]:
                    input_channels += 1 #cin+cy+3 # 2 for grid and 1 for residual
                self.enc[f'{res}x{res}_conv'] = Conv2d(in_channels=input_channels, out_channels=cout, kernel=1, **init) #kernel=3
                #self.enc[f'{res}x{res}_conv'] = UNOBlock(in_channels=cin+cy, out_channels=cout, n_modes=(n_modes_max, n_modes_max), rank=rank, group_norm=False, **block_kwargs)
            else:
                self.enc[f'{res}x{res}_down'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes_opt, n_modes_opt), min_n_modes=(min_n_modes, min_n_modes),rank=rank, down=True, **block_kwargs)
                if encoder_type == 'skip':
                    self.enc[f'{res}x{res}_aux_down'] = Conv2d(in_channels=caux, out_channels=caux, kernel=0, down=True, resample_filter=resample_filter)
                    self.enc[f'{res}x{res}_aux_skip'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, **init)
                if encoder_type == 'residual':
                    #raise NotImplementedError()
                    self.enc[f'{res}x{res}_aux_residual'] = Conv2d(in_channels=caux, out_channels=cout, kernel=1, down=True, resample_filter=resample_filter, fused_resample=True, **init) #kernel=3
                    #self.enc[f'{res}x{res}_aux_residual'] = UNOBlock(in_channels=caux, out_channels=cout, n_modes=(n_modes,n_modes), down=True, **block_kwargs)
                    caux = cout
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = (res in attn_resolutions)
                self.enc[f'{res}x{res}_block{idx}'] = UNOBlock(in_channels=cin, out_channels=cout, n_modes=(n_modes_opt, n_modes_opt), rank=rank, attention=attn, **block_kwargs)
        if not self.disable_skip:
            skips = [block.out_channels for name, block in self.enc.items() if 'aux' not in name]
        else:
            skips = [0 for name, block in self.enc.items() if 'aux' not in name]

        # Decoder.
        self.dec = torch.nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = img_resolution >> level
            n_modes = int(get_max_modes(res, 1.)*fmult)
            min_n_modes = int(get_max_modes(img_resolution >> (level+1), 1.)*fmult)
            ### optimised method
            prev_n_modes = n_modes_opt
            n_modes_opt = int(get_opt_modes(res, fmult, min_safe_modes=2))
            min_n_modes = prev_n_modes
            # n_modes_opt = n_modes
            if level == len(channel_mult) - 1:
                self.dec[f'{res}x{res}_in0'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes_opt,n_modes_opt), rank=rank, attention=True, **block_kwargs)
                self.dec[f'{res}x{res}_in1'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes_opt,n_modes_opt), rank=rank, **block_kwargs)
            else:
                self.dec[f'{res}x{res}_up'] = UNOBlock(in_channels=cout, out_channels=cout, n_modes=(n_modes_opt, n_modes_opt), min_n_modes=(min_n_modes, min_n_modes), rank=rank, up=True, **block_kwargs)
            prev_n_modes = n_modes_opt
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = (idx == num_blocks and res in attn_resolutions)
                self.dec[f'{res}x{res}_block{idx}'] = UNOBlock(in_channels=cin, out_channels=cout, n_modes=(n_modes_opt, n_modes_opt), rank=rank, attention=attn, **block_kwargs)
            if decoder_type == 'skip' or level == 0:
                if decoder_type == 'skip' and level < len(channel_mult) - 1:
                    self.dec[f'{res}x{res}_aux_up'] = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=0, up=True, resample_filter=resample_filter)
                self.dec[f'{res}x{res}_aux_norm'] = GroupNorm(num_channels=cout, eps=1e-6)
                # Had issus when making this a spectralconv, just make it a 1x1 kernel.
                self.dec[f'{res}x{res}_aux_conv'] = Conv2d(in_channels=cout, out_channels=out_channels, kernel=1, **init_zero) #kernel=3

    def forward(self, x, noise_labels, class_labels, mask=None, augment_labels=None, grid=None, pde_residual=None, pde_residual_severity=None):
        self.debug and print("x shape: ", x.shape)
        self.debug and print("noise_labels shape: ", noise_labels.shape)
        self.debug and print("class_labels shape: ", class_labels.shape)
        self.debug and print("mask shape: ", mask.shape if mask is not None else None)

        # print(" x shape: ", x.shape)
        # print(" noise_labels shape: ", noise_labels.shape)
        # print(" class_labels shape: ", class_labels.shape)
        # print(" mask shape: ", mask.shape if mask is not None else None)
        # print(" pde_residual shape: ", pde_residual.shape)


        if pde_residual is not None and self.debug:
            print("residual shape: ", pde_residual.shape)

        # Mapping.
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
        if self.map_augment is not None and augment_labels is not None:
            emb = emb + self.map_augment(augment_labels)
            
        emb = silu(self.map_layer0(emb))
        emb = silu(self.map_layer1(emb))

        # Encoder.
        skips = []
        aux = x

        if grid is None:
            grid = self.get_grid(x.shape, x.device)
        self.debug and print("grid shape: ", grid.shape)

        # # Preprocess PDE residual if mask is provided - add this code block
        # if pde_residual is not None and mask is not None and self.pde_residual_mode != "concat":
        #     # Fill masked regions with mean of observed regions to reduce spectral leakage
        #     observed_sum = (pde_residual * mask).sum(dim=(-2, -1), keepdim=True)
        #     observed_count = mask.sum(dim=(-2, -1), keepdim=True) + 1e-8  # avoid division by zero
        #     observed_mean = observed_sum / observed_count
        #     pde_residual = pde_residual * mask + observed_mean * (1 - mask)
        

        # no-op
        # class_labels = self.map_label(class_labels)
        inputs_to_concat = [x, class_labels]
        assert mask is not None, "Mask must be provided (unified training mode)"
        inputs_to_concat.append(mask)
        # Add residual if needed
        if self.pde_residual_mode in ['concat', "hybrid"]:
            if pde_residual is None:
                pde_residual = torch.zeros_like(x[:, :1, :, :])
            inputs_to_concat.append(pde_residual)
        # print(" input to concat shapes after residual: ", [inp.shape for inp in inputs_to_concat])
        # add grid last
        inputs_to_concat.append(grid)
        # print(" input to concat shapes after grid: ", [inp.shape for inp in inputs_to_concat])

        # Concatenate all inputs
        x = torch.cat(inputs_to_concat, dim=1)
        self.debug and print("concatenated x shape: ", x.shape)
        # print(" concatenated x shape: ", x.shape)
        
        for b, (name, block) in enumerate(self.enc.items()):            
            if 'aux_down' in name:
                aux = block(aux)
            elif 'aux_skip' in name:
                x = skips[-1] = x + block(aux)
                if self.disable_skip:
                    skips[-1] = torch.ones_like(skips[-1]) # todo: make cleaner
            elif 'aux_residual' in name:
                x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
                if self.disable_skip:
                    skips[-1] = torch.ones_like(skips[-1]) # todo: make cleaner
            else:
                # breakpoint()
                self.debug and print("Block name: ", name)
                # dynamically resize the original pde_residual to current x spatial dims
                if pde_residual is not None:
                    pde_residual_resized = F.interpolate(pde_residual, size=x.shape[-2:], 
                                        mode='bilinear', align_corners=False)
                else:
                    pde_residual_resized = None
                # if residuals_by_resolution is not None:
                #     res = int(name.split('x')[0])  # Extract res from name like '64x64_block0'
                #     pde_residual_resized = residuals_by_resolution[res]
                # else:
                #     pde_residual_resized = None
                x = block(x, emb, pde_residual_resized, pde_residual_severity) if isinstance(block, UNOBlock) else block(x)
                if not self.disable_skip:
                    skips.append(x)
                    self.debug and print("Skipssss: ", name)
                else:
                    self.debug and skips.append(torch.ones_like(x))

        # Decoder.
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if 'aux_up' in name:
                aux = block(aux)
            elif 'aux_norm' in name:
                tmp = block(x)
            elif 'aux_conv' in name:
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                self.debug and print("Block name: ", name)
                if x.shape[1] != block.in_channels:
                    # x = torch.cat([x, skips.pop()], dim=1)
                    ### include this to support odd dimensioned resolutions
                    if x.shape[-2:] != skips[-1].shape[-2:]:
                        # Resize the skip to match x
                        skip_aligned = F.interpolate(skips.pop(), size=x.shape[-2:], mode='nearest')
                    else:
                        skip_aligned = skips.pop()
                    x = torch.cat([x, skip_aligned], dim=1)
                # breakpoint()
                # dynamically resize the original pde_residual to current x spatial dims
                if pde_residual is not None:
                    pde_residual_resized = F.interpolate(pde_residual, size=x.shape[-2:], 
                                        mode='bilinear', align_corners=False)
                else:
                    pde_residual_resized = None
                # if residuals_by_resolution is not None:
                #     res = int(name.split('x')[0])  # Extract res from name like '64x64_block0'
                #     pde_residual_resized = residuals_by_resolution[res]
                # else:
                #     pde_residual_resized = None
                x = block(x, emb, pde_residual_resized, pde_residual_severity)
        return aux
        
    
    def get_grid(self, shape, device):
            batchsize, size_x, size_y = shape[0], shape[2], shape[3]
            gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
            gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
            gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
            gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
            return torch.cat((gridx, gridy), dim=-1).\
                transpose(-1,-2).transpose(-2,-3).to(device)

#----------------------------------------------------------------------------
class UNOBlock(torch.nn.Module):
    def __init__(self,
        in_channels, 
        out_channels, 
        emb_channels,
        n_modes,
        min_n_modes=None,  #to support up scaling incase x shape is lesser than n_modes
        rank = 1.0,
        up = False,
        down = False,
        attention = False,
        num_heads = None,
        channels_per_head=64,
        dropout = 0.,
        skip_scale = 1,
        eps = 1e-5,
        group_norm=True,
        resample_filter=[1,1], 
        resample_proj=False,
        #adaptive_scale,                
        init = dict(),
        init_zero = dict(init_weight=0),
        init_attn = None,
        spectral_conv="standard",
        debug=False,
        pde_residual_mode="freq_attn",
        pde_residual_mode_secondary="concat",
        residual_gate_type="scalar",  # 'scalar' or 'spatial'
        use_alpha=True,
        use_gating=True,
        gating_mode=1,
        do_conjugate=True      # Use conjugate in freq_complex mode
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.emb_channels = emb_channels
        self.num_heads = 0 if not attention else num_heads if num_heads is not None \
            else out_channels // channels_per_head
        self.dropout = dropout
        self.skip_scale = skip_scale
        #self.adaptive_scale = adaptive_scale
        self.min_n_modes = min_n_modes if min_n_modes else n_modes  # Use `minimum_n_modes` if provided
        self.spectral_conv = spectral_conv
        self.debug = debug
        self.pde_residual_mode = pde_residual_mode
        self.pde_residual_mode_secondary = pde_residual_mode_secondary
        self.use_gating = use_gating
        if self.pde_residual_mode != "hybrid":
            assert self.pde_residual_mode_secondary == self.pde_residual_mode

        if up and down:
            raise ValueError("up and down cannot both be true at once")
        output_scaling_factor = 1
        if up:
            output_scaling_factor = 2
        if down:
            output_scaling_factor = 0.5

        if group_norm:
            self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        else:
            self.norm0 = nn.Identity()

        if self.pde_residual_mode == "no_pde_res":
            self.conv0 = SpectralConv(
                in_channels=in_channels,
                out_channels=out_channels,
                output_scaling_factor=output_scaling_factor,
                n_modes=n_modes,
                rank=rank,
                factorization='ComplexTucker')
        elif self.pde_residual_mode in ["freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex", "hybrid", "concat"]:
            n_modes=self.min_n_modes
            self.conv0 = SpectralConv2d_tucker_opscaling(
                in_channels=in_channels,
                out_channels=out_channels,
                n_modes=n_modes,
                output_scaling_factor=(output_scaling_factor,output_scaling_factor),
                rank=rank,
                factorization='ComplexTucker',
                debug=debug,
                pde_residual_mode=pde_residual_mode_secondary,
                residual_gate_type=residual_gate_type,
                use_alpha=use_alpha,
                gating_mode=gating_mode, use_gating=use_gating,do_conjugate=do_conjugate
            )

        self.affine = Linear(
            in_features=emb_channels, 
            out_features=out_channels*2,
            **init
        )
        if group_norm:
            self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        else:
            self.norm1 = nn.Identity()

        if self.pde_residual_mode == "no_pde_res":
            self.conv1 = SpectralConv(
                in_channels=out_channels,
                out_channels=out_channels,
                output_scaling_factor=1,
                n_modes=n_modes,
                rank=rank,
                factorization='ComplexTucker' )
        elif self.pde_residual_mode in ["freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex", "hybrid", "concat"]:
            self.conv1 = SpectralConv2d_tucker_opscaling(
                in_channels=out_channels,
                out_channels=out_channels,
                n_modes=n_modes,
                output_scaling_factor=(1,1),
                rank=rank,
                factorization='ComplexTucker',
                debug=debug,
                pde_residual_mode=pde_residual_mode_secondary,
                residual_gate_type=residual_gate_type,
                use_alpha=use_alpha,
                gating_mode=gating_mode, use_gating=use_gating, do_conjugate=do_conjugate
            )

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels != in_channels else 0
            self.skip = Conv2d(
                in_channels=in_channels, 
                out_channels=out_channels,
                kernel=kernel,
                resample_filter=resample_filter,
                up=up,
                down=down,
                **init
            )
            #kernel=kernel, up=up, down=down, resample_filter=resample_filter, **init)

        if self.num_heads:
            self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
            self.qkv = Conv2d(in_channels=out_channels, out_channels=out_channels*3, kernel=1, **(init_attn if init_attn is not None else init))
            self.proj = Conv2d(in_channels=out_channels, out_channels=out_channels, kernel=1, **init_zero)
        
        if self.use_gating and self.pde_residual_mode in [ "freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex", "hybrid"]:
            self.residual_gate = ResidualGate(
                emb_channels    = emb_channels,
                gate_type       = residual_gate_type,
                residual_channels = 1   # assumes residual shape is (B, in_channels, H, W)
            )

    def forward(self, x, emb, pde_residual=None, pde_residual_severity=None):
        ###only for inf backward support
        try:
            if self.use_gating == False:
                self.use_gating = False
        except:
            self.use_gating = True
                
        if self.pde_residual_mode in ["concat", "no_pde_res"]:
            # print("nopderes mode, making pde res none")
            pde_residual = None
        orig = x
        if pde_residual is not None and self.pde_residual_mode in [ "freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex", "hybrid"]:
            gate = self.residual_gate(pde_residual, emb, pde_residual_severity) if self.use_gating else None # add residual gating based on diffusion smapling step / noise level
            self.debug and print("gate shape: ", gate.shape)
            x = self.conv0(silu(self.norm0(x)), pde_residual, gate)
        else:
            x = self.conv0(silu(self.norm0(x)))

        self.debug and print("x shape after conv0: ", x.shape)

        # x = self.conv0(silu(self.norm0(x)))

        params = self.affine(emb).unsqueeze(2).unsqueeze(3).to(x.dtype)
        scale, shift = params.chunk(chunks=2, dim=1)
        x = silu(torch.addcmul(shift, self.norm1(x), scale + 1))

        if pde_residual is not None and self.pde_residual_mode in [ "freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex", "hybrid"]:
            # resize original residual to current x spatial dims
            pde_residual_updated = F.interpolate(pde_residual, size=x.shape[-2:], mode='bilinear', align_corners=False)
            gate_updated = self.residual_gate(pde_residual_updated, emb, pde_residual_severity) if self.use_gating else None
            x = self.conv1(torch.nn.functional.dropout(x, p=self.dropout, training=self.training), pde_residual_updated, gate_updated)
        else:
            x = self.conv1(torch.nn.functional.dropout(x, p=self.dropout, training=self.training))
        
        # x = self.conv1(torch.nn.functional.dropout(x, p=self.dropout, training=self.training))
        # breakpoint()
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.num_heads:
            q, k, v = self.qkv(self.norm2(x)).reshape(x.shape[0] * self.num_heads, x.shape[1] // self.num_heads, 3, -1).unbind(2)
            w = AttentionOp.apply(q, k)
            a = torch.einsum('nqk,nck->ncq', w, v)
            x = self.proj(a.reshape(*x.shape)).add_(x)
            x = x * self.skip_scale
        return x

class SpectralConv2d_tucker_opscaling(nn.Module):
    def __init__(
        self,
        in_channels, out_channels,
        n_modes,                # tuple (modes1, modes2)
        output_scaling_factor, 
        rank,
        factorization='ComplexTucker',
        debug=False,
        pde_residual_mode="freq_attn",
        residual_gate_type="scalar",
        gating_mode=1,          # NEW: Different gating strategies
        use_alpha=True,         # Simple boolean: use alpha or not
        use_gating=True,       # Use gating mechanism
        alpha_type="learnable", # "learnable" or "fixed" 
        alpha_init=0.1,         # Initial alpha value
        do_conjugate=True      # Use conjugate in freq_complex mode
    ):
        super().__init__()
        self.modes1, self.modes2 = n_modes
        self.output_scaling_factor = output_scaling_factor
        self.debug = debug
        self.pde_residual_mode = pde_residual_mode
        self.residual_gate_type = residual_gate_type
        self.gating_mode = gating_mode
        self.use_alpha = use_alpha
        self.alpha_type = alpha_type
        self.use_gating = use_gating
        self.do_conjugate = do_conjugate 

        # wrap the NeuralOp Tucker‐factorised conv
        self.inner = SpectralConv(
            in_channels=in_channels,
            out_channels=out_channels,
            output_scaling_factor=output_scaling_factor,
            n_modes=n_modes,
            rank=rank,
            factorization=factorization
        )
        #  Learnable alpha parameters for frequency masking
        if self.use_alpha and pde_residual_mode in ["freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex"]:
            if alpha_type == "learnable":
                self.alpha = nn.Parameter(torch.ones(1, 1, 2*self.modes1, self.modes2) * alpha_init)
            else:  # "fixed"
                self.register_buffer('alpha', torch.ones(1, 1, 2*self.modes1, self.modes2) * alpha_init)

    def _compute_attention_base(self, x_ft, residual_ft):
        """Compute attention base for different modes - cleaner separation of logic"""
        
        if self.pde_residual_mode == "freq_mag":
            return torch.abs(residual_ft)
            
        elif self.pde_residual_mode == "freq_complex":
            if self.do_conjugate:
                attn = (x_ft * torch.conj(residual_ft)).sum(dim=1, keepdim=True)
            else:
                attn = (x_ft * residual_ft).sum(dim=1, keepdim=True)
            attn = attn / torch.sqrt(torch.tensor(x_ft.shape[1], dtype=torch.float32, device=x_ft.device))
            return torch.abs(attn)
        elif self.pde_residual_mode == "freq_attn_real":
            Q = x_ft.real
            K = residual_ft.real
            if K.shape[1] == 1 and Q.shape[1] != 1:
                K = K.expand(-1, Q.shape[1], -1, -1)

            scale_factor = torch.sqrt(torch.tensor(Q.shape[1], dtype=torch.float32)).to(x_ft.device)
            attn_logits = (Q * K) / scale_factor
                
            return attn_logits
            
        elif self.pde_residual_mode == "freq_attn":
            Q_real, Q_imag = x_ft.real, x_ft.imag
            K_real, K_imag = residual_ft.real, residual_ft.imag
            
            # Handle broadcasting
            if K_real.shape[1] == 1 and Q_real.shape[1] != 1:
                K_real = K_real.repeat(1, Q_real.shape[1], 1, 1)
            if K_imag.shape[1] == 1 and Q_imag.shape[1] != 1:
                K_imag = K_imag.repeat(1, Q_imag.shape[1], 1, 1)
            
            scale_factor = torch.sqrt(torch.tensor(Q_real.shape[1], dtype=torch.float32)).to(x_ft.device)
            attn_logits_real = (Q_real * K_real) / scale_factor
            attn_logits_imag = (Q_imag * K_imag) / scale_factor
            # Normalize attention 
            attn_logits_real = attn_logits_real / (attn_logits_real.abs().max(dim=-1, keepdim=True)[0] + 1e-8)
            attn_logits_imag = attn_logits_imag / (attn_logits_imag.abs().max(dim=-1, keepdim=True)[0] + 1e-8)
        
            attn_logits = (attn_logits_real + attn_logits_imag) 
            return attn_logits
            
        else:  # "freq_additive"
            return residual_ft

    def _apply_gating_strategy(self, mask, gate, mode="low"):
        """Apply different gating strategies for ablation studies"""
        if gate is None:
            return mask
            
        if self.gating_mode == 1:  # Linear interpolation (original)
            self.debug and print("Using linear interpolation for gating.")
            return gate * mask + (1 - gate)
        elif self.gating_mode == 2:  # Additive with identity
            self.debug and print("Using additive gating with identity path.")
            return gate + (1 - gate) * mask
        elif self.gating_mode == 3:  # Pure multiplicative
            self.debug and print("Using pure multiplicative gating.")
            return gate * mask
        elif self.gating_mode == 4:  # Inverse gating
            self.debug and print("Using inverse gating (1 - gate).")
            return (1 - gate) * mask
        elif self.gating_mode == 5:  # Sigmoid gating
            return torch.sigmoid(gate) * mask
        else:
            raise ValueError(f"Unknown gating_mode: {self.gating_mode}")

    def _apply_frequency_masking(self, x_ft, pde_residual, gate):
        """Apply frequency domain masking with configurable strategies"""
        residual_ft = torch.fft.rfft2(pde_residual)
        # Compute attention base
        base = self._compute_attention_base(x_ft, residual_ft)

        if self.use_alpha:
            self.debug and print("Using learnable/fixed alpha for frequency masking.")
            # Use learnable/fixed alpha
            # Split alpha for low and high frequencies
            alpha_low = self.alpha[:, :, :self.modes1, :self.modes2]
            alpha_high = self.alpha[:, :, self.modes1:, :self.modes2]
            
            # Process low frequencies
            low_slice = base[:, :, :self.modes1, :self.modes2]
            mask_low = torch.sigmoid(alpha_low * low_slice)
            
            # Process high frequencies  
            high_slice = base[:, :, -self.modes1:, :self.modes2]
            mask_high = torch.sigmoid(alpha_high * high_slice)
        else:
            self.debug and print("Using base attention directly without alpha.")
            # No alpha - just use base attention directly
            mask_low = torch.sigmoid(base[:, :, :self.modes1, :self.modes2])
            mask_high = torch.sigmoid(base[:, :, -self.modes1:, :self.modes2])
        
        ###only for inf backward support can remove later
        try:
            if self.use_gating == False:
                self.use_gating = False
        except:
            self.use_gating = True
        try:
            if self.use_alpha == False:
                self.use_alpha = False
        except:
            self.use_alpha = True
        # Apply gating for low frequencies
        if self.use_gating and gate is not None:
            # print("Applying gating mechanism.")
            if self.residual_gate_type == "spatial":
                gate_ft = torch.fft.rfft2(gate)
                gate_low = gate_ft[:, :, :self.modes1, :self.modes2]
                gate_high = gate_ft[:, :, -self.modes1:, :self.modes2]
                mask_low = self._apply_gating_strategy(mask_low, gate_low, "low")
                mask_high = self._apply_gating_strategy(mask_high, gate_high, "high")
            else:  # scalar gate
                mask_low = self._apply_gating_strategy(mask_low, gate, "low")
                mask_high = self._apply_gating_strategy(mask_high, gate, "high")
        
        # Apply masking
        mask = torch.zeros_like(x_ft)
        mask[:, :, :self.modes1, :self.modes2] = mask_low
        mask[:, :, -self.modes1:, :self.modes2] = mask_high
        
        # Apply masking strategy
        if self.pde_residual_mode == "additive":
            return x_ft - mask  # Subtractive approach
        else:
            return x_ft * mask  # Multiplicative approach

    def forward(self, x, pde_residual=None, gate=None):
        B, C, H, W = x.shape

        if not hasattr(self, 'do_conjugate'): #default True unless set false , backward compatibility
            self.do_conjugate = True
        # Early return if no residual processing needed
        if self.pde_residual_mode == "concat" or pde_residual is None:
            x_ft = torch.fft.rfft2(x)
            scaled_H = int(H * self.output_scaling_factor[0])
            scaled_W = int(W * self.output_scaling_factor[1])
            x_phys = torch.fft.irfft2(x_ft, s=(scaled_H, scaled_W))

            return self.inner(x_phys)
        
        # Compute Fourier coefficients
        x_ft = torch.fft.rfft2(x)
        
        if self.debug:
            print(f"x_ft shape: {x_ft.shape}")
            print(f"Processing mode: {self.pde_residual_mode}")
            if gate is not None:
                print(f"Gate shape: {gate.shape}, type: {self.residual_gate_type}")
        
        # Apply frequency domain processing
        if self.pde_residual_mode in ["freq_mag", "freq_complex", "freq_attn_real", "freq_attn", "freq_additive"]:
            x_ft = self._apply_frequency_masking(x_ft, pde_residual, gate)
        
        # Convert back to physical space with scaling
        scaled_H = int(H * self.output_scaling_factor[0])
        scaled_W = int(W * self.output_scaling_factor[1])
        x_phys = torch.fft.irfft2(x_ft, s=(scaled_H, scaled_W))
        
        return self.inner(x_phys)


    #----------------------------------------------------------------------------
class ResidualGate(nn.Module):
    def __init__(self, emb_channels: int, gate_type: str = "scalar", residual_channels: int = 1):
        """
        Learnable gate to modulate the influence of PDE residuals using noise embedding (emb).
        - gate_type: 'scalar' or 'spatial' 
        Provides dynamic control based on the diffusion process stage
        Scalar gate computes a single scalar value for the entire residual per batch sample
        Spatial gate computes a spatially varying gate for each pixel in the residual per batch sample.
        """
        super().__init__()
        self.gate_type = gate_type

        if gate_type == "scalar":
            self.net = nn.Sequential(
                nn.Linear(emb_channels + 1, emb_channels),
                nn.ReLU(),
                nn.Linear(emb_channels, 1),
                nn.Sigmoid()
            )

        elif gate_type == "spatial":
            self.net = nn.Sequential(
                nn.Conv2d(emb_channels + residual_channels, residual_channels, kernel_size=1),
                nn.Sigmoid()
            )
        else:
            raise ValueError(f"Unsupported gate_type: {gate_type}")

    def forward(self, pde_residual: torch.Tensor, emb: torch.Tensor, pde_residual_severity: torch.Tensor = None) -> torch.Tensor:
        """
        Inputs:
            pde_residual: (B, C, H, W)
            emb: (B, emb_channels)
            pde_residual_severity: (B, 1), optional. Precomputed severity statistic from the
                raw (pre-normalization) residual. When the residual fed into this block has
                already been per-sample mean-centered (see get_normalized_pde_residual in
                loss.py), torch.mean(pde_residual, dim=[2,3]) is ~0 for every sample and carries
                no severity information, so the scalar gate degenerates to reacting only to
                `emb`. Passing this in restores that signal.
        Output:
            gated_residual: same shape as pde_residual
        """
        B, C, H, W = pde_residual.shape
        # print("pde_residual.shape, emb.shape:", pde_residual.shape, emb.shape)

        if self.gate_type == "scalar":
            if pde_residual_severity is not None:
                mean_res = pde_residual_severity  # (B, 1)
            else:
                mean_res = torch.mean(pde_residual, dim=[2, 3])  # (B, C)
                mean_res = mean_res.mean(dim=1, keepdim=True)    # (B, 1)
            gate_input = torch.cat([emb, mean_res], dim=1)   # (B, emb+1)
            gate = self.net(gate_input).view(B, 1, 1, 1)
            return gate

        elif self.gate_type == "spatial":
            emb_expanded = emb.view(B, -1, 1, 1).expand(-1, -1, H, W)
            gate_input = torch.cat([pde_residual, emb_expanded], dim=1)
            gate = self.net(gate_input)  # (B, 1, H, W)
            return gate
# ----------------------------------------------------------------------------


#==============================================================================
# NOT used by any current config (pde_residual_mode="residual_guided_freq_mask",
# or spectral_conv="standard"). Kept for reference / in case older experimental
# configs need to be reproduced; not part of the active code path.
#==============================================================================

class SigmaGate(nn.Module):
    """Scalar λ(σ,…) in [0,1] from the EDM embedding; schedules residual strength."""
    def __init__(self, emb_channels, init_bias=-2.0):  # start ≈ 0.12
        super().__init__()
        self.fc = nn.Linear(emb_channels, 1)
        with torch.no_grad():
            self.fc.weight.mul_(0.01)
            self.fc.bias.fill_(init_bias)
    def forward(self, emb):  # emb: [B, E]
        return torch.sigmoid(self.fc(emb)).view(-1, 1, 1, 1)  # [B,1,1,1]

class SpatialFiLM2D(nn.Module):
    """Spatial FiLM: y = (1 + s*Δγ) ⊙ x + s*Δβ from residual + global embedding."""
    def __init__(self, emb_channels, out_channels, scale=0.1):
        super().__init__()
        self.conv_r = nn.Conv2d(1, 2*out_channels, kernel_size=1, bias=True)
        self.fc_e   = nn.Linear(emb_channels, 2*out_channels)
        self.scale  = scale
        with torch.no_grad():
            self.conv_r.weight.zero_(); self.conv_r.bias.zero_()
            self.fc_e.weight.zero_();   self.fc_e.bias.zero_()
    def forward(self, r, emb):  # r: [B,1,H,W], emb: [B,E]
        rb = self.conv_r(r)                          # [B,2C,H,W]
        gb = self.fc_e(emb).unsqueeze(2).unsqueeze(3)  # [B,2C,1,1]
        dgamma, dbeta = torch.chunk(rb + gb, 2, dim=1)
        gamma = 1.0 + self.scale * dgamma
        beta  = self.scale * dbeta
        return gamma, beta


class SpectralConv2dTuckerSimple(nn.Module):
    """
    Tucker spectral conv with *simple* frequency-domain residual modulation.

    - inject_pos: 'pre'  -> modulate input spectrum before self.inner
                  'post' -> modulate output spectrum after self.inner
    - Mechanism: multiplicative mask on kept modes:
         mask = 1 + softplus(alpha) * sigmoid( |R_k|_norm / tau )
      where |R_k|_norm is per-sample, per-frequency magnitude normalized to [0,1].
    """

    def __init__(self,
        in_channels, out_channels,
        n_modes,                      # (m1, m2)
        output_scaling_factor,        # (sx, sy)
        rank,
        factorization="ComplexTucker",
        inject_pos: str = "post",     # 'pre' or 'post'
        alpha_init: float = 0.05,     # very small; kept stable by softplus
        tau: float = 1.0,             # temperature for the sigmoid
    ):
        super().__init__()
        assert inject_pos in ("pre", "post")
        self.m1, self.m2 = n_modes
        self.sx, self.sy = output_scaling_factor
        self.inject_pos  = inject_pos
        self.tau         = tau

        # The actual NeuralOp spectral conv
        self.inner = SpectralConv(
            in_channels=in_channels,
            out_channels=out_channels,
            output_scaling_factor=output_scaling_factor,
            n_modes=n_modes,
            rank=rank,
            factorization=factorization,
        )

        # Single learnable gain (kept non-negative with softplus)
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    # ---------------- helpers ----------------

    @staticmethod
    def _rfft2(x):
        # Ortho keeps scales consistent across sizes
        return torch.fft.rfft2(x, norm="ortho")

    @staticmethod
    def _irfft2(X, s):
        return torch.fft.irfft2(X, s=s, norm="ortho")

    def _kept_slice(self, Z):
        """
        Keep UNO rectangles in rfft2 tensor:
          Z: [B,C,H, Wf] where Wf = W//2 + 1
        Keep rows [:m1] and [-m1:] (vertical), and cols [:m2] (horizontal).
        """
        m1, m2 = self.m1, self.m2
        B, C, H, Wf = Z.shape

        # Clip in case configured modes exceed current size
        m1 = min(m1, H // 2 if H > 1 else 1)
        m2 = min(m2, Wf)

        kept = torch.zeros_like(Z)
        kept[..., :m1, :m2]  = Z[..., :m1, :m2]
        kept[..., -m1:, :m2] = Z[..., -m1:, :m2]
        return kept, m1, m2

    @staticmethod
    def _put_back_kept(full, kept, m1, m2):
        out = full.clone()
        out[..., :m1, :m2]  = kept[..., :m1, :m2]
        out[..., -m1:, :m2] = kept[..., -m1:, :m2]
        return out

    def _norm_mag(self, Rk, eps=1e-6):
        mag = torch.abs(Rk)  # [B,C_or_1,H, Wf]
        mag = mag / (mag.amax(dim=(-2, -1), keepdim=True) + eps)
        return mag

    # --------------- main forward ----------------

    def forward(self, x, pde_residual=None, gate=None):
        """
        x:            [B, Cin, H, W]
        pde_residual: [B, 1,   H, W] or None (assume already normalized at dataset/loss level)
        gate:         [B,1,1,1] optional extra scalar from the block (defaults to 1)
        """
        B, Cin, H, W = x.shape
        gate = 1.0 if gate is None else gate
        gain = F.softplus(self.alpha) * gate  # non-negative, scaled by optional gate

        # Regular path (no frequency modulation)
        def _inner_forward(x_phys):
            return self.inner(x_phys)

        # PRE: modulate input spectrum, then call inner
        if (pde_residual is not None) and (self.inject_pos == "pre"):
            # print("Using pre-injection mode")
            r = F.interpolate(pde_residual, size=(H, W), mode="bilinear", align_corners=False)  # [B,1,H,W]
            Xk = self._rfft2(x)   # [B,Cin,H,Wf]
            Rk = self._rfft2(r)   # [B,1,H,Wf]

            Xk_kept, m1, m2 = self._kept_slice(Xk)
            Rk_kept, _,  _  = self._kept_slice(Rk)

            # Build bounded multiplicative mask from residual magnitude
            m = self._norm_mag(Rk_kept)                      # [B,1,Hk,Wfk]
            # will only amplify, no attenuation
            # mask = 1.0 + gain * torch.sigmoid(m / self.tau)  # [B,1,Hk,Wfk]
            # symmetruic centered, can attentuate or amplify
            mask = 1.0 + gain * (2.0 * torch.sigmoid(m / self.tau) - 1.0)
            Xk_new = Xk_kept * mask                          # broadcast to channels

            Xk_mod = self._put_back_kept(Xk, Xk_new, m1, m2)
            x_phys = self._irfft2(Xk_mod, s=(int(H*self.sx), int(W*self.sy)))
            y = _inner_forward(x_phys)

        else:
            # Standard inner conv
            x_ft   = self._rfft2(x)
            x_phys = self._irfft2(x_ft, s=(int(H*self.sx), int(W*self.sy)))
            y = _inner_forward(x_phys)

        # POST: modulate output spectrum after inner
        if (pde_residual is not None) and (self.inject_pos == "post"):
            # print("Using post-injection mode")
            H2, W2 = y.shape[-2:]
            r = F.interpolate(pde_residual, size=(H2, W2), mode="bilinear", align_corners=False)

            Yk = self._rfft2(y)  # [B,Cout,H2,W2f]
            Rk = self._rfft2(r)  # [B,1,  H2,W2f]

            Yk_kept, m1, m2 = self._kept_slice(Yk)
            Rk_kept, _,  _  = self._kept_slice(Rk)

            m = self._norm_mag(Rk_kept)                      # [B,1,Hk,Wfk]
            mask = 1.0 + gain * torch.sigmoid(m / self.tau)  # [B,1,Hk,Wfk]
            Yk_new = Yk_kept * mask

            Yk_mod = self._put_back_kept(Yk, Yk_new, m1, m2)
            y = self._irfft2(Yk_mod, s=(H2, W2))

        return y


class SpectralConv2d(torch.nn.Module):
    """Original (pre-Tucker) spectral conv; no longer constructed anywhere."""
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes2 = modes2
        self.modes1 = modes1 #Number of Fourier modes to multiply, at most floor(N/2) + 1

        self.scale = (1 / (in_channels * out_channels))
        ### hack for NCCL issue when using complexFloat with DDP
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels,
                                                            self.modes1, self.modes2, 2, dtype=torch.float))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels,
                                                            self.modes1, self.modes2, 2, dtype=torch.float))
    # Complex multiplication
    def compl_mul2d(self, input, weights):
        # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(batchsize, self.out_channels,  x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2],  torch.view_as_complex(self.weights1))
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2],  torch.view_as_complex(self.weights2))
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x


class SpectralConv2d_opscaling(nn.Module):
    """'standard' spectral_conv implementation; removed from UNOBlock, only 'tucker' is supported now."""
    def __init__(self, in_channels, out_channels, modes1, modes2, output_scaling_factor=(1.0, 1.0), debug=False,
                 pde_residual_mode="freq_attn", residual_gate_type="scalar"):
        super(SpectralConv2d_opscaling, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes along height
        self.modes2 = modes2  # Number of Fourier modes along width
        self.output_scaling_factor = output_scaling_factor
        self.pde_residual_mode = pde_residual_mode
        self.residual_gate_type = residual_gate_type
        self.scale = (1 / (in_channels * out_channels))
        ### hack for NCCL issue when using complexFloat with DDP
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels,
                                                            self.modes1, self.modes2, 2, dtype=torch.float))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels,
                                                            self.modes1, self.modes2, 2, dtype=torch.float))
        self.debug = debug

        if self.pde_residual_mode in ["freq_mag", "freq_attn", "freq_attn_real", "freq_additive", "freq_complex"]:
            self.alpha = nn.Parameter(torch.ones(1, 1, self.modes1*2, self.modes2) * 0.1)  # (1, 1, M1*2, M2)
    # Complex multiplication
    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x, pde_residual=None, gate=None):
        batchsize, _, height, width = x.shape

        if self.pde_residual_mode == "pixel" and pde_residual is not None and gate is not None:
            masked = pde_residual * gate
            x = x + self.pixel_conv(masked)

        x_ft = torch.fft.rfft2(x)

        scalar_gate = None
        spatial_gate_ft = None
        if gate is not None:
            if self.residual_gate_type == "spatial" and gate.shape[2:] == (height, width):
                spatial_gate_ft = torch.fft.rfft2(gate)
            else:
                scalar_gate = gate  # broadcastable (B,1,1,1)
        mask = None
        if self.pde_residual_mode in ["freq_mag","freq_complex","freq_attn_real", "freq_attn", "additive"] and pde_residual is not None:
            residual_ft = torch.fft.rfft2(pde_residual)
            mask = torch.zeros_like(x_ft)

            if self.pde_residual_mode=="freq_mag":
                base = torch.abs(residual_ft)
            elif self.pde_residual_mode=="freq_complex":
                attn = (x_ft*torch.conj(residual_ft)).sum(dim=1,keepdim=True)
                attn = attn / torch.sqrt(torch.tensor(x_ft.shape[1], dtype=torch.float32, device=x_ft.device))
                base = torch.abs(attn)
            elif self.pde_residual_mode=="freq_attn_real":
                Q = x_ft.real
                K = residual_ft.real
                if K.shape[1] == 1 and Q.shape[1] != 1:
                    K = K.expand(-1, Q.shape[1], -1, -1)
                scale_factor = torch.sqrt(torch.tensor(Q.shape[1], dtype=torch.float32)).to(x.device)
                attn_logits = (Q * K) / scale_factor
                base = attn_logits
            elif self.pde_residual_mode=="freq_attn":
                Q_real = x_ft.real
                Q_imag = x_ft.imag
                K_real = residual_ft.real
                K_imag = residual_ft.imag
                if K_real.shape[1] == 1 and Q_real.shape[1] != 1:
                    K_real = K_real.repeat(1, Q_real.shape[1], 1, 1)
                if K_imag.shape[1] == 1 and Q_imag.shape[1] != 1:
                    K_imag = K_imag.repeat(1, Q_imag.shape[1], 1, 1)
                scale_factor = torch.sqrt(torch.tensor(Q_real.shape[1], dtype=torch.float32)).to(x.device)
                attn_logits_real = (Q_real * K_real) / scale_factor
                attn_logits_imag = (Q_imag * K_imag) / scale_factor
                attn_logits_real = attn_logits_real / (attn_logits_real.abs().max(dim=-1, keepdim=True)[0] + 1e-8)
                attn_logits_imag = attn_logits_imag / (attn_logits_imag.abs().max(dim=-1, keepdim=True)[0] + 1e-8)
                attn_logits = attn_logits_real + attn_logits_imag
                base = attn_logits
            else:  # "additive"
                base = residual_ft

            alpha_low  = self.alpha[:, :, :self.modes1, :]
            alpha_high = self.alpha[:, :, self.modes1:, :]

            low_slice  = base[:,:, :self.modes1, :self.modes2]
            mask_low = torch.sigmoid(alpha_low * low_slice)
            if spatial_gate_ft is not None:
                gate_low = spatial_gate_ft[:,:, :self.modes1, :self.modes2]
                mask_low = gate_low*mask_low + (1-gate_low)
            elif scalar_gate is not None:
                mask_low = scalar_gate*mask_low + (1-scalar_gate)
            mask[:,:, :self.modes1, :self.modes2] = mask_low

            high_slice = base[:,:, -self.modes1:, :self.modes2]
            mask_high = torch.sigmoid(alpha_high * high_slice)
            if spatial_gate_ft is not None:
                gate_high = spatial_gate_ft[:,:, -self.modes1:, :self.modes2]
                mask_high = gate_high*mask_high + (1-gate_high)
            elif scalar_gate is not None:
                mask_high = scalar_gate*mask_high + (1-scalar_gate)
            mask[:,:, -self.modes1:, :self.modes2] = mask_high

            if self.pde_residual_mode=="additive":
                x_ft = x_ft - mask
            else:
                x_ft = x_ft * mask

        out_ft = torch.zeros(batchsize, self.out_channels,  x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2],  torch.view_as_complex(self.weights1))
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2],  torch.view_as_complex(self.weights2))

        scaled_height = int(height * self.output_scaling_factor[0])
        scaled_width = int(width * self.output_scaling_factor[1])
        x = torch.fft.irfft2(out_ft, s=(scaled_height, scaled_width))
        return x

