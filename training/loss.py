# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Loss functions used in the paper
"Elucidating the Design Space of Diffusion-Based Generative Models"."""

from networkx import sigma
import torch
from torch_utils import persistence
from einops import rearrange
from torch_utils import training_stats
from training.evaluation_utils import compute_pde_loss
#----------------------------------------------------------------------------
# Loss function corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPLoss:
    def __init__(self, beta_d=19.9, beta_min=0.1, epsilon_t=1e-5):
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.epsilon_t = epsilon_t

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma(1 + rnd_uniform * (self.epsilon_t - 1))
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

#----------------------------------------------------------------------------
# Loss function corresponding to the variance exploding (VE) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VELoss:
    def __init__(self, sigma_min=0.02, sigma_max=100):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** rnd_uniform)
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------
# Improved loss function proposed in the paper "Elucidating the Design Space
# of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5, debug=False):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.debug = debug

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        # self.debug and print("rnd_normal shape: ", rnd_normal.shape)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        # We want to augment pipe both x and y at once. #cond diffusion code
        x_dim = images.size(1)
        all_images = torch.cat((images, labels), dim=1)
        all_images_augmented, augment_labels = augment_pipe(all_images) if augment_pipe is not None else (images, None)
        # Extract out the x and y components
        y = all_images[:, 0:x_dim]
        labels = all_images[:,  x_dim::]
        # self.debug and print("labels shape: ", labels.shape) # BS,H,W
        # self.debug and print(" y shape: ", y.shape) # BS,H,W
        # labels = rearrange(labels, 'bs h w -> bs 1 h w')


        n = torch.randn_like(y) * sigma
        # self.debug and print("shape of n: ", n.shape)
        # self.debug and print("shape of y+n: ", (y+n).shape)
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------
# EDM Loss function with PDE residual 


@persistence.persistent_class
class EDMLossResidual:
    def __init__(self, noise_src, sampler, P_mean=-1.2, P_std=1.2, sigma_data=0.5,
                 dataset_obj=None, normalize_pde_residual=False,
                 guided_pde_residual_mode=False, pde_res_in_denorm=False, debug=False):
        """
        Args:
            dataset_obj: Dataset object with denorm_tensor method (unified mode only)
        """
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        print("Sigma data: ", self.sigma_data)
        self.noise_src = noise_src
        self.sampler = sampler
        self.debug = debug
        self.pde_res_tracker = None  # Will be set from training loop
        self.dataset_obj = dataset_obj  # Store the dataset object
        self.normalize_pde_residual = normalize_pde_residual
        self.guided_pde_residual_mode = guided_pde_residual_mode
        self.pde_res_in_denorm = pde_res_in_denorm
        print("Guided PDE residual mode:", self.guided_pde_residual_mode)

    def set_pde_res_tracker(self, tracker):
        """Set the PDE residual tracker"""
        self.pde_res_tracker = tracker

    def __call__(self, net, images, pde_loss_fn, pde_direction, labels=None, mask=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        # self.debug and print("rnd_normal shape: ", rnd_normal.shape)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        self.debug and print("sigma shape: ", sigma.shape) # BS,1,1,1
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        self.debug and print("weight shape: ", weight.shape) # BS,1,1,1

        # We want to augment pipe both x and y at once. #cond diffusion code
        x_dim = images.size(1)
        labels = images * mask  # labels are the masked version of images
        all_images = torch.cat((images, labels), dim=1)
        all_images_augmented, augment_labels = augment_pipe(all_images) if augment_pipe is not None else (images, None)
        # Extract out the x and y components
        y = all_images[:, 0:x_dim]
        labels = all_images[:,  x_dim::]

        if self.noise_src == "gauss":
            # Gaussian noise
            n = torch.randn_like(y) * sigma
        elif self.noise_src == "grf":
            # Gaussian Random Field noise
            n = self.sampler.sample(y.size(0)) * sigma
        else:
            raise ValueError(f"Unknown noise source: {self.noise_src}")
        noisy_y = y + n

        self.debug and print("shape of n: ", n.shape)
        self.debug and print("shape of y+n: ", (y+n).shape)

        # Compute residual for noisy input
        noisy_pde_input = noisy_y[:, 0:1]
        noisy_pde_output = noisy_y[:, 1:2]
        if self.guided_pde_residual_mode:
            # print("Forcing PDE residual computation in unified mode")
            pde_input = (1-mask[:, 0:1]) * noisy_pde_input + labels[:, 0:1] # labels is mask * images
            pde_output = (1-mask[:, 1:2]) * noisy_pde_output + labels[:, 1:2]
            if self.pde_res_in_denorm:
                # pde_input/pde_output are already (B,1,H,W) - cat along the existing
                # channel dim, not stack (stack would insert a *new* dim -> 5D tensor).
                pde_denorm = self.dataset_obj.denorm_tensor(torch.cat([pde_input, pde_output], dim=1))
                pde_input = pde_denorm[:, 0:1]
                pde_output = pde_denorm[:, 1:2]
            pde_residual = compute_pde_loss(pde_loss_fn, pde_direction, pde_input, pde_output, device=images.device).unsqueeze(1)
        else:
            pde_residual = compute_pde_loss(pde_loss_fn, pde_direction, noisy_pde_input, noisy_pde_output, device=images.device).unsqueeze(1)
        self.debug and print("Residual computed before forward pass, shape:", pde_residual.shape) # BS,1,H,W

        # Severity scalar for the residual gate, computed from the raw (pre-normalization)
        # residual so it isn't erased by the per-sample mean-centering below. log1p keeps it
        # bounded without self-normalizing away the very magnitude information the gate needs.
        pde_residual_severity = torch.log1p(pde_residual.abs().mean(dim=[2, 3]))

        # Normalize the residual to have std = sigma_data
        if self.normalize_pde_residual:
            self.debug and print("Normalizing PDE residual")
            pde_residual = self.get_normalized_pde_residual(pde_residual, self.sigma_data)
        D_yn = net(noisy_y, sigma, labels, pde_residual=pde_residual, pde_residual_severity=pde_residual_severity, mask=mask, augment_labels=augment_labels)
        self.debug and print("shape of D_yn: ", D_yn.shape) # BS,1,H,W

        loss = weight * ((D_yn - y) ** 2)

        if self.pde_res_tracker is not None:
            with torch.no_grad():
                D_yn_denorm = self.dataset_obj.denorm_tensor(D_yn)
                y_denorm = self.dataset_obj.denorm_tensor(y)
                labels_denorm = self.dataset_obj.denorm_tensor(labels)
                output_pde_residual = compute_pde_loss(pde_loss_fn, pde_direction, D_yn_denorm[:, 0:1], D_yn_denorm[:, 1:2]).unsqueeze(1)
            self.debug and print("Residual computed after forward pass, shape:", output_pde_residual.shape) # BS,1,H,W
            # Log residuals if tracker is available
            self.pde_res_tracker.log_residuals(output_pde_residual, sigma, getattr(self, '_current_step', 0))
            current_step = getattr(self, '_current_step', 0)

            self.pde_res_tracker.log_training_data_unified(
                ground_truth_a= y_denorm[:, 0:1],
                ground_truth_u= y_denorm[:, 1:2],
                model_input_a= labels_denorm[:, 0:1] * mask[:, 0:1],
                model_input_u= labels_denorm[:, 1:2] * mask[:, 1:2],
                predictions_a= D_yn_denorm[:, 0:1],
                predictions_u= D_yn_denorm[:, 1:2],
                mask_a=mask[:, 0:1],
                mask_u=mask[:, 1:2],
                pde_residuals=output_pde_residual,
                sigmas=sigma.squeeze(),
                step=current_step,
                direction=pde_direction,
                pde_loss_fn=pde_loss_fn
            )

        return loss
    
    def set_current_step(self, step):
        """Set current training step for logging"""
        self._current_step = step

    def get_normalized_pde_residual(self, residual, sigma_data=0.5):
        """
        Normalize PDE residual to have standard deviation matching sigma_data
        
        Args:
            residual: PDE residual tensor (B, 1, H, W)
            sigma_data: Target standard deviation (typically 0.5 or 1.0)
            
        Returns:
            Normalized residual with std = sigma_data
        """
        # Per-sample spatial normalization first (mean=0, std=1)
        mean = residual.mean(dim=[2, 3], keepdim=True)
        std = residual.std(dim=[2, 3], keepdim=True) + 1e-8
        normalized = (residual - mean) / std
        
        # Scale to target sigma_data
        normalized = normalized * sigma_data
        
        # # Clip outliers to avoid extreme values (optional)
        # threshold = 3.0 * sigma_data
        # normalized = torch.clamp(normalized, -threshold, threshold)
        
        return normalized

#----------------------------------------------------------------------------
# EDM Loss function wrapper

class EDMLossWrapper:
    def __init__(self, loss_type="edm", noise_src="grf", sampler=None, pde_loss_fn=None,
                 pde_direction=None, sigma_data=None,
                 dataset_obj=None, normalize_pde_residual=False,
                 guided_pde_residual_mode=False, pde_res_in_denorm=False, debug=False):
        self.loss_type = loss_type.lower()
        self.noise_src = noise_src
        self.sampler = sampler
        self.guided_pde_residual_mode = guided_pde_residual_mode
        self.pde_loss_fn = pde_loss_fn
        self.pde_direction = pde_direction
        self.debug = debug
        self.sigma_data = sigma_data

        if self.loss_type == "edm":
            self.loss_fn = EDMLoss(noise_src=self.noise_src, debug=debug)
        elif self.loss_type == "edm_residual":
            self.loss_fn = EDMLossResidual(noise_src=self.noise_src, sampler=self.sampler,
                                           sigma_data=sigma_data, dataset_obj=dataset_obj,
                                           normalize_pde_residual=normalize_pde_residual,
                                           guided_pde_residual_mode=guided_pde_residual_mode,
                                           pde_res_in_denorm=pde_res_in_denorm, debug=debug)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def __call__(self, net, images, labels, masks=None, augment_pipe=None):
        self.debug and print("In the Loss Wrapper")
        if self.loss_type == "edm":
            self.debug and print("Calling regular edm loss")
            return self.loss_fn(net, images, labels, augment_pipe)
        elif self.loss_type == "edm_residual":
            self.debug and print("calling edm residual loss")
            return self.loss_fn(net, images, self.pde_loss_fn, self.pde_direction, labels, masks, augment_pipe)
