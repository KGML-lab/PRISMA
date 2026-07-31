import os
import torch
import numpy as np
import scipy.io as sio
from training.utils import UnitGaussianNormalizer, ScaledGaussianNormalizer, ScaledGaussianNormalizer2
from torch.utils.data import Dataset as TorchDataset

class Dataset(TorchDataset):
    def __init__(self, gain=1.0, use_labels=True, pde_direction='forward',
                    normalizer_path=None, normalizer="UnitGaussian"):
        # Initialize common attributes
        self.gain = gain
        # NOTE: "conditional" mode support (sparse-conditioning curriculum, old_normalize, etc.)
        # was removed from this class. All dataset subclasses are "unified" mode only.

        if normalizer_path:
            self.normalizer_path = os.path.join(normalizer_path, "normalizers.npy")
        else:
            self.normalizer_path = None
        self.pde_direction = pde_direction
        self.pde_type = None
        self.input_normalizer = None
        self.output_normalizer = None
        self.normalizer = normalizer
        self.training = True  # Default to training mode


    @property
    def name(self):
        raise NotImplementedError("Subclasses should implement this property.")
    
    @property
    def num_channels(self):
        raise NotImplementedError("Subclasses should implement this property.")

    @property
    def resolution(self):
        raise NotImplementedError("Subclasses should implement this property.")

    @property
    def label_dim(self):
        return self.y_dim
    
    @property
    def pde_loss_function(self):
        raise NotImplementedError("Subclasses should implement this property.")

    def normalize(self, a_data: torch.Tensor, u_data: torch.Tensor, gain: float,
                check_valid: bool = False):
        """
        Initializes canonical normalizers for 'a' and 'u', and returns the stacked,
        normalized joint (a, u) tensor.
        """
        self.gain = gain
        # print("self.gain: ", self.gain)
        print("normalizer path: ", self.normalizer_path)
        # print("path exists: ", os.path.exists(self.normalizer_path) if self.normalizer_path else "No path provided")
        if self.normalizer_path and os.path.exists(self.normalizer_path):
            self.load_normalizers(self.normalizer_path)
            print("loading normalisers")
        else:
            print("Creating new normalisers")
            # Create canonical normalizers from the full dataset statistics
            if self.normalizer == "UnitGaussian":
                self.a_normalizer = UnitGaussianNormalizer(a_data)
                self.u_normalizer = UnitGaussianNormalizer(u_data)
            elif self.normalizer == "ScaledGaussian":
                self.a_normalizer = ScaledGaussianNormalizer(a_data)
                self.u_normalizer = ScaledGaussianNormalizer(u_data)
            else:
                self.a_normalizer = ScaledGaussianNormalizer2(a_data)
                self.u_normalizer = ScaledGaussianNormalizer2(u_data)

            if self.normalizer_path:
                self.save_normalizers(self.normalizer_path)

        # Set aliases for backward compatibility (norm_input/norm_output helpers below)
        self._set_conditional_normalizer_aliases()

        print(f"  [normalize] Stacking a_data ({a_data.shape}) and u_data ({u_data.shape})")
        au_normed = self.norm_tensor(torch.stack([a_data, u_data], dim=1))
        print(f"  [normalize] Joint tensor normed shape: {au_normed.shape}")
        if check_valid:
            denormed_tensor = self.denorm_tensor(au_normed)
            print(f"  [normalize check] Denormed tensor shape: {denormed_tensor.shape}")
            # Note: stacking for assertion should match the normalization stacking
            assert torch.isclose(denormed_tensor, torch.stack([a_data, u_data], dim=1), atol=1e-4).all()

        return au_normed

    def _set_conditional_normalizer_aliases(self):
        """Sets input/output normalizer aliases (used by norm_input/output helpers)."""
        if self.pde_direction == 'forward':
            self.input_normalizer = self.a_normalizer
            self.output_normalizer = self.u_normalizer
        else: # inverse
            self.input_normalizer = self.u_normalizer
            self.output_normalizer = self.a_normalizer

    def norm_tensor(self, tensor):
        """Normalize a tensor with two channels: channel 0 with a_normalizer, channel 1 with u_normalizer."""
        # print(f"  [norm_tensor] Input tensor shape: {tensor.shape}")
        assert tensor.shape[1] == 2, "Input tensor must have 2 channels (a, u)"
        normed_a = self.a_normalizer.encode(tensor[:, 0]) * self.gain
        normed_u = self.u_normalizer.encode(tensor[:, 1]) * self.gain
        result = torch.stack([normed_a, normed_u], dim=1)
        # print(f"  [norm_tensor] Channel 0 (a) normed: min={normed_a.min():.4f}, max={normed_a.max():.4f}, mean={normed_a.mean():.4f}, std={normed_a.std():.4f}")
        # print(f"  [norm_tensor] Channel 1 (u) normed: min={normed_u.min():.4f}, max={normed_u.max():.4f}, mean={normed_u.mean():.4f}, std={normed_u.std():.4f}")
        
        # print(f"  [norm_tensor] Output tensor shape: {result.shape}")
        return result
    
    def denorm_tensor(self, normed_tensor, device=None):
        """Denormalize a tensor with two channels: channel 0 with a_normalizer, channel 1 with u_normalizer."""
        # print(f"  [denorm_tensor] Input tensor shape: {normed_tensor.shape}")
        assert normed_tensor.shape[1] == 2, "Input tensor must have 2 channels (a, u)"
        # NOTE: previously defaulted to device="cpu" and force-moved normed_tensor there on
        # every call, silently round-tripping GPU tensors through the CPU (including in the
        # per-training-step pde_res_in_denorm path in loss.py). decode() already moves the
        # normalizer's mean/std to match the input tensor's device, so no forced move is
        # needed unless the caller explicitly wants the result on a specific device.
        if device is not None:
            normed_tensor = normed_tensor.to(device)
        denorm_a = self.a_normalizer.decode(normed_tensor[:, 0] / self.gain)
        denorm_u = self.u_normalizer.decode(normed_tensor[:, 1] / self.gain)
        result = torch.stack([denorm_a, denorm_u], dim=1)
        # print(f"  [denorm_tensor] Output tensor shape: {result.shape}")
        return result

    def norm_input(self, input_data):
        """Normalize input data for training"""
        return self.input_normalizer.encode(input_data) * self.gain

    def denorm_input(self, input_normed):
        """Denormalize input data"""
        input_normed = input_normed.to("cpu")
        return self.input_normalizer.decode(input_normed / self.gain)

    def norm_output(self, output_data):
        """Normalize output data for training"""
        return self.output_normalizer.encode(output_data) * self.gain

    def denorm_output(self, output_normed):
        """Denormalize output data"""
        output_normed = output_normed.to("cpu")
        return self.output_normalizer.decode(output_normed / self.gain)

    def update_normalizer_path(self,path):
        self.normalizer_path = os.path.join(path, "normalizers.npy")
        self.save_normalizers(self.normalizer_path)

    def save_normalizers(self, path):
        """Save canonical normalization parameters to the specified path."""
        if self.a_normalizer is None or self.u_normalizer is None:
            print("Warning: Normalizers not initialized. Cannot save.")
            return
        
        save_data = {
            'a_mean': self.a_normalizer.mean,
            'a_std': self.a_normalizer.std,
            'u_mean': self.u_normalizer.mean,
            'u_std': self.u_normalizer.std,
        }
        torch.save(save_data, path)

        #### old code for conditional version only
        # if self.pde_direction == 'forward':
        #     save_data = {
        #         'a_mean': self.input_normalizer.mean,
        #         'a_std': self.input_normalizer.std,
        #         'u_mean': self.output_normalizer.mean,
        #         'u_std': self.output_normalizer.std,
        #     }
        # else:  # For inverse 
        #     save_data = {
        #         'u_mean': self.input_normalizer.mean,
        #         'u_std': self.input_normalizer.std,
        #         'a_mean': self.output_normalizer.mean,
        #         'a_std': self.output_normalizer.std,
        #     }
        # torch.save(save_data, path)
        print(f"Normalization parameters saved to {path} with PDE direction '{self.pde_direction}'")
    
    def get_normalizers(self):
        """Return canonical normalization parameters."""
        if self.a_normalizer is None or self.u_normalizer is None: return None
        return {
            'a_mean': self.a_normalizer.mean,
            'a_std': self.a_normalizer.std,
            'u_mean': self.u_normalizer.mean,
            'u_std': self.u_normalizer.std,
        }
    
    def load_normalizers(self, path):
        """Load canonical normalization parameters and set up aliases."""
        checkpoint = torch.load(path)

        # Create and load canonical a_normalizer
        if self.normalizer == "UnitGaussian": self.a_normalizer = UnitGaussianNormalizer(torch.zeros(1))
        elif self.normalizer == "ScaledGaussian": self.a_normalizer = ScaledGaussianNormalizer(torch.zeros(1))
        else: self.a_normalizer = ScaledGaussianNormalizer2(torch.zeros(1))
        self.a_normalizer.mean = checkpoint['a_mean']
        self.a_normalizer.std = checkpoint['a_std']

        # Create and load canonical u_normalizer
        if self.normalizer == "UnitGaussian": self.u_normalizer = UnitGaussianNormalizer(torch.zeros(1))
        elif self.normalizer == "ScaledGaussian": self.u_normalizer = ScaledGaussianNormalizer(torch.zeros(1))
        else: self.u_normalizer = ScaledGaussianNormalizer2(torch.zeros(1))
        self.u_normalizer.mean = checkpoint['u_mean']
        self.u_normalizer.std = checkpoint['u_std']
        
        # Set aliases for backward compatibility
        self._set_conditional_normalizer_aliases()
        
        print(f"Canonical normalization parameters (a, u) loaded from {path}")

    def __getitem__(self, idx):
        raise NotImplementedError("Subclasses should implement this method.")

    def set_training(self, is_training):
        """Set dataset to training or evaluation mode"""
        self.training = is_training