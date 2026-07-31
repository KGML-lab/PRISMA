import torch
import os
import numpy as np
import scipy.io as sio
from training.datasets.dataset import Dataset
from training.evaluation_utils import get_burger_loss_diffusion_pde

class DiffusionPDEBurgersDataset(Dataset):
    def __init__(self, path, resolution=None, pde_direction='forward', use_labels=True,
                label_shape=None, normalizer_path=None, offset=0, num=None,
                train_downsample=False, normalizer="UnitGaussian",
                use_sparse_conditioning=False, unified_regime=None, **kwargs):
        """
        Initialize and load data from a single .mat file or a directory containing multiple .mat files.

        Args:
            path (str): Path to a single .mat file or a directory with multiple .mat files.
            pde_direction (str): Specifies 'forward' or 'inverse' direction for setting input and output.
        """
        # Load data depending on whether path is a directory or a single file
        super().__init__(gain=1.0, use_labels=use_labels, pde_direction=pde_direction,
                normalizer_path=normalizer_path, normalizer=normalizer)

        self.use_sparse_conditioning = use_sparse_conditioning
        unified_regime = unified_regime or {}
        self.task_probs = unified_regime.get('task_probs', {
            'full_fwd': 0.25, 'full_inv': 0.25, 'sparse_fwd': 0.2, 'sparse_inv': 0.2, 'uncond': 0.1
        })
        # Normalize probabilities to sum to 1
        total_prob = sum(self.task_probs.values())
        if total_prob > 0:
            self.task_probs = {k: v / total_prob for k, v in self.task_probs.items()}

        self.task_types = list(self.task_probs.keys())
        self.task_prob_values = list(self.task_probs.values())

        # Define the observation rate ranges for sparse tasks from the new dictionary
        self.sparse_obs_rates = unified_regime.get('sparse_obs_rates', {
            'sparse_fwd': [0.03, 0.5],
            'sparse_inv': [0.03, 0.5]
        })

        print(f"--- Initializing DiffusionPDEBurgeresDataset ---")
        print(f"  PDE direction: {self.pde_direction}")

        if os.path.isdir(path):
            self.a, self.u = self.load_and_merge_data(path)
        else:
            training_raw_data = sio.loadmat(path)
            self.a = torch.tensor(training_raw_data["output"], dtype=torch.float32)
            self.u = torch.tensor(training_raw_data["output"], dtype=torch.float32) #training script will have a and u
    
        original_size = 128
        if train_downsample:
            target_size =  resolution if resolution else original_size
        else:
            target_size = original_size
        sub = original_size // target_size 
        # Apply optional slicing for evaluation subset
        if num is not None:
            self.a = self.a[offset:offset + num]
            self.u = self.u[offset:offset + num]

        self.a = torch.tensor(self.a[:, ::sub, ::sub][:, :target_size, :target_size], dtype=torch.float32)
        self.u = torch.tensor(self.u[:, ::sub, ::sub][:, :target_size, :target_size], dtype=torch.float32)
        print(f"  Downsampled data shapes: a={self.a.shape}, u={self.u.shape}")

        self.joint_data = self.normalize(self.a, self.u, gain=1.0, check_valid=True)
        print(f"  joint_data shape={self.joint_data.shape}")

        self.label_shape = label_shape if label_shape else self.joint_data.shape[1:]
        self.res = resolution
        # self.pde_type = "Darcy"

    @property
    def resolution(self):
        return self.res if self.res else self.joint_data.shape[2]
    
    @property
    def name(self):
        return "DiffusionPDEBurgersDataset"
    
    @property
    def print_name(self):
        return "diffusion_pde_burgers" 
    
    @property
    def pde_loss_function(self):
        return get_burger_loss_diffusion_pde  

    @property
    def num_channels(self):
        return 2

    @property
    def y_dim(self):
        """How many channels are in y?"""
        return 2

    @property
    def has_masks(self):
        """Indicates if dataset provides masks"""
        return True

    def __len__(self):
        return len(self.joint_data)

    def __getitem__(self, idx):
        return self._getitem_unified(idx)

    def _getitem_unified(self, idx):
        """Return a combined tensor and a dynamic mask for unified inpainting-style training."""
        # Clone so we don't modify the stored dataset tensors in-place
        au_data = self.joint_data[idx].clone()

        # Apply a random sensor mask to the 'a' channel (channel 0). Keep k sensor columns.
        device = au_data.device
        k = 5
        sensor_mask = self._random_sensor(k=k, grid_size=au_data.shape[1], device=device)
        # Ensure mask dtype matches au_data
        au_data[0] = au_data[0] * sensor_mask.to(dtype=au_data.dtype)

        if self.training:
            mask = self._generate_unified_mask(spatial_shape=au_data.shape[1:])
        else:
            # During evaluation, use a dummy mask and handle it outside
            mask = torch.ones((2, au_data.shape[1], au_data.shape[2]), dtype=torch.float32, device=device)
        # For unified, the 'label' is not used in the same way. We return a placeholder.
        return au_data, torch.zeros_like(au_data), mask

    def _random_sensor(self, k, grid_size, seed=None, device=None):
        """Return a binary mask with k sensor columns randomly placed in a grid of size [grid_size, grid_size].

        This places sensors as full columns (as in the example). If you prefer point sensors
        instead of full columns, change mask[row, col] assignments accordingly.
        """
        if device is None:
            device = torch.device('cpu')
        if seed is not None:
            torch.manual_seed(seed)
        # Select k unique columns
        cols = torch.randperm(grid_size, device=device)[:k]
        mask = torch.zeros((grid_size, grid_size), dtype=torch.float32, device=device)
        for i in cols:
            mask[:, i] = 1.0
        return mask

    def _generate_unified_mask(self, spatial_shape):
        """
        Generates a unified 2-channel conditioning mask 'm' based on a multi-task sampling strategy.
        """
        H, W = spatial_shape
        m_a = torch.zeros((H, W), dtype=torch.float32)
        m_u = torch.zeros((H, W), dtype=torch.float32)

        # Sample a task based on its probability.
        task = np.random.choice(self.task_types, p=self.task_prob_values)

        if task == 'full_fwd': # Full Forward (a -> u)
            m_a = torch.ones((H, W), dtype=torch.float32)
        elif task == 'full_inv':  # Full Inverse (u -> a)
            m_u = torch.ones((H, W), dtype=torch.float32)
        elif task in self.sparse_obs_rates: # Handle all sparse tasks defined in the dictionary
            min_rate, max_rate = self.sparse_obs_rates[task]
            
            # Power-law sampling to heavily favor values near the minimum (high sparsity)
            # Using inverse transform sampling with a power distribution
            alpha = 3.0  # Higher alpha means stronger bias toward min_rate
            r = torch.rand(1).item()
            
            # Apply power-law transformation to favor low values
            # This generates values heavily skewed toward min_rate
            obs_rate = min_rate + (1 - r**alpha) * (max_rate - min_rate)
            
            # Additional bias: 50% chance to use values very close to min_rate
            if torch.rand(1).item() < 0.5:
                # Use a value in the lowest 10% of the range
                obs_rate = min_rate + torch.rand(1).item() * (max_rate - min_rate) * 0.1
            
            # Create a random binary mask with that rate
            sparse_mask = (torch.rand(spatial_shape) < obs_rate).float()
            
            if task == 'sparse_fwd':
                m_a = sparse_mask
            elif task == 'sparse_inv':
                m_u = sparse_mask
        # else: task == 'uncond' -> m_a and m_u remain zeros

        mask = torch.stack([m_a, m_u], dim=0)
        # print("Unified mask shape:", mask.shape)
        # print("Task selected:", task)
        # print("m_a sum:", m_a.sum().item(), "m_u sum:", m_u.sum().item())
        return mask

    
    def load_and_merge_data(self, dir_path):
        """
        Load and merge data from all .mat files in a directory.
        
        Args:
            dir_path (str): Path to the directory containing multiple .mat files.
        
        Returns:
            tuple: Concatenated tensors for 'a' and 'u' data.
        """
        # Initialize lists to collect data
        a_data = []
        u_data = []

        # Iterate over all .mat files in the directory
        for file_name in os.listdir(dir_path):
            if file_name.endswith('.mat'):
                file_path = os.path.join(dir_path, file_name)
                training_raw_data = sio.loadmat(file_path)
                
                # Append data to the lists
                a_data.append(torch.tensor(training_raw_data["output"], dtype=torch.float32))
                u_data.append(torch.tensor(training_raw_data["output"], dtype=torch.float32))
        
        # Concatenate all data along the first dimension
        a_merged = torch.cat(a_data, dim=0)
        u_merged = torch.cat(u_data, dim=0)
        return a_merged, u_merged