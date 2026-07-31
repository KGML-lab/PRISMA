import os
import numpy as np
import scipy.io as sio
import torch

from training.datasets.dataset import Dataset
from training.evaluation_utils import get_kolmogorov_loss_diffusion_pde


class KolmogorovDataset(Dataset):
    def __init__(
        self,
        path,
        resolution=None,
        pde_direction='forward',
        use_labels=True,
        label_shape=None,
        normalizer_path=None,
        offset=0,
        num=None,
        train_downsample=False,
        normalizer='UnitGaussian',
        use_sparse_conditioning=False,
        unified_regime=None,
        **kwargs,
    ):
        super().__init__(
            gain=1.0,
            use_labels=use_labels,
            pde_direction=pde_direction,
            normalizer_path=normalizer_path,
            normalizer=normalizer,
        )

        self.use_sparse_conditioning = use_sparse_conditioning
        unified_regime = unified_regime or {}

        self.task_probs = unified_regime.get(
            'task_probs',
            {
                'full_fwd': 0.25,
                'full_inv': 0.25,
                'sparse_fwd': 0.2,
                'sparse_inv': 0.2,
                'uncond': 0.1,
            },
        )
        total_prob = sum(self.task_probs.values())
        if total_prob > 0:
            self.task_probs = {k: v / total_prob for k, v in self.task_probs.items()}
        self.task_types = list(self.task_probs.keys())
        self.task_prob_values = list(self.task_probs.values())
        self.sparse_obs_rates = unified_regime.get(
            'sparse_obs_rates',
            {
                'sparse_fwd': [0.03, 0.5],
                'sparse_inv': [0.03, 0.5],
            },
        )

        print('--- Initializing KolmogorovDataset ---')
        print(f'  PDE direction: {self.pde_direction}')

        if os.path.isdir(path):
            self.a, self.u = self.load_and_merge_data(path)
        else:
            raw = sio.loadmat(path)
            self.a = torch.as_tensor(raw['a'], dtype=torch.float32)
            self.u = torch.as_tensor(raw['u'], dtype=torch.float32)

        if self.u.ndim == 4 and self.u.shape[-1] == 1:
            self.u = self.u[..., 0]

        original_size = int(self.a.shape[-1])
        target_size = resolution if (train_downsample and resolution) else original_size
        sub = max(original_size // target_size, 1)

        if num is not None:
            self.a = self.a[offset:offset + num]
            self.u = self.u[offset:offset + num]

        self.a = self.a[:, ::sub, ::sub][:, :target_size, :target_size].to(torch.float32)
        self.u = self.u[:, ::sub, ::sub][:, :target_size, :target_size].to(torch.float32)
        print(f'  Downsampled data shapes: a={self.a.shape}, u={self.u.shape}')

        self.joint_data = self.normalize(self.a, self.u, gain=1.0, check_valid=True)
        print(f'  joint_data shape={self.joint_data.shape}')

        self.label_shape = label_shape if label_shape else self.joint_data.shape[1:]
        self.res = resolution

    @property
    def resolution(self):
        return self.res if self.res else self.joint_data.shape[2]

    @property
    def name(self):
        return 'KolmogorovDataset'

    @property
    def print_name(self):
        return 'kolmogorov'

    @property
    def pde_loss_function(self):
        return get_kolmogorov_loss_diffusion_pde

    @property
    def num_channels(self):
        return 2

    @property
    def y_dim(self):
        return 2

    @property
    def has_masks(self):
        return True

    def __len__(self):
        return len(self.joint_data)

    def __getitem__(self, idx):
        return self._getitem_unified(idx)

    def _getitem_unified(self, idx):
        au_data = self.joint_data[idx]
        if self.training:
            mask = self._generate_unified_mask(spatial_shape=au_data.shape[1:])
        else:
            mask = torch.ones((2, au_data.shape[1], au_data.shape[2]), dtype=torch.float32)
        return au_data, torch.zeros_like(au_data), mask

    def _generate_unified_mask(self, spatial_shape):
        h, w = spatial_shape
        m_a = torch.zeros((h, w), dtype=torch.float32)
        m_u = torch.zeros((h, w), dtype=torch.float32)
        task = np.random.choice(self.task_types, p=self.task_prob_values)

        if task == 'full_fwd':
            m_a = torch.ones((h, w), dtype=torch.float32)
        elif task == 'full_inv':
            m_u = torch.ones((h, w), dtype=torch.float32)
        elif task in self.sparse_obs_rates:
            min_rate, max_rate = self.sparse_obs_rates[task]
            alpha = 3.0
            r = torch.rand(1).item()
            obs_rate = min_rate + (1 - r**alpha) * (max_rate - min_rate)
            if torch.rand(1).item() < 0.5:
                obs_rate = min_rate + torch.rand(1).item() * (max_rate - min_rate) * 0.1
            sparse_mask = (torch.rand(spatial_shape) < obs_rate).float()
            if task == 'sparse_fwd':
                m_a = sparse_mask
            elif task == 'sparse_inv':
                m_u = sparse_mask

        return torch.stack([m_a, m_u], dim=0)

    def load_and_merge_data(self, dir_path):
        a_data = []
        u_data = []
        for file_name in sorted(os.listdir(dir_path)):
            if not file_name.endswith('.mat'):
                continue
            file_path = os.path.join(dir_path, file_name)
            raw = sio.loadmat(file_path)
            a_data.append(torch.as_tensor(raw['a'], dtype=torch.float32))
            u = torch.as_tensor(raw['u'], dtype=torch.float32)
            if u.ndim == 4 and u.shape[-1] == 1:
                u = u[..., 0]
            u_data.append(u)

        if not a_data:
            raise ValueError(f'No .mat files found under: {dir_path}')
        return torch.cat(a_data, dim=0), torch.cat(u_data, dim=0)
