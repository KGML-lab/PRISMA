import math
import numpy as np
import torch


def resolve_observed_count(sparsity_ratio, resolution):
    n_obs = int(round((1.0 - float(sparsity_ratio)) * resolution * resolution))
    return max(1, min(n_obs, resolution * resolution))


def make_random_mask(n_obs, resolution, device, seed=None):
    rng = np.random.default_rng(seed)
    indices = rng.choice(resolution * resolution, n_obs, replace=False)
    rows, cols = np.unravel_index(indices, (resolution, resolution))
    mask = torch.zeros((resolution, resolution), dtype=torch.float32, device=device)
    mask[rows, cols] = 1.0
    return mask


def make_circle_mask(n_obs, resolution, device, center=None):
    if center is None:
        cy = cx = (resolution - 1) / 2.0
    else:
        cy, cx = center

    yy, xx = torch.meshgrid(
        torch.arange(resolution, dtype=torch.float32, device=device),
        torch.arange(resolution, dtype=torch.float32, device=device),
        indexing='ij',
    )
    distances = (yy - cy) ** 2 + (xx - cx) ** 2
    order = torch.argsort(distances.reshape(-1))
    mask = torch.zeros(resolution * resolution, dtype=torch.float32, device=device)
    mask[order[:n_obs]] = 1.0
    return mask.reshape(resolution, resolution)


def _derive_rectangle_dims(n_obs, resolution):
    best_height, best_width = 1, n_obs
    best_overflow = best_height * best_width - n_obs
    limit = min(resolution, int(math.sqrt(n_obs)) + 2)

    for height in range(1, limit + 1):
        width = int(math.ceil(n_obs / height))
        if width > resolution:
            continue
        overflow = height * width - n_obs
        if overflow < best_overflow:
            best_height, best_width = height, width
            best_overflow = overflow

    return best_height, best_width


def make_rectangle_mask(n_obs, resolution, device):
    rect_height, rect_width = _derive_rectangle_dims(n_obs, resolution)
    top = max(0, (resolution - rect_height) // 2)
    left = max(0, (resolution - rect_width) // 2)

    mask = torch.zeros((resolution, resolution), dtype=torch.float32, device=device)
    mask[top:top + rect_height, left:left + rect_width] = 1.0
    return mask


def build_sparse_mask(sparsity_ratio, resolution, device, mask_pattern='random', seed=None):
    n_obs = resolve_observed_count(sparsity_ratio, resolution)
    mask_pattern = (mask_pattern or 'random').lower()

    if mask_pattern == 'random':
        mask = make_random_mask(n_obs, resolution, device, seed=seed)
    elif mask_pattern == 'circle':
        mask = make_circle_mask(n_obs, resolution, device)
    elif mask_pattern == 'rectangle':
        mask = make_rectangle_mask(n_obs, resolution, device)
    else:
        raise ValueError(f"Unknown sparse mask pattern: {mask_pattern}")

    return mask.unsqueeze(0).unsqueeze(0)
