"""
Posterior / uncertainty check for a trained checkpoint.

For a handful of fixed test samples, repeats the SAME conditioning (same
observation/mask) through the sampler N times with different random latents
only ("ensemble members"), then measures:
  - ensemble spread (per-pixel std across the N members)
  - spread vs. observation mode (full/sparse/noisy) -- a genuine posterior
    should show more spread under more ill-posed conditioning (sparse/noisy)
    and less under full observation. A collapsed/deterministic model would
    show ~0 spread everywhere regardless of conditioning.
  - calibration/coverage: using ensemble mean +/- k*std as a per-pixel
    Gaussian interval, what fraction of ground-truth pixels actually fall
    inside, for k=1,2,3 (vs. the Gaussian-expected 68%/95%/99.7%)?
  - correlation between per-sample mean spread and per-sample mean error
    (does the model's uncertainty track when it's likely to be wrong?)

Reuses evaluate_checkpoints.py's exact network loading, dataset construction,
and mask/label construction per test_mode so the conditioning here is
identical to standard evaluation -- this script does not modify
evaluate_checkpoints.py.

Example:
    python analysis/check_uncertainty.py \\
      --checkpoint_dir <path to a training run dir with network-snapshot-*.pkl> \\
      --data <path to test .mat file> --test_direction forward \\
      --kimg_interval 20000 --test_mode sparse --sparsity_ratio=0.97 \\
      --mask_filling_mode=zero --num_samples=10 --n_members=16 \\
      --num_steps=18 --outdir=results/uncertainty_check
"""
import os
import sys
import json
import pickle
import click
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import dnnlib
from torch_utils import misc

from evaluate_checkpoints import (
    edm_sampler, get_masked_noisy_labels, apply_masks,
)
from sparse_mask_utils import build_sparse_mask
from training import evaluation_utils
from training.evaluation_utils import compute_relative_error


def build_conditioning(images_real, test_mode, effective_pde_direction, sparsity_ratio,
                        mask_filling_mode, noise_magnitude, mask_pattern, sample_idx, device):
    """Mirrors evaluate_checkpoints.py's evaluate_checkpoint() batch-loop mask/label
    construction, for a single sample (batch size 1)."""
    if test_mode == 'full':
        if effective_pde_direction == 'forward':
            m_a = torch.ones_like(images_real[:, 0:1])
            m_u = torch.zeros_like(images_real[:, 0:1])
        else:
            m_a = torch.zeros_like(images_real[:, 0:1])
            m_u = torch.ones_like(images_real[:, 0:1])
        masks = torch.cat([m_a, m_u], dim=1)
        labels = images_real * masks

    elif test_mode == 'noisy':
        if effective_pde_direction == 'forward':
            a_noisy = get_masked_noisy_labels(images_real[:, 0:1], sparsity_ratio, mask_filling_mode, noise_magnitude)
            u_zeros = torch.zeros_like(images_real[:, 1:2])
            labels = torch.cat([a_noisy, u_zeros], dim=1)
            m_a = torch.ones_like(images_real[:, 0:1])
            m_u = torch.zeros_like(images_real[:, 1:2])
        else:
            u_noisy = get_masked_noisy_labels(images_real[:, 1:2], sparsity_ratio, mask_filling_mode, noise_magnitude)
            a_zeros = torch.zeros_like(images_real[:, 0:1])
            labels = torch.cat([a_zeros, u_noisy], dim=1)
            m_a = torch.zeros_like(images_real[:, 0:1])
            m_u = torch.ones_like(images_real[:, 1:2])
        masks = torch.cat([m_a, m_u], dim=1)

    elif test_mode == 'sparse':
        if effective_pde_direction == 'forward':
            a_masks = build_sparse_mask(sparsity_ratio, images_real.shape[-1], device,
                                         mask_pattern=mask_pattern, seed=sample_idx)
            a_sparse = apply_masks(images_real[:, 0:1], a_masks, mode=mask_filling_mode)
            u_zeros = torch.zeros_like(images_real[:, 1:2])
            labels = torch.cat([a_sparse, u_zeros], dim=1)
            m_u = torch.zeros_like(images_real[:, 1:2])
            masks = torch.cat([a_masks, m_u], dim=1)
        else:
            u_masks = build_sparse_mask(sparsity_ratio, images_real.shape[-1], device,
                                         mask_pattern=mask_pattern, seed=sample_idx)
            u_sparse = apply_masks(images_real[:, 1:2], u_masks, mode=mask_filling_mode)
            a_zeros = torch.zeros_like(images_real[:, 0:1])
            labels = torch.cat([a_zeros, u_sparse], dim=1)
            m_a = torch.zeros_like(images_real[:, 1:2])
            masks = torch.cat([m_a, u_masks], dim=1)
    else:
        raise ValueError(f"Unknown test_mode: {test_mode}")

    return labels, masks


@click.command()
@click.option('--checkpoint_dir', type=str, required=True)
@click.option('--data', type=str, required=True)
@click.option('--test_direction', type=click.Choice(['forward', 'inverse']), required=True)
@click.option('--kimg_interval', type=int, required=True)
@click.option('--test_mode', type=click.Choice(['full', 'sparse', 'noisy']), default='full')
@click.option('--sparsity_ratio', type=float, default=0.97)
@click.option('--mask_filling_mode', type=str, default='zero')
@click.option('--mask_pattern', type=str, default='random')
@click.option('--noise_magnitude', type=float, default=1.0)
@click.option('--num_samples', type=int, default=10, help='Number of distinct fixed test samples')
@click.option('--n_members', type=int, default=16, help='Ensemble size per sample')
@click.option('--num_steps', type=int, default=18)
@click.option('--outdir', type=str, required=True)
def main(checkpoint_dir, data, test_direction, kimg_interval, test_mode, sparsity_ratio,
         mask_filling_mode, mask_pattern, noise_magnitude, num_samples, n_members, num_steps, outdir):
    device = torch.device('cuda')
    os.makedirs(outdir, exist_ok=True)

    config = dnnlib.EasyDict(json.loads(open(os.path.join(checkpoint_dir, "training_options.json")).read()))
    config.dataset_kwargs['path'] = data
    config.dataset_kwargs['num'] = num_samples
    config.dataset_kwargs['offset'] = 0
    dataset_obj = dnnlib.util.construct_class_by_name(**config.dataset_kwargs)
    if hasattr(dataset_obj, 'set_training'):
        dataset_obj.set_training(False)
    test_resolution = config.dataset_kwargs['resolution']

    effective_pde_direction = test_direction
    normalize_pde_residual = config.loss_kwargs.get('normalize_pde_residual', False)
    pde_res_in_denorm = config.loss_kwargs.get('pde_res_in_denorm', False)
    guided_pde_residual_mode = config.loss_kwargs.get('guided_pde_residual_mode', False)

    checkpoints = sorted(
        [os.path.join(checkpoint_dir, f) for f in os.listdir(checkpoint_dir) if f.endswith('.pkl')],
        key=lambda x: int(x.split('-')[-1].split('.')[0])
    )
    kimg_checkpoints = {int(ckpt.split('-')[-1].split('.')[0]): ckpt for ckpt in checkpoints}
    closest_kimg = min(kimg_checkpoints.keys(), key=lambda x: abs(x - kimg_interval))
    checkpoint_path = kimg_checkpoints[closest_kimg]
    print(f"Loading checkpoint closest to {kimg_interval} kimg: {closest_kimg} kimg")

    with dnnlib.util.open_url(checkpoint_path) as f:
        net = pickle.load(f)['ema'].to(device)
    net.img_resolution = test_resolution
    net.eval()

    channel = 1 if effective_pde_direction == 'forward' else 0

    dataset_iterator = iter(torch.utils.data.DataLoader(dataset=dataset_obj, batch_size=1, num_workers=2))

    per_sample_results = []
    for sample_idx in range(num_samples):
        images_real, labels_unused, mask_unused = next(dataset_iterator)
        images_real = images_real.to(device, non_blocking=True).to(torch.float32)

        labels, masks = build_conditioning(
            images_real, test_mode, effective_pde_direction, sparsity_ratio,
            mask_filling_mode, noise_magnitude, mask_pattern, sample_idx, device,
        )

        # Repeat the SAME conditioning N times -- only the latents differ across the batch.
        labels_batch = labels.expand(n_members, -1, -1, -1).contiguous()
        masks_batch = masks.expand(n_members, -1, -1, -1).contiguous()
        latents = torch.randn([n_members, net.img_channels, test_resolution, test_resolution], device=device)

        sampler_kwargs = dict(
            pde_residual_mode=True,
            pde_loss_function=dataset_obj.pde_loss_function,
            pde_direction=effective_pde_direction,
            compute_pde_loss_fn=evaluation_utils.compute_pde_loss,
            device=device,
            dataset_obj=dataset_obj,
            num_steps=num_steps,
            masks=masks_batch,
            normalize_pde_residual=normalize_pde_residual,
            pde_res_in_denorm=pde_res_in_denorm,
            pass_masks_to_model=True,
            guided_pde_residual_mode=guided_pde_residual_mode,
        )

        with torch.no_grad():
            images_pred, _, _ = edm_sampler(net, latents, labels_batch, **sampler_kwargs)
            images_pred = images_pred.to(torch.float32)

        images_pred_denorm = dataset_obj.denorm_tensor(images_pred)
        gt_denorm = dataset_obj.denorm_tensor(images_real)

        pred_channel = images_pred_denorm[:, channel:channel + 1]   # [N, 1, H, W]
        gt_channel = gt_denorm[:, channel:channel + 1]              # [1, 1, H, W]

        ens_mean = pred_channel.mean(dim=0, keepdim=True)   # [1, 1, H, W]
        ens_std = pred_channel.std(dim=0, keepdim=True)     # [1, 1, H, W]
        abs_error = (ens_mean - gt_channel).abs()

        mean_spread = ens_std.mean().item()
        mean_rel_error = compute_relative_error(ens_mean, gt_channel).item()

        coverage = {}
        for k in [1, 2, 3]:
            within = (abs_error <= k * ens_std).float().mean().item()
            coverage[f'coverage_k{k}'] = within

        per_sample_results.append({
            'sample_idx': sample_idx,
            'mean_spread': mean_spread,
            'mean_rel_error': mean_rel_error,
            **coverage,
        })
        print(f"[sample {sample_idx}] mean_spread={mean_spread:.5f} mean_rel_error={mean_rel_error:.5f} "
              f"coverage@1={coverage['coverage_k1']:.3f} coverage@2={coverage['coverage_k2']:.3f} coverage@3={coverage['coverage_k3']:.3f}")

        if sample_idx == 0:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            panels = [
                (gt_channel[0, 0].cpu().numpy(), 'Ground truth'),
                (ens_mean[0, 0].cpu().numpy(), 'Ensemble mean'),
                (ens_std[0, 0].cpu().numpy(), 'Ensemble std (uncertainty)'),
                (abs_error[0, 0].cpu().numpy(), 'Abs error'),
            ]
            for ax, (data, title) in zip(axes, panels):
                im = ax.imshow(data)
                ax.set_title(title)
                # Identical colorbar sizing on every panel -- otherwise panels with a
                # colorbar shrink relative to those without one (imshow keeps a square
                # aspect ratio, so the colorbar eats into that panel's width alone).
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.axis('off')
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, 'example_uncertainty_map.png'), dpi=200)
            plt.close(fig)

    spreads = np.array([r['mean_spread'] for r in per_sample_results])
    errors = np.array([r['mean_rel_error'] for r in per_sample_results])
    spread_error_corr = float(np.corrcoef(spreads, errors)[0, 1]) if len(spreads) > 2 else float('nan')

    summary = {
        'dataset_name': dataset_obj.name,
        'effective_pde_direction': effective_pde_direction,
        'test_mode': test_mode,
        'model_kimg': closest_kimg,
        'num_samples': num_samples,
        'n_members': n_members,
        'num_steps': num_steps,
        'mean_spread': float(spreads.mean()),
        'mean_rel_error': float(errors.mean()),
        'coverage_k1': float(np.mean([r['coverage_k1'] for r in per_sample_results])),
        'coverage_k2': float(np.mean([r['coverage_k2'] for r in per_sample_results])),
        'coverage_k3': float(np.mean([r['coverage_k3'] for r in per_sample_results])),
        'spread_error_pearson_r': spread_error_corr,
        'per_sample': per_sample_results,
    }
    with open(os.path.join(outdir, 'uncertainty_results.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved uncertainty results to {os.path.join(outdir, 'uncertainty_results.json')}")


if __name__ == '__main__':
    main()
