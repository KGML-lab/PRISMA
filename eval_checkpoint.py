"""Evaluate a single checkpoint file against test data and print/plot its relative error.

Unlike evaluate_checkpoints.py (which sweeps across many checkpoints in a training
run's own output directory, keyed by kimg intervals, and needs that run's
training_options.json to reconstruct dataset/loss settings), this script only needs:
  - one of the public configs/*.yaml files (to reconstruct the same dataset/loss
    settings the checkpoint was trained with -- reusing train.py's own
    build_model_config(), not a copy of the logic)
  - a path to a single checkpoint .pkl file (any filename, no kimg-suffix required)
  - a path to test data

Example:
    python eval_checkpoint.py --config=darcy_128_final_for.yaml \\
        --checkpoint=ckpts/darcy/for/darcy_for.pkl \\
        --data=/path/to/DiffusionPDE/testing/darcy.mat --steps=50 --test_mode=full
"""
import os
import re
import click
import torch
import yaml
import dnnlib
from torch_utils import misc

import train as train_module
import evaluate_checkpoints as ec


def build_eval_opts(config_name, overrides):
    """Start from train.py's own CLI defaults, then apply the config yaml on top --
    the same precedence load_and_update_config() uses when a run doesn't pass a
    flag explicitly. We skip the yaml's `data`/`validate_data` (those are training-time
    paths); the caller supplies --data for the test set instead."""
    defaults = {p.name: p.default for p in train_module.main.params}
    opts = dnnlib.EasyDict(defaults)

    config_path = os.path.join('configs', config_name)
    if not os.path.exists(config_path):
        raise click.ClickException(f'Config file not found: {config_path}')
    with open(config_path) as f:
        config = yaml.safe_load(f)
    for key, value in config.items():
        if key in ('data', 'validate_data'):
            continue
        opts[key] = value

    opts.update(overrides)
    return opts


@click.command()
@click.option('--config', required=True, help='Config filename under configs/, e.g. darcy_128_final_for.yaml')
@click.option('--checkpoint', required=True, help='Path to a single checkpoint .pkl file')
@click.option('--data', required=True, help='Path to test data (single .mat file or directory)')
@click.option('--outdir', default=None, help='Where to save plots/output. Default: alongside the checkpoint.')
@click.option('--test_direction', type=click.Choice(['forward', 'inverse']), default=None, help='Overrides the config direction.')
@click.option('--steps', 'num_steps', type=int, default=18, show_default=True, help='Number of sampling steps.')
@click.option('--batch', 'batch_size', type=int, default=50, show_default=True)
@click.option('--num_workers', type=int, default=4, show_default=True)
@click.option('--offset', type=int, default=0, show_default=True)
@click.option('--num', type=int, default=1000, show_default=True, help='Number of test samples to evaluate. Pass 0 for all.')
@click.option('--resolution', type=int, default=None)
@click.option('--test_mode', type=click.Choice(['full', 'sparse', 'noisy']), default='full', show_default=True)
@click.option('--sparsity_ratio', type=float, default=0.0, show_default=True)
@click.option('--mask_pattern', type=click.Choice(['random', 'circle', 'rectangle']), default='random', show_default=True)
@click.option('--mask_filling_mode', default='noise', show_default=True)
@click.option('--noise_magnitude', type=float, default=1.0, show_default=True)
@click.option('--viz_samples', type=int, default=10, show_default=True)
@click.option('--save_predictions', is_flag=True, default=False)
def main(config, checkpoint, data, outdir, test_direction, num_steps, batch_size, num_workers,
         offset, num, resolution, test_mode, sparsity_ratio, mask_pattern, mask_filling_mode,
         noise_magnitude, viz_samples, save_predictions):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    overrides = {'data': data}
    if resolution is not None:
        overrides['resolution'] = resolution
    opts = build_eval_opts(config, overrides)

    c, dataset_name, _ = train_module.build_model_config(opts)

    # Point the dataset at the test data, not the training-time path from the config.
    c.dataset_kwargs['path'] = data
    if num:  # 0 (or unset) means evaluate on the full test set
        c.dataset_kwargs['num'] = num
        c.dataset_kwargs['offset'] = offset
    test_resolution = resolution if resolution is not None else c.dataset_kwargs['resolution']
    c.dataset_kwargs['resolution'] = test_resolution

    dataset_obj = dnnlib.util.construct_class_by_name(**c.dataset_kwargs)
    if hasattr(dataset_obj, 'set_training'):
        dataset_obj.set_training(False)

    noise_sampler_kwargs = dnnlib.EasyDict(c.sampler_kwargs)
    noise_sampler_kwargs.n_in = dataset_obj.num_channels
    noise_sampler_kwargs.device = device
    noise_sampler_kwargs.Ln1 = test_resolution
    noise_sampler_kwargs.Ln2 = dataset_obj.resolution
    noise_sampler = dnnlib.util.construct_class_by_name(**noise_sampler_kwargs)

    effective_pde_direction = test_direction if test_direction else dataset_obj.pde_direction
    print(f"Using test direction: {effective_pde_direction} ({'specified by user' if test_direction else 'from dataset'})")

    sampler_kwargs = dnnlib.EasyDict(
        normalize_pde_residual=c.loss_kwargs.get('normalize_pde_residual', False),
        pde_res_in_denorm=c.loss_kwargs.get('pde_res_in_denorm', False),
        guided_pde_residual_mode=c.loss_kwargs.get('guided_pde_residual_mode', False),
        dataset_obj=dataset_obj,
        track_losses=True,
        pass_masks_to_model=True,
    )

    if outdir is None:
        outdir = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), f"eval_steps{num_steps}_{test_mode}")
    os.makedirs(outdir, exist_ok=True)

    dataset_iterator = iter(torch.utils.data.DataLoader(
        dataset=dataset_obj, batch_size=batch_size,
        pin_memory=True, num_workers=num_workers, prefetch_factor=2,
    ))

    kimg_match = re.search(r'(\d+)(?=\.pkl$)', os.path.basename(checkpoint))
    model_kimg = int(kimg_match.group(1)) if kimg_match else 'eval'

    norm_err, denorm_err = ec.evaluate_checkpoint(
        network_pkl=checkpoint, device=device, batch_size=batch_size,
        dataset_obj=dataset_obj, dataset_iterator=dataset_iterator,
        effective_pde_direction=effective_pde_direction, outdir=outdir, model_kimg=model_kimg,
        sampler_kwargs=sampler_kwargs, plot=True, viz_samples=viz_samples,
        test_mode=test_mode, sparsity_ratio=sparsity_ratio, mask_filling_mode=mask_filling_mode,
        noise_magnitude=noise_magnitude, mask_pattern=mask_pattern, noise_sampler=noise_sampler,
        num_steps=num_steps, save_predictions=save_predictions, test_resolution=test_resolution,
    )
    print(f"Normalized Mean Relative Error:   {norm_err}")
    print(f"Denormalized Mean Relative Error: {denorm_err}")


if __name__ == "__main__":
    main()
