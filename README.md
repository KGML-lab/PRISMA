## PRISMA: Improving the Accuracy–Latency Frontier of Diffusion-based PDE Solvers Using Physics-Informed Spectral Attention

### Environment Setup

**1. Create a Python 3.10.14 environment**
```bash
conda create -n physics python=3.10.14 pip -y
conda activate physics
```

**2. Install core packages**
```bash
pip install numpy==1.24.4
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install torch-scatter==2.1.2+pt22cu121 -f https://data.pyg.org/whl/torch-2.2.1+cu121.html
pip install torch-harmonics==0.6.3 --no-deps
pip install -r requirements.txt
```

**3. Install `neuraloperator` for UNO/FNO spectral layers**
```bash
git clone https://github.com/christopher-beckham/neuraloperator.git
cd neuraloperator && git checkout dev_refactor && pip install -e . && cd ..
```

### Training

```bash
torchrun --standalone --nproc_per_node=3 train.py \
  --config=darcy_128_final_for.yaml \
  --user=name \
  --project_prefix=/path/to/data_root \
  --scratch_prefix=/path/to/output_root \
  --num_gpus=3
```

`--config` is any file under `configs/` (forward `_for`, inverse `_inv`, or
`_joint` -- trains both directions in one model). See `scripts/exps.sh` /
`scripts/submit_train.sh` for a full example across every equation.

To resume: add `--resume=<path>/training-state-<kimg>.pt` (the matching
`network-snapshot-<kimg>.pkl` must be in the same directory).

### Evaluation

A pretrained Darcy-forward checkpoint is available at
`ckpts/darcy/for/darcy_for.pkl` for evaluation without training first:

```bash
python eval_checkpoint.py \
  --config=darcy_128_final_for.yaml \
  --checkpoint=ckpts/darcy/for/darcy_for.pkl \
  --data=/path/to/DiffusionPDE/testing/darcy.mat \
  --steps=50 --num=1000 --batch=50 --test_mode=full
```

`--test_mode` also supports `sparse` (e.g. `--sparsity_ratio=0.97`) and
`noisy` (`--noise_magnitude`) -- see `scripts/eval_example.sh` for all three.

### Dataset Generation

Darcy Flow, Poisson, Helmholtz, and non-bounded Navier-Stokes reuse the
DiffusionPDE benchmark's datasets: [training data](https://drive.google.com/file/d/1z4ypsU3JdkAsoY9Px-JSw9RS2f5StNv5/view?usp=sharing),
[test data](https://drive.google.com/file/d/1HdkeCKMLvDN_keIBTijOFYrRcA3Quy0l/view?usp=sharing)
(links from the [DiffusionPDE repo](https://github.com/jhhuangchloe/DiffusionPDE),
see Credits). Unzip so paths match each config's `data:`/`validate_data:`
fields (joined with `--project_prefix`).

Kolmogorov flow uses the dataset from [Shu, Li, and Farimani (2023), "A
Physics-informed Diffusion Model for High-fidelity Flow Field
Reconstruction"](https://arxiv.org/abs/2211.14680). The original simulations
are generated with a pseudo-spectral solver under periodic boundary
conditions, with the initial vorticity field sampled from a Gaussian random
field, downsampled to a 256x256 grid. We formulate this as next-step
prediction (as with the Navier-Stokes experiments) so the PDE residual stays
physically meaningful, giving a training set of ~12K samples and a test set
of 600 samples. `dataset_generation/kolmogorov/prepare_kolmogorov_nexttime_mat.py`
prepares the sliding-window `.mat` files this repo's dataset class expects.

`dataset_generation/{burgers,non-bounded-ns,static}/` contain data-generation
scripts for those PDEs.

### Checking Posterior Behavior / Uncertainty

`analysis/check_uncertainty.py` samples an ensemble from a checkpoint and
reports prediction spread (uncertainty) alongside ground truth and error.

`analysis/check_convergence.py` and `analysis/check_timing.py` track
accuracy/PDE-residual across the denoising trajectory and wall-clock time
(residual computation vs. network forward pass), respectively -- both read
output that `evaluate_checkpoints.py` can optionally write via
`--pde_res_tracking` / `--profile_timing`.

## Credits

`dnnlib`, `torch_utils`, `training`, and `train.py` are derived from the
[EDM codebase](https://github.com/NVlabs/edm), originally shared under the
[Attribution-NonCommercial-ShareAlike 4.0 International License](https://github.com/NVlabs/edm/blob/main/LICENSE.txt).

This work also builds on [DiffusionPDE](https://github.com/jhhuangchloe/DiffusionPDE)
(NeurIPS 2024) for its benchmark datasets and problem setup.

The UNO/FNO spectral layers use the [`neuraloperator` fork](https://github.com/christopher-beckham/neuraloperator)
(`dev_refactor` branch), itself built on [neuraloperator](https://neuraloperator.github.io/neuraloperator/dev/index.html),
shared under the [MIT license](https://github.com/neuraloperator/neuraloperator/blob/main/LICENSE).

Parts of the conditional diffusion sampling setup are adapted from
[`cond-diffusion-operators-edm`](https://github.com/neuraloperator/cond-diffusion-operators-edm)
("EDM in function spaces"), shared under the MIT license.
