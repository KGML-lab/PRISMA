#!/bin/bash
# Submits training for every config via scripts/submit_train.sh. Fill in
# PROJECT_PREFIX/SCRATCH_PREFIX for your own setup (see README.md), or pass
# real values as environment variables before running this script.
cd "$(dirname "$0")/.."

PROJECT_PREFIX=${PROJECT_PREFIX:-/path/to/your/data_root}
SCRATCH_PREFIX=${SCRATCH_PREFIX:-/path/to/your/output_root}
USER_LABEL=${USER_LABEL:-student}

sbatch -J train_helmholtz_128_final_for   --gres=gpu:3 scripts/submit_train.sh helmholtz_128_final_for.yaml   3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_helmholtz_128_final_inv   --gres=gpu:3 scripts/submit_train.sh helmholtz_128_final_inv.yaml   3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_helmholtz_128_final_joint --gres=gpu:3 scripts/submit_train.sh helmholtz_128_final_joint.yaml 3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"

sbatch -J train_darcy_128_final_for       --gres=gpu:3 scripts/submit_train.sh darcy_128_final_for.yaml       3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_darcy_128_final_inv       --gres=gpu:3 scripts/submit_train.sh darcy_128_final_inv.yaml       3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_darcy_128_final_joint     --gres=gpu:3 scripts/submit_train.sh darcy_128_final_joint.yaml     3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"

sbatch -J train_poisson_128_final_for     --gres=gpu:3 scripts/submit_train.sh poisson_128_final_for.yaml     3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_poisson_128_final_inv     --gres=gpu:3 scripts/submit_train.sh poisson_128_final_inv.yaml     3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_poisson_128_final_joint   --gres=gpu:3 scripts/submit_train.sh poisson_128_final_joint.yaml   3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"

sbatch -J train_ns_nonbounded_128_final_for   --gres=gpu:3 scripts/submit_train.sh ns_nonbounded_128_final_for.yaml   3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_ns_nonbounded_128_final_inv   --gres=gpu:3 scripts/submit_train.sh ns_nonbounded_128_final_inv.yaml   3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_ns_nonbounded_128_final_joint --gres=gpu:3 scripts/submit_train.sh ns_nonbounded_128_final_joint.yaml 3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"

sbatch -J train_kolmogorov_128_final_for     --gres=gpu:2 scripts/submit_train.sh kolmogorov_128_final_for.yaml     2 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_kolmogorov_128_final_inv     --gres=gpu:2 scripts/submit_train.sh kolmogorov_128_final_inv.yaml     2 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
sbatch -J train_kolmogorov_128_final_joint   --gres=gpu:2 scripts/submit_train.sh kolmogorov_128_final_joint.yaml   2 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"

sbatch -J train_eikonal_128_final_full_for --gres=gpu:3 scripts/submit_train.sh eikonal_128_final_full_for.yaml 3 "$PROJECT_PREFIX" "$SCRATCH_PREFIX" "$USER_LABEL"
