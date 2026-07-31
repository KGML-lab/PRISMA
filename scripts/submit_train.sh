#!/bin/bash
#SBATCH -J train_job
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
# --partition/--qos/--account are cluster-specific -- add your own #SBATCH
# lines here, or pass them on the sbatch command line, e.g.:
#   sbatch --partition=<your_partition> --account=<your_account> \
#       scripts/submit_train.sh <config> <num_gpus> <project_prefix> <scratch_prefix> [user]

# NOTE: module names below are just an example toolchain -- use whatever your
# cluster provides for a matching Python/CUDA setup, or remove the `module
# load` lines entirely if you manage your environment via conda alone.
module purge 2>/dev/null
# module load Miniconda3 GCC
source ~/.bashrc
conda activate physics

CONFIG=${1:?Usage: $0 <config.yaml under configs/> <num_gpus> <project_prefix> <scratch_prefix> [user]}
NUM_GPUS=${2:-1}
PROJECT_PREFIX=${3:?project_prefix is required}
SCRATCH_PREFIX=${4:?scratch_prefix is required}
USER_LABEL=${5:-$USER}

torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
  --config="$CONFIG" \
  --user="$USER_LABEL" \
  --project_prefix="$PROJECT_PREFIX" \
  --scratch_prefix="$SCRATCH_PREFIX" \
  --num_gpus=$NUM_GPUS
