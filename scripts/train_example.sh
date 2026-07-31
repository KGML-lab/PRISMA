#!/bin/bash
# Example training launch script. Fill in the placeholders below for your own
# machine/cluster, then run this (or copy it and adapt as needed).
#
# --config:          path relative to configs/ (train.py prepends "configs/"
#                     automatically -- do not include it here).
# --project_prefix:  root directory prepended to the config's relative
#                     data/validate_data paths (see configs/*.yaml).
# --scratch_prefix:  root directory under which output checkpoints/logs are
#                    written, as {scratch_prefix}/physics_diffusion_exp/experiments_{user}/...
# --user:            just a namespace label for your output directory, any string.
# --num_gpus:        must match --nproc_per_node below.

CONFIG=darcy_128_final_for.yaml   # pick any config under configs/
USER=student
PROJECT_PREFIX=/path/to/your/data_root
SCRATCH_PREFIX=/path/to/your/output_root
NUM_GPUS=1

torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
  --config="$CONFIG" \
  --user="$USER" \
  --project_prefix="$PROJECT_PREFIX" \
  --scratch_prefix="$SCRATCH_PREFIX" \
  --num_gpus=$NUM_GPUS
