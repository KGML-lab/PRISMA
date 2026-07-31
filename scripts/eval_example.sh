#!/bin/bash
# Example single-checkpoint evaluation. Fill in the placeholders below for
# your own data, then run this (or copy it and adapt as needed).
#
# --config:     config under configs/ that the checkpoint was trained with
#               (used to reconstruct the same dataset/loss settings).
# --checkpoint: path to a single checkpoint .pkl file.
# --data:       path to test data (single .mat file or directory).
# --steps:      number of sampling steps.
# --num:        number of test samples to evaluate (0 = full test set).

CONFIG=darcy_128_final_for.yaml
CHECKPOINT=ckpts/darcy/for/darcy_for.pkl
DATA=/path/to/your/DiffusionPDE/testing/darcy.mat
STEPS=50
NUM=1000

# Full observation
python eval_checkpoint.py \
  --config="$CONFIG" \
  --checkpoint="$CHECKPOINT" \
  --data="$DATA" \
  --steps=$STEPS \
  --num=$NUM \
  --test_mode=full --batch=50

# Sparse observation (3% of pixels observed)
python eval_checkpoint.py \
  --config="$CONFIG" \
  --checkpoint="$CHECKPOINT" \
  --data="$DATA" \
  --steps=$STEPS \
  --num=$NUM \
  --test_mode=sparse \
  --sparsity_ratio=0.97 --batch=50

# Noisy observation
python eval_checkpoint.py \
  --config="$CONFIG" \
  --checkpoint="$CHECKPOINT" \
  --data="$DATA" \
  --steps=$STEPS \
  --num=$NUM \
  --test_mode=noisy \
  --noise_magnitude=1.0 --batch=50
