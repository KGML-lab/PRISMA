"""
Intra-trajectory accuracy and PDE-residual evolution check.

Reads the `convergence_tracking_data.pkl` files written by evaluate_checkpoints.py
when run with --pde_res_tracking=True (see run_convergence_eval.sh), and produces:
  - one accuracy-vs-step PNG per (equation, direction) with a curve per mode (full/noisy/sparse)
  - one residual-norm-vs-step PNG per (equation, direction) with a curve per mode
  - a combined accuracy+residual overlay PNG per group, annotated with the Pearson
    correlation between the two trajectories (does declining residual actually
    track declining error, step by step?)
  - a summary CSV with early/mid/final-step accuracy and residual norm per run

Run from the repo root with the `physics` conda env active:
    python analysis/check_convergence.py --results_dir <path from run_convergence_eval.sh>

Each group's tracking pickle can be large (up to tens of GB, with nested
per-step image tensors) and needs several times that in peak RAM to unpickle,
which can exceed a single job's memory cap even when processed one file at a
time (Python's allocator doesn't always return freed memory to the OS, so
usage creeps up across groups within one long-running process). Pass
--only=<job_key> to process a single group in its own short-lived process --
see run_convergence_eval.sh's per-group invocation loop, which calls this
script once per group as a separate subprocess so the OS fully reclaims
memory between groups.
"""
import argparse
import glob
import gc
import os
import pickle
import sys
import csv

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from training.evaluation_utils import compute_relative_error

OUT_DIR = os.path.join(os.path.dirname(__file__), "plots_out")
os.makedirs(OUT_DIR, exist_ok=True)

MODE_COLORS = {"full": "#1f6f66", "noisy": "#a3690d", "sparse": "#3b6ea5"}
MODE_ORDER = ["full", "noisy", "sparse"]


def load_run(run_dir):
    """Find and load the single convergence_tracking_data.pkl under a run's outdir."""
    matches = glob.glob(os.path.join(run_dir, "**", "convergence_tracking_data.pkl"), recursive=True)
    if not matches:
        return None
    with open(matches[0], "rb") as f:
        return pickle.load(f)


def accuracy_vs_step(data):
    """Per-step mean relative L2 error across samples, using the same channel
    convention as the rest of evaluate_checkpoints.py: forward compares channel 1
    (u/output), inverse compares channel 0 (a/input).

    Newer tracking pickles carry a precomputed 'timestep_accuracy' scalar list
    (per timestep, per sample) so this can skip loading any per-step images at
    all -- older pickles (saved before this field existed) fall back to
    recomputing from the full per-sample-per-step image tensors."""
    if data.get("timestep_accuracy") is not None:
        per_step = data["timestep_accuracy"]
        steps = [t for t, vals in enumerate(per_step) if len(vals) > 0]
        means = [float(np.mean(per_step[t])) for t in steps]
        return steps, means

    direction = data["effective_pde_direction"]
    channel = 1 if direction == "forward" else 0

    gt_by_sample = {d["global_sample_idx"]: d["ground_truth"] for d in data["sample_ground_truth"]}

    per_step_errors = {}  # timestep -> list of per-sample relative errors
    for item in data["sample_timestep_predictions"]:
        t = item["timestep"]
        gsi = item["global_sample_idx"]
        if gsi not in gt_by_sample:
            continue
        pred = item["pde_predictions_image"]  # [1, 2, H, W] (or similar), denormalized
        gt = gt_by_sample[gsi]
        pred_c = pred[:, channel:channel + 1]
        gt_c = gt[:, channel:channel + 1]
        err = compute_relative_error(pred_c, gt_c).item()
        per_step_errors.setdefault(t, []).append(err)

    steps = sorted(per_step_errors.keys())
    means = [float(np.mean(per_step_errors[t])) for t in steps]
    return steps, means


def residual_norm_vs_step(data):
    """Per-step mean residual norm across samples, from the already-aggregated
    timestep_norms (populated inside evaluate_checkpoints.py's tracking block)."""
    timestep_norms = data["timestep_norms"]
    steps = list(range(len(timestep_norms)))
    means = [float(np.mean(vals)) if len(vals) > 0 else float("nan") for vals in timestep_norms]
    return steps, means


def find_runs(results_dir):
    """Group run directories by (equation_direction) so all 3 modes plot together."""
    groups = {}
    for run_dir in sorted(glob.glob(os.path.join(results_dir, "*"))):
        base = os.path.basename(run_dir)
        # base looks like "<job_key>_<mode>", mode is one of full/noisy/sparse
        for mode in MODE_ORDER:
            suffix = f"_{mode}"
            if base.endswith(suffix):
                job_key = base[: -len(suffix)]
                groups.setdefault(job_key, {})[mode] = run_dir
                break
    return groups


def plot_group(job_key, mode_dirs, csv_writer):
    fig_acc, ax_acc = plt.subplots(figsize=(6, 4))
    fig_res, ax_res = plt.subplots(figsize=(6, 4))
    fig_combo, axes_combo = plt.subplots(1, len([m for m in MODE_ORDER if m in mode_dirs]),
                                          figsize=(5 * max(1, len(mode_dirs)), 4), squeeze=False)
    axes_combo = axes_combo[0]
    any_data = False
    combo_idx = 0

    for mode in MODE_ORDER:
        if mode not in mode_dirs:
            continue
        data = load_run(mode_dirs[mode])
        if data is None:
            print(f"[{job_key}/{mode}] no tracking data found, skipping")
            continue
        any_data = True

        steps, acc = accuracy_vs_step(data)
        ax_acc.plot(steps, acc, label=mode, color=MODE_COLORS[mode], marker="o", markersize=3)

        rsteps, rnorm = residual_norm_vs_step(data)
        ax_res.plot(rsteps, rnorm, label=mode, color=MODE_COLORS[mode], marker="o", markersize=3)

        n = len(steps)
        early, mid, final = acc[0], acc[n // 2], acc[-1]
        rn_early, rn_mid, rn_final = rnorm[0], rnorm[len(rnorm) // 2], rnorm[-1]

        # Does declining residual actually track declining error? Pearson correlation
        # between the two trajectories, aligned on the overlapping step range
        # (accuracy is only logged where a prediction was stored; residual norm is
        # logged for every step).
        common_len = min(len(acc), len(rnorm))
        if common_len > 2:
            corr = float(np.corrcoef(acc[:common_len], rnorm[:common_len])[0, 1])
        else:
            corr = float("nan")

        csv_writer.writerow([job_key, mode, data["dataset_name"], data["model_kimg"],
                              n, early, mid, final, rn_early, rn_mid, rn_final, corr])

        # Combined overlay: accuracy (left axis) + residual norm (right axis) vs step,
        # one subplot per mode so the two curves' own scales don't obscure each other.
        ax1 = axes_combo[combo_idx]
        ax1.plot(steps, acc, color=MODE_COLORS[mode], marker="o", markersize=3, label="accuracy (rel. L2)")
        ax1.set_xlabel("Denoising step")
        ax1.set_ylabel("Relative L2 error", color=MODE_COLORS[mode])
        ax1.tick_params(axis="y", labelcolor=MODE_COLORS[mode])
        ax2 = ax1.twinx()
        ax2.plot(rsteps[:common_len], rnorm[:common_len], color="gray", marker="s", markersize=3,
                 linestyle="--", alpha=0.8, label="|PDE residual|")
        ax2.set_ylabel("Mean |PDE residual|", color="gray")
        ax2.tick_params(axis="y", labelcolor="gray")
        ax1.set_title(f"{mode}  (r={corr:.2f})")
        combo_idx += 1

        # Each mode's tracking pickle can hold full per-sample-per-step prediction
        # images; drop the reference and force collection before loading the next
        # mode so peak memory doesn't stack across modes.
        del data
        gc.collect()

    if not any_data:
        plt.close(fig_acc)
        plt.close(fig_res)
        plt.close(fig_combo)
        return

    ax_acc.set_xlabel("Denoising step")
    ax_acc.set_ylabel("Relative L2 error (denormalized)")
    ax_acc.set_title(f"Accuracy vs. denoising step — {job_key}")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3, linestyle="--")
    fig_acc.tight_layout()
    fig_acc.savefig(os.path.join(OUT_DIR, f"{job_key}_accuracy_vs_step.png"), dpi=200)
    plt.close(fig_acc)

    ax_res.set_xlabel("Denoising step")
    ax_res.set_ylabel("Mean |PDE residual|")
    ax_res.set_title(f"PDE residual norm vs. denoising step — {job_key}")
    ax_res.legend()
    ax_res.grid(alpha=0.3, linestyle="--")
    fig_res.tight_layout()
    fig_res.savefig(os.path.join(OUT_DIR, f"{job_key}_residual_vs_step.png"), dpi=200)
    plt.close(fig_res)

    fig_combo.suptitle(f"Accuracy vs. residual, per step — {job_key}\n(r = Pearson correlation between the two trajectories)")
    fig_combo.tight_layout()
    fig_combo.savefig(os.path.join(OUT_DIR, f"{job_key}_accuracy_vs_residual_combined.png"), dpi=200)
    plt.close(fig_combo)

    print(f"[{job_key}] saved accuracy_vs_step.png, residual_vs_step.png, accuracy_vs_residual_combined.png")


CSV_HEADER = ["job_key", "mode", "dataset_name", "model_kimg", "num_steps",
              "acc_step0", "acc_midstep", "acc_finalstep",
              "resnorm_step0", "resnorm_midstep", "resnorm_finalstep",
              "accuracy_residual_pearson_r"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True,
                         help="Directory containing <job_key>_<mode>/ subdirs, as produced by run_convergence_eval.sh")
    parser.add_argument("--only", type=str, default=None,
                         help="Process only this job_key (e.g. helmholtz_for) in this process, "
                              "appending its row(s) to the summary CSV instead of overwriting it.")
    args = parser.parse_args()

    groups = find_runs(args.results_dir)
    if not groups:
        print(f"No result runs found under {args.results_dir} -- has run_convergence_eval.sh finished any invocations yet?")
        return

    summary_path = os.path.join(OUT_DIR, "convergence_summary.csv")

    if args.only:
        if args.only not in groups:
            print(f"job_key '{args.only}' not found among: {sorted(groups.keys())}")
            return
        write_header = not os.path.exists(summary_path)
        with open(summary_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(CSV_HEADER)
            plot_group(args.only, groups[args.only], writer)
        return

    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for job_key, mode_dirs in groups.items():
            plot_group(job_key, mode_dirs, writer)

    print(f"Summary table: {summary_path}")


if __name__ == "__main__":
    main()
