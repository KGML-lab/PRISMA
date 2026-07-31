"""
Wall-clock breakdown check: PDE-residual computation vs. network forward pass,
plus GPU memory.

Reads the `timing_profile.json` files written by evaluate_checkpoints.py when run
with --profile_timing=True (see run_eval_timing.sh), and produces:
  - a summary CSV with residual_ms/network_ms totals, % share, avg per-call, GPU memory
  - a grouped bar chart (residual vs. network time) across all equation/direction runs
  - a GPU peak memory bar chart

Run from the repo root with the `physics` conda env active:
    python analysis/check_timing.py --results_dir <path from run_eval_timing.sh>
"""
import argparse
import glob
import os
import json
import csv

import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(__file__), "plots_out")
os.makedirs(OUT_DIR, exist_ok=True)


def load_run(run_dir):
    matches = glob.glob(os.path.join(run_dir, "**", "timing_profile.json"), recursive=True)
    if not matches:
        return None
    with open(matches[0]) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True,
                         help="Directory containing per-run subdirs, as produced by run_eval_timing.sh")
    args = parser.parse_args()

    run_dirs = sorted(glob.glob(os.path.join(args.results_dir, "*")))
    if not run_dirs:
        print(f"No result runs found under {args.results_dir} -- has run_eval_timing.sh finished any invocations yet?")
        return

    rows = []
    for run_dir in run_dirs:
        job_key = os.path.basename(run_dir)
        data = load_run(run_dir)
        if data is None:
            print(f"[{job_key}] no timing_profile.json found, skipping")
            continue
        res_ms, net_ms = data['residual_ms'], data['network_ms']
        total = res_ms + net_ms
        rows.append({
            'job_key': job_key,
            'dataset_name': data['dataset_name'],
            'direction': data['effective_pde_direction'],
            'num_steps': data['num_steps'],
            'residual_ms_total': res_ms,
            'network_ms_total': net_ms,
            'residual_pct': 100.0 * res_ms / total if total > 0 else float('nan'),
            'network_pct': 100.0 * net_ms / total if total > 0 else float('nan'),
            'residual_ms_per_call': res_ms / max(data['residual_calls'], 1),
            'network_ms_per_call': net_ms / max(data['network_calls'], 1),
            'gpu_max_memory_allocated_mb': data['gpu_max_memory_allocated_mb'],
        })

    if not rows:
        print("No valid timing data found.")
        return

    summary_path = os.path.join(OUT_DIR, "timing_summary.csv")
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary table: {summary_path}")

    # Grouped bar chart: residual vs. network time (ms), one group per equation/direction.
    labels = [r['job_key'] for r in rows]
    res_vals = [r['residual_ms_total'] for r in rows]
    net_vals = [r['network_ms_total'] for r in rows]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.3), 5))
    ax.bar(x - width / 2, res_vals, width, label='PDE residual', color='#3b6ea5')
    ax.bar(x + width / 2, net_vals, width, label='Network forward pass', color='#a3690d')
    ax.set_yscale('log')
    ax.set_ylabel('Total time (ms, log scale)')
    ax.set_title('Wall-clock breakdown: PDE residual vs. network forward pass')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "residual_vs_network_time.png"), dpi=200)
    plt.close(fig)
    print(f"Saved plot: {os.path.join(OUT_DIR, 'residual_vs_network_time.png')}")

    # GPU peak memory bar chart, one bar per equation/direction.
    mem_vals = [r['gpu_max_memory_allocated_mb'] for r in rows]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.3), 5))
    ax.bar(x, mem_vals, color='#5a8f5a')
    ax.set_ylabel('GPU peak memory allocated (MB)')
    ax.set_title('GPU peak memory during sampling')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "gpu_peak_memory.png"), dpi=200)
    plt.close(fig)
    print(f"Saved plot: {os.path.join(OUT_DIR, 'gpu_peak_memory.png')}")


if __name__ == "__main__":
    main()
