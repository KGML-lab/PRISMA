import argparse
import os

import numpy as np
import scipy.io as sio


def downsample_spatial(x, target_resolution):
    if x.ndim != 4:
        raise ValueError(f"Expected data with shape [B, T, H, W], got {x.shape}")

    _, _, h, w = x.shape
    if h != w:
        raise ValueError(f"Expected square frames, got H={h}, W={w}")
    if h % target_resolution != 0:
        raise ValueError(
            f"Cannot evenly downsample from {h} to {target_resolution}. "
            "Choose a target that divides the source resolution."
        )

    sub = h // target_resolution
    return x[:, :, ::sub, ::sub][:, :, :target_resolution, :target_resolution]


def build_nexttime_pairs(data):
    if data.ndim != 4:
        raise ValueError(f"Expected [B, T, H, W], got {data.shape}")

    current = data[:, :-1, :, :]
    nxt = data[:, 1:, :, :]

    a = current.reshape(-1, data.shape[2], data.shape[3]).astype(np.float32)
    u = nxt.reshape(-1, data.shape[2], data.shape[3]).astype(np.float32)
    return a, u


def save_split_mat(data, output_path):
    a, u = build_nexttime_pairs(data)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sio.savemat(output_path, {"a": a, "u": u})
    return a.shape[0]


def main():
    parser = argparse.ArgumentParser(
        description="Create trajectory-split Kolmogorov next-time MAT files for diffusion_operator_learning."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Raw Kolmogorov .npy path with shape [B, T, H, W].",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        required=True,
        help="Root directory where train/ and test/ subfolders will be created.",
    )
    parser.add_argument(
        "--train-trajectories",
        type=int,
        default=38,
        help="Number of whole trajectories to assign to train.",
    )
    parser.add_argument(
        "--target-resolution",
        type=int,
        default=128,
        help="Spatial resolution after downsampling.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=12.0,
        help="Divide data by this value before saving.",
    )
    args = parser.parse_args()

    raw = np.load(args.input, mmap_mode="r")
    if raw.ndim != 4:
        raise ValueError(f"Expected raw shape [B, T, H, W], got {raw.shape}")

    num_traj, num_steps, height, width = raw.shape
    if args.train_trajectories <= 0 or args.train_trajectories >= num_traj:
        raise ValueError(
            f"train_trajectories must be in [1, {num_traj - 1}], got {args.train_trajectories}"
        )

    print(f"Loaded raw data: {args.input}")
    print(f"Raw shape: {raw.shape}, dtype: {raw.dtype}")

    data = np.asarray(raw, dtype=np.float32) / float(args.scale)
    data = downsample_spatial(data, args.target_resolution)

    train_data = data[: args.train_trajectories]
    test_data = data[args.train_trajectories :]

    train_output = os.path.join(args.output_root, "train", "kolmogorov_train.mat")
    test_output = os.path.join(args.output_root, "test", "kolmogorov_test.mat")

    train_count = save_split_mat(train_data, train_output)
    test_count = save_split_mat(test_data, test_output)

    print("Finished writing Kolmogorov next-time splits.")
    print(f"Train trajectories: {train_data.shape[0]}")
    print(f"Test trajectories: {test_data.shape[0]}")
    print(f"Timesteps per trajectory: {num_steps}")
    print(f"Saved train MAT: {train_output}")
    print(f"Saved test MAT: {test_output}")
    print(f"Final train samples: {train_count}")
    print(f"Final test samples: {test_count}")


if __name__ == "__main__":
    main()
