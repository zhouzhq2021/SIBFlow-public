#!/usr/bin/env python3
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

Compute R-parameter and distortion-index statistics for a training set."""
import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pymatgen.core import Structure

from loss.physics_eval import calculate_local_distortion_index as local_distortion_index, calculate_r_parameter as r_parameter


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute R-parameter and Distortion Index statistics"
    )
    parser.add_argument("--csv", type=str, default="dataset/sib/train.csv")
    parser.add_argument("--output", type=str, default="results/physics_stats")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--n_workers", type=int, default=8)
    return parser.parse_args()


def compute_single(row):
    """Compute R-parameter and distortion index for one structure."""
    mid = row.get("material_id", "unknown")
    try:
        struct = Structure.from_str(row["cif"], fmt="cif")
        r = r_parameter(struct)
        d = local_distortion_index(struct)
        return mid, r, d
    except Exception:
        return mid, np.nan, np.nan


def main():
    args = parse_args()
    csv_path = PROJECT_ROOT / args.csv
    output_dir = PROJECT_ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading: {csv_path}")
    df = pd.read_csv(csv_path)
    if args.max_samples:
        df = df.sample(min(args.max_samples, len(df)), random_state=42).reset_index(
            drop=True
        )
    print(f"Total: {len(df)} structures\n")

    records = df[["material_id", "cif"]].to_dict("records")
    results = {}

    print(f"Computing with {args.n_workers} workers...")
    with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
        futures = {
            executor.submit(compute_single, r): r["material_id"] for r in records
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            mid, r, d = future.result()
            results[mid] = (r, d)

    r_vals = np.array([results[mid][0] for mid in df["material_id"]])
    d_vals = np.array([results[mid][1] for mid in df["material_id"]])

    r_valid = r_vals[~np.isnan(r_vals)]
    d_valid = d_vals[~np.isnan(d_vals)]

    print("\n" + "=" * 60)
    print("R-parameter Statistics")
    print("=" * 60)
    print(f"Valid samples: {len(r_valid)}")
    print(f"Mean:          {r_valid.mean():.4f}")
    print(f"Median:        {np.median(r_valid):.4f}")
    print(f"Std:           {r_valid.std():.4f}")
    print(f"p5:       {np.percentile(r_valid, 5):.4f}")
    print(f"p25:      {np.percentile(r_valid, 25):.4f}")
    print(f"p75:      {np.percentile(r_valid, 75):.4f}")
    print(f"p95:      {np.percentile(r_valid, 95):.4f}")

    print("\n" + "=" * 60)
    print("Distortion Index Statistics")
    print("=" * 60)
    print(f"Valid samples: {len(d_valid)}")
    print(f"Mean:          {d_valid.mean():.6f}")
    print(f"Median:        {np.median(d_valid):.6f}")
    print(f"Std:           {d_valid.std():.6f}")
    print(f"p5:       {np.percentile(d_valid, 5):.6f}")
    print(f"p25:      {np.percentile(d_valid, 25):.6f}")
    print(f"p75:      {np.percentile(d_valid, 75):.6f}")
    print(f"p95:      {np.percentile(d_valid, 95):.6f}")
    print("=" * 60)

    df_out = pd.DataFrame(
        {
            "material_id": df["material_id"],
            "r_parameter": r_vals,
            "distortion_index": d_vals,
        }
    )
    out_csv = output_dir / "physics_values.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved results to: {out_csv}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ax = axes[0]
        ax.hist(r_valid, bins=60, color="#4C72B0", edgecolor="white", alpha=0.85)
        ax.axvline(
            r_valid.mean(),
            color="red",
            linestyle="--",
            label=f"mean={r_valid.mean():.2f}",
        )
        ax.axvline(1.62, color="green", linestyle=":", linewidth=2, label="target=1.62")
        ax.set_xlabel("R-parameter", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("R-parameter Distribution", fontsize=13)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        ax = axes[1]
        ax.hist(d_valid, bins=60, color="#55A868", edgecolor="white", alpha=0.85)
        ax.axvline(
            d_valid.mean(),
            color="red",
            linestyle="--",
            label=f"mean={d_valid.mean():.3f}",
        )
        ax.axvline(
            0.008, color="green", linestyle=":", linewidth=2, label="target=0.008"
        )
        ax.set_xlabel("Distortion Index", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("Distortion Index Distribution", fontsize=13)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        fig_path = output_dir / "physics_distribution.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved distribution plot to: {fig_path}")
    except ImportError:
        print("(matplotlib not installed; skipping plot generation)")


if __name__ == "__main__":
    main()
