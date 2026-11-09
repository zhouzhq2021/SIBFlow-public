"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""
import argparse
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Dopant elements defined in generate_doped_structures.py
DOPANT_ELEMENTS = {
    "Mn",
    "Fe",
    "Co",
    "Cr",
    "V",
    "Mg",
    "Cu",
    "Zn",
    "Ti",
    "Zr",
    "Sn",
    "Nb",
    "Mo",
    "W",
    "Ca",
    "Al",
    "Y",
    "B",
}


def get_doping_type(formula: str) -> str:
    """Determine doping type (single/double/triple) from chemical formula."""
    elements = set(re.findall(r"[A-Z][a-z]?", formula))
    n_dopants = len(elements & DOPANT_ELEMENTS)
    return {1: "single", 2: "double", 3: "triple"}.get(n_dopants, "unknown")


def process_cif_files(input_dir, output_dir, relaxation_results_path, split_ratio):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cif_files = list(input_path.glob("**/*.cif"))

    if not Path(relaxation_results_path).exists():
        print(f"Error: Relaxation results file not found at {relaxation_results_path}")
        return

    results_df = pd.read_csv(relaxation_results_path)
    # create mapping from rel_path to row data to ensure unique matching
    # filename might be duplicated across different subdirectories
    if "rel_path" in results_df.columns:
        results_map = results_df.set_index("rel_path").to_dict("index")
        use_rel_path = True
    else:
        results_map = results_df.set_index("filename").to_dict("index")
        use_rel_path = False

    if not cif_files:
        print(f"No .cif files found in {input_dir}")
        return

    data = []
    print(f"Found {len(cif_files)} CIF files. Processing...")

    for cif_file in tqdm(cif_files):
        try:
            with open(cif_file, "r") as f:
                cif_content = f.read()

            material_id = cif_file.stem

            # Match using rel_path if available, otherwise fallback to filename
            if use_rel_path:
                try:
                    # Try to get the relative path from input_dir
                    # e.g., if input_dir is "O3", and file is "O3/1/structure.cif", rel_path is "1/structure.cif"
                    # This depends on how input_dir is passed. We assume input_dir is the root of the phase dir.
                    # A safer way is to check if the file's relative path to input_dir matches any key
                    rel_key = str(cif_file.relative_to(input_path))
                    # In relax_structures.py, rel_path might be just the filename if it was in the root,
                    # or "subdir/filename.cif". Let's try to match it.
                    if rel_key not in results_map:
                        # Fallback: maybe the input_dir is the parent of O3/P3
                        # Let's just search for a key that ends with this relative path
                        matched_key = None
                        for k in results_map.keys():
                            if str(k).endswith(rel_key):
                                matched_key = k
                                break
                        if matched_key:
                            rel_key = matched_key
                        else:
                            # Last resort: try just the filename
                            rel_key = cif_file.name
                except ValueError:
                    rel_key = cif_file.name

                lookup_key = rel_key
            else:
                lookup_key = cif_file.name

            if lookup_key not in results_map:
                # Try one more time with just the filename if rel_path failed
                if use_rel_path and cif_file.name in results_map:
                    lookup_key = cif_file.name
                else:
                    print(
                        f"Skipping {cif_file}: not found in relaxation results (key: {lookup_key})"
                    )
                    continue

            res = results_map[lookup_key]

            row = {
                "material_id": material_id,
                "formula": res["formula"],
                "cif": cif_content,
                "energy_diff": res["energy_diff"],
                "converged_energy_o3": res["converged_energy_o3"],
                "converged_volume_o3": res.get("converged_volume_o3", np.nan),
                "volume_diff": res.get("volume_diff", np.nan),
            }
            data.append(row)
        except Exception as e:
            print(f"Error reading {cif_file}: {e}")

    if not data:
        print("No valid data extracted. Exiting.")
        return

    df = pd.DataFrame(data)

    # Determine doping type for stratified splitting
    df["doping_type"] = df["formula"].apply(get_doping_type)
    doping_counts = df["doping_type"].value_counts()
    print(f"Doping type distribution: {doping_counts.to_dict()}")

    # Split data
    train_ratio, val_ratio, test_ratio = split_ratio
    # Normalize ratios
    total = sum(split_ratio)
    train_ratio /= total
    val_ratio /= total
    test_ratio /= total

    # Stratified split into train and temp (val + test)
    # Use doping_type as stratification variable to preserve single/double/triple proportions
    stratify_col = df["doping_type"] if df["doping_type"].nunique() > 1 else None
    if train_ratio < 1.0:
        train_df, temp_df = train_test_split(
            df, test_size=(1 - train_ratio), random_state=42, stratify=stratify_col
        )
    else:
        train_df = df
        temp_df = pd.DataFrame(columns=df.columns)

    # Stratified split of temp into val and test
    if len(temp_df) > 0 and (val_ratio + test_ratio) > 0:
        relative_val_ratio = val_ratio / (val_ratio + test_ratio)
        temp_stratify = (
            temp_df["doping_type"] if temp_df["doping_type"].nunique() > 1 else None
        )
        if relative_val_ratio > 0 and relative_val_ratio < 1.0:
            val_df, test_df = train_test_split(
                temp_df,
                train_size=relative_val_ratio,
                random_state=42,
                stratify=temp_stratify,
            )
        elif relative_val_ratio == 1.0:
            val_df = temp_df
            test_df = pd.DataFrame(columns=df.columns)
        else:
            val_df = pd.DataFrame(columns=df.columns)
            test_df = temp_df
    else:
        val_df = pd.DataFrame(columns=df.columns)
        test_df = pd.DataFrame(columns=df.columns)

    # Report doping type distribution per split
    for split_name, split_df in [
        ("Train", train_df),
        ("Val", val_df),
        ("Test", test_df),
    ]:
        if "doping_type" in split_df.columns and len(split_df) > 0:
            counts = split_df["doping_type"].value_counts().to_dict()
            print(f"  {split_name} ({len(split_df)}): {counts}")

    print(
        f"Split data into: Train ({len(train_df)}), Val ({len(val_df)}), Test ({len(test_df)})"
    )

    # Drop helper column before saving
    train_df = train_df.drop(columns=["doping_type"])
    val_df = val_df.drop(columns=["doping_type"], errors="ignore")
    test_df = test_df.drop(columns=["doping_type"], errors="ignore")

    # Save to CSV
    train_df.to_csv(output_path / "train.csv", index=False)
    val_df.to_csv(output_path / "val.csv", index=False)
    test_df.to_csv(output_path / "test.csv", index=False)

    print(f"Successfully saved CSV files to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert CIF files directory to CSV dataset for SIBFlow."
    )
    parser.add_argument(
        "--input_dir", type=str, required=True, help="Directory containing .cif files."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the output .csv files (train.csv, val.csv, test.csv).",
    )
    parser.add_argument(
        "--relaxation_results",
        type=str,
        required=True,
        help="Path to relaxation_results.csv",
    )
    parser.add_argument(
        "--split",
        type=float,
        nargs=3,
        default=[0.8, 0.1, 0.1],
        help="Train/Val/Test split ratios (default: 0.8 0.1 0.1).",
    )

    args = parser.parse_args()

    process_cif_files(
        args.input_dir, args.output_dir, args.relaxation_results, args.split
    )
