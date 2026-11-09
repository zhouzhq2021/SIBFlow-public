#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

Relax structures using NequIP model (Multi-GPU).
"""

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

warnings.filterwarnings("ignore")

try:
    from ase import Atoms
    from ase.data import atomic_numbers
    from ase.filters import FrechetCellFilter
    from ase.io import read, write
    from ase.optimize import FIRE
    from nequip.ase import NequIPCalculator
except ImportError:
    print("Error: Please install 'ase', 'torch', and 'nequip'.")
    sys.exit(1)

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

# Configuration
script_dir = Path(__file__).parent
DATA_DIR = script_dir.parent
PROJECT_ROOT = DATA_DIR.parent.parent.parent

DOPED_DIR = DATA_DIR / "doped_structures"
RELAXED_DIR = DATA_DIR / "relaxed_structures"
NEQUIP_MODEL = PROJECT_ROOT / "src" / "mir-group__NequIP-OAM-XL__0.1.nequip.pt2"

RELAXED_DIR.mkdir(exist_ok=True)
(RELAXED_DIR / "O3").mkdir(exist_ok=True)
(RELAXED_DIR / "P3").mkdir(exist_ok=True)

NUM_GPUS = 6
WORKERS_PER_GPU = 6
TOTAL_WORKERS = NUM_GPUS * WORKERS_PER_GPU


def get_custom_formula(atoms: Atoms) -> str:
    """
    Generate chemical formula with specific order: Na first, O last, others by atomic number.
    """
    from collections import defaultdict

    counts = defaultdict(int)
    for sym in atoms.get_chemical_symbols():
        counts[sym] += 1

    symbols = list(counts.keys())

    def sort_key(sym):
        if sym == "Na":
            return (0, 0)
        if sym == "O":
            return (2, 0)
        return (1, atomic_numbers.get(sym, 100))

    sorted_symbols = sorted(symbols, key=sort_key)

    formula = ""
    for sym in sorted_symbols:
        count = counts[sym]
        if count == 1:
            formula += sym
        else:
            formula += f"{sym}{count}"
    return formula


def relax_structure(
    atoms: Atoms, calc: NequIPCalculator, fmax: float, steps: int
) -> Tuple[Atoms, float, bool, float]:
    atoms = atoms.copy()
    atoms.calc = calc
    atoms = FrechetCellFilter(atoms)

    converged = False
    try:
        with FIRE(atoms, logfile=None) as opt:
            for _ in opt.irun(fmax=fmax, steps=steps):
                if np.max(np.linalg.norm(atoms.atoms.get_forces(), axis=1)) > 1e6:
                    raise RuntimeError("Forces too large, divergence detected.")

            try:
                forces = atoms.get_forces()
                converged = opt.converged(forces)
            except Exception:
                forces = atoms.get_forces()
                fmax_current = np.max(np.linalg.norm(forces, axis=1))
                converged = fmax_current <= fmax

        relaxed_atoms = atoms.atoms
        energy = relaxed_atoms.get_potential_energy()
    except Exception as e:
        print(f"Relaxation failed: {e}")
        relaxed_atoms = atoms.atoms
        energy = np.nan
        converged = False

    return (
        relaxed_atoms,
        energy,
        converged,
        relaxed_atoms.get_volume() if converged else np.nan,
    )


def run_parallel(
    tasks: List[Tuple[str, Path]], fmax: float, steps: int
) -> Dict[str, Dict[str, dict]]:
    """
    Run all relaxation tasks in parallel
    tasks: List of (phase, file_path)
    """
    if not tasks:
        return {"O3": {}, "P3": {}}

    print(
        f"\nProcessing {len(tasks)} structures with {TOTAL_WORKERS} workers on {NUM_GPUS} GPUs..."
    )

    chunk_size = math.ceil(len(tasks) / TOTAL_WORKERS)
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    while len(chunks) < TOTAL_WORKERS:
        chunks.append([])

    temp_dir = RELAXED_DIR / ".temp_results"
    temp_dir.mkdir(exist_ok=True)

    processes = []
    for rank in range(TOTAL_WORKERS):
        res_file = temp_dir / f"worker_{rank}.json"
        p = mp.Process(
            target=gpu_worker_combined,
            args=(rank, chunks[rank], NEQUIP_MODEL, RELAXED_DIR, fmax, steps, res_file),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    all_results = {"O3": {}, "P3": {}}
    for rank in range(TOTAL_WORKERS):
        res_file = temp_dir / f"worker_{rank}.json"
        if res_file.exists():
            try:
                with open(res_file, "r") as f:
                    results = json.load(f)
                for phase, res_list in results.items():
                    for res in res_list:
                        all_results[phase][res["rel_path"]] = res
            except Exception as e:
                print(f"Error reading results from worker {rank}: {e}")
            finally:
                res_file.unlink(missing_ok=True)

    try:
        temp_dir.rmdir()
    except OSError:
        pass

    return all_results


def gpu_worker_combined(
    rank: int,
    tasks: List[Tuple[str, Path]],
    model_path: Path,
    output_root: Path,
    fmax: float,
    steps: int,
    res_file: Path,
):
    gpu_id = rank % NUM_GPUS
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    local_results = {"O3": [], "P3": []}

    if not tasks:
        with open(res_file, "w") as f:
            json.dump(local_results, f)
        return

    try:
        calc = NequIPCalculator.from_compiled_model(
            compile_path=str(model_path),
            device=device,
            chemical_species_to_atom_type_map=True,
        )
    except Exception as e:
        print(f"Failed to load compiled model on Worker {rank} (GPU {gpu_id}): {e}")
        with open(res_file, "w") as f:
            json.dump(local_results, f)
        return

    for phase, file_path in tqdm(
        tasks, desc=f"Worker {rank} (GPU {gpu_id})", position=rank, leave=False
    ):
        try:
            rel_path = str(file_path.relative_to(DOPED_DIR / phase))
        except ValueError:
            rel_path = file_path.name

        try:
            atoms = read(str(file_path))
            relaxed_atoms, energy, converged, volume = relax_structure(
                atoms, calc, fmax, steps
            )

            formula = get_custom_formula(relaxed_atoms)

            if converged:
                save_path = output_root / phase / rel_path
                save_path.parent.mkdir(parents=True, exist_ok=True)
                write(str(save_path), relaxed_atoms, format="cif")

            local_results[phase].append(
                {
                    "rel_path": rel_path,
                    "filename": file_path.name,
                    "formula": formula,
                    "energy": float(energy) if not np.isnan(energy) else None,
                    "converged": bool(converged),
                    "volume": float(volume) if not np.isnan(volume) else None,
                }
            )

        except Exception as e:
            print(
                f"Error processing {file_path.name} in phase {phase} on Worker {rank}: {e}"
            )
            local_results[phase].append(
                {
                    "rel_path": rel_path,
                    "filename": file_path.name,
                    "formula": "Error",
                    "energy": None,
                    "converged": False,
                    "volume": None,
                }
            )

    with open(res_file, "w") as f:
        json.dump(local_results, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fmax", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()

    if not NEQUIP_MODEL.exists():
        print(f"Model file missing: {NEQUIP_MODEL}")
        sys.exit(1)

    print(f"Starting Multi-GPU Relaxation using {NUM_GPUS} GPUs")
    print(f"Model: {NEQUIP_MODEL}")

    # Collect all tasks
    tasks = []
    if (DOPED_DIR / "O3").exists():
        o3_files = list((DOPED_DIR / "O3").rglob("*.cif"))
        for f in o3_files:
            tasks.append(("O3", f))
            # Find matching P3
            rel_path = f.relative_to(DOPED_DIR / "O3")
            p3_f = DOPED_DIR / "P3" / rel_path
            if p3_f.exists():
                tasks.append(("P3", p3_f))

    if not tasks:
        print(f"No CIF files found in {DOPED_DIR}")
        sys.exit(0)

    # Shuffle tasks to balance load (optional but recommended)
    import random

    random.seed(42)
    random.shuffle(tasks)

    # Run everything in one go
    all_results = run_parallel(tasks, args.fmax, args.steps)
    o3_results = all_results["O3"]
    p3_results = all_results["P3"]

    final_data = []
    print("\nAggregating results...")
    all_keys = set(o3_results.keys()) | set(p3_results.keys())

    for key in all_keys:
        res_o3 = o3_results.get(key)
        res_p3 = p3_results.get(key)

        if res_o3 and res_p3:
            e_o3 = res_o3["energy"]
            e_p3 = res_p3["energy"]
            v_o3 = res_o3.get("volume")
            v_p3 = res_p3.get("volume")

            if e_o3 is not None and e_p3 is not None:
                dE = e_o3 - e_p3
            else:
                dE = np.nan

            if v_o3 is not None and v_p3 is not None:
                dV = v_p3 - v_o3
            else:
                dV = np.nan

            entry = {
                "rel_path": key,
                "filename": res_o3["filename"],
                "formula": res_o3["formula"],
                "converged_energy_o3": e_o3 if e_o3 is not None else np.nan,
                "converged_energy_p3": e_p3 if e_p3 is not None else np.nan,
                "energy_diff": dE,
                "converged_o3": res_o3["converged"],
                "converged_p3": res_p3["converged"],
                "converged_volume_o3": v_o3 if v_o3 is not None else np.nan,
                "converged_volume_p3": v_p3 if v_p3 is not None else np.nan,
                "volume_diff": dV,
            }
            final_data.append(entry)

    if final_data:
        df = pd.DataFrame(final_data)
        df["all_converged"] = df["converged_o3"] & df["converged_p3"]
        df = df.sort_values(
            by=["all_converged", "energy_diff"], ascending=[False, True]
        )
        df = df.drop(columns=["all_converged"])

        # Save all results
        csv_path_all = RELAXED_DIR / "relaxation_results_all.csv"
        df.to_csv(csv_path_all, index=False)
        print(f"All results saved to {csv_path_all}")

        # Save only converged results
        valid_df = df[df["converged_o3"] & df["converged_p3"]]
        csv_path_converged = RELAXED_DIR / "relaxation_results_converged.csv"
        valid_df.to_csv(csv_path_converged, index=False)
        print(f"Converged results saved to {csv_path_converged}")

        print("\nSummary:")
        print(f"Total pairs processed: {len(df)}")
        print(f"Fully converged pairs: {len(valid_df)}")
        if not valid_df.empty:
            print(f"Mean Energy Diff (O3-P3): {valid_df['energy_diff'].mean():.4f} eV")
            best = valid_df.loc[valid_df["energy_diff"].idxmin()]
            print(
                f"Most stable structure: {best['formula']} (dE={best['energy_diff']:.4f} eV)"
            )

            stats = {
                "count": len(df),
                "converged_count": len(valid_df),
                "mean_dE": valid_df["energy_diff"].mean(),
                "min_dE": valid_df["energy_diff"].min(),
                "max_dE": valid_df["energy_diff"].max(),
                "best_formula": best["formula"],
            }
            with open(RELAXED_DIR / "relaxation_summary.json", "w") as f:
                json.dump(stats, f, indent=2)
    else:
        print("No matched results found.")


if __name__ == "__main__":
    main()
