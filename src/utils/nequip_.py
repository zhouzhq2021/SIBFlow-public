#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

Standalone script to relax generated crystal structures using NequIP.
"""

import argparse
import json
import os
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from tqdm import tqdm

try:
    from ase import Atoms
    from ase.optimize import FIRE

    try:
        from ase.filters import FrechetCellFilter as CellFilter
    except ImportError:
        # Older ASE versions may not provide FrechetCellFilter
        from ase.filters import ExpCellFilter as CellFilter
    from nequip.ase import NequIPCalculator
except ImportError:
    raise ImportError("Please install 'ase' and 'nequip' to use this script.")

warnings.filterwarnings("ignore")


@dataclass
class UnrelaxedRelaxedStructurePair:
    """collector of endpoints of relaxations. values are in ase units."""

    structure_dicts: tuple[dict, dict]
    energies: tuple[float, float]
    n_steps_to_relax: int
    converged: bool
    stol: float = 0.5
    angle_tol: int = 10
    ltol: float = 0.3

    def __post_init__(self):
        self.matcher = StructureMatcher(
            stol=self.stol,
            angle_tol=self.angle_tol,
            ltol=self.ltol,
        )

    @cached_property
    def structures(self) -> tuple[Structure, Structure]:
        return tuple(Structure.from_dict(sd) for sd in self.structure_dicts)

    @cached_property
    def atoms(self) -> tuple[Atoms, Atoms]:
        return tuple(
            AseAtomsAdaptor.get_atoms(structure) for structure in self.structures
        )

    @cached_property
    def match(self) -> bool:
        return False if self.rms_dist is None else True

    @cached_property
    def rms_dist(self) -> float | None:
        out = self.matcher.get_rms_dist(self.structures[0], self.structures[1])
        if out is None:
            return out
        elif isinstance(out, tuple):
            return out[0]
        else:
            raise ValueError()

    @classmethod
    def from_nequip(
        cls,
        initial_structure: Structure,
        final_structure: Structure,
        initial_energy: float,
        final_energy: float,
        n_steps_to_relax: int,
        converged: bool,
    ):
        return cls(
            structure_dicts=(initial_structure.as_dict(), final_structure.as_dict()),
            energies=(initial_energy, final_energy),
            n_steps_to_relax=n_steps_to_relax,
            converged=converged,
        )


def prerelax_with_nequip(
    structure: Structure, calc: NequIPCalculator, fmax: float = 0.03, steps: int = 500
) -> UnrelaxedRelaxedStructurePair:
    """
    Relax a pymatgen Structure using NequIP and ASE FIRE optimizer.
    """
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    filtered_atoms = CellFilter(atoms)

    energies = []
    converged = False
    try:
        energies.append(atoms.get_potential_energy())
        with FIRE(filtered_atoms, logfile=None) as opt:
            for _ in opt.irun(fmax=fmax, steps=steps):
                energies.append(atoms.get_potential_energy())
                forces = atoms.get_forces()
                if np.max(np.linalg.norm(forces, axis=1)) > 1e6:
                    raise RuntimeError("Forces too large, divergence detected.")

            try:
                forces = atoms.get_forces()
                converged = opt.converged(forces)
            except Exception:
                forces = atoms.get_forces()
                fmax_current = np.max(np.linalg.norm(forces, axis=1))
                converged = fmax_current <= fmax

    except Exception as e:
        print(f"Relaxation failed: {e}")
        converged = False

    final_structure = AseAtomsAdaptor.get_structure(atoms)
    initial_energy = energies[0] if energies else np.nan
    final_energy = energies[-1] if energies else np.nan

    return UnrelaxedRelaxedStructurePair.from_nequip(
        initial_structure=structure,
        final_structure=final_structure,
        initial_energy=initial_energy,
        final_energy=final_energy,
        n_steps_to_relax=max(0, len(energies) - 1),
        converged=converged,
    )


def load_structures(input_path: Path):
    """
    Load structures from a directory of CIFs, or a JSON/CSV dataframe.
    Returns a list of tuples: (id, Structure)
    """
    structures = []
    if input_path.is_dir():
        for cif_file in input_path.glob("*.cif"):
            try:
                struct = Structure.from_file(cif_file)
                structures.append((cif_file.stem, struct))
            except Exception as e:
                print(f"Failed to load {cif_file}: {e}")
    elif input_path.suffix == ".json":
        df = pd.read_json(input_path)
        for idx, row in df.iterrows():
            struct_data = row.get("structure") or row.get("cif")
            if isinstance(struct_data, dict):
                struct = Structure.from_dict(struct_data)
            elif isinstance(struct_data, str):
                struct = Structure.from_str(struct_data, fmt="cif")
            else:
                continue
            struct_id = row.get("material_id", row.get("mp_id", f"struct_{idx}"))
            structures.append((str(struct_id), struct))
    elif input_path.suffix == ".csv":
        df = pd.read_csv(input_path)
        for idx, row in df.iterrows():
            struct_data = row.get("structure") or row.get("cif")
            if isinstance(struct_data, str):
                try:
                    # Try parsing as JSON dict first
                    struct_dict = json.loads(struct_data.replace("'", '"'))
                    struct = Structure.from_dict(struct_dict)
                except json.JSONDecodeError:
                    struct = Structure.from_str(struct_data, fmt="cif")
            else:
                continue
            struct_id = row.get("material_id", row.get("mp_id", f"struct_{idx}"))
            structures.append((str(struct_id), struct))
    else:
        raise ValueError(
            "Unsupported input format. Provide a directory, .json, or .csv file."
        )

    return structures


def main():
    parser = argparse.ArgumentParser(
        description="Relax crystal structures using NequIP."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Input directory of CIFs, or JSON/CSV file containing structures.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=Path,
        required=True,
        help="Directory to save relaxed CIFs and results CSV.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "src"
        / "mir-group__NequIP-OAM-XL__0.1.nequip.pt2",
        help="Path to NequIP model (.pt2).",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.03,
        help="Force tolerance for relaxation (eV/A).",
    )
    parser.add_argument(
        "--steps", type=int, default=500, help="Maximum number of relaxation steps."
    )

    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cif_out_dir = args.output_dir / "relaxed_cifs"
    cif_out_dir.mkdir(exist_ok=True)

    print(f"Loading structures from {args.input}...")
    structures = load_structures(args.input)
    print(f"Loaded {len(structures)} structures.")

    if not structures:
        print("No structures found. Exiting.")
        return

    print(f"Loading NequIP model from {args.model}...")
    calc = NequIPCalculator.from_file(args.model)

    results = []

    print("Starting relaxation...")
    for struct_id, struct in tqdm(structures):
        pair = prerelax_with_nequip(struct, calc, fmax=args.fmax, steps=args.steps)

        # Save relaxed structure
        out_cif_path = cif_out_dir / f"{struct_id}_relaxed.cif"
        pair.structures[1].to(fmt="cif", filename=str(out_cif_path))

        results.append(
            {
                "id": struct_id,
                "initial_energy": pair.energies[0],
                "final_energy": pair.energies[1],
                "energy_diff": pair.energies[1] - pair.energies[0],
                "steps": pair.n_steps_to_relax,
                "converged": pair.converged,
                "rms_dist": pair.rms_dist,
                "relaxed_cif_path": str(out_cif_path),
            }
        )

    # Save summary to CSV
    results_df = pd.DataFrame(results)
    csv_path = args.output_dir / "relaxation_summary.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"Relaxation complete. Summary saved to {csv_path}")


if __name__ == "__main__":
    main()
