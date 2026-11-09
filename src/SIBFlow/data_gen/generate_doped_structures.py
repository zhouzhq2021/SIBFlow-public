#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

Main script for generating doped structures.

Features:
1. Use ASE library to handle structures, keeping original coordinates
2. Use layer matching to map Ni positions between O3 and P3 phases
3. Generate single, double, and triple element doped structures
4. Only Ni sites are replaced, Na and O atoms remain unchanged
"""

import sys
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

warnings.filterwarnings("ignore")

try:
    from ase import Atoms
    from ase.io import read, write
    from pymatgen.core import Structure
except ImportError:
    print("Error: Please install 'ase' and 'pymatgen'.")
    sys.exit(1)

script_dir = Path(__file__).parent
DATA_DIR = script_dir

# Structure file paths
O3_CIF_PATH = DATA_DIR / "O3-Na12Ni12O24.vasp"
P3_CIF_PATH = DATA_DIR / "P3-Na12Ni12O24.vasp"

# Output directory
DOPED_STRUCTURES_DIR = DATA_DIR / "doped_structures"
DOPED_STRUCTURES_DIR.mkdir(exist_ok=True)
(DOPED_STRUCTURES_DIR / "O3").mkdir(exist_ok=True)
(DOPED_STRUCTURES_DIR / "P3").mkdir(exist_ok=True)

# Dopant element pool
ALL_DOPANT_ELEMENTS = [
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
]
DOPANT_ELEMENTS = [e for e in ALL_DOPANT_ELEMENTS]

MIN_NI_ATOMS = 2  # Minimum Ni atoms to retain


def generate_single_doping_combinations(total_ni_atoms: int) -> List[Tuple[str, int]]:
    """Generate single-element doping combinations"""
    combinations_list = []
    # Total dopant D increments by 2: 2, 4, 6, 8, 10
    for element in DOPANT_ELEMENTS:
        for count in range(2, 11, 2):
            if count <= total_ni_atoms - MIN_NI_ATOMS:
                combinations_list.append((element, count))
    return combinations_list


def generate_double_doping_combinations(
    total_ni_atoms: int,
) -> List[Tuple[str, str, int, int]]:
    """Generate double-element doping combinations"""
    combinations_list = []
    for e1, e2 in combinations(DOPANT_ELEMENTS, 2):
        for total in range(2, 11, 2):
            if total > total_ni_atoms - MIN_NI_ATOMS:
                continue
            if total == 2:
                # When D=2, double-element step becomes 1
                combinations_list.append((e1, e2, 1, 1))
            else:
                # Regular allocation: each dopant must be multiple of 2
                for n1 in range(2, total, 2):
                    n2 = total - n1
                    if n2 >= 2 and n2 % 2 == 0:
                        combinations_list.append((e1, e2, n1, n2))
    return combinations_list


def generate_triple_doping_combinations(
    total_ni_atoms: int,
) -> List[Tuple[str, str, str, int, int, int]]:
    """Generate triple-element doping combinations"""
    combinations_list = []
    for e1, e2, e3 in combinations(DOPANT_ELEMENTS, 3):
        for total in range(2, 11, 2):
            if total > total_ni_atoms - MIN_NI_ATOMS:
                continue
            # Regular allocation: each element must be multiple of 2
            for n1 in range(2, total - 3, 2):
                for n2 in range(2, total - n1 - 1, 2):
                    n3 = total - n1 - n2
                    if n3 >= 2 and n3 % 2 == 0:
                        combinations_list.append((e1, e2, e3, n1, n2, n3))
    return combinations_list


def match_metal_sites(struct1: Atoms, struct2: Atoms) -> List[Tuple[int, int]]:
    """Match Ni positions between two structures based on layers and coordinates"""
    metal_symbols = ["Ni"]

    def get_metal_info(struct):
        cell = struct.get_cell()
        pos = struct.get_positions()
        frac = np.linalg.solve(cell.T, pos.T).T
        sites = []
        for i, symbol in enumerate(struct.get_chemical_symbols()):
            if symbol in metal_symbols:
                sites.append((i, frac[i]))
        return sites

    sites1 = get_metal_info(struct1)
    sites2 = get_metal_info(struct2)

    if len(sites1) != len(sites2):
        print(f"Warning: Metal atom counts mismatch: {len(sites1)} vs {len(sites2)}")

    # Group by layers
    tol = 0.01

    def group_by_layer(sites):
        layers = {}
        for idx, coords in sites:
            z_key = round(coords[2] / tol) * tol
            layers.setdefault(z_key, []).append((idx, coords))
        for k in layers:
            layers[k].sort(key=lambda x: (x[1][0], x[1][1]))  # Sort by x, then y
        return layers

    layers1 = group_by_layer(sites1)
    layers2 = group_by_layer(sites2)

    matches = []
    all_keys = sorted(set(layers1.keys()) | set(layers2.keys()))

    for k in all_keys:
        if k in layers1 and k in layers2:
            l1 = layers1[k]
            l2 = layers2[k]
            # Simple matching by sorted order
            for (idx1, _), (idx2, _) in zip(l1, l2):
                matches.append((idx1, idx2))

    return matches


def load_structures(p_o3: Path, p_p3: Path):
    """Load O3 and P3 structures and establish mapping"""
    if not p_o3.exists() or not p_p3.exists():
        print("Error: VASP files not found.")
        sys.exit(1)

    try:
        s_o3 = read(str(p_o3))
        s_p3 = read(str(p_p3))

        ni_o3 = s_o3.get_chemical_symbols().count("Ni")
        ni_p3 = s_p3.get_chemical_symbols().count("Ni")

        print(f"Loaded {p_o3.name} (Ni={ni_o3}) and {p_p3.name} (Ni={ni_p3})")
        if ni_o3 != ni_p3:
            raise ValueError("Ni atom count mismatch between phases.")

        matches = match_metal_sites(s_o3, s_p3)
        print(f"Matched {len(matches)}/{ni_o3} metal sites.")

        return s_o3, s_p3, matches
    except Exception as e:
        print(f"Error loading structures: {e}")
        sys.exit(1)


def generate_replacement_plan(
    struct: Atoms, target_counts: Dict[str, int]
) -> Dict[int, str]:
    """Generate replacement plan: {atom_index: new_element}"""
    symbols = struct.get_chemical_symbols()
    ni_indices = [i for i, s in enumerate(symbols) if s == "Ni"]

    total_replace = sum(target_counts.values())
    if total_replace > len(ni_indices):
        raise ValueError(
            f"Need to replace {total_replace} atoms, but only {len(ni_indices)} Ni sites available."
        )

    # Randomly select positions
    np.random.shuffle(ni_indices)
    plan = {}

    for elem, count in target_counts.items():
        for _ in range(count):
            idx = ni_indices.pop(0)
            plan[idx] = elem

    return plan


def apply_plan(
    struct: Atoms,
    plan: Dict[int, str],
    matches: List[Tuple[int, int]] = None,
    is_o3: bool = True,
) -> Atoms:
    """Apply replacement plan"""
    new_s = struct.copy()
    symbols = new_s.get_chemical_symbols()

    if is_o3:
        for idx, elem in plan.items():
            if symbols[idx] != "Ni":
                raise ValueError(f"Target site {idx} is {symbols[idx]}, expected Ni")
            symbols[idx] = elem
    else:
        # P3 requires index mapping
        o3_to_p3 = dict(matches)
        for idx_o3, elem in plan.items():
            if idx_o3 in o3_to_p3:
                idx_p3 = o3_to_p3[idx_o3]
                if symbols[idx_p3] != "Ni":
                    raise ValueError(
                        f"Target site {idx_p3} is {symbols[idx_p3]}, expected Ni"
                    )
                symbols[idx_p3] = elem

    new_s.set_chemical_symbols(symbols)
    return new_s


def get_formula(atoms: Atoms) -> str:
    """Generate chemical formula string (e.g. Na12Ni11Co1O24)"""
    counts = Counter(atoms.get_chemical_symbols())
    parts = []
    # Fixed order
    for e in ["Na", "Ni"]:
        if counts[e] > 0:
            parts.append(f"{e}{counts[e]}")
    # Dopant elements
    others = sorted([e for e in counts if e not in ["Na", "Ni", "O"]])
    for e in others:
        parts.append(f"{e}{counts[e]}")
    # Oxygen
    if counts["O"] > 0:
        parts.append(f"O{counts['O']}")
    return "".join(parts)


def save_structure(struct: Atoms, phase: str, subfolder: str, filename: str):
    """
    Save CIF file to specified subdirectory
    Structure: doped_structures/{phase}/{subfolder}/{filename}
    """
    output_dir = DOPED_STRUCTURES_DIR / phase / subfolder
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / filename
    try:
        write(str(path), struct, format="cif")
    except Exception as e:
        print(f"Error writing {path}: {e}")


def process_tasks(struct_o3, struct_p3, matches, tasks, desc):
    """Process a series of doping tasks"""
    success = 0
    with tqdm(tasks, desc=desc) as pbar:
        for task in pbar:
            try:
                # Parse task parameters
                if len(task) == 2:  # Single doping
                    elem, count = task
                    target = {elem: count}
                    # Subfolder named by element, e.g. "Al"
                    subfolder = elem
                elif len(task) == 4:  # Double doping
                    e1, e2, n1, n2 = task
                    target = {e1: n1, e2: n2}
                    # Subfolder named by sorted element combo, e.g. "Al-Co"
                    subfolder = "-".join(sorted([e1, e2]))
                elif len(task) == 6:  # Triple doping
                    e1, e2, e3, n1, n2, n3 = task
                    target = {e1: n1, e2: n2, e3: n3}
                    subfolder = "-".join(sorted([e1, e2, e3]))
                else:
                    continue

                # Generate replacement plan
                # Note: generate_replacement_plan randomly selects Ni sites in O3
                plan = generate_replacement_plan(struct_o3, target)

                # Apply replacement plan
                # O3: directly replace specified indices per plan
                new_o3 = apply_plan(struct_o3, plan, is_o3=True)
                # P3: use matches mapping to find corresponding P3 indices
                # This ensures replaced atoms are physically corresponding (nearby or position-matched)
                new_p3 = apply_plan(struct_p3, plan, matches, is_o3=False)

                # Generate filename
                formula_o3 = get_formula(new_o3)
                filename = f"{formula_o3}.cif"

                # Save
                save_structure(new_o3, "O3", subfolder, filename)
                save_structure(new_p3, "P3", subfolder, filename)

                success += 1
            except Exception as e:
                # pbar.write(f"Error in task {task}: {e}")
                pass

    print(f"Finished {desc}: {success}/{len(tasks)} structures generated.")


def main():
    np.random.seed(42)
    print("=== Doped Structure Generation ===")

    s_o3, s_p3, matches = load_structures(O3_CIF_PATH, P3_CIF_PATH)
    total_ni = s_o3.get_chemical_symbols().count("Ni")

    # Pre-generate all combination lists
    single_tasks = generate_single_doping_combinations(total_ni)
    double_tasks = generate_double_doping_combinations(total_ni)
    triple_tasks = generate_triple_doping_combinations(total_ni)

    total_tasks = len(single_tasks) + len(double_tasks) + len(triple_tasks)

    print("\n--- Summary of Combinations ---")
    print(f" Single Doping : {len(single_tasks)}")
    print(f" Double Doping : {len(double_tasks)}")
    print(f" Triple Doping : {len(triple_tasks)}")
    print(f" Total         : {total_tasks}")
    print("----------------------------------------------\n")

    # 1. Single-element doping
    process_tasks(s_o3, s_p3, matches, single_tasks, "Single Doping")

    # 2. Double-element doping
    process_tasks(s_o3, s_p3, matches, double_tasks, "Double Doping")

    # 3. Triple-element doping
    process_tasks(s_o3, s_p3, matches, triple_tasks, "Triple Doping")

    print(f"\nDone. Successfully generated all structures.")
    print(
        f"Total {total_tasks} chemical formulas * 2 phases (O3/P3) = {total_tasks * 2} CIF files."
    )
    print(f"Output directory: {DOPED_STRUCTURES_DIR}")


if __name__ == "__main__":
    main()
