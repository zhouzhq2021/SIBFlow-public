# -*- coding: utf-8 -*-
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

Non-differentiable physical descriptors and evaluation utilities.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    from pymatgen.core import Element, Lattice, Structure
except ImportError:
    Structure = None
    Element = None
    Lattice = None

# Defaults for layered-oxide descriptor computation
LAYER_FRAC_TOLERANCE = 0.02
DEFAULT_TM_EXCLUDE = ("Na", "O")


# ---------------------------------------------------------------------------
# R-parameter (layer spacing ratio)
# ---------------------------------------------------------------------------
def _get_layer_gaps_and_labels(structure: "Structure", axis: int = 2):
    lattice = structure.lattice
    if axis == 2:
        plane_distance = lattice.d_hkl((0, 0, 1))
    elif axis == 1:
        plane_distance = lattice.d_hkl((0, 1, 0))
    elif axis == 0:
        plane_distance = lattice.d_hkl((1, 0, 0))
    else:
        plane_distance = lattice.abc[axis]

    frac_tol = LAYER_FRAC_TOLERANCE
    o_fracs, na_fracs, tm_fracs = [], [], []
    for site in structure:
        f = site.frac_coords[axis]
        sym = site.specie.symbol
        if sym == "O":
            o_fracs.append(f)
        elif sym == "Na":
            na_fracs.append(f)
        elif sym not in DEFAULT_TM_EXCLUDE:
            tm_fracs.append(f)
    if not o_fracs:
        return [], []
    o_fracs = np.sort(np.array(o_fracs))
    unique_o = [o_fracs[0]]
    for frac in o_fracs[1:]:
        if frac - unique_o[-1] > frac_tol:
            unique_o.append(frac)
    if unique_o[-1] - unique_o[0] > 1.0 - frac_tol:
        unique_o = unique_o[:-1]
    unique_o = np.array(unique_o)
    if len(unique_o) < 2:
        return [], []

    na_fracs = np.array(na_fracs) if na_fracs else np.array([])
    tm_fracs = np.array(tm_fracs) if tm_fracs else np.array([])
    eps = 0.001

    def in_interval(fracs: np.ndarray, low: float, high: float) -> bool:
        if len(fracs) == 0:
            return False
        low, high = low % 1.0, high % 1.0
        if low <= high:
            return bool(np.any((fracs >= low + eps) & (fracs <= high - eps)))
        return bool(np.any((fracs >= low + eps) | (fracs <= high - eps)))

    gaps_tm, gaps_na = [], []
    n = len(unique_o)
    for i in range(n - 1):
        low, high = unique_o[i], unique_o[i + 1]
        g_frac = high - low
        if g_frac <= frac_tol:
            continue
        d = g_frac * plane_distance
        tm_in = in_interval(tm_fracs, low, high)
        na_in = in_interval(na_fracs, low, high)
        if tm_in and not na_in:
            gaps_tm.append(d)
        elif na_in and not tm_in:
            gaps_na.append(d)
    wrap = (1.0 + unique_o[0] - unique_o[-1]) % 1.0
    if wrap > frac_tol:
        d = wrap * plane_distance
        tm_in = in_interval(tm_fracs, unique_o[-1], 1.0) or in_interval(
            tm_fracs, 0.0, unique_o[0]
        )
        na_in = in_interval(na_fracs, unique_o[-1], 1.0) or in_interval(
            na_fracs, 0.0, unique_o[0]
        )
        if tm_in and not na_in:
            gaps_tm.append(d)
        elif na_in and not tm_in:
            gaps_na.append(d)
    return gaps_tm, gaps_na


def calculate_r_parameter(structure: "Structure") -> float:
    """Compute the R-parameter (layer spacing ratio) for a layered oxide."""
    gaps_tm, gaps_na = _get_layer_gaps_and_labels(structure)
    if not gaps_tm or not gaps_na:
        return np.nan
    d_tm = np.mean(gaps_tm)
    d_na = np.mean(gaps_na)
    if d_tm <= 0:
        return np.nan
    return float(d_na / d_tm)


# ---------------------------------------------------------------------------
# Local distortion index (Baur's index)
# ---------------------------------------------------------------------------
def _identify_transition_metals(
    structure: "Structure", exclude: Tuple[str, ...] = DEFAULT_TM_EXCLUDE
) -> List[Tuple[int, str]]:
    return [
        (i, site.specie.symbol)
        for i, site in enumerate(structure)
        if site.specie.symbol not in exclude
    ]


def calculate_local_distortion_index(structure: "Structure") -> float:
    """Compute Baur's local distortion index for TM-O6 octahedra."""
    tm_atoms = _identify_transition_metals(structure)
    if not tm_atoms:
        return np.nan
    distortion_indices = []
    for idx, _ in tm_atoms:
        site = structure[idx]
        neighbors = structure.get_neighbors(site, r=3.0)
        o_neighbors = [nn for nn in neighbors if nn.specie.symbol == "O"]
        if len(o_neighbors) < 6:
            continue
        o_neighbors.sort(key=lambda x: x.nn_distance)
        bond_lengths = np.array([nn.nn_distance for nn in o_neighbors[:6]])
        l_bar = np.mean(bond_lengths)
        if l_bar > 0:
            d = np.mean(np.abs(bond_lengths - l_bar)) / l_bar
            distortion_indices.append(d)
    if not distortion_indices:
        return np.nan
    return float(np.mean(distortion_indices))


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------
def calculate_descriptors_from_structure(structure: Any) -> Dict[str, float]:
    """Compute both descriptors for a pymatgen Structure."""
    return {
        "r_parameter": calculate_r_parameter(structure),
        "local_distortion_index": calculate_local_distortion_index(structure),
    }


def calculate_descriptors_from_cif(cif_path: Union[str, Path]) -> Dict[str, float]:
    """Load a CIF and compute both descriptors."""
    if Structure is None:
        raise RuntimeError("pymatgen required")
    try:
        structure = Structure.from_file(str(cif_path))
        return calculate_descriptors_from_structure(structure)
    except Exception as exc:
        raise ValueError(f"Failed to parse structure from CIF: {cif_path}") from exc


def structure_from_arrays(
    lattice: np.ndarray, frac_coords: np.ndarray, species_symbols: List[str]
) -> "Structure":
    """Build a pymatgen Structure from arrays."""
    if Structure is None or Lattice is None:
        raise RuntimeError("pymatgen required")
    lat = Lattice(lattice)
    return Structure(lat, species_symbols, frac_coords, coords_are_cartesian=False)


def calculate_descriptors_from_arrays(
    lattice: np.ndarray, frac_coords: np.ndarray, species_symbols: List[str]
) -> Dict[str, float]:
    """Compute descriptors from lattice, coords, and species arrays."""
    structure = structure_from_arrays(lattice, frac_coords, species_symbols)
    return calculate_descriptors_from_structure(structure)
