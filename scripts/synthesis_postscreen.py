"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""
from __future__ import annotations

import argparse
import json
import pickle
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram
from pymatgen.core import Species, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore", message="Using UFloat objects with std_dev==0")
warnings.filterwarnings(
    "ignore",
    message=r"No Pauling electronegativity for (He|Ne|Ar|Kr|Xe|Rn|Og)\..*",
)

NOBLE_GAS_ELEMENTS = {"He", "Ne", "Ar", "Kr", "Xe", "Rn", "Og"}


# Common-oxide melting points (degC) from Wikipedia compound pages.
# Used as a practical processability proxy in solid-state synthesis triage.
OXIDE_MELTING_POINT_C: dict[str, float] = {
    "Al": 2072.0,
    "B": 450.0,
    "Ca": 2613.0,
    "Co": 895.0,
    "Cr": 2435.0,
    "Cu": 1326.0,
    "Fe": 1539.0,
    "Mg": 2852.0,
    "Mn": 1567.0,
    "Mo": 1100.0,
    "Nb": 1512.0,
    "Ni": 1955.0,
    "Sn": 1630.0,
    "Ti": 1843.0,
    "V": 1940.0,
    "W": 1473.0,
    "Y": 2425.0,
    "Zn": 1974.0,
    "Zr": 2715.0,
}

# Representative redox centers from Wikipedia standard electrode potentials
# (vs SHE), converted to vs Na/Na+ by E(vs Na/Na+) = E(vs SHE) + 2.71.
_SHE_TO_NA_SHIFT_V = 2.71
_REDOX_SHE_V: dict[str, float] = {
    "Co": 1.92,  # Co3+ + e- <=> Co2+
    "Cr": -0.407,  # Cr3+ + e- <=> Cr2+
    "Cu": 0.159,  # Cu2+ + e- <=> Cu+
    "Fe": 0.771,  # Fe3+ + e- <=> Fe2+
    "Mn": 0.95,  # MnO2 + 4H+ + e- <=> Mn3+ + 2H2O
    "Mo": 0.43,  # H2MoO4 + 6H+ + 3e- <=> Mo3+ + 4H2O
    "Nb": -0.10,  # Nb2O5 + 10H+ + 4e- <=> 2Nb3+ + 5H2O
    "Ni": 1.59,  # NiO2 + 2H+ + 2e- <=> Ni2+ + 2OH-
    "Sn": 0.151,  # Sn4+ + 2e- <=> Sn2+
    "Ti": 0.19,  # TiO2+ + 2H+ + e- <=> Ti3+ + H2O
    "V": 1.00,  # [VO2]+ + 2H+ + e- <=> [VO]2+ + H2O
    "W": -0.09,  # WO3 + 6H+ + 6e- <=> W + 3H2O
}
REDOX_CENTER_V: dict[str, float] = {
    k: round(v + _SHE_TO_NA_SHIFT_V, 3) for k, v in _REDOX_SHE_V.items()
}


def _as_float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _parse_host_elements(s: str) -> set[str]:
    return {token.strip() for token in s.split(",") if token.strip()}


def _safe_formula(struct_obj: Any) -> Optional[str]:
    try:
        if isinstance(struct_obj, dict) and struct_obj:
            return Structure.from_dict(struct_obj).composition.reduced_formula
    except Exception:
        return None
    return None


def _stable_binary_oxide_candidates(ppd: PatchedPhaseDiagram) -> dict[str, list]:
    by_metal: dict[str, list] = defaultdict(list)
    for entry in ppd.stable_entries:
        elements = {str(el) for el in entry.composition.elements}
        if elements & NOBLE_GAS_ELEMENTS:
            continue
        if len(elements) == 2 and "O" in elements:
            metal = next(iter(elements - {"O"}))
            by_metal[metal].append(entry)
    return by_metal


def _infer_oxide_oxidation_state(entry, metal: str) -> Optional[float]:
    comp = entry.composition.reduced_composition
    amounts = comp.get_el_amt_dict()
    m = amounts.get(metal, 0.0)
    o = amounts.get("O", 0.0)
    if m <= 0:
        return None
    return (2.0 * o) / m


def _infer_crystal_system(entry) -> Optional[str]:
    try:
        return SpacegroupAnalyzer(entry.structure, symprec=0.1).get_crystal_system()
    except Exception:
        return None


def _build_oxide_reference(
    ppd: PatchedPhaseDiagram,
    metals: set[str],
) -> dict[str, dict[str, Any]]:
    by_metal = _stable_binary_oxide_candidates(ppd)
    out: dict[str, dict[str, Any]] = {}
    for metal in sorted(metals):
        candidates = by_metal.get(metal, [])
        if not candidates:
            out[metal] = {
                "stable_oxide_formula": None,
                "stable_oxide_entry_id": None,
                "stable_oxide_form_e_per_atom": None,
                "stable_oxide_crystal_system": None,
                "inferred_oxidation_state": None,
                "oxide_melting_point_c": OXIDE_MELTING_POINT_C.get(metal),
            }
            continue
        best = min(candidates, key=lambda e: ppd.get_form_energy_per_atom(e))
        out[metal] = {
            "stable_oxide_formula": best.composition.reduced_formula,
            "stable_oxide_entry_id": str(getattr(best, "entry_id", "")),
            "stable_oxide_form_e_per_atom": float(ppd.get_form_energy_per_atom(best)),
            "stable_oxide_crystal_system": _infer_crystal_system(best),
            "inferred_oxidation_state": _infer_oxide_oxidation_state(best, metal),
            "oxide_melting_point_c": OXIDE_MELTING_POINT_C.get(metal),
        }
    return out


def _estimate_ionic_radius(
    symbol: str, oxidation_state: Optional[float]
) -> Optional[float]:
    if oxidation_state is None:
        return None
    rounded_oxi = int(round(float(oxidation_state)))
    try:
        sp = Species(symbol, rounded_oxi)
        radius = sp.ionic_radius
        if radius is None:
            return None
        return float(radius)
    except Exception:
        return None


def _select_experiment_pool(
    df_ranked: pd.DataFrame,
    max_exp_structures: Optional[int],
    max_per_dominant_dopant: int,
) -> list[Any]:
    selected: list[Any] = []
    counts: dict[str, int] = defaultdict(int)
    for idx, row in df_ranked.iterrows():
        dominant = str(row.get("dominant_dopant", "none"))
        if counts[dominant] >= max_per_dominant_dopant:
            continue
        selected.append(idx)
        counts[dominant] += 1
        if max_exp_structures is not None and len(selected) >= max_exp_structures:
            break
    if max_exp_structures is not None and len(selected) < max_exp_structures:
        for idx in df_ranked.index:
            if idx in selected:
                continue
            selected.append(idx)
            if len(selected) >= max_exp_structures:
                break
    return selected


def _build_hard_fail_reasons(
    ehull: float,
    step4_ehull_max: float,
    delta_tm: float,
    has_multi_tm_refs: bool,
    max_melting_point_gap_c: float,
    crystal_system_variety: int,
    max_crystal_system_variety: int,
    radius_mismatch: Optional[float],
    max_radius_mismatch: float,
    max_delta_v: Optional[float],
    max_voltage_mismatch_v: float,
) -> list[str]:
    reasons: list[str] = []
    if pd.isna(ehull) or ehull > step4_ehull_max:
        reasons.append(f"ehull_gt_{step4_ehull_max}")
    if has_multi_tm_refs and delta_tm > max_melting_point_gap_c:
        reasons.append(f"delta_tm_gt_{max_melting_point_gap_c}")
    if crystal_system_variety > max_crystal_system_variety:
        reasons.append(f"crystal_variety_gt_{max_crystal_system_variety}")
    if radius_mismatch is not None and radius_mismatch > max_radius_mismatch:
        reasons.append(f"radius_mismatch_gt_{max_radius_mismatch}")
    if max_delta_v is not None and max_delta_v > max_voltage_mismatch_v:
        reasons.append(f"delta_v_gt_{max_voltage_mismatch_v}")
    return reasons


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthesis postscreen: build experiment and DFT candidate pools with EXP subset of DFT."
    )
    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="Input candidate JSON (typically filtered_prerelaxed.json).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to write Step-4 outputs.",
    )
    parser.add_argument(
        "--phase_diagram_pkl",
        type=str,
        default=str(
            Path(__file__).parents[1] / "phase_diagram" / "2026-03-05-ppd-mp.pkl"
        ),
        help="PatchedPhaseDiagram pickle path.",
    )
    parser.add_argument(
        "--host_elements",
        type=str,
        default="Na,Ni,O",
        help="Comma-separated host elements used to identify dopants.",
    )
    parser.add_argument(
        "--max_exp_structures",
        type=int,
        default=None,
        help="Optional cap on experiment-priority candidates. Default: keep all hard-pass candidates.",
    )
    parser.add_argument(
        "--max_dft_structures",
        type=int,
        default=None,
        help="Optional cap on DFT candidates. Default: keep all hard-pass candidates.",
    )
    parser.add_argument(
        "--max_per_dominant_dopant",
        type=int,
        default=2,
        help="Diversity cap per dominant dopant in EXP pool.",
    )
    parser.add_argument(
        "--step4_ehull_max",
        type=float,
        default=0.2,
        help="Hard cutoff for corrected ehull (eV/atom) in Step-4.",
    )
    parser.add_argument(
        "--max_melting_point_gap_c",
        type=float,
        default=1400.0,
        help="Hard cutoff for oxide melting-point gap among dopants in DFT pool (degC).",
    )
    parser.add_argument(
        "--max_melting_point_gap_c_exp",
        type=float,
        default=1400.0,
        help="Hard cutoff for oxide melting-point gap among dopants in experiment pool (degC).",
    )
    parser.add_argument(
        "--max_crystal_system_variety",
        type=int,
        default=3,
        help="Hard max unique crystal-system count among dopant stable oxides.",
    )
    parser.add_argument(
        "--max_radius_mismatch",
        type=float,
        default=0.15,
        help="Hard cutoff for weighted ionic-radius mismatch (fractional).",
    )
    parser.add_argument(
        "--max_voltage_mismatch_v",
        type=float,
        default=1.0,
        help="Hard cutoff for max redox mismatch vs host center voltage in DFT pool (V).",
    )
    parser.add_argument(
        "--max_voltage_mismatch_v_exp",
        type=float,
        default=1.0,
        help="Hard cutoff for max redox mismatch vs host center voltage in experiment pool (V).",
    )
    parser.add_argument(
        "--host_oxidation_state",
        type=float,
        default=3.0,
        help="Reference host TM oxidation state for charge mismatch.",
    )
    parser.add_argument(
        "--host_voltage_center_v",
        type=float,
        default=3.9,
        help="Effective host redox-center voltage for layered Na-Ni oxide under practical operation (V), used as a heuristic mismatch reference rather than a formal aqueous standard potential.",
    )
    parser.add_argument(
        "--low_melting_point_c",
        type=float,
        default=900.0,
        help="Threshold for volatile/low-Tm oxide process-risk count.",
    )
    args = parser.parse_args()

    if (
        args.max_dft_structures is not None
        and args.max_exp_structures is not None
        and args.max_dft_structures < args.max_exp_structures
    ):
        raise ValueError(
            "max_dft_structures must be >= max_exp_structures to guarantee EXP ⊆ DFT."
        )
    if args.max_melting_point_gap_c_exp > args.max_melting_point_gap_c:
        raise ValueError(
            "max_melting_point_gap_c_exp must be <= max_melting_point_gap_c to guarantee EXP ⊆ DFT."
        )
    if args.max_voltage_mismatch_v_exp > args.max_voltage_mismatch_v:
        raise ValueError(
            "max_voltage_mismatch_v_exp must be <= max_voltage_mismatch_v to guarantee EXP ⊆ DFT."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_json = Path(args.input_json)
    phase_diagram_pkl = Path(args.phase_diagram_pkl)
    host_elements = _parse_host_elements(args.host_elements)

    df_in = pd.read_json(input_json)
    if len(df_in) == 0:
        raise ValueError(f"Input JSON contains no rows: {input_json}")

    ehull_col = (
        "e_above_hull_per_atom_nequip_corrected"
        if "e_above_hull_per_atom_nequip_corrected" in df_in.columns
        else "e_above_hull_per_atom_nequip"
    )
    if ehull_col not in df_in.columns:
        raise ValueError("Missing ehull column in input JSON.")

    all_dopants: set[str] = set()
    structure_cache: dict[Any, Structure] = {}
    dopant_map: dict[Any, list[str]] = {}
    for idx, row in df_in.iterrows():
        structure = Structure.from_dict(row["structure"])
        structure_cache[idx] = structure
        elements = {str(el) for el in structure.composition.elements}
        dopants = sorted(elements - host_elements)
        dopant_map[idx] = dopants
        all_dopants.update(dopants)

    with open(phase_diagram_pkl, "rb") as f:
        ppd: PatchedPhaseDiagram = pickle.load(f)

    oxide_ref = _build_oxide_reference(ppd, all_dopants)
    host_radius = _estimate_ionic_radius("Ni", args.host_oxidation_state)

    records: list[dict[str, Any]] = []
    for idx, row in df_in.iterrows():
        structure = structure_cache[idx]
        comp = structure.composition
        amt = comp.get_el_amt_dict()
        dopants = dopant_map[idx]

        tm_total = sum(v for k, v in amt.items() if k not in {"Na", "O"})
        dopant_amounts = {d: float(amt.get(d, 0.0)) for d in dopants}
        dopant_fracs = {
            d: (dopant_amounts[d] / tm_total if tm_total > 0 else 0.0) for d in dopants
        }
        dominant_dopant = (
            max(dopant_fracs, key=dopant_fracs.get) if dopant_fracs else "none"
        )

        known_melting_points = [
            oxide_ref[d]["oxide_melting_point_c"]
            for d in dopants
            if oxide_ref.get(d, {}).get("oxide_melting_point_c") is not None
        ]
        delta_tm = (
            float(max(known_melting_points) - min(known_melting_points))
            if len(known_melting_points) >= 2
            else 0.0
        )
        low_tm_count = int(
            sum(tm < args.low_melting_point_c for tm in known_melting_points)
        )

        crystals = [
            oxide_ref[d]["stable_oxide_crystal_system"]
            for d in dopants
            if oxide_ref.get(d, {}).get("stable_oxide_crystal_system") is not None
        ]
        unique_crystals = sorted(set(crystals))

        ox_states = {
            d: oxide_ref[d]["inferred_oxidation_state"]
            for d in dopants
            if oxide_ref.get(d, {}).get("inferred_oxidation_state") is not None
        }
        charge_mismatch = (
            float(
                sum(
                    dopant_fracs[d]
                    * abs(float(ox_states[d]) - args.host_oxidation_state)
                    for d in ox_states
                )
            )
            if ox_states
            else None
        )

        radius_mismatch = None
        if host_radius is not None and ox_states:
            weighted = 0.0
            covered = 0.0
            for d, ox in ox_states.items():
                r_d = _estimate_ionic_radius(d, ox)
                if r_d is None:
                    continue
                frac = dopant_fracs.get(d, 0.0)
                weighted += frac * abs(r_d - host_radius) / max(host_radius, 1e-6)
                covered += frac
            if covered > 0:
                radius_mismatch = float(weighted / covered)

        voltage_mismatches = [
            abs(REDOX_CENTER_V[d] - args.host_voltage_center_v)
            for d in dopants
            if d in REDOX_CENTER_V
        ]
        max_delta_v = max(voltage_mismatches) if voltage_mismatches else None

        ehull = _as_float(row.get(ehull_col))

        has_multi_tm_refs = len(known_melting_points) >= 2
        hard_fail_reasons = _build_hard_fail_reasons(
            ehull=ehull,
            step4_ehull_max=args.step4_ehull_max,
            delta_tm=delta_tm,
            has_multi_tm_refs=has_multi_tm_refs,
            max_melting_point_gap_c=args.max_melting_point_gap_c,
            crystal_system_variety=len(unique_crystals),
            max_crystal_system_variety=args.max_crystal_system_variety,
            radius_mismatch=radius_mismatch,
            max_radius_mismatch=args.max_radius_mismatch,
            max_delta_v=max_delta_v,
            max_voltage_mismatch_v=args.max_voltage_mismatch_v,
        )
        hard_fail_reasons_exp = _build_hard_fail_reasons(
            ehull=ehull,
            step4_ehull_max=args.step4_ehull_max,
            delta_tm=delta_tm,
            has_multi_tm_refs=has_multi_tm_refs,
            max_melting_point_gap_c=args.max_melting_point_gap_c_exp,
            crystal_system_variety=len(unique_crystals),
            max_crystal_system_variety=args.max_crystal_system_variety,
            radius_mismatch=radius_mismatch,
            max_radius_mismatch=args.max_radius_mismatch,
            max_delta_v=max_delta_v,
            max_voltage_mismatch_v=args.max_voltage_mismatch_v_exp,
        )

        phase_score = (
            _clamp01(1.0 - (ehull / max(args.step4_ehull_max, 1e-9)))
            if pd.notna(ehull)
            else 0.0
        )
        if len(known_melting_points) >= 2:
            melting_span_score = _clamp01(
                1.0 - (delta_tm / max(args.max_melting_point_gap_c, 1e-9))
            )
        else:
            melting_span_score = 0.6

        crystal_system_score = _clamp01(
            1.0
            - (
                max(len(unique_crystals) - 1, 0)
                / max(args.max_crystal_system_variety, 1)
            )
        )
        radius_mismatch_score = _clamp01(
            1.0
            - (
                (radius_mismatch if radius_mismatch is not None else args.max_radius_mismatch)
                / max(args.max_radius_mismatch, 1e-9)
            )
        )
        voltage_mismatch_score = _clamp01(
            1.0
            - (
                (max_delta_v if max_delta_v is not None else args.max_voltage_mismatch_v)
                / max(args.max_voltage_mismatch_v, 1e-9)
            )
        )

        synthesis_score = (
            0.40 * phase_score
            + 0.15 * melting_span_score
            + 0.15 * crystal_system_score
            + 0.15 * radius_mismatch_score
            + 0.15 * voltage_mismatch_score
        )

        records.append(
            {
                "sample_index": idx,
                "formula": row.get("formula", _safe_formula(row.get("structure"))),
                "dopants": ",".join(dopants),
                "dominant_dopant": dominant_dopant,
                "ehull_corrected": ehull,
                "delta_tm_c": delta_tm if len(known_melting_points) >= 2 else None,
                "low_tm_oxide_count": low_tm_count,
                "stable_oxide_crystal_systems": ",".join(unique_crystals),
                "crystal_system_variety": len(unique_crystals),
                "weighted_charge_mismatch": charge_mismatch,
                "weighted_radius_mismatch": radius_mismatch,
                "max_voltage_mismatch_v": max_delta_v,
                "melting_span_score": melting_span_score,
                "crystal_system_score": crystal_system_score,
                "radius_mismatch_score": radius_mismatch_score,
                "voltage_mismatch_score": voltage_mismatch_score,
                "phase_score": phase_score,
                "synthesis_score": synthesis_score,
                "hard_pass": len(hard_fail_reasons) == 0,
                "hard_fail_reasons": ";".join(hard_fail_reasons),
                "hard_pass_exp": len(hard_fail_reasons_exp) == 0,
                "hard_fail_reasons_exp": ";".join(hard_fail_reasons_exp),
            }
        )

    df_scores = pd.DataFrame.from_records(records).set_index("sample_index")
    df_scores = df_scores.sort_values(
        by=["hard_pass", "synthesis_score", "ehull_corrected"],
        ascending=[False, False, True],
        na_position="last",
    )

    hard_pass_ranked = df_scores[df_scores["hard_pass"]]
    exp_ranked = df_scores[df_scores["hard_pass_exp"]]
    exp_indices = _select_experiment_pool(
        exp_ranked,
        max_exp_structures=(
            min(args.max_exp_structures, len(exp_ranked))
            if args.max_exp_structures is not None
            else None
        ),
        max_per_dominant_dopant=args.max_per_dominant_dopant,
    )

    if args.max_dft_structures is None:
        dft_indices = list(hard_pass_ranked.index)
    else:
        dft_indices = list(exp_indices)
        for idx in hard_pass_ranked.index:
            if idx in dft_indices:
                continue
            dft_indices.append(idx)
            if len(dft_indices) >= args.max_dft_structures:
                break

        # If hard-pass pool is too small, backfill DFT with highest-score soft-fail rows.
        if len(dft_indices) < args.max_dft_structures:
            for idx in df_scores.index:
                if idx in dft_indices:
                    continue
                dft_indices.append(idx)
                if len(dft_indices) >= args.max_dft_structures:
                    break

    df_scores["in_exp_pool"] = df_scores.index.isin(exp_indices)
    df_scores["in_dft_pool"] = df_scores.index.isin(dft_indices)

    exp_json = output_dir / "experiment_candidates.json"
    dft_json = output_dir / "dft_candidates.json"
    full_csv = output_dir / "synthesis_postscreen_scores.csv"
    oxide_ref_csv = output_dir / "oxide_reference_by_dopant.csv"
    summary_json = output_dir / "synthesis_postscreen_summary.json"

    df_scores.to_csv(full_csv)

    df_oxide_ref = (
        pd.DataFrame.from_dict(oxide_ref, orient="index")
        .reset_index()
        .rename(columns={"index": "dopant"})
    )
    df_oxide_ref.to_csv(oxide_ref_csv, index=False)

    df_in.loc[exp_indices].to_json(exp_json)
    df_in.loc[dft_indices].to_json(dft_json)

    summary = {
        "input_json": str(input_json),
        "phase_diagram_pkl": str(phase_diagram_pkl),
        "host_elements": sorted(host_elements),
        "num_input_candidates": int(len(df_in)),
        "num_hard_pass": int(df_scores["hard_pass"].sum()),
        "num_hard_pass_exp": int(df_scores["hard_pass_exp"].sum()),
        "num_experiment_candidates": int(len(exp_indices)),
        "num_dft_candidates": int(len(dft_indices)),
        "exp_subset_of_dft": bool(set(exp_indices).issubset(set(dft_indices))),
        "max_exp_structures": (
            int(args.max_exp_structures)
            if args.max_exp_structures is not None
            else None
        ),
        "max_dft_structures": (
            int(args.max_dft_structures)
            if args.max_dft_structures is not None
            else None
        ),
        "thresholds": {
            "step4_ehull_max": float(args.step4_ehull_max),
            "max_melting_point_gap_c": float(args.max_melting_point_gap_c),
            "max_melting_point_gap_c_exp": float(args.max_melting_point_gap_c_exp),
            "max_crystal_system_variety": int(args.max_crystal_system_variety),
            "max_radius_mismatch": float(args.max_radius_mismatch),
            "max_voltage_mismatch_v": float(args.max_voltage_mismatch_v),
            "max_voltage_mismatch_v_exp": float(args.max_voltage_mismatch_v_exp),
        },
        "outputs": {
            "scores_csv": str(full_csv),
            "oxide_reference_csv": str(oxide_ref_csv),
            "experiment_candidates_json": str(exp_json),
            "dft_candidates_json": str(dft_json),
        },
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("Synthesis postscreen finished")
    print(f"Input candidates: {len(df_in)}")
    print(f"Hard-pass DFT candidates: {int(df_scores['hard_pass'].sum())}")
    print(f"Hard-pass EXP candidates: {int(df_scores['hard_pass_exp'].sum())}")
    print(f"Experiment pool: {len(exp_indices)}")
    print(f"DFT pool: {len(dft_indices)}")
    print(f"EXP subset of DFT: {set(exp_indices).issubset(set(dft_indices))}")
    print(f"Scores CSV: {full_csv}")
    print(f"Experiment pool JSON: {exp_json}")
    print(f"DFT pool JSON: {dft_json}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
