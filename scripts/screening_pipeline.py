"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import torch
from pymatgen.core import Structure

from utils.tabular import VALID_TABULAR_DATASETS


def _safe_formula(struct_obj) -> Optional[str]:
    try:
        if isinstance(struct_obj, dict) and struct_obj:
            return Structure.from_dict(struct_obj).composition.reduced_formula
    except Exception:
        pass
    return None


def _prefix_reference_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return df.rename(columns={col: f"{prefix}_{col}" for col in df.columns})


def _novelty_resume_valid(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        existing_cols = set(pd.read_json(path).columns)
        return {
            "unique",
            "novel",
            "in_train",
            "in_val",
            "in_test",
            "composition_in_train",
            "composition_match_count_train",
        }.issubset(existing_cols)
    except Exception:
        return False


def _run_novelty_metadata(
    scripts_dir: Path,
    prerelaxed_json: Path,
    output_json: Path,
    tabular_dataset: str,
    resume: bool,
    novelty_n_jobs: Optional[int],
) -> None:
    if resume and _novelty_resume_valid(output_json):
        print(f"Skipping novelty metadata for {tabular_dataset}: found {output_json}")
        return
    if resume and output_json.exists():
        print(
            f"Re-running novelty metadata for {tabular_dataset}: "
            f"{output_json} lacks required per-structure columns."
        )

    cmd = [
        sys.executable,
        str(scripts_dir / "novelty.py"),
        str(prerelaxed_json),
        str(output_json),
        "--tabular_dataset",
        tabular_dataset,
    ]
    if novelty_n_jobs is not None:
        cmd.extend(["--n_jobs", str(novelty_n_jobs)])
    print(f"Executing novelty metadata ({tabular_dataset}): {' '.join(cmd)}")
    novelty_run = subprocess.run(cmd, check=True, text=True, capture_output=True)
    if novelty_run.stderr:
        print(novelty_run.stderr, end="")


def _reference_structure_known_mask(
    df: pd.DataFrame, prefix: str, index: pd.Index
) -> pd.Series:
    cols = [f"{prefix}_in_{stage}" for stage in ("train", "val", "test")]
    cols = [col for col in cols if col in df.columns]
    if cols:
        return df[cols].fillna(False).astype(bool).any(axis=1).reindex(index)

    match_cols = [
        col
        for col in df.columns
        if col.startswith(f"{prefix}_match_ind_")
        and any(f"_{stage}-" in col for stage in ("train", "val", "test"))
    ]
    if match_cols:
        return df[match_cols].notna().any(axis=1).reindex(index)

    return pd.Series(False, index=index)


def _select_lowest_ehull_per_formula(
    df: pd.DataFrame,
    ehull: pd.Series,
    formula_col: str = "formula",
) -> tuple[pd.Series, pd.Series, pd.Series]:
    formula = df[formula_col] if formula_col in df.columns else pd.Series(index=df.index)
    formula = formula.where(formula.notna(), None)
    formula_counts = formula.value_counts(dropna=True)
    group_size = formula.map(formula_counts).fillna(0).astype(int)

    valid = formula.notna() & ehull.notna()
    if "converged" in df.columns:
        valid &= df["converged"].astype("boolean").fillna(False).astype(bool)

    rank = pd.Series(pd.NA, index=df.index, dtype="Int64")
    best = pd.Series(False, index=df.index)
    if valid.any():
        candidates = pd.DataFrame(
            {
                "formula": formula[valid],
                "ehull": ehull[valid],
                "sample_order": range(int(valid.sum())),
            },
            index=df.index[valid],
        ).sort_values(["formula", "ehull", "sample_order"])
        rank.loc[candidates.index] = (
            candidates.groupby("formula", sort=False).cumcount() + 1
        ).astype("Int64")
        best.loc[candidates.groupby("formula", sort=False).head(1).index] = True

    return best.astype(bool), group_size, rank


def _export_consensus_eval_pt(df: pd.DataFrame, pt_out: Path) -> int:
    rows = []
    for idx, row in df.iterrows():
        struct_obj = row.get("structure")
        if not isinstance(struct_obj, dict) or not struct_obj:
            continue
        try:
            structure = Structure.from_dict(struct_obj)
        except Exception:
            continue
        rows.append((idx, row, structure))

    if len(rows) == 0:
        return 0

    num_atoms = []
    atom_types = []
    frac_coords = []
    lengths = []
    angles = []
    batch_indices = []
    source_indices = []

    for idx, row, structure in rows:
        num_atoms.append(structure.num_sites)
        atom_types.append(
            torch.tensor([int(site.specie.Z) for site in structure], dtype=torch.long)
        )
        frac_coords.append(torch.tensor(structure.frac_coords, dtype=torch.float32))
        lengths.append(torch.tensor(structure.lattice.abc, dtype=torch.float32))
        angles.append(torch.tensor(structure.lattice.angles, dtype=torch.float32))
        batch_indices.append(int(idx))
        source_indices.append(
            int(row["source_index"])
            if "source_index" in row and pd.notna(row["source_index"])
            else int(idx)
        )

    consensus_eval = {
        "num_atoms": torch.tensor(num_atoms, dtype=torch.long),
        "atom_types": torch.cat(atom_types, dim=0),
        "frac_coords": torch.cat(frac_coords, dim=0),
        "lengths": torch.stack(lengths, dim=0),
        "angles": torch.stack(angles, dim=0),
        "batch_indices": torch.tensor(batch_indices, dtype=torch.long),
        "source_indices": torch.tensor(source_indices, dtype=torch.long),
        "eval_setting": None,
    }
    torch.save(consensus_eval, pt_out)
    return len(rows)


def _build_postscreen_traceback_seed(
    df_merged: pd.DataFrame, ehull_threshold: float
) -> pd.DataFrame:
    """Build a traceback table for candidates that pass corrected-ehull threshold before Step-4."""
    cols_required = {"pass_ehull_corrected"}
    if not cols_required.issubset(df_merged.columns):
        return pd.DataFrame(
            columns=[
                "sample_index",
                "formula",
                "e_above_hull_per_atom_nequip_corrected",
                "pass_candidate_pool",
                "pass_ehull_corrected",
                "entered_postscreen",
                "postscreen_executed",
                "postscreen_status",
                "postscreen_retained",
                "postscreen_eliminated",
                "postscreen_synthesis_score",
                "postscreen_hard_pass",
                "postscreen_in_dft_pool",
                "postscreen_in_exp_pool",
                "postscreen_hard_fail_reasons",
            ]
        )

    candidate_pool_col = (
        "pass_candidate_pool" if "pass_candidate_pool" in df_merged.columns else None
    )
    entered_col = (
        "pass_candidate_pool_and_corrected"
        if "pass_candidate_pool_and_corrected" in df_merged.columns
        else "pass_ehull_corrected"
    )

    df_seed = df_merged[df_merged["pass_ehull_corrected"].fillna(False)].copy()
    if "formula" not in df_seed.columns:
        df_seed["formula"] = df_seed["structure"].map(_safe_formula)

    out = pd.DataFrame(index=df_seed.index)
    out.index.name = "sample_index"
    out["formula"] = df_seed["formula"]
    out["e_above_hull_per_atom_nequip_corrected"] = pd.to_numeric(
        df_seed["e_above_hull_per_atom_nequip_corrected"], errors="coerce"
    ).round(6)
    if candidate_pool_col is not None:
        out["pass_candidate_pool"] = (
            df_seed[candidate_pool_col].fillna(False).astype(bool)
        )
    out["pass_ehull_corrected"] = (
        df_seed["pass_ehull_corrected"].fillna(False).astype(bool)
    )
    out["entered_postscreen"] = df_seed[entered_col].fillna(False).astype(bool)

    out["postscreen_executed"] = False
    out["postscreen_status"] = "pending_postscreen"
    out.loc[
        ~out["entered_postscreen"], "postscreen_status"
    ] = "filtered_before_postscreen_candidate_pool"
    out["postscreen_retained"] = pd.NA
    out["postscreen_eliminated"] = pd.NA
    out["postscreen_synthesis_score"] = pd.NA
    out["postscreen_hard_pass"] = pd.NA
    out["postscreen_in_dft_pool"] = pd.NA
    out["postscreen_in_exp_pool"] = pd.NA
    out["postscreen_hard_fail_reasons"] = pd.NA
    out["ehull_threshold"] = float(ehull_threshold)
    return out.reset_index()


def _finalize_postscreen_traceback(
    trace_df: pd.DataFrame,
    score_csv: Optional[Path],
    postscreen_executed: bool,
) -> pd.DataFrame:
    """Update traceback table with post Step-4 outcomes and scores."""
    out = trace_df.copy()
    if len(out) == 0:
        return out

    entered_mask = out["entered_postscreen"].fillna(False).astype(bool)
    out["postscreen_executed"] = bool(postscreen_executed)

    if not postscreen_executed:
        out.loc[entered_mask, "postscreen_status"] = "postscreen_skipped"
        return out

    if score_csv is None or (not score_csv.exists()):
        out.loc[entered_mask, "postscreen_status"] = "postscreen_scores_missing"
        return out

    scores = pd.read_csv(score_csv)
    if "sample_index" not in scores.columns:
        out.loc[entered_mask, "postscreen_status"] = "postscreen_scores_missing_index"
        return out

    keep_cols = [
        "sample_index",
        "synthesis_score",
        "hard_pass",
        "in_dft_pool",
        "in_exp_pool",
        "hard_fail_reasons",
    ]
    keep_cols = [c for c in keep_cols if c in scores.columns]
    rename_map = {
        "synthesis_score": "postscreen_synthesis_score",
        "hard_pass": "postscreen_hard_pass",
        "in_dft_pool": "postscreen_in_dft_pool",
        "in_exp_pool": "postscreen_in_exp_pool",
        "hard_fail_reasons": "postscreen_hard_fail_reasons",
    }
    scores_small = scores[keep_cols].rename(columns=rename_map)
    for col in rename_map.values():
        if col in out.columns:
            out = out.drop(columns=[col])
    out = out.merge(scores_small, on="sample_index", how="left")

    has_postscreen_record = (
        out.get(
            "postscreen_in_dft_pool", pd.Series(index=out.index, dtype=object)
        ).notna()
        | out.get(
            "postscreen_synthesis_score", pd.Series(index=out.index, dtype=object)
        ).notna()
        | out.get(
            "postscreen_hard_pass", pd.Series(index=out.index, dtype=object)
        ).notna()
    )
    in_dft_bool = out["postscreen_in_dft_pool"].astype("boolean")
    retained_mask = entered_mask & in_dft_bool.fillna(False)
    eliminated_mask = entered_mask & has_postscreen_record & (~retained_mask)
    missing_mask = entered_mask & (~has_postscreen_record)

    out.loc[retained_mask, "postscreen_status"] = "kept_after_postscreen"
    out.loc[eliminated_mask, "postscreen_status"] = "eliminated_after_postscreen"
    out.loc[missing_mask, "postscreen_status"] = "postscreen_record_missing"

    out.loc[has_postscreen_record, "postscreen_retained"] = in_dft_bool[
        has_postscreen_record
    ]
    out.loc[has_postscreen_record, "postscreen_eliminated"] = ~in_dft_bool[
        has_postscreen_record
    ]

    return out


def main():
    project_root = Path(__file__).resolve().parents[1]
    scripts_dir = project_root / "scripts"
    default_output_dir = project_root / "results"

    parser = argparse.ArgumentParser(
        description="Run the post-relax screening pipeline (ehull -> novelty -> synthesis Step-4 -> DFT inputs)."
    )
    parser.add_argument(
        "--prerelaxed_json",
        type=str,
        default=None,
        help="Path to prerelaxed.json generated manually by scripts/prerelax.py in a NequIP-compatible environment. Default: <output_dir>/prerelaxed.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_output_dir),
        help="Directory to store intermediate and final results. Default: <repo>/results",
    )
    parser.add_argument(
        "--dft_dir",
        type=str,
        default=None,
        help="Directory to store DFT input files. Default: <output_dir>/dft_inputs",
    )
    parser.add_argument(
        "--ehull_threshold",
        type=float,
        default=0.2,
        help="Threshold for e_above_hull_per_atom_nequip (eV/atom). Default 0.2 for broad first-pass screening.",
    )
    parser.add_argument(
        "--consensus_threshold",
        type=float,
        default=-1.0,
        help=(
            "Export formula-best relaxed structures with corrected ehull below "
            "this threshold to eval_for_consensus.pt. Default: disabled; "
            "set >= 0 to enable."
        ),
    )
    parser.add_argument(
        "--max_dft_structures",
        type=int,
        default=None,
        help="Optional cap on generated DFT structures. Default: no cap after Step-4 hard filtering.",
    )
    parser.add_argument(
        "--max_exp_structures",
        type=int,
        default=None,
        help="Optional cap on experiment-priority structures in Step-4. Default: no cap after Step-4 hard filtering.",
    )
    parser.add_argument(
        "--host_elements",
        type=str,
        default="Na,Ni,O",
        help="Comma-separated host elements used to identify dopants in Step-4 (default: Na,Ni,O).",
    )
    parser.add_argument(
        "--max_voltage_mismatch_v",
        type=float,
        default=1.0,
        help="Step-4 hard cutoff for redox-voltage mismatch in DFT pool (V). Default: 1.0.",
    )
    parser.add_argument(
        "--max_voltage_mismatch_v_exp",
        type=float,
        default=1.0,
        help="Step-4 hard cutoff for redox-voltage mismatch in experiment pool (V). Default: 1.0.",
    )
    parser.add_argument(
        "--phase_diagram_pkl",
        type=str,
        default=str(project_root / "phase_diagram" / "2026-03-05-ppd-mp.pkl"),
        help="PatchedPhaseDiagram pickle used by Step-4 synthesis screening.",
    )
    parser.add_argument(
        "--skip_synthesis_postscreen",
        action="store_true",
        help="Skip Synthesis postscreen and send filtered_prerelaxed.json directly to DFT input generation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume pipeline from existing intermediate files (ehulls.json, novelty_results.json).",
    )
    parser.add_argument(
        "--novelty_n_jobs",
        type=int,
        default=None,
        help="Optional override for novelty.py workers. Default: auto-selected by novelty.py.",
    )
    parser.add_argument(
        "--tabular_dataset",
        type=str,
        choices=VALID_TABULAR_DATASETS,
        default="sib",
        help="Reference split used by novelty.py. Default: sib.",
    )
    parser.add_argument(
        "--mp20_tabular_dataset",
        type=str,
        choices=VALID_TABULAR_DATASETS,
        default="diffcsp_mp20",
        help=(
            "MP20 reference split used for additional per-structure novelty "
            "judgement. Default: diffcsp_mp20."
        ),
    )
    parser.add_argument(
        "--skip_mp20_reference",
        action="store_true",
        help="Skip the additional MP20 per-structure novelty/reference judgement.",
    )
    args = parser.parse_args()

    if args.max_voltage_mismatch_v_exp > args.max_voltage_mismatch_v:
        raise ValueError(
            "max_voltage_mismatch_v_exp must be <= max_voltage_mismatch_v."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prerelaxed_json = (
        Path(args.prerelaxed_json)
        if args.prerelaxed_json
        else output_dir / "prerelaxed.json"
    )
    ehulls_json = output_dir / "ehulls.json"
    novelty_json = output_dir / "novelty_results.json"
    mp20_novelty_json = output_dir / f"novelty_results_{args.mp20_tabular_dataset}.json"
    sun_count_json = output_dir / "sun_count.json"
    filtered_json = output_dir / "filtered_prerelaxed.json"
    ehull_candidates_csv = output_dir / "ehull_corrected_candidates.csv"
    corrected_failures_csv = output_dir / "ehull_corrected_failures.csv"
    intermediate_csv = output_dir / "screening_intermediates.csv"
    summary_json = output_dir / "screening_summary.json"
    hit_rates_json = output_dir / "screening_hit_rates.json"
    dft_dir = Path(args.dft_dir) if args.dft_dir else output_dir / "dft_inputs"
    synthesis_postscreen_dir = output_dir / "synthesis_postscreen"
    synthesis_postscreen_dft_json = synthesis_postscreen_dir / "dft_candidates.json"
    synthesis_postscreen_exp_json = (
        synthesis_postscreen_dir / "experiment_candidates.json"
    )
    synthesis_postscreen_scores_csv = (
        synthesis_postscreen_dir / "synthesis_postscreen_scores.csv"
    )
    ehull_postscreen_traceback_csv = output_dir / "ehull_postscreen_traceback.csv"
    if not prerelaxed_json.exists():
        raise FileNotFoundError(
            f"prerelaxed json not found: {prerelaxed_json}. "
            "Please run scripts/prerelax.py manually in your NequIP environment first, "
            "then switch back to SIBFlow environment and rerun this pipeline."
        )

    # Step 1: ehull_correction.py
    print("\n" + "=" * 50)
    print("=== Step 1: Running ehull_correction.py ===")
    print("=" * 50)
    if args.resume and ehulls_json.exists():
        print(f"Skipping Step 1: Found existing {ehulls_json}")
    else:
        cmd2 = [
            sys.executable,
            str(scripts_dir / "ehull_correction.py"),
            str(prerelaxed_json),
            str(ehulls_json),
        ]
        print(f"Executing: {' '.join(cmd2)}")
        subprocess.run(cmd2, check=True)

    # Step 2: novelty.py (without ehull prefilter)
    print("\n" + "=" * 50)
    print("=== Step 2: Running novelty/reference metadata ===")
    print("=" * 50)
    _run_novelty_metadata(
        scripts_dir=scripts_dir,
        prerelaxed_json=prerelaxed_json,
        output_json=novelty_json,
        tabular_dataset=args.tabular_dataset,
        resume=args.resume,
        novelty_n_jobs=args.novelty_n_jobs,
    )
    if not args.skip_mp20_reference:
        _run_novelty_metadata(
            scripts_dir=scripts_dir,
            prerelaxed_json=prerelaxed_json,
            output_json=mp20_novelty_json,
            tabular_dataset=args.mp20_tabular_dataset,
            resume=args.resume,
            novelty_n_jobs=args.novelty_n_jobs,
        )

    # novelty.py legacy artifact; not used by this pipeline.
    if sun_count_json.exists():
        sun_count_json.unlink()
        print(f"Removed unused legacy file: {sun_count_json}")

    # Step 3: Filter and dft_create_inputs.py
    print("\n" + "=" * 50)
    print("=== Step 3: Filtering candidates for Step-4 and DFT ===")
    print("=" * 50)

    print("Reading intermediate JSON files for filtering...")

    # Read metadata for original sample count
    metadata_file = prerelaxed_json.parent / "prerelax_metadata.json"
    if metadata_file.exists():
        with open(metadata_file, "r") as f:
            metadata = json.load(f)
        num_sampled = metadata.get("num_sampled", None)
    else:
        num_sampled = None
        print(
            f"Warning: {metadata_file} not found. prerelax_pass_rate will not be calculated."
        )

    df_prerelaxed = pd.read_json(prerelaxed_json)
    df_ehulls = pd.read_json(ehulls_json)
    df_novelty = pd.read_json(novelty_json)
    df_mp20_novelty = (
        _prefix_reference_columns(pd.read_json(mp20_novelty_json), "mp20")
        if (not args.skip_mp20_reference and mp20_novelty_json.exists())
        else pd.DataFrame()
    )

    # Ensure index alignment across intermediates. novelty/ehull outputs are expected
    # to be indexed by the same sample index as prerelaxed.json.
    if not df_ehulls.index.equals(df_prerelaxed.index):
        missing_in_ehull = int((~df_prerelaxed.index.isin(df_ehulls.index)).sum())
        print(
            f"Warning: ehulls index does not fully align with prerelaxed index "
            f"(missing {missing_in_ehull} rows after join)."
        )
    if len(df_novelty) > 0 and not df_novelty.index.isin(df_prerelaxed.index).all():
        bad = int((~df_novelty.index.isin(df_prerelaxed.index)).sum())
        print(
            f"Warning: novelty index has {bad} rows not found in prerelaxed index; "
            "these rows will be dropped by join."
        )
    if len(df_mp20_novelty) > 0 and not df_mp20_novelty.index.isin(
        df_prerelaxed.index
    ).all():
        bad = int((~df_mp20_novelty.index.isin(df_prerelaxed.index)).sum())
        print(
            f"Warning: MP20 novelty index has {bad} rows not found in prerelaxed index; "
            "these rows will be dropped by join."
        )

    print("Merging dataframes...")
    # Keep all prerelaxed structures for global hit-rate denominators.
    df_merged = (
        df_prerelaxed.join(df_ehulls, how="left")
        .join(df_novelty, how="left")
        .join(df_mp20_novelty, how="left")
    )
    if "formula" not in df_merged.columns:
        df_merged["formula"] = df_merged["structure"].map(_safe_formula)

    num_prerelaxed_success = (
        int(df_prerelaxed["converged"].sum())
        if "converged" in df_prerelaxed.columns
        else len(df_prerelaxed)
    )

    train_match_col = next(
        (c for c in df_novelty.columns if c.startswith("match_ind_train-0")),
        None,
    )

    def _as_bool_series(series: Optional[pd.Series], index: pd.Index) -> pd.Series:
        if series is None:
            return pd.Series(False, index=index)
        return series.astype("boolean").fillna(False).astype(bool)

    if "in_train" in df_merged.columns:
        in_train_mask = _as_bool_series(df_merged["in_train"], df_merged.index)
    elif train_match_col is not None and train_match_col in df_merged.columns:
        in_train_mask = df_merged[train_match_col].notna()
    else:
        in_train_mask = pd.Series(False, index=df_merged.index)

    composition_in_train_mask = (
        _as_bool_series(df_merged["composition_in_train"], df_merged.index)
        if "composition_in_train" in df_merged.columns
        else pd.Series(False, index=df_merged.index)
    )
    composition_in_val_mask = (
        _as_bool_series(df_merged["composition_in_val"], df_merged.index)
        if "composition_in_val" in df_merged.columns
        else pd.Series(False, index=df_merged.index)
    )
    composition_in_test_mask = (
        _as_bool_series(df_merged["composition_in_test"], df_merged.index)
        if "composition_in_test" in df_merged.columns
        else pd.Series(False, index=df_merged.index)
    )
    mp20_known_structure_mask = _reference_structure_known_mask(
        df_merged, "mp20", df_merged.index
    ).fillna(False)
    sib_training_set_mask = in_train_mask | composition_in_train_mask

    status_col = "e_above_hull_per_atom_nequip_corrected_status"
    if status_col in df_merged.columns:
        corrected_status_counts = {
            str(k): int(v)
            for k, v in df_merged[status_col]
            .fillna("missing_status")
            .value_counts()
            .items()
        }
    else:
        corrected_status_counts = {}

    ehull_corr = pd.to_numeric(
        df_merged["e_above_hull_per_atom_nequip_corrected"], errors="coerce"
    )
    ehull_for_formula_selection = ehull_corr.mask(mp20_known_structure_mask)
    (
        formula_best_ehull_mask,
        formula_group_size,
        formula_ehull_rank,
    ) = _select_lowest_ehull_per_formula(df_merged, ehull_for_formula_selection)
    candidate_pool_mask = formula_best_ehull_mask & (~mp20_known_structure_mask)
    num_candidate_pool = int(candidate_pool_mask.sum())
    num_unique_formulas = int(df_merged["formula"].dropna().nunique())
    num_duplicate_formula_rows = int((formula_group_size > 1).sum())
    num_mp20_known_structures = int(mp20_known_structure_mask.sum())
    print(
        f"Total structures attempted: {len(df_merged)} "
        f"(successfully relaxed: {num_prerelaxed_success}, "
        f"unique_formulas: {num_unique_formulas}, "
        f"duplicate_formula_rows: {num_duplicate_formula_rows}, "
        f"mp20_known_structures: {num_mp20_known_structures}, "
        f"candidate_pool_lowest_ehull_per_formula: {num_candidate_pool})"
    )
    num_valid_corrected_ehull = int(ehull_corr.notna().sum())
    num_missing_corrected_ehull = int(ehull_corr.isna().sum())
    num_converged_missing_corrected_ehull = (
        int((df_merged["converged"].fillna(False) & ehull_corr.isna()).sum())
        if "converged" in df_merged.columns
        else num_missing_corrected_ehull
    )
    if num_missing_corrected_ehull > 0:
        print(
            f"Warning: {num_missing_corrected_ehull} structures have NaN corrected ehull "
            f"(including {num_converged_missing_corrected_ehull} converged structures); "
            "these rows will be excluded from corrected-ehull filtering."
        )
        if corrected_status_counts:
            print(f"Corrected-ehull status counts: {corrected_status_counts}")

    # Comparable metrics for screening quality:
    # 1) corrected ehull distribution + threshold-hit counts
    # 2) relaxation-step (n_to_relax) distribution
    ehull_hits = {
        "num_lt_0.2": int((ehull_corr < 0.2).sum()),
        "num_lt_0.1": int((ehull_corr < 0.1).sum()),
        "num_lt_0.05": int((ehull_corr < 0.05).sum()),
        "num_lt_threshold": int((ehull_corr < float(args.ehull_threshold)).sum()),
    }
    if num_valid_corrected_ehull > 0:
        ehull_dist = {
            "mean": float(ehull_corr.mean()),
            "std": float(ehull_corr.std(ddof=0)),
            "min": float(ehull_corr.min()),
            "p10": float(ehull_corr.quantile(0.10)),
            "p25": float(ehull_corr.quantile(0.25)),
            "p50": float(ehull_corr.quantile(0.50)),
            "p75": float(ehull_corr.quantile(0.75)),
            "p90": float(ehull_corr.quantile(0.90)),
            "max": float(ehull_corr.max()),
        }
    else:
        ehull_dist = {
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "max": None,
        }

    n_to_relax_series = (
        pd.to_numeric(df_merged["n_to_relax"], errors="coerce")
        if "n_to_relax" in df_merged.columns
        else pd.Series(dtype=float)
    )
    n_to_relax_valid = int(n_to_relax_series.notna().sum())
    if n_to_relax_valid > 0:
        n_to_relax_stats = {
            "num_valid": n_to_relax_valid,
            "mean": float(n_to_relax_series.mean()),
            "std": float(n_to_relax_series.std(ddof=0)),
            "min": float(n_to_relax_series.min()),
            "p50": float(n_to_relax_series.quantile(0.50)),
            "p90": float(n_to_relax_series.quantile(0.90)),
            "max": float(n_to_relax_series.max()),
        }
    else:
        n_to_relax_stats = {
            "num_valid": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p50": None,
            "p90": None,
            "max": None,
        }

    # Persist stage-wise intermediate metrics for post-hoc hit-rate analysis.
    df_merged["structure_in_training_set"] = in_train_mask
    df_merged["composition_in_training_set"] = composition_in_train_mask
    df_merged["composition_in_validation_set"] = composition_in_val_mask
    df_merged["composition_in_test_set"] = composition_in_test_mask
    # Historical alias used in candidate recommendation tables. It is SIB train
    # membership at either structure or reduced-composition/formula level.
    df_merged["in_training_set"] = sib_training_set_mask
    df_merged["mp20_known_structure"] = mp20_known_structure_mask
    df_merged["known_structure"] = mp20_known_structure_mask
    df_merged["pass_mp20_not_known_structure"] = ~mp20_known_structure_mask
    df_merged["formula_duplicate_count"] = formula_group_size
    df_merged["formula_ehull_rank"] = formula_ehull_rank
    df_merged["pass_formula_lowest_ehull"] = formula_best_ehull_mask
    df_merged["pass_candidate_pool"] = candidate_pool_mask
    df_merged["pass_ehull_corrected"] = (
        df_merged["e_above_hull_per_atom_nequip_corrected"] < args.ehull_threshold
    )
    df_merged["pass_candidate_pool_and_corrected"] = (
        df_merged["pass_candidate_pool"]
        & df_merged["pass_ehull_corrected"]
        & df_merged["pass_mp20_not_known_structure"]
    )

    print(f"Saving screening intermediates to {intermediate_csv}...")
    df_merged.to_csv(intermediate_csv, index=True)

    corrected_failure_mask = df_merged["e_above_hull_per_atom_nequip_corrected"].isna()
    if status_col in df_merged.columns:
        corrected_failure_mask &= (
            df_merged[status_col].fillna("missing_status") != "success"
        )
    df_corrected_failures = df_merged[corrected_failure_mask].copy()
    if len(df_corrected_failures) > 0:

        def _to_formula(struct_obj):
            try:
                if isinstance(struct_obj, dict) and struct_obj:
                    return Structure.from_dict(struct_obj).composition.reduced_formula
            except Exception:
                pass
            return None

        if "formula" not in df_corrected_failures.columns:
            df_corrected_failures["formula"] = df_corrected_failures["structure"].map(
                _to_formula
            )

        failure_key_columns = [
            "formula",
            "e_above_hull_per_atom_nequip_corrected_status",
            "e_above_hull_per_atom_nequip_corrected_failed",
            "e_above_hull_per_atom_nequip_corrected",
            "e_above_hull_per_atom_nequip",
            "e_above_hull_per_atom_nequip_gen",
            "converged",
            "known_structure",
            "mp20_known_structure",
            "structure_in_training_set",
            "composition_in_training_set",
            "in_training_set",
            "num_sites",
            "e_gen",
            "e_relax",
            "e_delta",
            "rms_dist",
        ]
        failure_export_columns = [
            c for c in failure_key_columns if c in df_corrected_failures.columns
        ]
        df_failure_export = (
            df_corrected_failures[failure_export_columns]
            .reset_index()
            .rename(columns={"index": "sample_index"})
        )
        df_failure_export.to_csv(corrected_failures_csv, index=False)
        print(
            f"Exported {len(df_failure_export)} corrected-ehull failures to {corrected_failures_csv}."
        )

    if args.consensus_threshold >= 0:
        consensus_pt = output_dir / "eval_for_consensus.pt"
        consensus_meta_json = output_dir / "consensus_candidates_metadata.json"
        df_consensus = df_merged[
            df_merged["converged"].fillna(False)
            & df_merged["pass_candidate_pool"].fillna(False)
            & df_merged["e_above_hull_per_atom_nequip_corrected"].notna()
            & (
                df_merged["e_above_hull_per_atom_nequip_corrected"]
                < args.consensus_threshold
            )
        ].copy()
        num_consensus = _export_consensus_eval_pt(df_consensus, consensus_pt)
        consensus_meta = {
            "consensus_threshold": float(args.consensus_threshold),
            "candidate_rule": "mp20_unknown_lowest_corrected_ehull_per_formula",
            "num_candidates": int(num_consensus),
            "pt_path": str(consensus_pt),
        }
        with open(consensus_meta_json, "w", encoding="utf-8") as f:
            json.dump(consensus_meta, f, indent=2, ensure_ascii=False)
        if num_consensus > 0:
            print(
                f"Exported {num_consensus} formula-best corrected-ehull candidates "
                f"(< {args.consensus_threshold} eV/atom) to {consensus_pt}."
            )
        else:
            if consensus_pt.exists():
                consensus_pt.unlink()
            print(
                f"No converged structures met consensus threshold {args.consensus_threshold}; "
                f"wrote metadata to {consensus_meta_json}."
            )

    summary = {
        "ehull_threshold": float(args.ehull_threshold),
        "tabular_dataset": args.tabular_dataset,
        "mp20_tabular_dataset": None
        if args.skip_mp20_reference
        else args.mp20_tabular_dataset,
        "novelty_json": str(novelty_json),
        "mp20_novelty_json": None
        if args.skip_mp20_reference
        else str(mp20_novelty_json),
        "num_sampled": int(num_sampled) if num_sampled else None,
        "num_prerelaxed": int(num_prerelaxed_success),
        "num_formula_best_candidates": num_candidate_pool,
        "num_formula_best_and_corrected": int(
            df_merged["pass_candidate_pool_and_corrected"].sum()
        ),
        "candidate_pool_rule": "mp20_unknown_lowest_corrected_ehull_per_formula",
        "num_mp20_known_structures": num_mp20_known_structures,
        "num_unique_formulas": num_unique_formulas,
        "num_duplicate_formula_rows": num_duplicate_formula_rows,
        "num_valid_corrected_ehull": num_valid_corrected_ehull,
        "num_missing_corrected_ehull": num_missing_corrected_ehull,
        "num_converged_missing_corrected_ehull": num_converged_missing_corrected_ehull,
        "corrected_ehull_threshold_hits": ehull_hits,
        "corrected_ehull_distribution": ehull_dist,
        "n_to_relax_stats": n_to_relax_stats,
        "corrected_ehull_status_counts": corrected_status_counts,
        "corrected_failures_csv": str(corrected_failures_csv)
        if num_missing_corrected_ehull > 0
        else None,
        "ehull_postscreen_traceback_csv": str(ehull_postscreen_traceback_csv),
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved stage-wise summary to {summary_json}.")

    num_sampled = summary["num_sampled"]
    num_prerelaxed = summary["num_prerelaxed"]

    hit_rates = {
        "prerelax_pass_rate": (num_prerelaxed / num_sampled) if num_sampled else None,
        "corrected_ehull_lt_0.2_rate": (ehull_hits["num_lt_0.2"] / num_prerelaxed)
        if num_prerelaxed > 0
        else 0.0,
        "corrected_ehull_lt_0.1_rate": (ehull_hits["num_lt_0.1"] / num_prerelaxed)
        if num_prerelaxed > 0
        else 0.0,
        "corrected_ehull_lt_0.05_rate": (ehull_hits["num_lt_0.05"] / num_prerelaxed)
        if num_prerelaxed > 0
        else 0.0,
        "formula_best_and_corrected_rate": (
            int(df_merged["pass_candidate_pool_and_corrected"].sum())
            / num_prerelaxed
        )
        if num_prerelaxed > 0
        else 0.0,
    }
    with open(hit_rates_json, "w", encoding="utf-8") as f:
        json.dump(hit_rates, f, indent=2, ensure_ascii=False)
    print(f"Saved hit rates to {hit_rates_json}: {hit_rates}")

    # Final candidate filtering blocks MP20 StructureMatcher matches, then keeps
    # the lowest corrected-ehull representative for each formula under threshold.
    df_filtered = df_merged[df_merged["pass_candidate_pool_and_corrected"]]
    print(
        f"Filtered down to {len(df_filtered)} structures "
        f"(MP20-unknown, lowest corrected ehull per formula, "
        f"ehull_corrected < {args.ehull_threshold} eV/atom)."
    )

    if len(df_filtered) == 0:
        # Fallback export: keep all structures with valid corrected ehull for manual analysis.
        df_ehull_candidates = df_merged[
            df_merged["e_above_hull_per_atom_nequip_corrected"].notna()
        ].copy()
        if len(df_ehull_candidates) > 0:

            def _to_formula(struct_obj):
                try:
                    if isinstance(struct_obj, dict) and struct_obj:
                        return Structure.from_dict(
                            struct_obj
                        ).composition.reduced_formula
                except Exception:
                    pass
                return None

            if "formula" not in df_ehull_candidates.columns:
                df_ehull_candidates["formula"] = df_ehull_candidates["structure"].map(
                    _to_formula
                )

            df_ehull_candidates = df_ehull_candidates.sort_values(
                by="e_above_hull_per_atom_nequip_corrected", ascending=True
            )

            key_columns = [
                "formula",
                "e_above_hull_per_atom_nequip_corrected",
                "e_above_hull_per_atom_nequip_corrected_status",
                "e_above_hull_per_atom_nequip_corrected_failed",
                "e_above_hull_per_atom_nequip",
                "e_above_hull_per_atom_nequip_gen",
                "converged",
                "known_structure",
                "mp20_known_structure",
                "structure_in_training_set",
                "composition_in_training_set",
                "in_training_set",
                "pass_mp20_not_known_structure",
                "pass_candidate_pool",
                "pass_formula_lowest_ehull",
                "formula_duplicate_count",
                "formula_ehull_rank",
                "pass_ehull_corrected",
                "pass_candidate_pool_and_corrected",
                "num_sites",
                "e_gen",
                "e_relax",
                "e_delta",
                "rms_dist",
            ]
            export_columns = [
                c for c in key_columns if c in df_ehull_candidates.columns
            ]
            df_export = (
                df_ehull_candidates[export_columns]
                .reset_index()
                .rename(columns={"index": "sample_index"})
            )
            df_export.to_csv(ehull_candidates_csv, index=False)
            print(
                f"No formula-best + stable structures. Saved {len(df_export)} "
                f"ehull-corrected structures to {ehull_candidates_csv}."
            )
        else:
            print("No structures with valid ehull_corrected found to export.")
        postscreen_trace_df = _build_postscreen_traceback_seed(
            df_merged, float(args.ehull_threshold)
        )
        postscreen_trace_df = _finalize_postscreen_traceback(
            postscreen_trace_df, None, postscreen_executed=False
        )
        postscreen_trace_df.to_csv(ehull_postscreen_traceback_csv, index=False)
        print(
            f"Saved corrected-ehull -> postscreen traceback to {ehull_postscreen_traceback_csv}."
        )
        print("No structures passed the filter! Exiting.")
        return

    print(f"Saving filtered structures to {filtered_json}...")
    df_filtered.to_json(filtered_json)

    postscreen_trace_df = _build_postscreen_traceback_seed(
        df_merged, float(args.ehull_threshold)
    )
    postscreen_executed = False

    dft_input_json = filtered_json
    if args.skip_synthesis_postscreen:
        print("Synthesis postscreen is skipped by --skip_synthesis_postscreen.")
    else:
        print("\n" + "=" * 50)
        print("=== Step 4: Running synthesis_postscreen.py ===")
        print("=" * 50)
        cmd_step4 = [
            sys.executable,
            str(scripts_dir / "synthesis_postscreen.py"),
            "--input_json",
            str(filtered_json),
            "--output_dir",
            str(synthesis_postscreen_dir),
        ]
        default_phase_diagram_pkl = str(
            project_root / "phase_diagram" / "2026-03-05-ppd-mp.pkl"
        )
        if str(args.phase_diagram_pkl) != default_phase_diagram_pkl:
            cmd_step4.extend(["--phase_diagram_pkl", str(args.phase_diagram_pkl)])
        if str(args.host_elements) != "Na,Ni,O":
            cmd_step4.extend(["--host_elements", str(args.host_elements)])
        if args.max_exp_structures is not None:
            cmd_step4.extend(["--max_exp_structures", str(args.max_exp_structures)])
        if args.max_dft_structures is not None:
            cmd_step4.extend(["--max_dft_structures", str(args.max_dft_structures)])
        if float(args.max_voltage_mismatch_v) != 1.0:
            cmd_step4.extend(
                ["--max_voltage_mismatch_v", str(args.max_voltage_mismatch_v)]
            )
        if float(args.max_voltage_mismatch_v_exp) != 1.0:
            cmd_step4.extend(
                ["--max_voltage_mismatch_v_exp", str(args.max_voltage_mismatch_v_exp)]
            )
        print(f"Executing: {' '.join(cmd_step4)}")
        subprocess.run(cmd_step4, check=True)
        postscreen_executed = True
        if not synthesis_postscreen_dft_json.exists():
            raise FileNotFoundError(
                f"Synthesis postscreen expected DFT candidate file not found: {synthesis_postscreen_dft_json}"
            )
        dft_input_json = synthesis_postscreen_dft_json
        if synthesis_postscreen_exp_json.exists():
            print(
                f"Synthesis postscreen experiment candidates: {synthesis_postscreen_exp_json}"
            )

    postscreen_trace_df = _finalize_postscreen_traceback(
        postscreen_trace_df,
        synthesis_postscreen_scores_csv if postscreen_executed else None,
        postscreen_executed=postscreen_executed,
    )
    postscreen_trace_df.to_csv(ehull_postscreen_traceback_csv, index=False)
    print(
        f"Saved corrected-ehull -> postscreen traceback to {ehull_postscreen_traceback_csv}."
    )

    print(f"Final DFT input JSON source: {dft_input_json}")

    cmd4 = [
        sys.executable,
        str(scripts_dir / "dft_create_inputs.py"),
        str(dft_input_json),
        str(dft_dir),
    ]
    if args.max_dft_structures is not None:
        cmd4.extend(["--max_num_structures", str(args.max_dft_structures)])
    print(f"Executing: {' '.join(cmd4)}")
    subprocess.run(cmd4, check=True)

    print("\n" + "=" * 50)
    print(f"=== Pipeline finished successfully! ===")
    print(f"DFT inputs have been generated in: {dft_dir}")
    print("You can now submit these folders to your HPC for VASP calculations.")
    print("This pipeline ends at DFT input generation.")
    print("=" * 50)


if __name__ == "__main__":
    main()
