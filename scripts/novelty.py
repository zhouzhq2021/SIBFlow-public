"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""

from __future__ import annotations

import io
import json
import os
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure
from toolz import compose

from utils.joblib_ import joblib_map
from utils.pandas_ import filter_prerelaxed, get_intersection, maybe_get_missing_columns
from utils.pymatgen_ import COLUMNS_COMPUTATIONS, get_chemsys, to_structure
from utils.tabular import VALID_STAGES, VALID_TABULAR_DATASETS, get_tabular_dataset

trap = io.StringIO()


def _composition_ratio_key(composition) -> tuple[tuple[str, float], ...] | None:
    try:
        if isinstance(composition, dict):
            comp = Composition.from_dict(composition)
        elif isinstance(composition, str):
            comp = Composition(composition)
        elif isinstance(composition, Structure):
            comp = composition.composition
        else:
            comp = composition
        reduced = comp.reduced_composition
        return tuple(
            sorted((str(el), round(float(amount), 8)) for el, amount in reduced.items())
        )
    except Exception:
        return None


def save_metrics(path: Path, metrics: dict[str, int]) -> None:
    path = Path(path)
    existing = {}
    if path.exists():
        with open(path, "r") as f:
            existing = json.load(f)

    for key, value in metrics.items():
        existing[key] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)


def get_matches(
    structure: Structure, alternatives: pd.Series, matcher: StructureMatcher
) -> tuple[list[int], list[float]]:
    if not isinstance(structure, Structure):
        with redirect_stdout(trap):
            structure = to_structure(structure)
    matches, rms_dists = [], []
    for ind, alt in alternatives.items():
        alt_structure = alt
        if not isinstance(alt_structure, Structure):
            with redirect_stdout(trap):
                alt_structure = to_structure(alt_structure)
        rms_dist = matcher.get_rms_dist(structure, alt_structure)
        if rms_dist is not None:
            rms_dist, *_ = rms_dist
            rms_dists.append(rms_dist)
            matches.append(ind)
    return matches, rms_dists


def _resolve_n_jobs(n_jobs: int | None) -> int:
    if n_jobs is not None:
        return n_jobs
    cpu = os.cpu_count() or 1
    # Conservative auto-parallelism avoids oversubscription for multi-checkpoint runs.
    return max(1, min(32, cpu // 2))


def main(args: Namespace) -> None:
    n_jobs = _resolve_n_jobs(args.n_jobs)
    print(f"novelty n_jobs={n_jobs}")

    df = pd.read_json(args.json_in)
    df = maybe_get_missing_columns(df, COLUMNS_COMPUTATIONS)

    if args.ehulls is not None:
        df_hull = pd.read_json(args.ehulls)
        df = df.join(df_hull, how="inner")
        # filter out high energy structures
        df = df[df[args.e_above_hull_column] <= args.e_above_hull_maximum]

    df = filter_prerelaxed(
        df,
        args.num_structures,
        filter_converged=True,
        maximum_nary=args.maximum_nary,
        minimum_nary=args.minimum_nary - 1,
    )

    path_json_sun_count = args.json_out.parent / args.json_sun_count
    save_metrics(path_json_sun_count, {"num_stable": len(df)})

    if len(df) == 0:
        print("No structures passed the filters. Writing empty output.")
        save_metrics(
            path_json_sun_count, {"num_stable": 0, "num_novel_unique_materials": 0}
        )
        pd.DataFrame().to_json(args.json_out)
        return

    matcher = StructureMatcher()

    structures = df["structure"].map(to_structure)
    gen_chemsys = df["composition"].map(compose(tuple, sorted, get_chemsys))
    gen_composition_keys = df["composition"].map(_composition_ratio_key)
    chemsys_to_indices = gen_chemsys.groupby(gen_chemsys).groups

    if args.skip_uniqueness:
        print(
            "Skipping uniqueness matching: marking all structures as unique for downstream testing."
        )
        uniq_out = pd.DataFrame(index=df.index)
        uniq_out["uniq_match_ind-0"] = pd.Series(
            pd.array([pd.NA] * len(df), dtype="Int64"), index=df.index
        )
        uniq_out["uniq_rms_dist_to-0"] = float("nan")
    else:
        # uniqueness: only compare within the same chemical system group.
        matches_rms_dists_s = joblib_map(
            lambda ind: get_matches(
                structures.loc[ind],
                structures.loc[chemsys_to_indices[gen_chemsys.loc[ind]]],
                matcher,
            ),
            df.index.tolist(),
            n_jobs=n_jobs,
            inner_max_num_threads=1,
            desc="Matching for uniqueness",
            total=len(df),
        )

        # place those lists into a dataframe
        records = []
        for j, (matches, rms_dists) in enumerate(matches_rms_dists_s):
            assert len(matches) == len(rms_dists)
            ind_self = df.index[j]

            if len(matches) == 0:
                record = {
                    "uniq_match_ind-0": pd.NA,
                    "uniq_rms_dist_to-0": float("nan"),
                }
            elif len(matches) == 1:
                if ind_self == matches[0]:
                    record = {
                        "uniq_match_ind-0": pd.NA,
                        "uniq_rms_dist_to-0": float("nan"),
                    }
                else:
                    print(
                        f"did not match self! Matched {ind_self} to {matches[0]} with RMSD {rms_dists[0]}"
                    )
                    record = {
                        "uniq_match_ind-0": matches[0],
                        "uniq_rms_dist_to-0": rms_dists[0],
                    }
            else:
                record = {}
                for i, (match, rms_dist) in enumerate(zip(matches, rms_dists)):
                    if ind_self == match:
                        record[f"uniq_match_ind-{i}"] = pd.NA
                        record[f"uniq_rms_dist_to-{i}"] = float("nan")
                    else:
                        record[f"uniq_match_ind-{i}"] = (
                            pd.NA if np.isnan(match) else match
                        )
                        record[f"uniq_rms_dist_to-{i}"] = rms_dist
            records.append(record)
        if records:
            uniq_out = pd.DataFrame.from_records(records, index=df.index)
        else:
            uniq_out = pd.DataFrame(index=df.index)
        uniq_match_cols = [
            col for col in uniq_out.columns if col.startswith("uniq_match")
        ]
        uniq_out[uniq_match_cols] = uniq_out[uniq_match_cols].astype("Int64")

    # load tabular data to compare to
    tds = get_tabular_dataset(args.tabular_dataset)

    # novelty
    outs = []
    has_ref_masks: dict[str, pd.Series] = {}
    composition_in_stage: dict[str, pd.Series] = {}
    composition_match_counts: dict[str, pd.Series] = {}
    for stage in VALID_STAGES:
        if args.reprocess:
            tds.process(stage)
        tabular: pd.DataFrame = getattr(tds, stage + "_df")
        tab_composition_keys = tabular["composition"].map(_composition_ratio_key)
        tab_composition_counts = tab_composition_keys.value_counts(dropna=True)
        composition_in_stage[stage] = gen_composition_keys.map(
            lambda key: key is not None and key in tab_composition_counts.index
        )
        composition_match_counts[stage] = (
            gen_composition_keys.map(tab_composition_counts).fillna(0).astype(int)
        )
        # compositions must match to compare the resulting structure
        tab_chemsys = tabular["composition"].map(compose(tuple, sorted, get_chemsys))
        intersection = get_intersection(gen_chemsys, tab_chemsys)
        has_ref_mask = gen_chemsys.isin(intersection)
        has_ref_masks[stage] = has_ref_mask
        gen_to_compare = structures[has_ref_mask]
        tab_to_compare = tab_chemsys.isin(intersection)
        tab_structures = tabular["cif"].map(to_structure)
        tab_to_compare_structures = tab_structures[tab_to_compare]

        # now do pairwise comparisons between these filtered groups
        matches_rms_dists_s = joblib_map(
            lambda structure: get_matches(
                structure, tab_to_compare_structures, matcher
            ),
            gen_to_compare.array,
            n_jobs=n_jobs,
            inner_max_num_threads=1,
            desc="Matching for novelty",
            total=len(gen_to_compare),
        )

        # place those lists into a dataframe
        records = []
        for matches, rms_dists in matches_rms_dists_s:
            assert len(matches) == len(rms_dists)
            if len(matches) == 0:
                record = {
                    f"match_ind_{stage}-0": pd.NA,
                    f"rms_dist_to_{stage}-0": float("nan"),
                }
            else:
                record = {}
                for i, (match, rms_dist) in enumerate(zip(matches, rms_dists)):
                    record[f"match_ind_{stage}-{i}"] = match
                    record[f"rms_dist_to_{stage}-{i}"] = rms_dist
            records.append(record)
        out = (
            pd.DataFrame.from_records(records, index=gen_to_compare.index)
            if records
            else pd.DataFrame(index=gen_to_compare.index)
        )

        # Ensure columns exist even if empty
        if len(out.columns) == 0:
            out[f"match_ind_{stage}-0"] = pd.NA
            out[f"rms_dist_to_{stage}-0"] = float("nan")

        outs.append(out)
    out = pd.concat(outs, axis=1)
    out = pd.concat([uniq_out, out], axis=1)
    out = out.reindex(df.index)

    # Fill NaN for structures that were skipped due to no intersection
    # This ensures all rows have the expected columns
    for stage in VALID_STAGES:
        col = f"match_ind_{stage}-0"
        if col in out.columns:
            # For rows where this column is NaN (because they weren't in gen_to_compare), it's already NA/NaN
            # But we need to make sure the column exists for all rows in df
            pass
        else:
            # Should not happen with the fix above, but as a safeguard
            out[col] = pd.NA

    print(f"{len(df)=}")
    print(f"{len(out)=}")
    not_in_train = out[out["match_ind_train-0"].isna()]
    print(f"{len(not_in_train)=}")

    # Derive explicit boolean columns to avoid ambiguity from match-index NaNs.
    # The uniqueness matcher reports all generated structures that match each
    # row, so a duplicate pair appears in both directions. Keep the earliest
    # row in each duplicate group and only mark later rows as non-unique.
    uniq_match_cols = [col for col in out.columns if col.startswith("uniq_match")]
    if uniq_match_cols:
        index_position = {idx: pos for pos, idx in enumerate(out.index)}
        has_generated_dupe = pd.Series(False, index=out.index)
        for idx, row in out[uniq_match_cols].iterrows():
            pos = index_position[idx]
            matched_positions = []
            for match_idx in row.dropna().tolist():
                if match_idx in index_position:
                    matched_positions.append(index_position[match_idx])
            if matched_positions and min(matched_positions) < pos:
                has_generated_dupe.loc[idx] = True
    else:
        has_generated_dupe = pd.Series(False, index=out.index)

    for stage in VALID_STAGES:
        out[f"has_ref_{stage}"] = (
            has_ref_masks[stage].reindex(out.index).fillna(False).astype(bool)
        )
        out[f"in_{stage}"] = out[f"match_ind_{stage}-0"].notna()
        out[f"composition_in_{stage}"] = (
            composition_in_stage[stage].reindex(out.index).fillna(False).astype(bool)
        )
        out[f"composition_match_count_{stage}"] = (
            composition_match_counts[stage].reindex(out.index).fillna(0).astype(int)
        )

    out["in_train"] = out["in_train"].astype(bool)
    out["composition_in_train"] = out["composition_in_train"].astype(bool)
    out["unique"] = (~has_generated_dupe).astype(bool)
    out["novel"] = (~out["in_train"]).astype(bool)
    out["novel_unique"] = (out["novel"] & out["unique"]).astype(bool)
    out["composition_novel"] = (~out["composition_in_train"]).astype(bool)
    out["composition_novel_unique"] = (
        out["composition_novel"] & out["unique"]
    ).astype(bool)

    print(f"novel_unique_count={int(out['novel_unique'].sum())}")
    print(
        f"composition_in_train_count={int(out['composition_in_train'].sum())}"
    )
    save_metrics(
        path_json_sun_count,
        {
            "num_novel_unique_materials": int(out["novel_unique"].sum()),
            "num_composition_in_train": int(out["composition_in_train"].sum()),
            "num_composition_novel_unique_materials": int(
                out["composition_novel_unique"].sum()
            ),
        },
    )
    out.to_json(args.json_out)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("json_in", type=Path, help="prerelaxed dataframe")
    parser.add_argument("json_out", type=Path, help="new dataframe")
    parser.add_argument(
        "--tabular_dataset",
        type=str,
        choices=VALID_TABULAR_DATASETS,
        default="sib",
    )
    parser.add_argument("-n", "--num_structures", type=int, default=None)
    parser.add_argument("--slurm_partition", type=str, default="ocp")
    parser.add_argument(
        "--maximum_nary",
        type=int,
        default=None,  # we know there aren't structures in the dataset with more than this
        help="Any queries to structures with higher nary are avoided.",
    )
    parser.add_argument(
        "--minimum_nary",
        type=int,
        default=2,
        help="Any queries to structures with lower nary are avoided.",
    )
    parser.add_argument("--ehulls", type=str, default=None)
    parser.add_argument(
        "--e_above_hull_column", type=str, default="e_above_hull_per_atom_dft_corrected"
    )
    parser.add_argument("--e_above_hull_maximum", type=float, default=0.0)
    parser.add_argument("--reprocess", action="store_true")
    parser.add_argument("--json_sun_count", type=str, default="sun_count.json")
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=None,
        help="Parallel workers for StructureMatcher jobs. Default: conservative auto value.",
    )
    parser.add_argument(
        "--skip_uniqueness",
        action="store_true",
        help="Temporarily skip uniqueness matching and mark all structures as unique.",
    )
    args = parser.parse_args()

    main(args)
