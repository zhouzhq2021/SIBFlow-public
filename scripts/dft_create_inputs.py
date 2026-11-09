"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

There are several relevant settings for DFT.
1. The MP20 settings. This is what we use to evaluate CDVAE and DiffCSP which were trained on that data.

2. The OCP settings. These will be used to evaluate models trained on larger datasets than MP20.
"""
from __future__ import annotations

import shutil
import subprocess
import warnings
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from pymatgen.io.vasp.outputs import Vasprun
from pymatgen.io.vasp.sets import MPRelaxSet
from tqdm import tqdm

from utils.pandas_ import filter_prerelaxed, maybe_get_missing_columns
from utils.pymatgen_ import COLUMNS_COMPUTATIONS, get_nary, to_structure

try:
    _ENCODING_WARNING_CATEGORY = EncodingWarning
except NameError:
    _ENCODING_WARNING_CATEGORY = Warning


def _write_relax_input_with_filtered_pymatgen_warnings(
    relax_set: MPRelaxSet,
    path: Path,
) -> None:
    # pymatgen still emits this from its internal zopen(..., mode="wt") call.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"We strongly encourage explicit `encoding`.*",
            category=_ENCODING_WARNING_CATEGORY,
            module=r"pymatgen\.io\.vasp\.inputs",
        )
        relax_set.write_input(
            output_dir=str(path.resolve()),
            make_dir_if_not_present=True,
            potcar_spec=True,  # always write POTCAR.spec first
        )


def _write_cif_with_filtered_pymatgen_warnings(
    cif_writer: CifWriter,
    cif_path: Path,
) -> None:
    # Different pymatgen versions either accept encoding or warn internally.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"We strongly discourage using implicit binary/text `mode`.*",
            category=FutureWarning,
            module=r"pymatgen\.io\.cif",
        )
        try:
            cif_writer.write_file(cif_path, mode="wt", encoding="utf-8")
        except TypeError:
            cif_writer.write_file(cif_path)


def parse_vasp(path: Path | str):
    path = Path(path)
    vrun = Vasprun(filename=path)
    vrun.final_structure
    vrun.final_energy


def write_vasp_directory(
    structure: Structure | dict,
    path: Path | str,
    potcar_spec: bool = False,
) -> None:
    path = Path(path)
    structure = to_structure(structure)
    structure = structure.copy()
    try:
        structure.add_oxidation_state_by_guess()
    except Exception:
        pass
    relax_set = MPRelaxSet(structure=structure)
    try:
        _write_relax_input_with_filtered_pymatgen_warnings(relax_set, path)
    except (TypeError, KeyError, ValueError) as exp:
        print(f"{exp}")

    # Try to generate POTCAR with vaspkit if available and not in spec-only mode
    if not potcar_spec and shutil.which("vaspkit") is not None:
        try:
            subprocess.run(
                ["vaspkit", "-task", "103"],
                cwd=str(path.resolve()),
                capture_output=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            print(
                f"vaspkit POTCAR generation failed for {path.name}: {e.stderr.decode().strip()}"
            )

    # Write reduced chemical formula
    formula = structure.composition.reduced_formula
    (path / "formula.txt").write_text(formula + "\n", encoding="utf-8")

    # Ensure exported CIF has spec-compliant unique _atom_site_label values.
    cif_structure = structure.copy()
    cif_structure.relabel_sites(ignore_uniq=True)

    # Write CIF file (pymatgen versions differ on write_file kwargs support)
    cif_path = path / "structure.cif"
    cif_writer = CifWriter(cif_structure)
    _write_cif_with_filtered_pymatgen_warnings(cif_writer, cif_path)

    return None


def subsample_by_nary(
    df: pd.DataFrame, num_structures: int
) -> tuple[pd.DataFrame, dict[int, float]]:
    assert num_structures <= len(df)
    weight_map = (df.groupby("nary").count()["e_relax"] / len(df)).to_dict()
    df["weights"] = df["nary"].map(weight_map)
    return df.sample(num_structures, weights=df["weights"]), weight_map


def subsample(df: pd.DataFrame, num_structures: int) -> pd.DataFrame:
    return df.sample(num_structures)


def get_equal_weights(df: pd.DataFrame) -> dict[int, float]:
    if len(df) == 0:
        return {}
    return {i: 1 / df["nary"].max() for i in range(1, df["nary"].max() + 1)}


def _mp20_known_structure_mask(df: pd.DataFrame) -> pd.Series:
    mp20_known_cols = [
        col for col in ("mp20_in_train", "mp20_in_val", "mp20_in_test") if col in df
    ]
    if mp20_known_cols:
        return df[mp20_known_cols].fillna(False).astype(bool).any(axis=1)
    if "mp20_novel" in df.columns:
        return ~df["mp20_novel"].fillna(False).astype(bool)
    return pd.Series(False, index=df.index)


def _sib_structure_in_train_mask(df: pd.DataFrame) -> pd.Series:
    if "in_train" in df.columns:
        return df["in_train"].fillna(False).astype(bool)
    if "match_ind_train-0" in df.columns:
        return df["match_ind_train-0"].notna()
    return pd.Series(False, index=df.index)


def _sib_training_set_mask(df: pd.DataFrame) -> pd.Series:
    structure_in_train = _sib_structure_in_train_mask(df)
    if "composition_in_training_set" in df.columns:
        composition_in_train = df["composition_in_training_set"].fillna(False).astype(
            bool
        )
    elif "composition_in_train" in df.columns:
        composition_in_train = df["composition_in_train"].fillna(False).astype(bool)
    else:
        composition_in_train = pd.Series(False, index=df.index)
    return structure_in_train | composition_in_train


def build_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    rec = pd.DataFrame(index=df.index)
    rec.insert(0, "dft_dir", [f"{i:06d}" for i in df.index])
    rec.insert(
        1,
        "formula",
        df["structure"].map(lambda s: to_structure(s).composition.reduced_formula),
    )
    rec["nary"] = df["nary"]

    if "e_above_hull_per_atom_nequip_corrected" in df.columns:
        rec["e_above_hull_corrected"] = df[
            "e_above_hull_per_atom_nequip_corrected"
        ].round(4)
    if "e_above_hull_per_atom_nequip" in df.columns:
        rec["e_above_hull_raw"] = df["e_above_hull_per_atom_nequip"].round(4)

    rec["e_delta_eV"] = (df["e_relax"] - df["e_gen"]).round(3)
    rec["relax_steps"] = df["n_to_relax"]
    for score_col in [
        "synthesis_score",
        "phase_score",
        "process_score",
        "charge_score",
    ]:
        if score_col in df.columns:
            rec[score_col] = df[score_col].round(4)
    if "in_exp_pool" in df.columns:
        rec["in_exp_pool"] = df["in_exp_pool"]

    rec["known_structure"] = _mp20_known_structure_mask(df)
    rec["structure_in_training_set"] = _sib_structure_in_train_mask(df)
    rec["in_training_set"] = _sib_training_set_mask(df)

    rms_cols = [c for c in df.columns if c.startswith("rms_dist_to_train")]
    if rms_cols:
        rec["min_rms_to_train"] = df[rms_cols].min(axis=1).round(4)

    hull_col = (
        "e_above_hull_corrected"
        if "e_above_hull_corrected" in rec.columns
        else "e_above_hull_raw"
    )
    if "synthesis_score" in rec.columns:
        sort_cols: list[str] = []
        ascending: list[bool] = []
        if "in_exp_pool" in rec.columns:
            sort_cols.append("in_exp_pool")
            ascending.append(False)
        sort_cols.append("synthesis_score")
        ascending.append(False)
        if hull_col in rec.columns:
            sort_cols.append(hull_col)
            ascending.append(True)
        else:
            sort_cols.append("relax_steps")
            ascending.append(True)
        return rec.sort_values(sort_cols, ascending=ascending, na_position="last")
    sort_col = hull_col if hull_col in rec.columns else "relax_steps"
    return rec.sort_values(sort_col, na_position="last")


def attach_synthesis_scores(df: pd.DataFrame, json_in: Path) -> pd.DataFrame:
    """Join Step-4 synthesis-postscreen metrics when they are available."""
    score_csv = json_in.parent / "synthesis_postscreen_scores.csv"
    if not score_csv.exists():
        return df

    scores = pd.read_csv(score_csv)
    if "sample_index" not in scores.columns:
        return df

    keep_cols = [
        "sample_index",
        "synthesis_score",
        "phase_score",
        "process_score",
        "charge_score",
        "in_exp_pool",
    ]
    keep_cols = [c for c in keep_cols if c in scores.columns]
    if "sample_index" not in keep_cols:
        return df

    score_slice = scores[keep_cols].set_index("sample_index")
    df = df.join(score_slice, how="left")
    print(f"Joined synthesis scores from {score_csv}")
    return df


def _write_empty_run_artifacts(args: Namespace, df: pd.DataFrame) -> None:
    args.root.mkdir(parents=True, exist_ok=True)
    with open(args.root / "args.yaml", "w") as f:
        to_save = deepcopy(vars(args))
        to_save["json_in"] = str(to_save["json_in"])
        to_save["root"] = str(to_save["root"])
        yaml.dump(to_save, f)
    with open(args.root / "weights.yaml", "w") as f:
        yaml.dump({}, f)
    df.drop(columns=["structure"], errors="ignore").to_csv(args.root / "dataframe.csv")
    pd.DataFrame(columns=["dft_dir", "formula"]).to_csv(
        args.root / "recommendations.csv", index=False
    )


def main(args: Namespace) -> None:
    print(f"{args.root=}")

    # easier to reason with positives...
    filter_converged = not args.do_not_filter_converged

    # load data
    print("reading json")
    df = pd.read_json(args.json_in)
    print(f"{len(df)=} loaded")
    if len(df) == 0:
        print("No candidates found in input JSON. Writing empty DFT artifacts and exiting.")
        _write_empty_run_artifacts(args, df)
        return

    df = maybe_get_missing_columns(df, COLUMNS_COMPUTATIONS)
    print(f"{len(df)=} get missing cols")
    df = filter_prerelaxed(
        df,
        filter_converged=filter_converged,
        maximum_nary=args.maximum_nary,
    )
    print(f"{len(df)=} filtered prerelaxed")
    if "chemsys" not in df.columns:
        raise ValueError(
            "Missing required column 'chemsys' after preprocessing in dft_create_inputs.py."
        )
    # no potential for these
    df = df[~df["chemsys"].map(lambda x: "Ra" in x)]
    df = df[~df["chemsys"].map(lambda x: "At" in x)]
    df = df[~df["chemsys"].map(lambda x: "Po" in x)]
    print(f"{len(df)=} removed structures without labels")
    df = attach_synthesis_scores(df, args.json_in)
    df["nary"] = df["chemsys"].map(get_nary)

    mp20_known_mask = _mp20_known_structure_mask(df)
    if mp20_known_mask.any():
        num_removed = int(mp20_known_mask.sum())
        df = df[~mp20_known_mask].copy()
        print(
            f"{len(df)=} after blocking {num_removed} MP20-known structures "
            "matched by StructureMatcher"
        )
        if len(df) == 0:
            print("No MP20-unknown candidates remain. Writing empty DFT artifacts and exiting.")
            _write_empty_run_artifacts(args, df)
            return

    if args.ehulls is not None:
        df_hull = pd.read_json(args.ehulls)
        df = df.join(df_hull, how="inner")

    print("finished")

    args.root.mkdir(parents=True, exist_ok=True)
    if args.max_num_structures is None:
        num_structures = len(df)
    else:
        num_structures = min(args.max_num_structures, len(df))
    print(f"In the end, producing {num_structures=} dft input files")
    weights = get_equal_weights(df)

    # choose subsampling stragegy
    if args.subsample is None:
        # keep all, use equal default weights metadata
        df = df[:num_structures]
    elif args.subsample == "first":
        df = df[:num_structures]
    elif args.subsample == "random":
        print("subsample randomly with equal weight")
        df = subsample(df, num_structures)
        weights = get_equal_weights(df)
    elif args.subsample == "nary":
        print("subsample weighted by nary")
        df, weights = subsample_by_nary(df, num_structures)
    else:
        raise ValueError()
    print(f"{len(df)=}")

    # save basics
    with open(args.root / "args.yaml", "w") as f:
        to_save = deepcopy(vars(args))
        to_save["json_in"] = str(to_save["json_in"])
        to_save["root"] = str(to_save["root"])
        yaml.dump(to_save, f)
    with open(args.root / "weights.yaml", "w") as f:
        yaml.dump(weights, f)
    df.drop(columns=["structure"], errors="ignore").to_csv(args.root / "dataframe.csv")

    # Write a concise priority-ranked candidate CSV for the sampled DFT subset
    rec = build_recommendations(df)
    hull_col = (
        "e_above_hull_corrected"
        if "e_above_hull_corrected" in rec.columns
        else "e_above_hull_raw"
    )

    rec.to_csv(args.root / "recommendations.csv", index=False)
    print(f"\n{'='*50}")
    print("=== Candidate Recommendations ===")
    print_cols = ["dft_dir", "formula"]
    if "synthesis_score" in rec.columns:
        print_cols.append("synthesis_score")
    print_cols.extend([hull_col, "known_structure", "in_training_set"])
    if "in_exp_pool" in rec.columns:
        print_cols.append("in_exp_pool")
    print(rec[print_cols].to_string())
    print(f"{'='*50}\n")

    Parallel(n_jobs=args.n_jobs)(
        delayed(write_vasp_directory)(
            structure,
            args.root / f"{i:06d}",
            potcar_spec=getattr(args, "potcar_spec", False),
        )
        for i, structure in tqdm(df["structure"].items())
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("json_in", type=Path, help="prerelaxed dataframe")
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--subsample",
        type=str,
        choices=["first", "random", "nary"],
        default="random",
    )
    parser.add_argument(
        "--max_num_structures",
        type=int,
        default=None,
        help="Optional cap for number of DFT structures. Default: no cap (keep all).",
    )
    parser.add_argument(
        "--maximum_nary",
        type=int,
        default=None,
        help="Any queries to structures with higher nary are avoided.",
    )
    parser.add_argument(
        "--ehulls",
        type=Path,
        default=None,
        help="if given, join ehull annotations without additional threshold filtering",
    )  # an alternative is to triage with nequip instead of cutoff
    parser.add_argument("--do_not_filter_converged", action="store_true")
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument(
        "--potcar_spec",
        action="store_true",
        help="Write POTCAR.spec instead of actual POTCAR (use when VASP PSP not configured).",
    )
    args = parser.parse_args()

    main(args)
