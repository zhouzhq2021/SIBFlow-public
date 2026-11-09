"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""

from __future__ import annotations

import json
import os
import time
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import submitit
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from utils.nequip_ import prerelax_with_nequip
from utils.pymatgen_ import get_get_structure, safe_torch_load


@dataclass
class RelaxationData:
    source_index: list[int] = field(default_factory=list)
    index: list[int] = field(default_factory=list)
    e_gen: list[float] = field(default_factory=list)
    e_relax: list[float] = field(default_factory=list)
    n_to_relax: list[int] = field(default_factory=list)
    rms_dist: list[float] = field(default_factory=list)
    matched: list[bool] = field(default_factory=list)
    converged: list[bool] = field(default_factory=list)
    exception: list[bool] = field(default_factory=list)
    num_sites: list[int] = field(default_factory=list)
    structure: list[dict] = field(default_factory=list)


def wait_for_jobs_to_finish(jobs: list, sleep_time_s: int = 5) -> None:
    # wait for the job to be finished
    num_finished = 0
    print(f"number of jobs: {len(jobs):02d}")
    while num_finished < len(jobs):
        time.sleep(sleep_time_s)
        num_finished = sum(job.done() for job in jobs)
        print(f"number finished: {num_finished:02d}", flush=True, end="\r")
    print("")
    print("jobs done!")
    return None


def gpu_worker(
    rank: int,
    gpu_ids: list[int],
    tasks: list[int],
    gen_file: Path,
    steps: int,
    fmax: float,
    model_path: Path,
    queue,
):
    import pandas as pd
    import torch
    from nequip.ase import NequIPCalculator
    from tqdm import tqdm

    from utils.nequip_ import prerelax_with_nequip
    from utils.pymatgen_ import get_get_structure, safe_torch_load

    num_gpus = len(gpu_ids)
    if num_gpus > 0:
        gpu_id = gpu_ids[rank % num_gpus]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    try:
        calc = NequIPCalculator.from_compiled_model(
            compile_path=str(model_path),
            device=device,
            chemical_species_to_atom_type_map=True,
        )
    except Exception as e:
        print(f"Failed to load NequIP model on Worker {rank}: {e}")
        queue.put([])
        return

    # Load gen data
    gen = safe_torch_load(gen_file, map_location="cpu")
    for k, v in gen.items():
        if isinstance(v, torch.Tensor):
            gen[k] = v.squeeze(0)

    get_structure = get_get_structure(gen, clip_atom_types=False)

    local_results = []
    for i in tqdm(
        tasks, desc=f"Worker {rank}", position=rank, leave=True, dynamic_ncols=True
    ):
        try:
            structure = get_structure(gen, i)
            pair = prerelax_with_nequip(
                structure=structure,
                calc=calc,
                steps=steps,
                fmax=fmax,
            )
            local_results.append(
                {
                    "source_index": i,
                    "index": i,
                    "e_gen": pair.energies[0],
                    "e_relax": pair.energies[1],
                    "n_to_relax": pair.n_steps_to_relax,
                    "rms_dist": pair.rms_dist,
                    "matched": pair.match,
                    "converged": pair.converged,
                    "exception": False,
                    "num_sites": structure.num_sites,
                    "structure": pair.structures[1].as_dict(),
                }
            )
        except Exception as exp:
            print(f"Error processing index {i} on Worker {rank}: {exp}")
            local_results.append(
                {
                    "source_index": i,
                    "index": i,
                    "e_gen": None,
                    "e_relax": None,
                    "n_to_relax": pd.NA,
                    "rms_dist": None,
                    "matched": False,
                    "converged": False,
                    "exception": True,
                    "num_sites": pd.NA,
                    "structure": {},
                }
            )

    queue.put(local_results)


def resolve_gpu_ids(gpu_ids_arg: str | None) -> list[int]:
    if not torch.cuda.is_available():
        return []
    if gpu_ids_arg:
        try:
            parsed = [int(x.strip()) for x in gpu_ids_arg.split(",") if x.strip()]
        except ValueError:
            raise ValueError(f"Invalid --gpu_ids value: {gpu_ids_arg}")
        if not parsed:
            raise ValueError(f"Empty --gpu_ids value: {gpu_ids_arg}")
        print(f"Using CLI-specified GPU IDs: {parsed}")
        return parsed
    total_gpus = torch.cuda.device_count()
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        try:
            parsed = [int(x.strip()) for x in env.split(",") if x.strip()]
            print(f"Using user-specified CUDA_VISIBLE_DEVICES={env}")
            return parsed
        except ValueError:
            print(
                f"Non-integer CUDA_VISIBLE_DEVICES={env}, fallback to all visible GPUs"
            )
            return list(range(total_gpus))
    default_visible = list(range(total_gpus))
    print(f"Using default visible GPUs: {default_visible}")
    return default_visible


def prerelax_multiple(
    gen_file: Path,
    steps: int,
    fmax: float,
    model_path: Path,
    gpu_ids_arg: str | None,
    index: np.ndarray,
    json_file: Path,
) -> pd.DataFrame:
    """generated structures, max relaxation steps, list of indexes -> json file"""
    import math

    import torch.multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    gpu_ids = resolve_gpu_ids(gpu_ids_arg)
    num_gpus = len(gpu_ids)
    if num_gpus > 0:
        workers_per_gpu = 8
        total_workers = num_gpus * workers_per_gpu
    else:
        total_workers = 8

    tasks = index.tolist()
    if not tasks:
        return pd.DataFrame()

    chunk_size = math.ceil(len(tasks) / total_workers)
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    while len(chunks) < total_workers:
        chunks.append([])

    queue = mp.Queue()
    processes = []

    for rank in range(total_workers):
        p = mp.Process(
            target=gpu_worker,
            args=(
                rank,
                gpu_ids,
                chunks[rank],
                gen_file,
                steps,
                fmax,
                model_path,
                queue,
            ),
        )
        p.start()
        processes.append(p)

    all_results = []
    for _ in range(total_workers):
        all_results.extend(queue.get())

    for p in processes:
        p.join()

    # Reconstruct rd
    rd = RelaxationData()
    # Sort results by index to maintain order
    all_results.sort(key=lambda x: x["index"])

    for res in all_results:
        rd.source_index.append(res["source_index"])
        rd.index.append(res["index"])
        rd.e_gen.append(res["e_gen"])
        rd.e_relax.append(res["e_relax"])
        rd.n_to_relax.append(res["n_to_relax"])
        rd.rms_dist.append(res["rms_dist"])
        rd.matched.append(res["matched"])
        rd.converged.append(res["converged"])
        rd.exception.append(res["exception"])
        rd.num_sites.append(res["num_sites"])
        rd.structure.append(res["structure"])

    # dataclasses.fields(rd) produces blank :(
    # dataclasses.asdict(rd) also produces blank
    pre_pandas = dict(
        (field.name, getattr(rd, field.name))
        for field in getattr(rd, "__dataclass_fields__").values()
    )

    device = "cpu"
    gen = safe_torch_load(gen_file, map_location=device)
    if "batch_indices" in gen.keys():
        pre_pandas["index"] = gen["batch_indices"][rd.index].tolist()
    else:
        print("no batch_indices given so assuming order is correct")

    df = pd.DataFrame.from_dict(pre_pandas)

    # Check for duplicate indices before setting
    if df["index"].duplicated().any():
        print(
            f"Warning: Found {df['index'].duplicated().sum()} duplicate indices, resetting to range index"
        )
        df = df.reset_index(drop=True)
    else:
        df = df.set_index("index")

    df.loc[:, "e_delta"] = np.abs(df.loc[:, "e_relax"] - df.loc[:, "e_gen"])

    # Use orient='records' to avoid index uniqueness requirement
    df.to_json(json_file, orient="records", indent=2)
    return df


def write_prerelax_summary_csv(df: pd.DataFrame, gen_file: Path, csv_out: Path) -> None:
    """Export concise pre/post relaxation statistics for quick diagnostics."""
    gen = safe_torch_load(gen_file, map_location="cpu")
    for k, v in gen.items():
        if isinstance(v, torch.Tensor):
            gen[k] = v.squeeze(0)
    get_structure = get_get_structure(gen, clip_atom_types=False)

    if "source_index" not in df.columns:
        raise ValueError("Expected column 'source_index' in prerelax dataframe.")

    sample_index_series = (
        pd.Series(df.index, index=df.index)
        if df.index.name == "index"
        else pd.Series(df["index"].values, index=df.index)
        if "index" in df.columns
        else pd.Series(np.arange(len(df)), index=df.index)
    )

    rows = []
    for row_idx, row in df.iterrows():
        try:
            source_index = int(row["source_index"])
            s_gen = get_structure(gen, source_index)
            s_relax = (
                Structure.from_dict(row["structure"])
                if isinstance(row["structure"], dict) and row["structure"]
                else None
            )
            volume_gen = float(s_gen.volume)
            volume_relax = (
                float(s_relax.volume) if s_relax is not None else float("nan")
            )
            volume_delta = (
                volume_relax - volume_gen if pd.notna(volume_relax) else float("nan")
            )
            volume_delta_pct = (
                (volume_delta / volume_gen) * 100.0
                if pd.notna(volume_delta) and volume_gen != 0
                else float("nan")
            )
            num_sites = int(s_gen.num_sites)
            e_gen = float(row["e_gen"]) if pd.notna(row["e_gen"]) else float("nan")
            e_relax = (
                float(row["e_relax"]) if pd.notna(row["e_relax"]) else float("nan")
            )
            e_delta = (
                e_relax - e_gen
                if pd.notna(e_gen) and pd.notna(e_relax)
                else float("nan")
            )
            rows.append(
                {
                    "sample_index": int(sample_index_series.loc[row_idx]),
                    "source_index": source_index,
                    "formula_gen": s_gen.composition.reduced_formula,
                    "formula_relax": s_relax.composition.reduced_formula
                    if s_relax is not None
                    else None,
                    "num_sites": num_sites,
                    "converged": bool(row["converged"]),
                    "exception": bool(row["exception"]),
                    "n_to_relax": row["n_to_relax"],
                    "rms_dist": row["rms_dist"],
                    "e_gen_eV": e_gen,
                    "e_relax_eV": e_relax,
                    "e_delta_eV": e_delta,
                    "e_delta_eV_abs": abs(e_delta)
                    if pd.notna(e_delta)
                    else float("nan"),
                    "e_gen_eV_per_atom": e_gen / num_sites
                    if pd.notna(e_gen) and num_sites > 0
                    else float("nan"),
                    "e_relax_eV_per_atom": e_relax / num_sites
                    if pd.notna(e_relax) and num_sites > 0
                    else float("nan"),
                    "volume_gen_A3": volume_gen,
                    "volume_relax_A3": volume_relax,
                    "volume_delta_A3": volume_delta,
                    "volume_delta_pct": volume_delta_pct,
                }
            )
        except Exception:
            rows.append(
                {
                    "sample_index": int(sample_index_series.loc[row_idx]),
                    "source_index": int(row["source_index"]),
                    "formula_gen": None,
                    "formula_relax": None,
                    "num_sites": row.get("num_sites", pd.NA),
                    "converged": bool(row.get("converged", False)),
                    "exception": bool(row.get("exception", True)),
                    "n_to_relax": row.get("n_to_relax", pd.NA),
                    "rms_dist": row.get("rms_dist", float("nan")),
                    "e_gen_eV": row.get("e_gen", float("nan")),
                    "e_relax_eV": row.get("e_relax", float("nan")),
                    "e_delta_eV": float("nan"),
                    "e_delta_eV_abs": float("nan"),
                    "e_gen_eV_per_atom": float("nan"),
                    "e_relax_eV_per_atom": float("nan"),
                    "volume_gen_A3": float("nan"),
                    "volume_relax_A3": float("nan"),
                    "volume_delta_A3": float("nan"),
                    "volume_delta_pct": float("nan"),
                }
            )

    summary_df = pd.DataFrame(rows).sort_values("sample_index")
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(csv_out, index=False)


def main(args: Namespace) -> None:
    project_root = Path(__file__).resolve().parents[1]
    default_output_dir = project_root / "results"

    if args.path_to_json is None:
        args.path_to_json = default_output_dir / "prerelaxed.json"
    if args.log_dir is None:
        args.log_dir = default_output_dir / "logs"

    args.path_to_json = Path(args.path_to_json)
    args.log_dir = Path(args.log_dir)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    # get file
    gen_file = Path(args.path_to_structures)
    print(f"reading file: {str(gen_file.resolve())}")

    # determine how many structures there are
    num_structures = safe_torch_load(gen_file)["num_atoms"].squeeze().numel()
    if args.num_structures is not None:
        assert args.num_structures <= num_structures
        num_structures = args.num_structures
    print(f"{num_structures=}")

    # split structures into parts
    index = np.arange(num_structures)
    indexes = np.array_split(index, args.num_jobs)
    indexes = [i for i in indexes if i.size > 0]  # filter out blanks

    # compute the energies
    files = [
        Path(args.log_dir) / f"{index.min():07d}-{index.max():07d}.json"
        for index in indexes
    ]

    # set cluster
    cluster = "local" if args.slurm_partition is None else "slurm"
    if args.debug:
        cluster = "debug"

    executor = submitit.AutoExecutor(
        folder=args.log_dir,
        cluster=cluster,
    )
    executor.update_parameters(
        slurm_array_parallelism=args.num_jobs,
        nodes=1,
        slurm_ntasks_per_node=1,
        cpus_per_task=72,
        slurm_gres=f"gpu:4090D:{args.gpus_per_node}",
        timeout_min=args.timeout_min,
        slurm_partition=args.slurm_partition,
    )
    doit = partial(
        prerelax_multiple, gen_file, args.steps, args.fmax, args.model, args.gpu_ids
    )
    jobs = executor.map_array(doit, indexes, files)

    wait_for_jobs_to_finish(jobs)

    # write to file
    df = pd.concat([job.result() for job in jobs])

    # Save metadata with original sample count and successful relaxation count
    num_prerelaxed_success = (
        int(df["converged"].sum()) if "converged" in df.columns else len(df)
    )
    metadata = {"num_sampled": num_structures, "num_prerelaxed": num_prerelaxed_success}
    metadata_file = Path(args.path_to_json).parent / "prerelax_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    df.to_json(Path(args.path_to_json))
    summary_csv = Path(args.path_to_json).parent / "prerelax_summary.csv"
    write_prerelax_summary_csv(df, gen_file=gen_file, csv_out=summary_csv)
    print(f"wrote file to: ")
    print(f"{args.path_to_json}")
    print(f"wrote summary csv to: ")
    print(f"{summary_csv}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "path_to_structures",
        type=Path,
        help="Path to a sampled structure file, typically eval_for_relax.pt.",
    )
    parser.add_argument(
        "path_to_json",
        type=Path,
        nargs="?",
        default=None,
        help="output json path (default: <repo>/results/prerelaxed.json)",
    )
    parser.add_argument(
        "log_dir",
        type=Path,
        nargs="?",
        default=None,
        help="log directory (default: <repo>/results/logs)",
    )
    parser.add_argument(
        "--num_jobs",
        type=int,
        default=1,
        help="number of jobs to divide structures between, only works when --slurm_partition is set",
    )
    parser.add_argument("-n", "--num_structures", type=int, default=None)
    parser.add_argument(
        "--steps", type=int, default=1500, help="maximum number of steps in relaxation"
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.03,
        help="Force convergence threshold (eV/Å). Default 0.03. "
        "Increase (e.g. 0.1~0.2) for highly distorted initial structures "
        "to prioritize robustness over strict convergence.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "src"
        / "mir-group__NequIP-OAM-XL__0.1.nequip.pt2",
        help="path to NequIP model (.pt2)",
    )
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default=None,
        help="Comma-separated GPU IDs for a local --debug run, for example 0,1.",
    )
    parser.add_argument("--timeout_min", type=int, default=2880)  # 48 hours
    parser.add_argument("--slurm_partition", type=str, default="hpc")
    parser.add_argument(
        "--gpus_per_node",
        type=int,
        default=4,
        help="number of GPUs per node for slurm jobs",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="run the prerelaxations sequentially in the same process as this script.",
    )
    args = parser.parse_args()

    main(args)
