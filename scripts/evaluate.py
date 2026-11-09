"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""

from __future__ import annotations

import json
import os
import shutil
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, Sequence

import click
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import wandb
from ase.data import chemical_symbols
from diffcsp.script_utils import GenDataset
from pymatgen.core import Lattice, Structure
from pytorch_lightning.callbacks import BasePredictionWriter
from pytorch_lightning.loggers.wandb import WandbLogger
from torch_geometric.data import Batch, Data, DataLoader

from SIBFlow.model.eval_utils import (
    CSPDataset,
    get_loaders,
    load_cfg,
    load_date_from_wandb,
    load_group_from_wandb,
    load_id_from_wandb,
    load_model,
    load_project_from_wandb,
    register_omega_conf_resolvers,
)
from SIBFlow.old_eval.generation_metrics import compute_generation_metrics
from SIBFlow.old_eval.lattice_metrics import compute_lattice_metrics
from SIBFlow.old_eval.reconstruction_metrics import compute_reconstruction_metrics

TASKS_TYPE = Literal[
    "reconstruct", "recon_trajectory", "generate", "gen_trajectory", "pred"
]
TASKS = deepcopy(TASKS_TYPE.__args__)
STAGE_TYPE = Literal["train", "val", "test"]
STAGES = deepcopy(STAGE_TYPE.__args__)
register_omega_conf_resolvers()

# Sampling-stage geometry gates. Bounds follow the range observed on
# dataset/sib train/val/test (O-O minimum and volume per atom).
DEFAULT_MIN_O_O_DISTANCE = 2.0
DEFAULT_MIN_VOLUME_PER_ATOM = 10.0
DEFAULT_MAX_VOLUME_PER_ATOM = 13.6


class TorchPredictionWriter(BasePredictionWriter):
    def __init__(
        self,
        output_dir: Path | str,
        write_interval: Literal["batch", "epoch", "batch_and_epoch"] = "epoch",
    ):
        super().__init__(write_interval)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

    def write_on_epoch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        predictions: Sequence[Any],
        batch_indices: Sequence[Any] | None,
    ) -> None:
        torch.save(
            predictions, self.output_dir / f"predictions_{trainer.global_rank:02d}.pt"
        )

        torch.save(
            batch_indices,
            self.output_dir / f"batch_indices_{trainer.global_rank:02d}.pt",
        )


@click.group()
def cli():
    pass


@cli.command()
@click.argument("checkpoint", type=Path)
@click.option("--stage", type=click.Choice(STAGES, case_sensitive=False), default="val")
@click.option("--batch_size", type=int, default=16384)
@click.option("--num_evals", type=int, default=1)
@click.option("--limit_predict_batches", type=str, default="1.")
@click.option("--num_steps", type=int, default=None)
@click.option(
    "--div_mode",
    type=click.Choice(["exact", "rademacher"], case_sensitive=False),
    default=None,
)
@click.option(
    "--single_gpu/--multi_gpu",
    is_flag=True,
    show_default=True,
    default=False,
    help="use one gpu, not ddp",
)
def nll(
    checkpoint: Path,
    stage: STAGE_TYPE,
    batch_size: int,
    num_evals: int,
    limit_predict_batches: str,
    num_steps: int,
    div_mode: bool,
    single_gpu: bool,
) -> None:
    raise NotImplementedError(
        "there are currently base distributions which make this unappealing."
    )


def parse_gpu_ids(gpu_ids: str | None) -> list[int] | None:
    if gpu_ids is None:
        return None
    parsed = [int(x.strip()) for x in gpu_ids.split(",") if x.strip()]
    if not parsed:
        raise ValueError(f"Empty --gpu_ids value: {gpu_ids}")
    return parsed


def _distributed_rank() -> int:
    for name in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    return 0


def _is_rank_zero() -> bool:
    return _distributed_rank() == 0


def _expected_prediction_shards(
    single_gpu: bool,
    parsed_gpu_ids: list[int] | None,
) -> int:
    if single_gpu:
        return 1
    if parsed_gpu_ids is not None:
        return len(parsed_gpu_ids)
    return max(1, torch.cuda.device_count())


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _read_json_when_ready(
    path: Path,
    timeout_s: float = 3600.0,
    poll_s: float = 1.0,
) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                last_error = exc
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for {path}") from last_error


def _resolve_legacy_option(
    new_value: Any,
    legacy_value: Any,
    option_name: str,
    default_value: Any = None,
) -> Any:
    if legacy_value is None:
        return new_value
    if (
        new_value is not None
        and new_value != default_value
        and new_value != legacy_value
    ):
        raise click.BadParameter(
            f"Use either --{option_name} or the corresponding legacy option, not both."
        )
    return legacy_value


def _wait_for_prediction_shards(
    directory: Path,
    expected_shards: int,
    timeout_s: float = 600.0,
    poll_s: float = 1.0,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        preds = list(directory.glob("predictions_??.pt"))
        batches = list(directory.glob("batch_indices_??.pt"))
        if len(preds) >= expected_shards and len(batches) >= expected_shards:
            return
        time.sleep(poll_s)
    raise TimeoutError(
        f"Timed out waiting for {expected_shards} prediction shards in {directory}; "
        f"found predictions={len(list(directory.glob('predictions_??.pt')))}, "
        f"batch_indices={len(list(directory.glob('batch_indices_??.pt')))}"
    )


def _prediction_payload_from_eval(retained: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in retained.items()
        if k not in {"eval_setting", "batch_indices"} and isinstance(v, torch.Tensor)
    }


def _run_generate_once(
    checkpoint: Path,
    cfg: Any,
    model: Any,
    target_dir: Path,
    directory: str,
    num_samples: int,
    batch_size: int,
    single_gpu: bool,
    parsed_gpu_ids: list[int] | None,
) -> None:
    sample_set = GenDataset(dataset=cfg.data.dataset_name, total_num=num_samples)
    num_workers = min(16, os.cpu_count() or 1)
    loader = DataLoader(sample_set, batch_size=batch_size, num_workers=num_workers)

    output_dir = target_dir / directory
    pred_writer = TorchPredictionWriter(
        output_dir=output_dir,
        write_interval="epoch",
    )
    (output_dir / "num_steps.txt").write_text(str(cfg.integrate.num_steps))

    if single_gpu:
        devices = 1 if parsed_gpu_ids is None else [parsed_gpu_ids[0]]
        trainer = pl.Trainer(
            logger=False,
            accelerator="gpu",
            devices=devices,
            callbacks=[pred_writer],
        )
    else:
        devices = "auto" if parsed_gpu_ids is None else parsed_gpu_ids
        trainer = pl.Trainer(
            logger=False,
            accelerator="gpu",
            strategy="ddp",
            devices=devices,
            callbacks=[pred_writer],
        )
    trainer.predict(
        model,
        dataloaders=loader,
        return_predictions=False,
        ckpt_path=checkpoint,
    )


def get_target_dir(checkpoint: Path, subdir: str) -> Path:
    from SIBFlow.model.eval_utils import load_cfg

    try:
        cfg = load_cfg(checkpoint)
        dataset_name = cfg.data.dataset_name
    except Exception:
        dataset_name = "default"

    project_root = Path(__file__).resolve().parents[1]

    # Extract unique training ID from checkpoint path
    ckpt_parts = str(checkpoint).split("/")
    train_id = None
    for i, part in enumerate(ckpt_parts):
        if (
            part.startswith("null_")
            or part.startswith("simplex_")
            or part.startswith("abits_")
        ):
            train_id = part
            break

    if not train_id:
        # Released checkpoints (downloaded from the model repository) are not
        # stored under a training-run directory; fall back to the parent
        # directory name, e.g. `with_physics`.
        train_id = Path(checkpoint).parent.name or "released"

    base_dir = project_root / "results" / f"{dataset_name}_{train_id}"

    if subdir:
        target_dir = base_dir / subdir
    else:
        target_dir = base_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir.resolve()


@cli.command()
@click.argument("checkpoint", type=Path)
@click.option("--stage", type=click.Choice(STAGES, case_sensitive=False), default="val")
@click.option("--batch_size", type=int, default=16384)
@click.option("--num_evals", type=int, default=1)
@click.option("--limit_predict_batches", type=str, default="1.")
@click.option("--num_steps", type=int, default=None)
@click.option(
    "--single_gpu/--multi_gpu",
    is_flag=True,
    show_default=True,
    default=False,
    help="use one gpu, not ddp",
)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option(
    "--inference_anneal_slope",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_offset",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_types/--no-inference_anneal_types",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--inference_anneal_coords/--no-inference_anneal_coords",
    is_flag=True,
    show_default=True,
    default=True,
)
@click.option(
    "--inference_anneal_lattice/--no-inference_anneal_lattice",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--compute_traj_velo_norms",
    is_flag=True,
    show_default=True,
    default=False,
)
def reconstruct(
    checkpoint: Path,
    stage: STAGE_TYPE,
    batch_size: int | None,
    num_evals: int,
    limit_predict_batches: str,
    num_steps: int | None,
    single_gpu: bool,
    subdir: str,
    inference_anneal_slope: float | None,
    inference_anneal_offset: float | None,
    inference_anneal_types: bool,
    inference_anneal_coords: bool,
    inference_anneal_lattice: bool,
    compute_traj_velo_norms: bool | None,
) -> None:
    cfg, model = load_model(checkpoint)

    if "null" not in cfg.model.manifold_getter.atom_type_manifold:
        raise ValueError(
            f"you cannot do reconstruction with an unconditional atom_type_manifold {cfg.model.manifold_getter.atom_type_manifold=}"
        )

    stage = stage.lower()
    if batch_size is None:  # this must be explicitly set since the default is int
        batch_size = getattr(cfg.data.datamodule.batch_size, stage)
        print(f"Using {batch_size=} from default cfg")
    else:
        setattr(cfg.data.datamodule.batch_size, stage, batch_size)
        print(f"Using custom {batch_size=}")

    if num_steps is not None:
        cfg.integrate.num_steps = num_steps
    if inference_anneal_slope is not None:
        cfg.integrate.inference_anneal_slope = inference_anneal_slope
    if inference_anneal_offset is not None:
        assert (0 <= inference_anneal_offset) and (inference_anneal_offset < 1)
        cfg.integrate.inference_anneal_offset = inference_anneal_offset
    if compute_traj_velo_norms:
        cfg.integrate.compute_traj_velo_norms = compute_traj_velo_norms

    cfg.integrate.inference_anneal_types = inference_anneal_types
    cfg.integrate.inference_anneal_coords = inference_anneal_coords
    cfg.integrate.inference_anneal_lattice = inference_anneal_lattice

    loaders = get_loaders(cfg)
    loader = loaders[STAGES.index(stage)]

    target_dir = get_target_dir(checkpoint, subdir)

    assert num_evals > 0
    directories = [f"reconstruct_{i:02d}" for i in range(num_evals)]

    for directory in directories:
        pred_writer = TorchPredictionWriter(
            output_dir=target_dir / directory,
            write_interval="epoch",
        )
        (target_dir / directory / "num_steps.txt").write_text(
            str(cfg.integrate.num_steps)
        )

        if single_gpu:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                devices=1,
                callbacks=[pred_writer],
                limit_predict_batches=float(limit_predict_batches),
            )
        else:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                strategy="ddp",
                devices="auto",
                callbacks=[pred_writer],
                limit_predict_batches=float(limit_predict_batches),
            )
        trainer.predict(
            model,
            dataloaders=loader,
            return_predictions=False,
            ckpt_path=checkpoint,
        )


@cli.command(name="recon_trajectory")
@click.argument("checkpoint", type=Path)
@click.option("--stage", type=click.Choice(STAGES, case_sensitive=False), default="val")
@click.option("--batch_size", type=int, default=16384)
@click.option("--num_evals", type=int, default=1)
@click.option("--limit_predict_batches", type=str, default="1.")
@click.option("--num_steps", type=int, default=None)
@click.option(
    "--single_gpu/--multi_gpu",
    is_flag=True,
    show_default=True,
    default=False,
    help="use one gpu, not ddp",
)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option(
    "--inference_anneal_slope",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_offset",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_types/--no-inference_anneal_types",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--inference_anneal_coords/--no-inference_anneal_coords",
    is_flag=True,
    show_default=True,
    default=True,
)
@click.option(
    "--inference_anneal_lattice/--no-inference_anneal_lattice",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--compute_traj_velo_norms",
    is_flag=True,
    show_default=True,
    default=False,
)
def recon_trajectory(
    checkpoint: Path,
    stage: STAGE_TYPE,
    batch_size: int | None,
    num_evals: int,
    limit_predict_batches: str,
    num_steps: int | None,
    single_gpu: bool,
    subdir: str,
    inference_anneal_slope: float | None,
    inference_anneal_offset: float | None,
    inference_anneal_types: bool,
    inference_anneal_coords: bool,
    inference_anneal_lattice: bool,
    compute_traj_velo_norms: bool | None,
) -> None:
    cfg, model = load_model(checkpoint)

    if "null" not in cfg.model.manifold_getter.atom_type_manifold:
        raise ValueError(
            f"you cannot do reconstruction with an unconditional atom_type_manifold {cfg.model.manifold_getter.atom_type_manifold=}"
        )

    stage = stage.lower()
    if batch_size is None:  # this must be explicitly set since the default is int
        batch_size = getattr(cfg.data.datamodule.batch_size, stage)
        print(f"Using {batch_size=} from default cfg")
    else:
        setattr(cfg.data.datamodule.batch_size, stage, batch_size)
        print(f"Using custom {batch_size=}")

    if num_steps is not None:
        cfg.integrate.num_steps = num_steps
    if inference_anneal_slope is not None:
        cfg.integrate.inference_anneal_slope = inference_anneal_slope
    if inference_anneal_offset is not None:
        assert (0 <= inference_anneal_offset) and (inference_anneal_offset < 1)
        cfg.integrate.inference_anneal_offset = inference_anneal_offset
    if compute_traj_velo_norms:
        cfg.integrate.compute_traj_velo_norms = compute_traj_velo_norms

    cfg.integrate.inference_anneal_types = inference_anneal_types
    cfg.integrate.inference_anneal_coords = inference_anneal_coords
    cfg.integrate.inference_anneal_lattice = inference_anneal_lattice

    cfg.integrate.entire_traj = True

    loaders = get_loaders(cfg)
    loader = loaders[STAGES.index(stage)]

    target_dir = get_target_dir(checkpoint, subdir)

    assert num_evals > 0
    directories = [f"recon_trajectory_{i:02d}" for i in range(num_evals)]

    for directory in directories:
        pred_writer = TorchPredictionWriter(
            output_dir=target_dir / directory,
            write_interval="epoch",
        )
        (target_dir / directory / "num_steps.txt").write_text(
            str(cfg.integrate.num_steps)
        )

        if single_gpu:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                devices=1,
                callbacks=[pred_writer],
                limit_predict_batches=float(limit_predict_batches),
            )
        else:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                strategy="ddp",
                devices="auto",
                callbacks=[pred_writer],
                limit_predict_batches=float(limit_predict_batches),
            )
        trainer.predict(
            model,
            dataloaders=loader,
            return_predictions=False,
            ckpt_path=checkpoint,
        )


@cli.command()
@click.argument("checkpoint", type=Path)
@click.option("--num_samples", type=int, default=10_000)
@click.option("--batch_size", type=int, default=16384)
@click.option("--num_steps", type=int, default=None)
@click.option(
    "--single_gpu/--multi_gpu",
    is_flag=True,
    show_default=True,
    default=False,
    help="use one gpu, not ddp",
)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option(
    "--gpu_ids", type=str, default=None, help="comma-separated GPU IDs, e.g. 0,1,2,3"
)
@click.option("--gen_id", type=int, default=0, help=r"folder name is generate_{gen_id}")
@click.option(
    "--inference_anneal_slope",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_offset",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_types/--no-inference_anneal_types",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--inference_anneal_coords/--no-inference_anneal_coords",
    is_flag=True,
    show_default=True,
    default=True,
)
@click.option(
    "--inference_anneal_lattice/--no-inference_anneal_lattice",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--compute_traj_velo_norms",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--sampling_constraints_until_target/--no-sampling_constraints_until_target",
    is_flag=True,
    show_default=True,
    default=False,
    help=(
        "keep sampling free-generation batches until structures passing "
        "sampling-stage physical constraints reach num_samples"
    ),
)
@click.option(
    "--sampling_constraints_batch_samples",
    type=int,
    default=1000,
    show_default=True,
    help="raw samples generated per constrained-sampling round",
)
@click.option(
    "--sampling_constraints_max_rounds",
    type=int,
    default=None,
    show_default=True,
    help="optional safety cap for constrained-sampling rounds; default is unlimited",
)
@click.option(
    "--sampling_constraints_eval_pt",
    type=str,
    default="eval_for_relax.pt",
    show_default=True,
    help="final eval pt saved after enough physically constrained structures are retained",
)
@click.option(
    "--sampling_constraints_summary",
    type=str,
    default="sampling_constraints_summary.json",
    show_default=True,
    help="JSON summary written under the result directory",
)
@click.option(
    "--sampling_constraints_resume/--no-sampling_constraints_resume",
    is_flag=True,
    show_default=True,
    default=False,
    help="allow using existing constrained-sampling shards in the result directory",
)
@click.option(
    "--sampling_uniqueness_filter/--no-sampling_uniqueness_filter",
    is_flag=True,
    show_default=True,
    default=True,
    help=(
        "during constrained sampling, stop after num_samples unique reduced "
        "formulas but retain duplicate candidates for those formulas"
    ),
)
@click.option(
    "--hard_guidance_until_target/--no-hard_guidance_until_target",
    "legacy_hard_guidance_until_target",
    is_flag=True,
    default=None,
    hidden=True,
)
@click.option(
    "--hard_guidance_batch_samples",
    "legacy_hard_guidance_batch_samples",
    type=int,
    default=None,
    hidden=True,
)
@click.option(
    "--hard_guidance_max_rounds",
    "legacy_hard_guidance_max_rounds",
    type=int,
    default=None,
    hidden=True,
)
@click.option(
    "--hard_guidance_eval_pt",
    "legacy_hard_guidance_eval_pt",
    type=str,
    default=None,
    hidden=True,
)
@click.option(
    "--hard_guidance_summary",
    "legacy_hard_guidance_summary",
    type=str,
    default=None,
    hidden=True,
)
@click.option(
    "--hard_guidance_resume/--no-hard_guidance_resume",
    "legacy_hard_guidance_resume",
    is_flag=True,
    default=None,
    hidden=True,
)
@click.option(
    "--constrain_atom_types",
    type=click.Choice(["False", "adaptive"], case_sensitive=False),
    default="False",
    show_default=True,
    help="optional composition projection before sampling-stage physical filtering",
)
@click.option("--constraint_total_atoms", type=int, default=48, show_default=True)
@click.option("--constraint_na_count", type=int, default=12, show_default=True)
@click.option("--constraint_o_count", type=int, default=24, show_default=True)
@click.option(
    "--constraint_tm_topk",
    type=click.IntRange(2, 4),
    default=4,
    show_default=True,
)
@click.option(
    "--constraint_tm_adaptive_threshold",
    type=float,
    default=0.70,
    show_default=True,
)
@click.option(
    "--constraint_strict_total/--no-constraint_strict_total",
    is_flag=True,
    show_default=True,
    default=True,
)
@click.option(
    "--min_o_o_distance",
    type=float,
    default=DEFAULT_MIN_O_O_DISTANCE,
    show_default=True,
    help="minimum allowed O-O distance in Angstrom for sampling-stage physical constraints",
)
@click.option(
    "--min_volume_per_atom",
    type=float,
    default=DEFAULT_MIN_VOLUME_PER_ATOM,
    show_default=True,
    help="minimum allowed volume per atom in Angstrom^3 for sampling-stage physical constraints",
)
@click.option(
    "--max_volume_per_atom",
    type=float,
    default=DEFAULT_MAX_VOLUME_PER_ATOM,
    show_default=True,
    help="maximum allowed volume per atom in Angstrom^3 for sampling-stage physical constraints",
)
def generate(
    checkpoint: Path,
    num_samples: int,
    batch_size: int | None,
    num_steps: int | None,
    single_gpu: bool,
    subdir: str,
    gpu_ids: str | None,
    gen_id: int,
    inference_anneal_slope: float | None,
    inference_anneal_offset: float | None,
    inference_anneal_types: bool,
    inference_anneal_coords: bool,
    inference_anneal_lattice: bool,
    compute_traj_velo_norms: bool | None,
    sampling_constraints_until_target: bool,
    sampling_constraints_batch_samples: int | None,
    sampling_constraints_max_rounds: int | None,
    sampling_constraints_eval_pt: str,
    sampling_constraints_summary: str,
    sampling_constraints_resume: bool,
    sampling_uniqueness_filter: bool,
    legacy_hard_guidance_until_target: bool | None,
    legacy_hard_guidance_batch_samples: int | None,
    legacy_hard_guidance_max_rounds: int | None,
    legacy_hard_guidance_eval_pt: str | None,
    legacy_hard_guidance_summary: str | None,
    legacy_hard_guidance_resume: bool | None,
    constrain_atom_types: str,
    constraint_total_atoms: int,
    constraint_na_count: int,
    constraint_o_count: int,
    constraint_tm_topk: int,
    constraint_tm_adaptive_threshold: float,
    constraint_strict_total: bool,
    min_o_o_distance: float,
    min_volume_per_atom: float,
    max_volume_per_atom: float,
) -> None:
    sampling_constraints_until_target = _resolve_legacy_option(
        sampling_constraints_until_target,
        legacy_hard_guidance_until_target,
        "sampling_constraints_until_target",
        default_value=False,
    )
    sampling_constraints_batch_samples = _resolve_legacy_option(
        sampling_constraints_batch_samples,
        legacy_hard_guidance_batch_samples,
        "sampling_constraints_batch_samples",
    )
    sampling_constraints_max_rounds = _resolve_legacy_option(
        sampling_constraints_max_rounds,
        legacy_hard_guidance_max_rounds,
        "sampling_constraints_max_rounds",
    )
    sampling_constraints_eval_pt = _resolve_legacy_option(
        sampling_constraints_eval_pt,
        legacy_hard_guidance_eval_pt,
        "sampling_constraints_eval_pt",
        default_value="eval_for_relax.pt",
    )
    sampling_constraints_summary = _resolve_legacy_option(
        sampling_constraints_summary,
        legacy_hard_guidance_summary,
        "sampling_constraints_summary",
        default_value="sampling_constraints_summary.json",
    )
    sampling_constraints_resume = _resolve_legacy_option(
        sampling_constraints_resume,
        legacy_hard_guidance_resume,
        "sampling_constraints_resume",
        default_value=False,
    )

    cfg, model = load_model(checkpoint)

    if "null" in cfg.model.manifold_getter.atom_type_manifold:
        raise ValueError(
            f"you cannot do generation with a conditional atom_type_manifold {cfg.model.manifold_getter.atom_type_manifold=}"
        )

    if num_steps is not None:
        cfg.integrate.num_steps = num_steps
    if inference_anneal_slope is not None:
        cfg.integrate.inference_anneal_slope = inference_anneal_slope
    if inference_anneal_offset is not None:
        assert (0 <= inference_anneal_offset) and (inference_anneal_offset < 1)
        cfg.integrate.inference_anneal_offset = inference_anneal_offset
    if compute_traj_velo_norms:
        cfg.integrate.compute_traj_velo_norms = compute_traj_velo_norms
    cfg.integrate.inference_anneal_types = inference_anneal_types
    cfg.integrate.inference_anneal_coords = inference_anneal_coords
    cfg.integrate.inference_anneal_lattice = inference_anneal_lattice

    parsed_gpu_ids = parse_gpu_ids(gpu_ids)
    target_dir = get_target_dir(checkpoint, subdir)

    if not sampling_constraints_until_target:
        _run_generate_once(
            checkpoint=checkpoint,
            cfg=cfg,
            model=model,
            target_dir=target_dir,
            directory=f"generate_{gen_id:02d}",
            num_samples=num_samples,
            batch_size=batch_size,
            single_gpu=single_gpu,
            parsed_gpu_ids=parsed_gpu_ids,
        )
        return

    if num_samples <= 0:
        raise ValueError(
            "--num_samples must be positive in sampling-constraints mode"
        )
    if (
        sampling_constraints_max_rounds is not None
        and sampling_constraints_max_rounds <= 0
    ):
        raise ValueError("--sampling_constraints_max_rounds must be positive")
    round_num_samples = sampling_constraints_batch_samples or num_samples
    if round_num_samples <= 0:
        raise ValueError("--sampling_constraints_batch_samples must be positive")

    rank_zero = _is_rank_zero()
    expected_shards = _expected_prediction_shards(
        single_gpu=single_gpu,
        parsed_gpu_ids=parsed_gpu_ids,
    )
    control_dir = target_dir / ".sampling_constraints_control"
    final_gen_dir = target_dir / f"generate_{gen_id:02d}"
    if (
        final_gen_dir.exists()
        and list(final_gen_dir.glob("predictions_??.pt"))
        and not sampling_constraints_resume
    ):
        raise FileExistsError(
            f"Target directory {final_gen_dir} already contains predictions. "
            "Pass --sampling_constraints_resume if resuming, or choose a new "
            "--gen_id/--subdir."
        )
    if rank_zero:
        control_dir.mkdir(parents=True, exist_ok=True)

    # In Lightning DDP, every rank re-enters this CLI.  Keep every rank in the
    # same predict loop, but let rank 0 own all filesystem control/filtering.
    generated_dirs: list[Path] = []
    round_idx = 0
    while (
        sampling_constraints_max_rounds is None
        or round_idx < sampling_constraints_max_rounds
    ):
        current_gen_id = gen_id + round_idx
        directory = f".tmp_sampling_constraints_shard_{current_gen_id:02d}"
        output_dir = target_dir / directory
        plan_path = control_dir / f"round_{round_idx + 1:03d}_plan.json"
        state_path = control_dir / f"round_{round_idx + 1:03d}_state.json"
        if output_dir.exists() and not sampling_constraints_resume:
            raise FileExistsError(
                f"{output_dir} already exists. Choose a new --gen_id/--subdir or "
                "pass --sampling_constraints_resume to include existing shards."
            )
        if rank_zero:
            reused_existing = bool(
                sampling_constraints_resume
                and output_dir.exists()
                and list(output_dir.glob("predictions_??.pt"))
            )
            _write_json_atomic(
                plan_path,
                {
                    "round": round_idx + 1,
                    "generate_dir": directory,
                    "run_predict": not reused_existing,
                    "reused_existing": reused_existing,
                },
            )
        plan = _read_json_when_ready(plan_path)

        if plan["reused_existing"]:
            if rank_zero:
                print(f"Sampling constraints resume: reusing {output_dir}")
        elif plan["run_predict"]:
            _run_generate_once(
                checkpoint=checkpoint,
                cfg=cfg,
                model=model,
                target_dir=target_dir,
                directory=directory,
                num_samples=round_num_samples,
                batch_size=batch_size,
                single_gpu=single_gpu,
                parsed_gpu_ids=parsed_gpu_ids,
            )
        generated_dirs.append(output_dir)

        if rank_zero:
            _wait_for_prediction_shards(output_dir, expected_shards=expected_shards)
            consolidated = _consolidate(
                target_dir, "generate", directories=generated_dirs
            )
            raw_total = (
                _count_structures(_unwrap_consolidated(consolidated, merge_evals=True))
                if consolidated is not None
                else 0
            )
            retained = _prepare_eval_consolidated(
                consolidated=consolidated,
                target_dir=target_dir,
                constrain_atom_types=constrain_atom_types,
                constraint_total_atoms=constraint_total_atoms,
                constraint_na_count=constraint_na_count,
                constraint_o_count=constraint_o_count,
                constraint_tm_topk=constraint_tm_topk,
                constraint_tm_adaptive_threshold=constraint_tm_adaptive_threshold,
                constraint_strict_total=constraint_strict_total,
                sampling_geometry_filter=True,
                min_o_o_distance=min_o_o_distance,
                min_volume_per_atom=min_volume_per_atom,
                max_volume_per_atom=max_volume_per_atom,
                geometry_filter_report=(
                    f"sampling_constraints_geometry_round_{round_idx + 1:03d}.json"
                ),
                merge_evals=True,
            )
            formula_target_summary = None
            if sampling_uniqueness_filter:
                (
                    retained_for_eval,
                    formula_target_summary,
                ) = _select_sampling_formula_target_pool(
                    retained,
                    target_unique_formulas=num_samples,
                    report_path=(
                        target_dir
                        / f"sampling_formula_target_round_{round_idx + 1:03d}.json"
                    ),
                )
                target_unique_count = int(
                    formula_target_summary["num_selected_unique_formulas"]
                )
                kept = target_unique_count
                total_eval_candidates = _count_structures(retained_for_eval)
            else:
                retained_for_eval = retained
                kept = _count_structures(retained)
                total_eval_candidates = kept
            round_record = {
                "round": round_idx + 1,
                "generate_dir": directory,
                "reused_existing": bool(plan["reused_existing"]),
                "requested_raw_samples_this_round": round_num_samples,
                "raw_structures_total": raw_total,
                "retained_total": _count_structures(retained),
                "target_unique_formulas_total": kept
                if sampling_uniqueness_filter
                else None,
                "eval_candidates_total": total_eval_candidates,
                "sampling_uniqueness_filter": bool(sampling_uniqueness_filter),
            }
            progress_label = (
                "unique_formulas" if sampling_uniqueness_filter else "retained"
            )
            print(
                "Sampling constraints progress: "
                f"round={round_idx + 1}, {progress_label}={kept}/{num_samples}, "
                f"eval_candidates={total_eval_candidates}, raw_structures={raw_total}"
            )
            if kept >= num_samples:
                if sampling_uniqueness_filter:
                    retained = retained_for_eval
                else:
                    retained = _truncate_consolidated_structures(retained, num_samples)
                final_retained = _count_structures(retained)
                final_path = target_dir / sampling_constraints_eval_pt
                torch.save(retained, final_path)

                final_gen_dir.mkdir(parents=True, exist_ok=True)
                prediction_payload = _prediction_payload_from_eval(retained)
                torch.save([[prediction_payload]], final_gen_dir / "predictions_00.pt")
                torch.save(
                    [[torch.arange(final_retained)]],
                    final_gen_dir / "batch_indices_00.pt",
                )
                if generated_dirs:
                    num_steps_file = generated_dirs[0] / "num_steps.txt"
                    if num_steps_file.exists():
                        shutil.copy(num_steps_file, final_gen_dir / "num_steps.txt")

                for d in generated_dirs:
                    if d.exists() and d.is_dir():
                        shutil.rmtree(d)

                previous_rounds = []
                for prev_round in range(round_idx):
                    prev_state = control_dir / f"round_{prev_round + 1:03d}_state.json"
                    if prev_state.exists():
                        previous_rounds.append(
                            json.loads(prev_state.read_text(encoding="utf-8"))[
                                "round_record"
                            ]
                        )
                rounds = previous_rounds + [round_record]
                summary = {
                    "target_unique_formulas": num_samples
                    if sampling_uniqueness_filter
                    else None,
                    "target_retained": num_samples,
                    "final_retained": final_retained,
                    "final_unique_formulas": kept
                    if sampling_uniqueness_filter
                    else None,
                    "round_sample_count": round_num_samples,
                    "rounds": rounds,
                    "composition_constraints": {
                        "constrain_atom_types": constrain_atom_types,
                        "constraint_total_atoms": constraint_total_atoms,
                        "constraint_na_count": constraint_na_count,
                        "constraint_o_count": constraint_o_count,
                        "constraint_tm_topk": constraint_tm_topk,
                        "constraint_tm_adaptive_threshold": (
                            constraint_tm_adaptive_threshold
                        ),
                        "constraint_strict_total": constraint_strict_total,
                    },
                    "sampling_geometry_thresholds": {
                        "min_o_o_distance_A": min_o_o_distance,
                        "min_volume_per_atom_A3": min_volume_per_atom,
                        "max_volume_per_atom_A3": max_volume_per_atom,
                    },
                    "sampling_uniqueness_filter": {
                        "enabled": bool(sampling_uniqueness_filter),
                        "formula": (
                            "pymatgen reduced_formula; first num_samples unique "
                            "formulas selected, duplicate candidates for those "
                            "formulas retained for relaxation"
                        ),
                        "structure": "no sampling-stage StructureMatcher pruning",
                    },
                    "sampling_formula_target": formula_target_summary,
                    "generated_dirs": [final_gen_dir.name],
                    "eval_pt": str(final_path),
                }
                summary_path = target_dir / sampling_constraints_summary
                summary_path.write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"
                )
                _write_json_atomic(
                    state_path,
                    {
                        "stop": True,
                        "round_record": round_record,
                        "eval_pt": str(final_path),
                        "summary": str(summary_path),
                    },
                )
                print("sampling-constraints eval_pt:")
                print(final_path)
                print("sampling-constraints summary:")
                print(summary_path)
                return

            _write_json_atomic(
                state_path,
                {"stop": False, "round_record": round_record},
            )

        state = _read_json_when_ready(state_path)
        if state["stop"]:
            return
        round_idx += 1

    if rank_zero:
        raise RuntimeError(
            "sampling-constraints generation did not reach the requested target "
            f"within {sampling_constraints_max_rounds} rounds"
        )


@cli.command(name="gen_trajectory")
@click.argument("checkpoint", type=Path)
@click.option("--num_samples", type=int, default=256)
@click.option("--batch_size", type=int, default=256)
@click.option("--num_steps", type=int, default=None)
@click.option(
    "--single_gpu/--multi_gpu",
    is_flag=True,
    show_default=True,
    default=False,
    help="use one gpu, not ddp",
)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option("--gen_id", type=int, default=0, help=r"folder name is generate_{gen_id}")
@click.option(
    "--inference_anneal_slope",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_offset",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_types/--no-inference_anneal_types",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--inference_anneal_coords/--no-inference_anneal_coords",
    is_flag=True,
    show_default=True,
    default=True,
)
@click.option(
    "--inference_anneal_lattice/--no-inference_anneal_lattice",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--compute_traj_velo_norms",
    is_flag=True,
    show_default=True,
    default=False,
)
def gen_trajectory(
    checkpoint: Path,
    num_samples: int,
    batch_size: int | None,
    num_steps: int | None,
    single_gpu: bool,
    subdir: str,
    gen_id: int,
    inference_anneal_slope: float | None,
    inference_anneal_offset: float | None,
    inference_anneal_types: bool,
    inference_anneal_coords: bool,
    inference_anneal_lattice: bool,
    compute_traj_velo_norms: bool | None,
) -> None:
    cfg, model = load_model(checkpoint)

    if "null" in cfg.model.manifold_getter.atom_type_manifold:
        raise ValueError(
            f"you cannot do generation with a conditional atom_type_manifold {cfg.model.manifold_getter.atom_type_manifold=}"
        )

    if num_steps is not None:
        cfg.integrate.num_steps = num_steps
    if inference_anneal_slope is not None:
        cfg.integrate.inference_anneal_slope = inference_anneal_slope
    if inference_anneal_offset is not None:
        assert (0 <= inference_anneal_offset) and (inference_anneal_offset < 1)
        cfg.integrate.inference_anneal_offset = inference_anneal_offset
    if compute_traj_velo_norms:
        cfg.integrate.compute_traj_velo_norms = compute_traj_velo_norms

    cfg.integrate.inference_anneal_types = inference_anneal_types
    cfg.integrate.inference_anneal_coords = inference_anneal_coords
    cfg.integrate.inference_anneal_lattice = inference_anneal_lattice

    cfg.integrate.entire_traj = True

    sample_set = GenDataset(dataset=cfg.data.dataset_name, total_num=num_samples)
    num_workers = min(16, os.cpu_count() or 1)
    loader = DataLoader(sample_set, batch_size=batch_size, num_workers=num_workers)

    target_dir = get_target_dir(checkpoint, subdir)

    directories = [f"gen_trajectory_{gen_id:02d}"]

    for directory in directories:
        pred_writer = TorchPredictionWriter(
            output_dir=target_dir / directory,
            write_interval="epoch",
        )
        (target_dir / directory / "num_steps.txt").write_text(
            str(cfg.integrate.num_steps)
        )

        if single_gpu:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                devices=1,
                callbacks=[pred_writer],
            )
        else:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                strategy="ddp",
                devices="auto",
                callbacks=[pred_writer],
            )
        trainer.predict(
            model,
            dataloaders=loader,
            return_predictions=False,
            ckpt_path=checkpoint,
        )


@cli.command()
@click.argument("checkpoint", type=Path)
@click.argument("atom_types_path", type=Path)
@click.option("--batch_size", type=int, default=16384)
@click.option("--num_steps", type=int, default=None)
@click.option(
    "--single_gpu/--multi_gpu",
    is_flag=True,
    show_default=True,
    default=False,
    help="use one gpu, not ddp",
)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option("--pred_id", type=int, default=0, help=r"folder name is pred_{pred_id}")
@click.option(
    "--inference_anneal_slope",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_offset",
    type=float,
    default=None,
)
@click.option(
    "--inference_anneal_types/--no-inference_anneal_types",
    is_flag=True,
    show_default=True,
    default=False,
)
@click.option(
    "--inference_anneal_coords/--no-inference_anneal_coords",
    is_flag=True,
    show_default=True,
    default=True,
)
@click.option(
    "--inference_anneal_lattice/--no-inference_anneal_lattice",
    is_flag=True,
    show_default=True,
    default=False,
)
def predict(
    checkpoint: Path,
    atom_types_path: Path,
    batch_size: int | None,
    num_steps: int | None,
    single_gpu: bool,
    subdir: str,
    pred_id: int,
    inference_anneal_slope: float | None,
    inference_anneal_offset: float | None,
    inference_anneal_types: bool,
    inference_anneal_coords: bool,
    inference_anneal_lattice: bool,
) -> None:
    cfg, model = load_model(checkpoint)

    if num_steps is not None:
        cfg.integrate.num_steps = num_steps
    if inference_anneal_slope is not None:
        cfg.integrate.inference_anneal_slope = inference_anneal_slope
    if inference_anneal_offset is not None:
        assert (0 <= inference_anneal_offset) and (inference_anneal_offset < 1)
        cfg.integrate.inference_anneal_offset = inference_anneal_offset

    cfg.integrate.inference_anneal_types = inference_anneal_types
    cfg.integrate.inference_anneal_coords = inference_anneal_coords
    cfg.integrate.inference_anneal_lattice = inference_anneal_lattice

    with open(atom_types_path, "r") as f:
        atom_types = f.read()
    atom_types = eval(atom_types)
    dataset = CSPDataset(atom_types)
    num_workers = min(16, os.cpu_count() or 1)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

    target_dir = get_target_dir(checkpoint, subdir)

    directories = [f"pred_{pred_id:02d}"]

    for directory in directories:
        pred_writer = TorchPredictionWriter(
            output_dir=target_dir / directory,
            write_interval="epoch",
        )
        (target_dir / directory / "num_steps.txt").write_text(
            str(cfg.integrate.num_steps)
        )

        if single_gpu:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                devices=1,
                callbacks=[pred_writer],
            )
        else:
            trainer = pl.Trainer(
                logger=False,
                accelerator="gpu",
                strategy="ddp",
                devices="auto",
                callbacks=[pred_writer],
            )
        trainer.predict(
            model,
            dataloaders=loader,
            return_predictions=False,
            ckpt_path=checkpoint,
        )


def _get_consolidated_path(directory: Path, task: str) -> str:
    return directory / f"consolidated_{task}.pt"


def _list_of_dicts_to_dict_of_lists(
    lod: list[dict[str, torch.Tensor | Batch]],
    keys_to_ignore: tuple[str] = (),
) -> dict[str, list[torch.Tensor] | list[Data]]:
    out = {k: [] for k in lod[0].keys()}
    for key, val in out.items():
        for d in lod:
            if key in keys_to_ignore:
                continue
            elif isinstance(d[key], Batch):
                val.append(d[key].to_data_list())
            else:
                val.append(d[key])
    return out


def _consolidate(
    target_dir: Path,
    task: TASKS_TYPE,
    directories: Sequence[Path] | None = None,
) -> dict[str, list[dict[str, torch.Tensor | list[Data] | list[int]]]] | None:
    pattern = f"{task}_??"
    directories = (
        sorted(list(target_dir.glob(pattern)))
        if directories is None
        else [Path(d) for d in directories]
    )

    if not directories:
        print(f"no! directories found with the pattern {pattern}")
        return None
    else:
        print(f"yes directories found with the pattern {pattern}")

    # to a single array
    num_stepss = []
    out_by_eval = []
    for _, directory in enumerate(directories):
        preds = sorted(list(directory.glob("predictions_??.pt")))
        batches = sorted(list(directory.glob("batch_indices_??.pt")))
        if len(preds) == 0:
            print(f"warning: no prediction shards found in {directory}, skipping.")
            continue
        if len(batches) not in (0, len(preds)):
            raise ValueError(
                f"Found {len(preds)} prediction shards but {len(batches)} batch-index shards in {directory}."
            )

        keys = torch.load(preds[0], map_location="cpu")[0][0].keys()
        out = {k: [] for k in keys}
        order = []

        shard_pairs = (
            zip(preds, batches) if len(batches) > 0 else [(p, None) for p in preds]
        )
        next_synth_index = 0
        for pred, batch in shard_pairs:
            pred = torch.load(pred, map_location="cpu")  # 1, 1, dict
            batch = torch.load(batch, map_location="cpu") if batch is not None else None

            if batch is None:
                for pp in pred:
                    for p in pp:
                        for k, v in p.items():
                            if isinstance(v, torch.Tensor):
                                out[k].append(v)
                            elif isinstance(v, Data):
                                out[k].extend(v.to_data_list())
                            else:
                                raise TypeError("don't know what to do with that type.")
                        bs = int(p["num_atoms"].numel()) if "num_atoms" in p else 1
                        order.extend(range(next_synth_index, next_synth_index + bs))
                        next_synth_index += bs
            else:
                for pp, bb in zip(pred, batch):
                    for p, b in zip(pp, bb):
                        for k, v in p.items():
                            if isinstance(v, torch.Tensor):
                                out[k].append(v)
                            elif isinstance(v, Data):
                                out[k].extend(v.to_data_list())
                            else:
                                raise TypeError("don't know what to do with that type.")
                        order.extend(b)

        for k, v in out.items():
            if k == "input_data_batch":
                out[k] = Batch.from_data_list(v)
            elif k in ["atom_types", "frac_coords", "lattices", "lengths", "angles"]:
                if "trajectory" in task:
                    out[k] = torch.concat(v, dim=1)
                else:
                    out[k] = torch.concat(v, dim=0)
            elif k == "x0":
                try:
                    out[k] = torch.concat(v, dim=0)
                except RuntimeError:
                    # Some datasets produce variable-width x0 tensors.
                    out[k] = v
            elif k == "num_atoms":
                out[k] = torch.concat(v, dim=0)
            else:
                raise ValueError(f"don't know what to do with {k=}")
        num_stepss.append(int((target_dir / directory / "num_steps.txt").read_text()))
        out["batch_indices"] = torch.tensor(order)
        out_by_eval.append(out)

    if len(out_by_eval) == 0:
        print(f"no valid consolidated outputs for task={task}")
        return None

    assert all(
        [num_stepss[0] == i for i in num_stepss]
    ), f"not all num_steps agreed, got {num_stepss=}"
    num_steps = num_stepss[0]

    (_get_consolidated_path(target_dir, task).parent / "num_steps.txt").write_text(
        str(num_steps)
    )
    out_by_eval = _list_of_dicts_to_dict_of_lists(out_by_eval)
    torch.save(out_by_eval, _get_consolidated_path(target_dir, task))
    return out_by_eval


def _count_structures(consolidated: dict[str, Any]) -> int:
    if "num_atoms" not in consolidated:
        return 0
    num_atoms = consolidated["num_atoms"]
    if not isinstance(num_atoms, torch.Tensor):
        return 0
    return int(num_atoms.numel())


def _unwrap_consolidated(
    consolidated: dict[str, Any],
    merge_evals: bool = False,
) -> dict[str, Any]:
    if not merge_evals:
        return {
            k: (v[0] if isinstance(v, list) else v) for k, v in consolidated.items()
        }

    out: dict[str, Any] = {}
    for key, value in consolidated.items():
        if not isinstance(value, list):
            out[key] = value
        elif len(value) == 0:
            out[key] = value
        elif all(isinstance(v, torch.Tensor) for v in value):
            out[key] = torch.cat(value, dim=0)
        elif all(isinstance(v, Batch) for v in value):
            data_list = []
            for batch in value:
                data_list.extend(batch.to_data_list())
            out[key] = Batch.from_data_list(data_list)
        elif all(isinstance(v, list) for v in value):
            merged = []
            for items in value:
                merged.extend(items)
            out[key] = merged
        else:
            out[key] = value[0]
    return out


def _truncate_consolidated_structures(
    consolidated: dict[str, Any],
    max_structures: int,
) -> dict[str, Any]:
    n_structures = _count_structures(consolidated)
    if n_structures <= max_structures:
        return consolidated
    keep_mask = torch.zeros(n_structures, dtype=torch.bool)
    keep_mask[:max_structures] = True
    return _filter_consolidated_by_structure_mask(consolidated, keep_mask)


def _structure_from_consolidated_index(
    consolidated: dict[str, Any],
    structure_index: int,
    segment_slice: slice,
    atom_numbers: torch.Tensor,
) -> Structure:
    frac_coords = consolidated["frac_coords"][segment_slice].detach().cpu().tolist()
    species = atom_numbers[segment_slice].detach().cpu().tolist()

    if "lattices" in consolidated and isinstance(consolidated["lattices"], torch.Tensor):
        lattice = Lattice(consolidated["lattices"][structure_index].detach().cpu().tolist())
    elif (
        "lengths" in consolidated
        and "angles" in consolidated
        and isinstance(consolidated["lengths"], torch.Tensor)
        and isinstance(consolidated["angles"], torch.Tensor)
    ):
        lengths = consolidated["lengths"][structure_index].detach().cpu().tolist()
        angles = consolidated["angles"][structure_index].detach().cpu().tolist()
        lattice = Lattice.from_parameters(*(lengths + angles))
    else:
        raise ValueError("missing lattices or lengths/angles")

    return Structure(
        lattice=lattice,
        species=species,
        coords=frac_coords,
        coords_are_cartesian=False,
    )


def _sampling_formula_diagnostics(
    consolidated: dict[str, Any],
) -> list[dict[str, Any]]:
    required = {"atom_types", "frac_coords", "num_atoms"}
    missing = required - set(consolidated)
    if missing:
        raise ValueError(
            f"Cannot inspect sampling formulas; missing keys: {missing}"
        )
    if "lattices" not in consolidated and (
        "lengths" not in consolidated or "angles" not in consolidated
    ):
        raise ValueError(
            "Cannot inspect sampling formulas; missing lattices or lengths/angles."
        )

    atom_types = consolidated["atom_types"]
    num_atoms = consolidated["num_atoms"]
    if not isinstance(atom_types, torch.Tensor) or not isinstance(num_atoms, torch.Tensor):
        raise TypeError("Sampling formula inspection expects tensor atom_types/num_atoms.")

    atom_numbers = _decode_atomic_numbers(atom_types)
    segment_slices = _segment_slices(num_atoms)
    diagnostics: list[dict[str, Any]] = []

    for i, seg_slice in enumerate(segment_slices):
        try:
            structure = _structure_from_consolidated_index(
                consolidated=consolidated,
                structure_index=i,
                segment_slice=seg_slice,
                atom_numbers=atom_numbers,
            )
            formula = structure.composition.reduced_formula
            diagnostics.append(
                {
                    "sample_index": i,
                    "formula": formula,
                    "valid_formula": True,
                    "drop_reason": None,
                }
            )
        except Exception as exc:
            diagnostics.append(
                {
                    "sample_index": i,
                    "formula": None,
                    "valid_formula": False,
                    "drop_reason": f"invalid_structure: {exc}",
                }
            )

    return diagnostics


def _select_sampling_formula_target_pool(
    consolidated: dict[str, Any],
    target_unique_formulas: int,
    report_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    diagnostics = _sampling_formula_diagnostics(consolidated)
    selected_formulas: list[str] = []
    selected_formula_set: set[str] = set()
    all_formula_set: set[str] = set()
    valid_formula_count = 0

    for row in diagnostics:
        formula = row["formula"]
        if formula is None:
            continue
        valid_formula_count += 1
        all_formula_set.add(formula)
        if (
            len(selected_formulas) < target_unique_formulas
            and formula not in selected_formula_set
        ):
            selected_formulas.append(formula)
            selected_formula_set.add(formula)

    keep: list[bool] = []
    selected_duplicate_count = 0
    seen_selected: set[str] = set()
    for row in diagnostics:
        formula = row["formula"]
        pass_target = formula in selected_formula_set if formula is not None else False
        if pass_target:
            if formula in seen_selected:
                selected_duplicate_count += 1
            else:
                seen_selected.add(formula)
        keep.append(pass_target)
        row["pass_sampling_formula_target"] = bool(pass_target)

    keep_mask = torch.tensor(keep, dtype=torch.bool)
    n_total = int(keep_mask.numel())
    n_selected = int(keep_mask.sum().item())
    n_invalid = n_total - valid_formula_count
    summary = {
        "target_unique_formulas": int(target_unique_formulas),
        "num_total": n_total,
        "num_valid_formula": int(valid_formula_count),
        "num_invalid_formula": int(n_invalid),
        "num_unique_formulas_in_pool": int(len(all_formula_set)),
        "num_selected_unique_formulas": int(len(selected_formulas)),
        "num_selected_candidates": n_selected,
        "num_selected_duplicate_formula_candidates": int(selected_duplicate_count),
        "target_reached": bool(len(selected_formulas) >= target_unique_formulas),
        "method": {
            "formula": (
                "pymatgen reduced_formula; select the first target_unique_formulas "
                "unique formulas in sampling order, then retain every candidate in "
                "the current sampling pool whose formula is selected"
            ),
            "post_relax_selection": (
                "screening_pipeline.py keeps the lowest corrected ehull per formula"
            ),
        },
        "selected_formulas": selected_formulas,
        "diagnostics": diagnostics,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "Sampling formula target summary: "
        f"unique_formulas={len(selected_formulas)}/{target_unique_formulas}, "
        f"eval_candidates={n_selected}, duplicate_formula_candidates={selected_duplicate_count}, "
        f"total={n_total}, report={report_path}"
    )
    return _filter_consolidated_by_structure_mask(consolidated, keep_mask), summary


def _prepare_eval_consolidated(
    consolidated: dict[str, torch.Tensor] | None,
    target_dir: Path,
    constrain_atom_types: str = "False",
    constraint_total_atoms: int = 48,
    constraint_na_count: int = 12,
    constraint_o_count: int = 24,
    constraint_tm_topk: int = 4,
    constraint_tm_adaptive_threshold: float = 0.70,
    constraint_strict_total: bool = True,
    sampling_geometry_filter: bool = False,
    min_o_o_distance: float = DEFAULT_MIN_O_O_DISTANCE,
    min_volume_per_atom: float = DEFAULT_MIN_VOLUME_PER_ATOM,
    max_volume_per_atom: float = DEFAULT_MAX_VOLUME_PER_ATOM,
    geometry_filter_report: str | None = None,
    merge_evals: bool = False,
) -> dict[str, Any]:
    # consolidated = {k: v.reshape(-1, v.shape[-1]) if k != "lattices" else v.reshape(-1, *v.shape[-2:]) for k, v in r.items()}
    if consolidated is None:
        raise ValueError(
            f"you cannot try to save an eval_pt with no data, {consolidated=}"
        )
    consolidated = _unwrap_consolidated(consolidated, merge_evals=merge_evals)
    consolidated["eval_setting"] = None

    if str(constrain_atom_types).lower() != "false":
        consolidated = _apply_sib_composition_constraints(
            consolidated=consolidated,
            total_atoms=constraint_total_atoms,
            na_count=constraint_na_count,
            o_count=constraint_o_count,
            tm_topk_mode=str(constrain_atom_types),
            tm_topk=constraint_tm_topk,
            tm_adaptive_threshold=constraint_tm_adaptive_threshold,
            strict_total=constraint_strict_total,
        )

    if sampling_geometry_filter:
        consolidated = _apply_sib_sampling_geometry_filter(
            consolidated=consolidated,
            min_o_o_distance=min_o_o_distance,
            min_volume_per_atom=min_volume_per_atom,
            max_volume_per_atom=max_volume_per_atom,
            report_path=(
                target_dir / geometry_filter_report
                if geometry_filter_report is not None
                else target_dir / "sampling_geometry_filter_summary.json"
            ),
        )

    return consolidated


def _create_eval_pt(
    consolidated: dict[str, torch.Tensor] | None,
    target_dir: Path,
    filename: str,
    constrain_atom_types: str = "False",
    constraint_total_atoms: int = 48,
    constraint_na_count: int = 12,
    constraint_o_count: int = 24,
    constraint_tm_topk: int = 4,
    constraint_tm_adaptive_threshold: float = 0.70,
    constraint_strict_total: bool = True,
    sampling_geometry_filter: bool = False,
    min_o_o_distance: float = DEFAULT_MIN_O_O_DISTANCE,
    min_volume_per_atom: float = DEFAULT_MIN_VOLUME_PER_ATOM,
    max_volume_per_atom: float = DEFAULT_MAX_VOLUME_PER_ATOM,
    geometry_filter_report: str | None = None,
) -> Path:
    consolidated = _prepare_eval_consolidated(
        consolidated=consolidated,
        target_dir=target_dir,
        constrain_atom_types=constrain_atom_types,
        constraint_total_atoms=constraint_total_atoms,
        constraint_na_count=constraint_na_count,
        constraint_o_count=constraint_o_count,
        constraint_tm_topk=constraint_tm_topk,
        constraint_tm_adaptive_threshold=constraint_tm_adaptive_threshold,
        constraint_strict_total=constraint_strict_total,
        sampling_geometry_filter=sampling_geometry_filter,
        min_o_o_distance=min_o_o_distance,
        min_volume_per_atom=min_volume_per_atom,
        max_volume_per_atom=max_volume_per_atom,
        geometry_filter_report=geometry_filter_report,
    )
    path = target_dir / filename
    torch.save(consolidated, path)
    return path


def _to_atomic_number(symbol: str) -> int:
    return chemical_symbols.index(symbol)


def _is_probability_like(x: torch.Tensor) -> bool:
    if x.ndim != 2:
        return False
    if x.numel() == 0:
        return False
    if (x < 0).any():
        return False
    row_sum = x.sum(dim=-1)
    return torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-3, rtol=1e-3)


def _to_log_probs(atom_repr: torch.Tensor) -> torch.Tensor:
    if _is_probability_like(atom_repr):
        return torch.log(atom_repr.clamp_min(1e-12))
    return F.log_softmax(atom_repr, dim=-1)


def _distribute_tm_counts(
    log_probs: torch.Tensor,
    tm_atomic_numbers: list[int],
    n_tm: int,
    tm_topk: int,
) -> dict[int, int]:
    if n_tm <= 0:
        return {}
    tm_topk = max(1, min(tm_topk, n_tm, len(tm_atomic_numbers)))
    tm_scores = []
    for z in tm_atomic_numbers:
        score = log_probs[:, z - 1].exp().sum()
        tm_scores.append((z, float(score)))
    tm_scores.sort(key=lambda x: x[1], reverse=True)
    selected = [z for z, _ in tm_scores[:tm_topk]]
    selected_scores = torch.tensor([max(s, 1e-12) for _, s in tm_scores[:tm_topk]])

    # Guarantee each selected TM appears at least once when possible.
    counts = torch.ones(tm_topk, dtype=torch.long)
    remaining = n_tm - tm_topk
    if remaining > 0:
        weights = selected_scores / selected_scores.sum()
        raw = weights * remaining
        base = torch.floor(raw).to(torch.long)
        frac = raw - base
        counts += base
        leftover = int(remaining - int(base.sum()))
        if leftover > 0:
            top_frac = torch.argsort(frac, descending=True)[:leftover]
            counts[top_frac] += 1
    elif remaining < 0:
        # n_tm < tm_topk, keep the highest-score n_tm species only.
        selected = selected[:n_tm]
        counts = torch.ones(n_tm, dtype=torch.long)

    return {z: int(c) for z, c in zip(selected, counts.tolist())}


def _score_tm_species(
    log_probs: torch.Tensor,
    tm_atomic_numbers: list[int],
) -> list[tuple[int, float]]:
    tm_scores = []
    for z in tm_atomic_numbers:
        score = log_probs[:, z - 1].exp().sum()
        tm_scores.append((z, float(score)))
    tm_scores.sort(key=lambda x: x[1], reverse=True)
    return tm_scores


def _choose_adaptive_tm_topk(
    tm_scores: list[tuple[int, float]],
    n_tm: int,
    threshold: float,
    min_topk: int = 2,
    max_topk: int = 4,
) -> int:
    if n_tm <= 0 or len(tm_scores) == 0:
        return 1

    max_feasible = min(len(tm_scores), max(1, n_tm), max_topk)
    min_feasible = min(max_feasible, max(1, min_topk))

    score_tensor = torch.tensor(
        [max(score, 1e-12) for _, score in tm_scores], dtype=torch.float32
    )
    mass = score_tensor / score_tensor.sum().clamp_min(1e-12)
    cumulative_mass = torch.cumsum(mass, dim=0)
    raw_k = (
        int(
            torch.searchsorted(
                cumulative_mass,
                torch.tensor(threshold, dtype=mass.dtype),
            ).item()
        )
        + 1
    )
    return max(min_feasible, min(max_feasible, raw_k))


def _solve_fixed_count_assignment(
    log_probs: torch.Tensor,
    composition_counts: dict[int, int],
) -> torch.Tensor:
    slot_labels: list[int] = []
    for z, c in composition_counts.items():
        slot_labels.extend([z] * c)
    n_sites = log_probs.shape[0]
    if len(slot_labels) != n_sites:
        raise ValueError(
            f"slot count mismatch: len(slot_labels)={len(slot_labels)} vs n_sites={n_sites}"
        )

    # Global optimum assignment (linear sum assignment) over fixed composition slots.
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception as exc:
        raise ImportError(
            "scipy is required for constrained global assignment decoding."
        ) from exc

    slot_idx = torch.tensor(
        [z - 1 for z in slot_labels], dtype=torch.long, device=log_probs.device
    )
    score = log_probs[:, slot_idx]  # [n_sites, n_sites]
    cost = (-score).detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost)
    atom_types = torch.empty(n_sites, dtype=torch.long, device=log_probs.device)
    assigned_labels = torch.tensor(
        slot_labels, dtype=torch.long, device=log_probs.device
    )
    atom_types[torch.tensor(row_ind, device=log_probs.device)] = assigned_labels[
        torch.tensor(col_ind, device=log_probs.device)
    ]
    return atom_types


def _atomic_numbers_to_one_hot(
    atom_numbers: torch.Tensor,
    num_classes: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return F.one_hot(atom_numbers - 1, num_classes=num_classes).to(dtype=dtype)


def _segment_slices(num_atoms: torch.Tensor) -> list[slice]:
    slices: list[slice] = []
    cursor = 0
    for n in num_atoms.reshape(-1).tolist():
        n = int(n)
        slices.append(slice(cursor, cursor + n))
        cursor += n
    return slices


def _decode_atomic_numbers(atom_repr: torch.Tensor) -> torch.Tensor:
    if atom_repr.ndim == 1:
        return atom_repr.to(torch.long)
    if atom_repr.ndim == 2:
        return atom_repr.argmax(dim=-1).to(torch.long) + 1
    raise ValueError(f"Unsupported atom type representation shape: {atom_repr.shape}")


def _structure_min_pair_distance(
    frac_coords: torch.Tensor,
    lattice: torch.Tensor,
    site_mask: torch.Tensor,
) -> float:
    idx = torch.nonzero(site_mask, as_tuple=False).flatten()
    if idx.numel() < 2:
        return float("inf")
    coords = frac_coords[idx]
    delta = coords[:, None, :] - coords[None, :, :]
    delta = delta - torch.round(delta)
    cart = torch.matmul(delta, lattice)
    dist = torch.linalg.norm(cart, dim=-1)
    dist = dist + torch.eye(idx.numel(), device=dist.device, dtype=dist.dtype) * 1e6
    return float(dist.min().detach().cpu())


def _geometry_filter_diagnostics(
    consolidated: dict[str, Any],
    min_o_o_distance: float,
    min_volume_per_atom: float,
    max_volume_per_atom: float,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    required = {"atom_types", "frac_coords", "lattices", "num_atoms"}
    missing = required - set(consolidated)
    if missing:
        raise ValueError(
            f"Cannot apply sampling geometry filter; missing keys: {missing}"
        )

    atom_types = consolidated["atom_types"]
    frac_coords = consolidated["frac_coords"]
    lattices = consolidated["lattices"]
    num_atoms = consolidated["num_atoms"]
    if not all(isinstance(consolidated[k], torch.Tensor) for k in required):
        raise TypeError(
            "Sampling geometry filter expects tensor "
            "atom_types/frac_coords/lattices/num_atoms."
        )

    atom_numbers = _decode_atomic_numbers(atom_types)
    o_z = _to_atomic_number("O")
    keep: list[bool] = []
    rows: list[dict[str, Any]] = []
    for i, seg_slice in enumerate(_segment_slices(num_atoms)):
        n = int(num_atoms.reshape(-1)[i].item())
        lattice = lattices[i]
        volume = float(torch.abs(torch.linalg.det(lattice)).detach().cpu())
        volume_per_atom = volume / max(n, 1)
        seg_numbers = atom_numbers[seg_slice]
        seg_frac = frac_coords[seg_slice]
        min_oo = _structure_min_pair_distance(
            frac_coords=seg_frac,
            lattice=lattice,
            site_mask=seg_numbers == o_z,
        )
        pass_min_oo = min_oo >= min_o_o_distance
        pass_volume = min_volume_per_atom <= volume_per_atom <= max_volume_per_atom
        pass_all = bool(pass_min_oo and pass_volume)
        keep.append(pass_all)
        rows.append(
            {
                "sample_index": i,
                "num_atoms": n,
                "min_o_o_distance_A": min_oo,
                "volume_A3": volume,
                "volume_per_atom_A3": volume_per_atom,
                "pass_min_o_o": bool(pass_min_oo),
                "pass_volume_per_atom": bool(pass_volume),
                "pass_sampling_geometry": pass_all,
            }
        )
    return torch.tensor(keep, dtype=torch.bool), rows


def _filter_consolidated_by_structure_mask(
    consolidated: dict[str, Any],
    keep_mask: torch.Tensor,
) -> dict[str, Any]:
    num_atoms = consolidated["num_atoms"]
    segment_slices = _segment_slices(num_atoms)
    atom_keep_parts = [
        torch.full(
            (int(num_atoms.reshape(-1)[i].item()),),
            bool(keep_mask[i]),
            dtype=torch.bool,
        )
        for i in range(len(segment_slices))
    ]
    atom_keep = (
        torch.cat(atom_keep_parts, dim=0)
        if atom_keep_parts
        else torch.empty(0, dtype=torch.bool)
    )
    out: dict[str, Any] = {}
    n_structures = int(num_atoms.numel())
    for key, value in consolidated.items():
        if isinstance(value, torch.Tensor):
            if key in {"atom_types", "frac_coords"}:
                out[key] = value[atom_keep.to(value.device)]
            elif value.shape[:1] == (n_structures,):
                out[key] = value[keep_mask.to(value.device)]
            else:
                out[key] = value
        elif isinstance(value, Batch):
            data_list = value.to_data_list()
            if len(data_list) == n_structures:
                out[key] = Batch.from_data_list(
                    [d for d, keep in zip(data_list, keep_mask.tolist()) if keep]
                )
            else:
                out[key] = value
        else:
            out[key] = value
    return out


def _apply_sib_sampling_geometry_filter(
    consolidated: dict[str, Any],
    min_o_o_distance: float,
    min_volume_per_atom: float,
    max_volume_per_atom: float,
    report_path: Path,
) -> dict[str, Any]:
    keep_mask, diagnostics = _geometry_filter_diagnostics(
        consolidated=consolidated,
        min_o_o_distance=min_o_o_distance,
        min_volume_per_atom=min_volume_per_atom,
        max_volume_per_atom=max_volume_per_atom,
    )
    n_total = int(keep_mask.numel())
    n_keep = int(keep_mask.sum().item())
    n_drop = n_total - n_keep
    summary = {
        "thresholds": {
            "min_o_o_distance_A": min_o_o_distance,
            "min_volume_per_atom_A3": min_volume_per_atom,
            "max_volume_per_atom_A3": max_volume_per_atom,
        },
        "num_total": n_total,
        "num_kept": n_keep,
        "num_dropped": n_drop,
        "drop_rate": (n_drop / n_total) if n_total else None,
        "diagnostics": diagnostics,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "Sampling geometry filter summary: "
        f"kept={n_keep}, dropped={n_drop}, total={n_total}, report={report_path}"
    )
    return _filter_consolidated_by_structure_mask(consolidated, keep_mask)


def _apply_sib_hard_geometry_filter(
    consolidated: dict[str, Any],
    min_o_o_distance: float,
    min_volume_per_atom: float,
    max_volume_per_atom: float,
    report_path: Path,
) -> dict[str, Any]:
    return _apply_sib_sampling_geometry_filter(
        consolidated=consolidated,
        min_o_o_distance=min_o_o_distance,
        min_volume_per_atom=min_volume_per_atom,
        max_volume_per_atom=max_volume_per_atom,
        report_path=report_path,
    )


def _apply_sib_composition_constraints(
    consolidated: dict[str, Any],
    total_atoms: int,
    na_count: int,
    o_count: int,
    tm_topk_mode: str,
    tm_topk: int,
    tm_adaptive_threshold: float,
    strict_total: bool,
) -> dict[str, Any]:
    if "atom_types" not in consolidated or "num_atoms" not in consolidated:
        print(
            "Skipping constrained decode: missing atom_types or num_atoms in consolidated output."
        )
        return consolidated

    atom_types = consolidated["atom_types"]
    num_atoms = consolidated["num_atoms"]
    if not isinstance(atom_types, torch.Tensor) or atom_types.ndim != 2:
        print(
            f"Skipping constrained decode: expected atom_types shape [N, K], got "
            f"{getattr(atom_types, 'shape', None)}."
        )
        return consolidated
    if not isinstance(num_atoms, torch.Tensor):
        print("Skipping constrained decode: num_atoms is not a tensor.")
        return consolidated

    na_z = _to_atomic_number("Na")
    o_z = _to_atomic_number("O")
    tm_elements = [
        "Mn",
        "Fe",
        "Co",
        "Ni",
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
    tm_atomic_numbers = [_to_atomic_number(e) for e in tm_elements]
    max_required_z = max([na_z, o_z] + tm_atomic_numbers)
    if atom_types.shape[1] < max_required_z:
        print(
            "Skipping constrained decode: atom-type representation does not expose "
            f"direct element logits/probabilities (K={atom_types.shape[1]}, need >= {max_required_z})."
        )
        return consolidated

    mode = str(tm_topk_mode).lower()
    if mode != "adaptive":
        print(
            f"Skipping constrained decode: unsupported constraint mode {tm_topk_mode!r}. "
            "Expected one of: False, adaptive."
        )
        return consolidated
    if tm_topk < 2:
        raise ValueError(
            f"constraint_tm_topk must be >= 2 in adaptive mode, got {tm_topk}."
        )

    out_atom_types = atom_types.clone()
    n_constrained, n_skipped_total, n_fail = 0, 0, 0
    adaptive_k_counts = {k: 0 for k in range(2, tm_topk + 1)}
    cursor = 0
    for n in num_atoms.reshape(-1).tolist():
        n = int(n)
        seg = out_atom_types[cursor : cursor + n]
        if strict_total and n != total_atoms:
            n_skipped_total += 1
            cursor += n
            continue
        if n < (na_count + o_count):
            n_fail += 1
            cursor += n
            continue

        n_tm = n - na_count - o_count
        try:
            log_probs = _to_log_probs(seg)
            tm_scores = _score_tm_species(
                log_probs=log_probs,
                tm_atomic_numbers=tm_atomic_numbers,
            )
            tm_topk_local = _choose_adaptive_tm_topk(
                tm_scores=tm_scores,
                n_tm=n_tm,
                threshold=tm_adaptive_threshold,
                max_topk=tm_topk,
            )
            if tm_topk_local in adaptive_k_counts:
                adaptive_k_counts[tm_topk_local] += 1
            tm_counts = _distribute_tm_counts(
                log_probs=log_probs,
                tm_atomic_numbers=tm_atomic_numbers,
                n_tm=n_tm,
                tm_topk=tm_topk_local,
            )
            composition_counts = {na_z: na_count, o_z: o_count}
            composition_counts.update(tm_counts)
            constrained_types = _solve_fixed_count_assignment(
                log_probs=log_probs,
                composition_counts=composition_counts,
            )
            constrained_one_hot = _atomic_numbers_to_one_hot(
                atom_numbers=constrained_types,
                num_classes=seg.shape[-1],
                dtype=seg.dtype,
            )
            out_atom_types[cursor : cursor + n] = constrained_one_hot
            n_constrained += 1
        except Exception as exc:
            n_fail += 1
            print(
                f"Constrained decode failed for one structure; keeping original decode. Error: {exc}"
            )
        cursor += n

    consolidated["atom_types"] = out_atom_types
    print(
        "Constrained decode summary: "
        f"constrained={n_constrained}, skipped_non_target_total={n_skipped_total}, failed={n_fail}, "
        f"target_total={total_atoms}, Na={na_count}, O={o_count}, tm_topk_mode={tm_topk_mode}"
    )
    print(
        "Adaptive TM complexity summary: "
        + ", ".join(
            [f"k={k} -> {adaptive_k_counts[k]}" for k in sorted(adaptive_k_counts)]
        )
        + f", cumulative_mass_threshold={tm_adaptive_threshold}, k_max={tm_topk}"
    )
    return consolidated


@cli.command()
@click.argument("checkpoint", type=Path)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option(
    "--path_eval_pt",
    show_default=True,
    default=None,
    help="select a path to save the eval_pt, otherwise it is not saved",
)
@click.option(
    "--task_to_save",
    default=None,
    help="if it is ambiguous, you can select the task for path_eval_pt",
)
@click.option(
    "--constrain_atom_types",
    type=click.Choice(["False", "adaptive"], case_sensitive=False),
    default="False",
    show_default=True,
    help="atom-type decoding mode: False keeps raw output; adaptive selects TM complexity in {2,...,constraint_tm_topk} by cumulative TM mass and enforces Na12TM12O24 via fixed-count assignment",
)
@click.option("--constraint_total_atoms", type=int, default=48, show_default=True)
@click.option("--constraint_na_count", type=int, default=12, show_default=True)
@click.option("--constraint_o_count", type=int, default=24, show_default=True)
@click.option(
    "--constraint_tm_topk",
    type=click.IntRange(2, 4),
    default=4,
    show_default=True,
    help="max allowed adaptive TM top-k; e.g. 3 means adaptive k is limited to {2,3}",
)
@click.option(
    "--constraint_tm_adaptive_threshold",
    type=float,
    default=0.70,
    show_default=True,
    help="when adaptive mode is used, choose the smallest TM top-k whose cumulative structure-level TM mass exceeds the threshold, then clip to [2, constraint_tm_topk]",
)
@click.option(
    "--constraint_strict_total/--no-constraint_strict_total",
    is_flag=True,
    show_default=True,
    default=True,
    help="only constrain structures with num_atoms == constraint_total_atoms",
)
@click.option(
    "--sampling_geometry_filter/--no-sampling_geometry_filter",
    is_flag=True,
    show_default=True,
    default=False,
    help="drop geometrically implausible SIB structures before prerelaxation",
)
@click.option(
    "--hard_geometry_filter/--no-hard_geometry_filter",
    "legacy_hard_geometry_filter",
    is_flag=True,
    default=None,
    hidden=True,
)
@click.option(
    "--min_o_o_distance",
    type=float,
    default=DEFAULT_MIN_O_O_DISTANCE,
    show_default=True,
    help="minimum allowed O-O distance in Angstrom for sampling geometry filtering",
)
@click.option(
    "--min_volume_per_atom",
    type=float,
    default=DEFAULT_MIN_VOLUME_PER_ATOM,
    show_default=True,
    help="minimum allowed volume per atom in Angstrom^3 for sampling geometry filtering",
)
@click.option(
    "--max_volume_per_atom",
    type=float,
    default=DEFAULT_MAX_VOLUME_PER_ATOM,
    show_default=True,
    help="maximum allowed volume per atom in Angstrom^3 for sampling geometry filtering",
)
@click.option(
    "--geometry_filter_report",
    type=str,
    default=None,
    help="optional JSON report filename/path under the result directory",
)
def consolidate(
    checkpoint: Path,
    subdir: str,
    path_eval_pt: str | None,
    task_to_save: TASKS_TYPE | None,
    constrain_atom_types: str,
    constraint_total_atoms: int,
    constraint_na_count: int,
    constraint_o_count: int,
    constraint_tm_topk: int,
    constraint_tm_adaptive_threshold: float,
    constraint_strict_total: bool,
    sampling_geometry_filter: bool,
    legacy_hard_geometry_filter: bool | None,
    min_o_o_distance: float,
    min_volume_per_atom: float,
    max_volume_per_atom: float,
    geometry_filter_report: str | None,
) -> None:
    sampling_geometry_filter = _resolve_legacy_option(
        sampling_geometry_filter,
        legacy_hard_geometry_filter,
        "sampling_geometry_filter",
        default_value=False,
    )
    target_dir = get_target_dir(checkpoint, subdir)
    r = _consolidate(target_dir, "reconstruct")
    rt = _consolidate(target_dir, "recon_trajectory")
    g = _consolidate(target_dir, "generate")
    gt = _consolidate(target_dir, "gen_trajectory")
    p = _consolidate(target_dir, "pred")

    consolidations = {k: v for k, v in zip(TASKS, [r, rt, g, gt, p])}
    did_consolidate = {k: v is not None for k, v in consolidations.items()}

    if any(did_consolidate.values()):
        if task_to_save is not None:
            print(f"consolidating {task_to_save}")
            consolidated = consolidations[task_to_save]
        elif sum(did_consolidate.values()) == 1:
            consolidated_task = list(consolidations.keys())[
                list((did_consolidate.values())).index(True)
            ]
            print(f"only {consolidated_task} was consolidated")
            consolidated = consolidations[consolidated_task]
        else:
            raise ValueError(
                f"more than one task was consolidated, so you must specify which one to save as eval_pt. FYI: {did_consolidate=}"
            )
    else:
        raise ValueError(
            "nothing was consolidated, so the program cannot print an eval for dft"
        )

    if sum(did_consolidate.values()) > 0 and path_eval_pt is not None:
        path = _create_eval_pt(
            consolidated=consolidated,
            target_dir=target_dir,
            filename=path_eval_pt,
            constrain_atom_types=constrain_atom_types,
            constraint_total_atoms=constraint_total_atoms,
            constraint_na_count=constraint_na_count,
            constraint_o_count=constraint_o_count,
            constraint_tm_topk=constraint_tm_topk,
            constraint_tm_adaptive_threshold=constraint_tm_adaptive_threshold,
            constraint_strict_total=constraint_strict_total,
            sampling_geometry_filter=sampling_geometry_filter,
            min_o_o_distance=min_o_o_distance,
            min_volume_per_atom=min_volume_per_atom,
            max_volume_per_atom=max_volume_per_atom,
            geometry_filter_report=geometry_filter_report,
        )
        print("eval_pt:")
        print(path)


def _reconstruction_metrics_wandb(
    target_dir: Path,
    consolidated_reconstruction_path: Path,
    global_step: int,
    stage: STAGE_TYPE,
    ground_truth_path: Path | None,
    recon_stol: float,
    recon_angle_tol: float,
    recon_ltol: float,
    recon_check_validity: bool,
) -> dict[str, float]:
    recon_metrics = {}
    if consolidated_reconstruction_path.exists():
        tmp, num_evals = compute_reconstruction_metrics(
            consolidated_reconstruction_path,
            multi_eval=True,
            metrics_path=target_dir / f"old_eval_metrics_reconstruct_multi.json",
            ground_truth_path=ground_truth_path,
            stol=recon_stol,
            angle_tol=recon_angle_tol,
            ltol=recon_ltol,
            check_validity=recon_check_validity,
        )
        recon_metrics.update(
            {f"{stage}/" + k + f"_{num_evals:02d}": v for k, v in tmp.items()}
        )

        tmp, num_evals = compute_reconstruction_metrics(
            consolidated_reconstruction_path,
            multi_eval=False,
            metrics_path=target_dir / f"old_eval_metrics_reconstruct_single.json",
            ground_truth_path=ground_truth_path,
            stol=recon_stol,
            angle_tol=recon_angle_tol,
            ltol=recon_ltol,
            check_validity=recon_check_validity,
        )
        recon_metrics.update(
            {f"{stage}/" + k + f"_{num_evals:02d}": v for k, v in tmp.items()}
        )

        recon_num_steps = int(
            (consolidated_reconstruction_path.parent / "num_steps.txt").read_text()
        )
        recon_metrics.update({f"{stage}/recon_num_steps": recon_num_steps})
        recon_metrics.update({"trainer/global_step": global_step})
    return recon_metrics


def _generation_metrics_wandb(
    target_dir: Path,
    consolidated_generation_path: Path,
    gt_dataset_path: Path,
    global_step: int,
    eval_model_name: Literal["carbon", "mp20", "perovskite"],
    n_subsamples: int,
    stage: STAGE_TYPE,
) -> dict[str, float]:
    gen_metrics = {}
    if consolidated_generation_path.exists():
        tmp = compute_generation_metrics(
            path=consolidated_generation_path,
            metrics_path=target_dir / f"old_eval_metrics_generate.json",
            ground_truth_path=gt_dataset_path,
            eval_model_name=eval_model_name,
            n_subsamples=n_subsamples,
        )
        gen_metrics.update({f"{stage}/" + k: v for k, v in tmp.items()})
        gen_num_steps = int(
            (consolidated_generation_path.parent / "num_steps.txt").read_text()
        )
        gen_metrics.update({f"{stage}/gen_n_subsamples": n_subsamples})
        gen_metrics.update({f"{stage}/gen_num_steps": gen_num_steps})
        gen_metrics.update({"trainer/global_step": global_step})
    return gen_metrics


@cli.command(name="old_eval_metrics")
@click.argument("checkpoint", type=Path)
@click.option(
    "--log_wandb",
    is_flag=True,
    show_default=True,
    default=False,
    help="log results in the wandb training run",
)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option(
    "--gen_subsamples",
    type=int,
    default=1_000,
    help="gen metrics are on this many subsamples",
)
@click.option(
    "--ground_truth_path",
    type=Path,
    default=None,
    help="optional GT path (.csv/.pt) for reconstruction metrics",
)
@click.option("--recon_stol", type=float, default=0.5)
@click.option("--recon_angle_tol", type=float, default=10.0)
@click.option("--recon_ltol", type=float, default=0.3)
@click.option(
    "--recon_check_validity/--no-recon_check_validity",
    is_flag=True,
    show_default=True,
    default=True,
    help="whether to require c1.valid & c2.valid before matching",
)
@click.option("--stage", type=click.Choice(STAGES, case_sensitive=False), default="val")
def old_eval_metrics(
    checkpoint: Path,
    log_wandb: bool,
    subdir: str,
    gen_subsamples: int,
    ground_truth_path: Path | None,
    recon_stol: float,
    recon_angle_tol: float,
    recon_ltol: float,
    recon_check_validity: bool,
    stage: STAGE_TYPE,
) -> None:
    target_dir = get_target_dir(checkpoint, subdir)

    chkp = torch.load(checkpoint)
    global_step = chkp["global_step"]

    print(f"")
    print(f"======= reconstruction =======")
    print(f"")
    consolidated_reconstruction_path = target_dir / _get_consolidated_path(
        target_dir, "reconstruct"
    )
    if consolidated_reconstruction_path.exists():
        recon_metrics = _reconstruction_metrics_wandb(
            target_dir=target_dir,
            consolidated_reconstruction_path=consolidated_reconstruction_path,
            global_step=global_step,
            stage=stage,
            ground_truth_path=ground_truth_path,
            recon_stol=recon_stol,
            recon_angle_tol=recon_angle_tol,
            recon_ltol=recon_ltol,
            recon_check_validity=recon_check_validity,
        )
    else:
        recon_metrics = {}
        print(f"{consolidated_reconstruction_path=} not found")
        print(f"Not performing reconstruction metrics!")

    print(f"")
    print(f"======= generation =======")
    print(f"")

    consolidated_generation_path = target_dir / _get_consolidated_path(
        target_dir, "generate"
    )
    if consolidated_generation_path.exists():
        cfg = load_cfg(checkpoint)
        gen_metrics = _generation_metrics_wandb(
            target_dir=target_dir,
            consolidated_generation_path=consolidated_generation_path,
            gt_dataset_path=cfg.data.datamodule.datasets[stage][0].save_path,
            global_step=global_step,
            eval_model_name=cfg.data.eval_model_name,
            n_subsamples=gen_subsamples,
            stage=stage,
        )
    else:
        gen_metrics = {}
        print(f"{consolidated_generation_path=} not found")
        print(f"Not performing generation metrics!")

        print(f"")

    if (
        not consolidated_reconstruction_path.exists()
        and not consolidated_generation_path.exists()
    ):
        raise FileNotFoundError(
            f"Neither {consolidated_reconstruction_path=} nor {consolidated_generation_path=} exists."
        )

    if log_wandb:
        cfg = load_cfg(checkpoint)
        wandb_config = cfg.logging.wandb
        wandb_config.project = load_project_from_wandb(checkpoint)
        wandb_config.group = load_group_from_wandb(checkpoint)
        wandb_config.job_type = "cdvae_metrics"
        wandb_config.tags = [
            load_date_from_wandb(checkpoint),
            load_id_from_wandb(checkpoint),
        ]
        wandb_config = dict(wandb_config)
        del wandb_config["log_model"]
        wandb.init(**wandb_config)
        wandb.log(recon_metrics, global_step)
        wandb.log(gen_metrics, global_step)
        wandb.finish()


@cli.command(name="lattice_metrics")
@click.argument("checkpoint", type=Path)
@click.option(
    "--subdir", type=str, default="", help="subdir name at level of checkpoint"
)
@click.option("--stage", type=click.Choice(STAGES, case_sensitive=False), default="val")
def lattice_metrics(
    checkpoint: Path,
    subdir: str,
    stage: STAGE_TYPE,
) -> None:
    target_dir = get_target_dir(checkpoint, subdir)

    chkp = torch.load(checkpoint)
    global_step = chkp["global_step"]

    consolidated_reconstruction_path = target_dir / _get_consolidated_path(
        target_dir, "reconstruct"
    )
    if consolidated_reconstruction_path.exists():
        compute_lattice_metrics(
            consolidated_reconstruction_path,
            metrics_path=target_dir / f"lattice_metrics_reconstruct_single.json",
        )  # right now this returns nothing since it just plots the distribution

    consolidated_generation_path = target_dir / _get_consolidated_path(
        target_dir, "generate"
    )
    if consolidated_generation_path.exists():
        cfg = load_cfg(checkpoint)
        compute_lattice_metrics(
            consolidated_generation_path,
            metrics_path=target_dir / f"lattice_metrics_generate.json",
            ground_truth_path=cfg.data.datamodule.datasets[stage][0].save_path,
        )  # right now this returns nothing since it just plots the distribution

    if (
        not consolidated_reconstruction_path.exists()
        and not consolidated_generation_path.exists()
    ):
        raise FileNotFoundError(
            f"Neither {consolidated_reconstruction_path=} nor {consolidated_generation_path=} exist."
        )


if __name__ == "__main__":
    cli()
