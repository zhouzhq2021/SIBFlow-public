"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any, Literal

import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
from ase.data import chemical_symbols
from diffcsp.common.data_utils import lattices_to_params_shape
from geoopt.manifolds.euclidean import Euclidean
from geoopt.manifolds.product import ProductManifold
from manifm.ema import EMA
from manifm.model_pl import ManifoldFMLitModule, div_fn, output_and_div
from manifm.solvers import projx_integrator, projx_integrator_return_last
from omegaconf import DictConfig
from pytorch_lightning.utilities.warnings import PossibleUserWarning
from torch.func import jvp, vjp
from torch_geometric.data import Data
from torchmetrics import MeanMetric, MinMetric

from loss import (
    _get_type_masks,
    descriptor_guidance_loss_batched,
)
from SIBFlow.model.arch import CSPNet, ProjectedConjugatedCSPNet
from SIBFlow.model.solvers import (
    projx_cond_integrator_return_last,
    projx_integrate_xt_to_x1,
)
from SIBFlow.model.standardize import get_affine_stats
from SIBFlow.rfm.manifold_getter import Dims, ManifoldGetter
from SIBFlow.rfm.manifolds.spd import SPDGivenN, SPDNonIsotropicRandom
from SIBFlow.rfm.vmap import VMapManifolds


def output_and_div(
    vecfield: callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    v: torch.Tensor | None = None,
    div_mode: Literal["exact", "rademacher"] = "exact",
) -> tuple[torch.Tensor, torch.Tensor]:
    if div_mode == "exact":
        dx = vecfield(x)
        div = div_fn(vecfield)(x)
    else:
        dx, vjpfunc = vjp(vecfield, x)
        vJ = vjpfunc(v)[0]
        div = torch.sum(vJ * v, dim=-1)
    return dx, div


class MaterialsRFMLitModule(ManifoldFMLitModule):
    def __init__(self, cfg: DictConfig):
        pl.LightningModule.__init__(self)
        self.cfg = cfg
        self.save_hyperparameters()

        self.manifold_getter = ManifoldGetter(
            atom_type_manifold=cfg.model.manifold_getter.atom_type_manifold,
            coord_manifold=cfg.model.manifold_getter.coord_manifold,
            lattice_manifold=cfg.model.manifold_getter.lattice_manifold,
            dataset=cfg.data.dataset_name,
            analog_bits_scale=cfg.model.manifold_getter.get("analog_bits_scale", None),
            length_inner_coef=cfg.model.manifold_getter.get("length_inner_coef", None),
        )

        if "null" in cfg.model.manifold_getter.atom_type_manifold:
            cost_type = 0.0
            cost_cross_ent = 0.0
            warnings.warn(
                f"since {cfg.model.manifold_getter.atom_type_manifold=}, set {cost_type=} & {cost_cross_ent=}",
                PossibleUserWarning,
            )
        else:
            cost_type = cfg.model.cost_type
            cost_cross_ent = cfg.model.cost_cross_ent

        use_physical_loss = cfg.model.get("use_physical_loss", False)
        self.use_physical_loss = bool(use_physical_loss)
        cost_phys_config = cfg.model.get("cost_phys", 1.0)
        self.costs = {
            "loss_a": cost_type,
            "loss_f": cfg.model.cost_coord,
            "loss_l": cfg.model.cost_lattice,
            "loss_ce": cost_cross_ent,
            "loss_phys": cost_phys_config if self.use_physical_loss else 0.0,
        }
        self.phys_delay_epochs = cfg.model.get("phys_delay_epochs", 0)

        # Dynamic cost_phys scheduling
        self.cost_phys_initial = (
            cfg.model.get("cost_phys_initial", None) if self.use_physical_loss else None
        )
        self.cost_phys_warmup_epochs = cfg.model.get("cost_phys_warmup_epochs", 0)
        self.phys_monitor_start_epoch = (
            int(self.phys_delay_epochs or 0) + int(self.cost_phys_warmup_epochs or 0)
            if self.use_physical_loss
            else 0
        )
        if not self.use_physical_loss:
            has_phys_schedule = (
                cfg.model.get("cost_phys", 0.0) not in (None, 0, 0.0)
                or cfg.model.get("cost_phys_initial", None) not in (None, 0, 0.0)
                or cfg.model.get("cost_phys_warmup_epochs", 0) not in (0, None)
                or cfg.model.get("phys_delay_epochs", 0) not in (0, None)
            )
            if has_phys_schedule:
                warnings.warn(
                    "use_physical_loss=False but physical schedule/config values are set; these values are ignored.",
                    PossibleUserWarning,
                )

        # Apply affine normalization to balance loss scales
        do_affine = (
            cfg.model.get("affine_combine_costs", False) or not self.use_physical_loss
        )
        if do_affine:
            total_cost = sum([v for v in self.costs.values()])
            self.costs = {k: v / total_cost for k, v in self.costs.items()}
            if self.use_physical_loss and self.cost_phys_initial is not None:
                # Keep warmup interpolation in the same (possibly affine-normalized) space.
                # Otherwise cost_phys_current can jump high at delay start and then decrease.
                self.cost_phys_initial = self.cost_phys_initial / total_cost

        # Store final cost_phys after normalization
        self.cost_phys_final = self.costs["loss_phys"]
        if (
            self.use_physical_loss
            and self.cost_phys_initial is not None
            and self.cost_phys_warmup_epochs > 0
            and self.cost_phys_initial > self.cost_phys_final
        ):
            warnings.warn(
                "cost_phys_initial > cost_phys_final; warmup will decrease instead of increase.",
                PossibleUserWarning,
            )

        # Precompute physical loss constants once (avoid hot-path cfg lookups and mask rebuilds)
        if self.use_physical_loss:
            self.phys_target_r = cfg.model.get("target_r", 1.9)
            self.phys_weight_r = cfg.model.get("weight_r", 1.0)
            self.phys_target_distortion = cfg.model.get("target_distortion", 0.0)
            self.phys_weight_distortion = cfg.model.get("weight_distortion", 1.0)
            # Species type masks: fixed for the whole training run (chemical_symbols[1:101])
            # Registered as buffers so they move to the correct device automatically.
            _K = 100  # NUM_ATOMIC_TYPES
            _species_list = chemical_symbols[1 : _K + 1]
            _mask_o, _mask_na, _mask_tm = _get_type_masks(_species_list)
            self.register_buffer("phys_mask_o", _mask_o, persistent=False)
            self.register_buffer("phys_mask_na", _mask_na, persistent=False)
            self.register_buffer("phys_mask_tm", _mask_tm, persistent=False)

        model: CSPNet = hydra.utils.instantiate(
            self.cfg.vectorfield, _convert_="partial"
        )
        # Model of the vector field.
        cspnet = ProjectedConjugatedCSPNet(
            cspnet=model,
            manifold_getter=self.manifold_getter,
            lattice_affine_stats=get_affine_stats(
                cfg.data.dataset_name, self.manifold_getter.lattice_manifold
            ),
            coord_affine_stats=get_affine_stats(
                cfg.data.dataset_name, self.manifold_getter.coord_manifold
            ),
        )
        if cfg.optim.get("ema_decay", None) is None:
            self.model = cspnet
        else:
            self.model = EMA(
                cspnet,
                cfg.optim.ema_decay,
            )

        # use separate metric instance for train, val and test step
        # to ensure a proper reduction over the epoch
        self.train_metrics = nn.ModuleDict(
            {
                "loss": MeanMetric(),
                "loss_a": MeanMetric(),
                "loss_f": MeanMetric(),
                "loss_l": MeanMetric(),
                "loss_ce": MeanMetric(),
                "loss_phys": MeanMetric(),
                "unscaled_loss_a": MeanMetric(),
                "unscaled_loss_f": MeanMetric(),
                "unscaled_loss_l": MeanMetric(),
                "unscaled_loss_ce": MeanMetric(),
                "unscaled_loss_phys": MeanMetric(),
                "unscaled_loss_r": MeanMetric(),
                "unscaled_loss_distortion": MeanMetric(),
            }
        )
        self.val_metrics = nn.ModuleDict(
            {
                "loss": MeanMetric(),
                "loss_a": MeanMetric(),
                "loss_f": MeanMetric(),
                "loss_l": MeanMetric(),
                "loss_ce": MeanMetric(),
                "loss_phys": MeanMetric(),
                "unscaled_loss_a": MeanMetric(),
                "unscaled_loss_f": MeanMetric(),
                "unscaled_loss_l": MeanMetric(),
                "unscaled_loss_ce": MeanMetric(),
                "unscaled_loss_phys": MeanMetric(),
                "unscaled_loss_r": MeanMetric(),
                "unscaled_loss_distortion": MeanMetric(),
                "cost_phys_current": MeanMetric(),
            }
        )
        self.test_metrics = nn.ModuleDict(
            {
                "loss": MeanMetric(),
                "loss_a": MeanMetric(),
                "loss_f": MeanMetric(),
                "loss_l": MeanMetric(),
                "loss_ce": MeanMetric(),
                "loss_phys": MeanMetric(),
                "unscaled_loss_a": MeanMetric(),
                "unscaled_loss_f": MeanMetric(),
                "unscaled_loss_l": MeanMetric(),
                "unscaled_loss_ce": MeanMetric(),
                "unscaled_loss_phys": MeanMetric(),
                "unscaled_loss_r": MeanMetric(),
                "unscaled_loss_distortion": MeanMetric(),
                "nll": MeanMetric(),
            }
        )
        # for logging best so far validation accuracy
        self.val_metrics_best = nn.ModuleDict(
            {
                "loss": MinMetric(),
                "loss_a": MinMetric(),
                "loss_f": MinMetric(),
                "loss_l": MinMetric(),
                "loss_ce": MinMetric(),
                "loss_phys": MinMetric(),
                "unscaled_loss_a": MinMetric(),
                "unscaled_loss_f": MinMetric(),
                "unscaled_loss_l": MinMetric(),
                "unscaled_loss_ce": MinMetric(),
                "unscaled_loss_phys": MinMetric(),
                "unscaled_loss_r": MinMetric(),
                "unscaled_loss_distortion": MinMetric(),
            }
        )
        if self.cfg.val.compute_nll:
            self.val_metrics["nll"] = MeanMetric()
            self.val_metrics_best["nll"] = MinMetric()

    @staticmethod
    def _annealing_schedule(
        t: torch.Tensor, slope: float, intercept: float
    ) -> torch.Tensor:
        return slope * torch.nn.functional.relu(t - intercept) + 1.0

    def _shift_lattice_prior(self, x0: torch.Tensor, dims) -> torch.Tensor:
        """Shift x0's lattice slice from N(0,1) to N(data_mean, 1).

        For the non_symmetric manifold the random prior is N(0,I) in raw
        Angstrom space, but real SIB lattice matrices have a diagonal of
        ~[6, 5, 16] Å.  The resulting near-zero-diagonal matrices at t≈0
        are near-singular, collapsing the interplanar spacing and causing
        radius_graph_pbc to find no neighbours.  Shifting the prior mean
        to match the training-data mean (loaded as lat_x_t_mean in the
        architecture) prevents this without any train/inference mismatch.
        """
        if self.manifold_getter.lattice_manifold != "non_symmetric":
            return x0
        inner = self.model.model if hasattr(self.model, "model") else self.model
        lat_mean = getattr(inner, "lat_x_t_mean", None)
        if lat_mean is None:
            return x0
        x0 = x0.clone()
        lat_start = dims.a + dims.f
        x0[:, lat_start:] = x0[:, lat_start:] + lat_mean.reshape(-1).to(x0)
        return x0

    @torch.no_grad()
    def sample(
        self,
        batch: Data,
        x0: torch.Tensor = None,
        num_steps: int = 1_000,
        entire_traj: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            x1,
            manifold,
            a_manifold,
            f_manifold,
            l_manifold,
            dims,
            mask_a_or_f,
        ) = self.manifold_getter(
            batch.batch,
            batch.atom_types,
            batch.frac_coords,
            batch.lengths,
            batch.angles,
            split_manifold=True,
        )
        if x0 is None:
            if self.cfg.base_distribution_from_data:
                x0 = self.manifold_getter(
                    batch.batch,
                    batch.atom_types_initial,
                    batch.frac_coords_initial,
                    batch.lengths_initial,
                    batch.angles_initial,
                    split_manifold=True,
                )[0]
            else:
                x0 = manifold.random(*x1.shape, dtype=x1.dtype, device=x1.device)
                x0 = self._shift_lattice_prior(x0, dims)
        else:
            x0 = x0.to(x1)

        return self.finish_sampling(
            x0=x0,
            manifold=manifold,
            a_manifold=a_manifold,
            f_manifold=f_manifold,
            l_manifold=l_manifold,
            dims=dims,
            num_atoms=batch.num_atoms,
            node2graph=batch.batch,
            mask_a_or_f=mask_a_or_f,
            num_steps=num_steps,
            entire_traj=entire_traj,
        )

    @torch.no_grad()
    def gen_sample(
        self,
        node2graph: torch.LongTensor,
        dim_coords: int,
        x0: torch.Tensor = None,
        num_steps: int = 1_000,
        entire_traj: bool = False,
        return_x0: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[
            torch.Tensor
            | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            torch.Tensor,
        ]
    ):
        (
            shape,
            manifold,
            a_manifold,
            f_manifold,
            l_manifold,
            dims,
            mask_a_or_f,
        ) = self.manifold_getter.from_empty_batch(
            node2graph, dim_coords, split_manifold=True
        )
        num_atoms = self.manifold_getter._get_num_atoms(mask_a_or_f)

        if x0 is None:
            assert (
                not self.cfg.base_distribution_from_data
            ), "Need to sample from the base distribution"
            x0 = manifold.random(*shape, device=node2graph.device)
            x0 = self._shift_lattice_prior(x0, dims)
        else:
            x0 = x0.to(device=node2graph.device)

        sample_out = self.finish_sampling(
            x0=x0,
            manifold=manifold,
            a_manifold=a_manifold,
            f_manifold=f_manifold,
            l_manifold=l_manifold,
            dims=dims,
            num_atoms=num_atoms,
            node2graph=node2graph,
            mask_a_or_f=mask_a_or_f,
            num_steps=num_steps,
            entire_traj=entire_traj,
        )
        if return_x0:
            return sample_out, x0
        return sample_out

    @torch.no_grad()
    def pred_sample(
        self,
        node2graph: torch.LongTensor,
        atom_types: torch.LongTensor,
        dim_coords: int,
        x0: torch.Tensor = None,
        num_steps: int = 1_000,
        entire_traj: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            shape,
            manifold,
            a_manifold,
            f_manifold,
            l_manifold,
            dims,
            mask_a_or_f,
        ) = self.manifold_getter.from_only_atom_types(
            node2graph, atom_types, dim_coords, split_manifold=True
        )
        num_atoms = self.manifold_getter._get_num_atoms(mask_a_or_f)

        if x0 is None:
            assert (
                not self.cfg.base_distribution_from_data
            ), "Need to sample from the base distribution"
            x0 = manifold.random(*shape, device=node2graph.device)
            x0 = self._shift_lattice_prior(x0, dims)
        else:
            x0 = x0.to(device=node2graph.device)

        return self.finish_sampling(
            x0=x0,
            manifold=manifold,
            a_manifold=a_manifold,
            f_manifold=f_manifold,
            l_manifold=l_manifold,
            dims=dims,
            num_atoms=num_atoms,
            node2graph=node2graph,
            mask_a_or_f=mask_a_or_f,
            num_steps=num_steps,
            entire_traj=entire_traj,
        )

    @torch.no_grad()
    def finish_sampling(
        self,
        x0: torch.Tensor,
        manifold: VMapManifolds,
        a_manifold: VMapManifolds,
        f_manifold: VMapManifolds,
        l_manifold: VMapManifolds,
        dims: Dims,
        num_atoms: torch.LongTensor,
        node2graph: torch.LongTensor,  # aka batch.batch
        mask_a_or_f: torch.BoolTensor,
        num_steps: int,
        entire_traj: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        vecfield = partial(
            self.vecfield,
            num_atoms=num_atoms,
            node2graph=node2graph,
            dims=dims,
            mask_a_or_f=mask_a_or_f,
        )

        compute_traj_velo_norms = self.cfg.integrate.get(
            "compute_traj_velo_norms", False
        )

        c = self.cfg.integrate.get("inference_anneal_slope", 0.0)
        b = self.cfg.integrate.get("inference_anneal_offset", 0.0)

        anneal_types = self.cfg.integrate.get("inference_anneal_types", False)
        anneal_coords = self.cfg.integrate.get("inference_anneal_coords", True)
        anneal_lattice = self.cfg.integrate.get("inference_anneal_lattice", False)

        def scheduled_fn_to_integrate(
            t: torch.Tensor, x: torch.Tensor, cond: torch.Tensor | None = None
        ) -> torch.Tensor:
            anneal_factor = self._annealing_schedule(t, c, b)
            out = vecfield(
                t=torch.atleast_2d(t),
                x=torch.atleast_2d(x),
                manifold=manifold,
                cond=torch.atleast_2d(cond) if isinstance(cond, torch.Tensor) else cond,
            )
            if anneal_types:
                out[:, : dims.a].mul_(anneal_factor)
            if anneal_coords:
                out[:, dims.a : -dims.l].mul_(anneal_factor)
            if anneal_lattice:
                out[:, -dims.l :].mul_(anneal_factor)
            return out

        if self.cfg.model.get("self_cond", False):
            x1 = projx_cond_integrator_return_last(
                manifold,
                scheduled_fn_to_integrate,
                x0,
                t=torch.linspace(0, 1, num_steps + 1).to(x0.device),
                method=self.cfg.integrate.get("method", "euler"),
                projx=True,
                local_coords=False,
                pbar=True,
            )
            return x1

        elif entire_traj or compute_traj_velo_norms:
            xs, vs = projx_integrator(
                manifold,
                scheduled_fn_to_integrate,
                x0,
                t=torch.linspace(0, 1, num_steps + 1).to(x0.device),
                method=self.cfg.integrate.get("method", "euler"),
                projx=True,
                pbar=True,
            )
        else:
            x1 = projx_integrator_return_last(
                manifold,
                scheduled_fn_to_integrate,
                x0,
                t=torch.linspace(0, 1, num_steps + 1).to(x0.device),
                method=self.cfg.integrate.get("method", "euler"),
                projx=True,
                local_coords=False,
                pbar=True,
            )
            return x1

        export_traj_vs = self.cfg.integrate.get("export_traj_vs", False)

        if compute_traj_velo_norms:
            s = 0
            e = dims.a
            norm_a = a_manifold.inner(
                xs[..., s:e], vs[..., s:e], vs[..., s:e], data_in_dim=1
            )

            s = e
            e += dims.f
            norm_f = f_manifold.inner(
                xs[..., s:e], vs[..., s:e], vs[..., s:e], data_in_dim=1
            )

            s = e
            e += dims.l
            norm_l = l_manifold.inner(
                xs[..., s:e], vs[..., s:e], vs[..., s:e], data_in_dim=1
            )

        if entire_traj and compute_traj_velo_norms and export_traj_vs:
            return xs, vs, norm_a, norm_f, norm_l
        elif entire_traj and compute_traj_velo_norms:
            return xs, norm_a, norm_f, norm_l
        elif entire_traj and not compute_traj_velo_norms and export_traj_vs:
            return xs, vs
        elif entire_traj and not compute_traj_velo_norms:
            return xs
        elif not entire_traj and compute_traj_velo_norms:
            return xs[0], norm_a, norm_f, norm_l
        else:
            # this should happen due to logic above
            return xs[0]

    @torch.no_grad()
    def compute_exact_loglikelihood(
        self,
        batch: Data,
        stage: str,
        t1: float = 1.0,
        return_projx_error: bool = False,
        num_steps: int = 1_000,
    ):
        """Computes the negative log-likelihood of a batch of data."""
        x1, manifold, dims, mask_a_or_f = self.manifold_getter(
            batch.batch,
            batch.atom_types,
            batch.frac_coords,
            batch.lengths,
            batch.angles,
            split_manifold=False,
        )
        dim = sum(dims)

        nfe = [0]

        div_mode = self.cfg.integrate.get(
            "div_mode", "rademacher"
        )  # alternative: exact

        v = None
        if div_mode == "rademacher":
            v = torch.randint(low=0, high=2, size=x1.shape).to(x1) * 2 - 1

        vecfield = partial(
            self.vecfield,
            num_atoms=batch.num_atoms,
            node2graph=batch.batch,
            dims=dims,
            mask_a_or_f=mask_a_or_f,
        )

        def odefunc(t, tensor):
            nfe[0] += 1
            t = t.to(tensor)
            x = tensor[..., :dim]
            l_vecfield = lambda x: vecfield(
                t=torch.atleast_2d(t), x=torch.atleast_2d(x), manifold=manifold
            )
            dx, div = output_and_div(l_vecfield, x, v=v, div_mode=div_mode)

            if hasattr(manifold, "logdetG"):
                corr = jvp(manifold.logdetG, (x,), (dx,))[1]
                div = div + 0.5 * corr.to(div)

            div = div.reshape(-1, 1)
            del t, x
            return torch.cat([dx, div], dim=-1)

        # Solve ODE on the product manifold of data manifold x euclidean.
        prod_manis = [
            ProductManifold((m, dim), (Euclidean(), 1)) for m in manifold.manifolds
        ]
        product_man = VMapManifolds(prod_manis)
        state1 = torch.cat([x1, torch.zeros_like(x1[..., :1])], dim=-1)

        with torch.no_grad():
            state0 = projx_integrator_return_last(
                product_man,
                odefunc,
                state1,
                t=torch.linspace(t1, 0, num_steps + 1).to(x1),
                method=self.cfg.integrate.get("method", "euler"),
                projx=True,
                local_coords=False,
                pbar=True,
            )

        # log number of function evaluations
        # self.log(
        #     f"{stage}/nfe",
        #     float(nfe[0]),
        #     prog_bar=True,
        #     logger=True,
        #     batch_size=batch.batch_size,
        # )

        x0, logdetjac = state0[..., :dim], state0[..., -1]

        x0_ = x0
        x0 = manifold.projx(x0)

        # log how close the final solution is to the manifold.
        integ_error = (x0[..., :dim] - x0_[..., :dim]).abs().max()
        # self.log(f"{stage}/integ_error", integ_error, batch_size=batch.batch_size)

        logp0 = manifold.base_logprob(x0)
        logp1 = logp0 + logdetjac

        if self.cfg.get("normalize_loglik", True):
            logp1 = logp1 / batch.num_atoms

        # Mask out those that left the manifold
        masked_logp1 = logp1
        if isinstance(manifold, (SPDGivenN, SPDNonIsotropicRandom)):
            mask = integ_error < 1e-5
            # self.log(
            #     f"{stage}/frac_within_manifold",
            #     mask.sum() / mask.nelement(),
            #     batch_size=batch.batch_size,
            # )
            masked_logp1 = logp1[mask]

        if return_projx_error:
            return logp1, integ_error
        else:
            return masked_logp1

    def loss_fn(self, batch: Data, *args, **kwargs) -> dict[str, torch.Tensor]:
        return self.rfm_loss_fn(batch, *args, **kwargs)

    def rfm_loss_fn(
        self, batch: Data, x0: torch.Tensor = None
    ) -> dict[str, torch.Tensor]:
        (
            x1,
            manifold,
            a_manifold,
            f_manifold,
            l_manifold,
            dims,
            mask_a_or_f,
        ) = self.manifold_getter(
            batch.batch,
            batch.atom_types,
            batch.frac_coords,
            batch.lengths,
            batch.angles,
            split_manifold=True,
        )
        if x0 is None:
            if self.cfg.base_distribution_from_data:
                x0 = self.manifold_getter(
                    batch.batch,
                    batch.atom_types_initial,
                    batch.frac_coords_initial,
                    batch.lengths_initial,
                    batch.angles_initial,
                    split_manifold=True,
                )[0]
            else:
                x0 = manifold.random(*x1.shape, dtype=x1.dtype, device=x1.device)
                x0 = self._shift_lattice_prior(x0, dims)

        vecfield = partial(
            self.vecfield,
            num_atoms=batch.num_atoms,
            node2graph=batch.batch,
            dims=dims,
            mask_a_or_f=mask_a_or_f,
        )

        N = x1.shape[0]

        t = torch.rand(N, dtype=x1.dtype, device=x1.device).reshape(-1, 1)

        x1 = manifold.projx(x1)

        x_t, u_t = manifold.cond_u(x0, x1, t)
        x_t = x_t.reshape(N, x0.shape[-1])
        u_t = u_t.reshape(N, x0.shape[-1])

        # this projects out the mean from the tangent vectors
        # our model cannot predict it, so keeping it in inflates the loss
        u_t = manifold.proju(x_t, u_t)

        cond = None
        if self.cfg.model.self_cond:
            with torch.no_grad():
                if torch.rand((1)) < 0.5:
                    cond = projx_integrate_xt_to_x1(
                        manifold,
                        lambda t, x: vecfield(
                            t=torch.atleast_2d(t),
                            x=torch.atleast_2d(x),
                            manifold=manifold,
                        ),
                        x_t,
                        t,
                    ).detach_()

        u_t_pred = vecfield(t=t, x=x_t, manifold=manifold, cond=cond)
        diff = u_t_pred - u_t

        max_num_atoms = mask_a_or_f.size(-1)
        dim_a_per_atom = dims.a / max_num_atoms
        dim_f_per_atom = dims.f / max_num_atoms

        x1_pred_t = None
        if self.costs["loss_ce"] > 0.0:
            x1_pred_t = projx_integrate_xt_to_x1(
                manifold,
                None,  # already computed velocity
                x_t,
                t,
                u_t_pred,
            )
            a1_pred_t = x1_pred_t[:, : dims.a].reshape(N * max_num_atoms, -1)
            a1 = x1[:, : dims.a].reshape(N * max_num_atoms, -1)
            if self.manifold_getter.atom_type_manifold == "analog_bits":
                loss_ce = torch.einsum("bi,bi->b", a1_pred_t, a1).reshape(
                    N, max_num_atoms
                )
                loss_ce = torch.nn.functional.logsigmoid(loss_ce) * mask_a_or_f
            elif self.manifold_getter.atom_type_manifold == "simplex":
                a1 = self.manifold_getter._inverse_atomic_one_hot(a1)
                loss_ce = torch.nn.functional.cross_entropy(
                    a1_pred_t,
                    a1,
                    reduce=False,
                ).reshape(N, max_num_atoms)
                loss_ce = loss_ce * mask_a_or_f
            else:
                raise ValueError(
                    f"{self.manifold_getter.atom_type_manifold=} cannot do cross entropy"
                )
            loss_ce = (loss_ce.sum(dim=-1) / mask_a_or_f.sum(dim=-1)).mean()
        else:
            loss_ce = torch.Tensor([0.0]).squeeze().to(diff)

        s = 0
        e = dims.a
        loss_a = (
            a_manifold.inner(x_t[:, s:e], diff[:, s:e], diff[:, s:e]).mean()
            / dim_a_per_atom
        )  # per dim, already per atom

        s = e
        e += dims.f
        loss_f = (
            f_manifold.inner(x_t[:, s:e], diff[:, s:e], diff[:, s:e]).mean()
            / dim_f_per_atom
        )  # per dim, already per atom

        s = e
        e += dims.l
        loss_l = (
            l_manifold.inner(x_t[:, s:e], diff[:, s:e], diff[:, s:e]).mean() / dims.l
        )  # per dim

        loss_phys = torch.tensor(0.0, device=x1.device)
        loss_r = torch.tensor(0.0, device=x1.device)
        loss_dist = torch.tensor(0.0, device=x1.device)

        # Dynamic cost_phys scheduling
        current_cost_phys = self.costs["loss_phys"]
        if (
            self.use_physical_loss
            and self.cost_phys_initial is not None
            and self.current_epoch >= self.phys_delay_epochs
        ):
            # Linear warmup from initial to final
            epochs_since_start = self.current_epoch - self.phys_delay_epochs
            if epochs_since_start < self.cost_phys_warmup_epochs:
                alpha = epochs_since_start / self.cost_phys_warmup_epochs
                current_cost_phys = self.cost_phys_initial + alpha * (
                    self.cost_phys_final - self.cost_phys_initial
                )
            else:
                current_cost_phys = self.cost_phys_final

        is_phys_active = (
            self.use_physical_loss
            and current_cost_phys > 0.0
            and self.current_epoch >= self.phys_delay_epochs
        )

        if is_phys_active:
            if x1_pred_t is None:
                x1_pred_t = projx_integrate_xt_to_x1(manifold, None, x_t, t, u_t_pred)
            (
                atom_types_pred,
                frac_coords_pred,
                lattices_pred,
            ) = self.manifold_getter.flatrep_to_crystal(x1_pred_t, dims, mask_a_or_f)

            # atom-type probabilities: simplex → softmax; null_manifold → already one-hot
            if self.manifold_getter.atom_type_manifold == "simplex":
                species_probs = atom_types_pred.softmax(dim=-1)
            else:
                species_probs = atom_types_pred

            # Convert sparse [total_atoms, K] → dense [B, max_N, K] using the padding mask.
            # mask_a_or_f: [B, max_N], True for real atoms.
            B_phys, max_N = mask_a_or_f.shape
            K = species_probs.shape[-1]
            frac_dense = torch.zeros(B_phys, max_N, 3, device=x1.device, dtype=x1.dtype)
            probs_dense = torch.zeros(
                B_phys, max_N, K, device=x1.device, dtype=x1.dtype
            )
            frac_dense[mask_a_or_f] = frac_coords_pred
            probs_dense[mask_a_or_f] = species_probs

            # Fully-vectorized: no Python loop over structures
            loss_phys, loss_r, loss_dist = descriptor_guidance_loss_batched(
                lattices_pred,
                frac_dense,
                probs_dense,
                mask_a_or_f,
                self.phys_mask_na,
                self.phys_mask_tm,
                self.phys_mask_o,
                target_r=self.phys_target_r,
                weight_r=self.phys_weight_r,
                target_distortion=self.phys_target_distortion,
                weight_distortion=self.phys_weight_distortion,
            )

        raw_losses = {
            "loss_a": loss_a,
            "loss_f": loss_f,
            "loss_l": loss_l,
            "loss_ce": loss_ce,
            "loss_phys": loss_phys,
        }

        # Simple weighted sum with dynamic cost_phys
        phys_weight = current_cost_phys if is_phys_active else 0.0
        scaled = {
            "loss_a": self.costs["loss_a"] * loss_a,
            "loss_f": self.costs["loss_f"] * loss_f,
            "loss_l": self.costs["loss_l"] * loss_l,
            "loss_ce": self.costs["loss_ce"] * loss_ce,
            "loss_phys": phys_weight * loss_phys,
        }
        loss = sum(scaled.values())

        result = {
            "loss": loss,
            **scaled,
            "unscaled/loss_a": loss_a,
            "unscaled/loss_f": loss_f,
            "unscaled/loss_l": loss_l,
            "unscaled/loss_ce": loss_ce,
            "unscaled/loss_phys": loss_phys,
            "unscaled/loss_r": loss_r,
            "unscaled/loss_distortion": loss_dist,
            "cost_phys_current": torch.tensor(phys_weight, device=loss_a.device),
        }
        return result

    def training_step(self, batch: Data, batch_idx: int):
        loss_dict = self.loss_fn(batch)

        if torch.isfinite(loss_dict["loss"]):
            # log train metrics
            for k, v in loss_dict.items():
                self.log(
                    f"train/{k}",
                    v,
                    batch_size=batch.batch_size,
                )
                metric_key = k.replace("/", "_")
                if metric_key in self.train_metrics:
                    self.train_metrics[metric_key].update(v)
        else:
            # skip step if loss is NaN.
            print(f"Skipping iteration because loss is {loss_dict['loss'].item()}.")
            return None

        # we can return here dict with any tensors
        # and then read it in some callback or in `training_epoch_end()` below
        # remember to always return loss from `training_step()` or else backpropagation will fail!
        return loss_dict

    def training_epoch_end(self, outputs: list[Any]):
        # `outputs` is a list of dicts returned from `training_step()`
        for train_metric in self.train_metrics.values():
            train_metric.reset()

    def shared_eval_step(
        self,
        batch: Data,
        batch_idx: int,
        stage: Literal["val", "test"],
        compute_loss: bool,
        compute_nll: bool,
    ) -> dict[str, torch.Tensor]:
        if stage not in ["val", "test"]:
            raise ValueError("stage must be 'val' or 'test'.")
        metrics = getattr(self, f"{stage}_metrics")
        out = {}

        if compute_loss:
            with torch.enable_grad():
                loss_dict = self.loss_fn(batch)

            # Detach tensors to prevent memory leaks since we forced gradient calculation
            loss_dict = {
                k: (v.detach() if isinstance(v, torch.Tensor) else v)
                for k, v in loss_dict.items()
            }

            for k, v in loss_dict.items():
                self.log(
                    f"{stage}/{k}",
                    v,
                    on_epoch=True,
                    prog_bar=True,
                    batch_size=batch.batch_size,
                    sync_dist=True,
                )
                metric_key = k.replace("/", "_")
                if metric_key in metrics:
                    metrics[metric_key].update(v)
            out.update(loss_dict)

        if compute_nll:
            nll_dict = {}
            logprob = self.compute_exact_loglikelihood(
                batch,
                stage,
                num_steps=self.cfg.integrate.get("num_steps", 1_000),
            )
            nll = -logprob.mean()
            nll_dict[f"{stage}/nll"] = nll
            nll_dict[f"{stage}/nll_num_steps"] = self.cfg.integrate.num_steps
            # self.log(
            #     f"{stage}/nll",
            #     nll,
            #     prog_bar=True,
            #     batch_size=batch.batch_size,
            # )
            # self.log(
            #     f"{stage}/nll_num_steps",
            #     self.cfg.integrate.num_steps,
            #     prog_bar=True,
            #     batch_size=batch.batch_size,
            # )
            self.logger.log_metrics(nll_dict, step=self.global_step)
            metrics["nll"].update(nll)
            out.update(nll_dict)

        return out

    def compute_reconstruction(
        self,
        batch: Data,
        num_steps: int = 1_000,
    ) -> dict[str, torch.Tensor | Data]:
        *_, dims, mask_a_or_f = self.manifold_getter(
            batch.batch,
            batch.atom_types,
            batch.frac_coords,
            batch.lengths,
            batch.angles,
            split_manifold=False,
        )
        if self.cfg.base_distribution_from_data:
            x0 = self.manifold_getter(
                batch.batch,
                batch.atom_types_initial,
                batch.frac_coords_initial,
                batch.lengths_initial,
                batch.angles_initial,
                split_manifold=True,
            )[0]
        else:
            x0 = None

        if self.cfg.integrate.get("compute_traj_velo_norms", False):
            recon, norms_a, norms_f, norms_l = self.sample(
                batch, num_steps=num_steps, x0=x0
            )
            norms = {"norms_a": norms_a, "norms_f": norms_f, "norms_l": norms_l}
        else:
            recon = self.sample(batch, num_steps=num_steps, x0=x0)
            norms = {}
        atom_types, frac_coords, lattices = self.manifold_getter.flatrep_to_crystal(
            recon, dims, mask_a_or_f
        )
        lengths, angles = lattices_to_params_shape(lattices)
        out = {
            "atom_types": atom_types,
            "frac_coords": frac_coords,
            "lattices": lattices,
            "lengths": lengths,
            "angles": angles,
            "num_atoms": batch.num_atoms,
            "input_data_batch": batch,
        }
        out.update(norms)
        return out

    def compute_recon_trajectory(
        self,
        batch: Data,
        num_steps: int = 1_000,
    ) -> dict[str, torch.Tensor | Data]:
        *_, dims, mask_a_or_f = self.manifold_getter(
            batch.batch,
            batch.atom_types,
            batch.frac_coords,
            batch.lengths,
            batch.angles,
            split_manifold=False,
        )
        export_traj_vs = self.cfg.integrate.get("export_traj_vs", False)
        if self.cfg.integrate.get("compute_traj_velo_norms", False):
            sample_out = self.sample(batch, num_steps=num_steps, entire_traj=True)
            if export_traj_vs:
                recon, traj_vs, norms_a, norms_f, norms_l = sample_out
            else:
                recon, norms_a, norms_f, norms_l = sample_out
                traj_vs = None
            norms = {"norms_a": norms_a, "norms_f": norms_f, "norms_l": norms_l}
        else:
            sample_out = self.sample(batch, num_steps=num_steps, entire_traj=True)
            if export_traj_vs:
                recon, traj_vs = sample_out
            else:
                recon = sample_out
                traj_vs = None
            norms = {}

        atom_types, frac_coords, lattices = [], [], []
        lengths, angles = [], []
        frac_velocities = []
        for recon_step in recon:
            a, f, l = self.manifold_getter.flatrep_to_crystal(
                recon_step, dims, mask_a_or_f
            )
            lns, angs = lattices_to_params_shape(l)
            atom_types.append(a)
            frac_coords.append(f)
            lattices.append(l)
            lengths.append(lns)
            angles.append(angs)
        if traj_vs is not None:
            max_num_atoms = mask_a_or_f.shape[-1]
            s = dims.a
            e = dims.a + dims.f
            for v_step in traj_vs:
                v_frac_dense = v_step[:, s:e].reshape(-1, max_num_atoms, 3)
                frac_velocities.append(v_frac_dense[mask_a_or_f])
        out = {
            "atom_types": torch.stack(atom_types, dim=0),
            "frac_coords": torch.stack(frac_coords, dim=0),
            "lattices": torch.stack(lattices, dim=0),
            "lengths": torch.stack(lengths, dim=0),
            "angles": torch.stack(angles, dim=0),
            "num_atoms": batch.num_atoms,
            "input_data_batch": batch,
        }
        if frac_velocities:
            out["frac_velocities"] = torch.stack(frac_velocities, dim=0)
        out.update(norms)
        return out

    def compute_generation(
        self,
        batch: Data,
        dim_coords: int = 3,
        num_steps: int = 1_000,
    ) -> dict[str, torch.Tensor | Data]:
        *_, dims, mask_a_or_f = self.manifold_getter.from_empty_batch(
            batch.batch, dim_coords, split_manifold=False
        )

        if self.cfg.base_distribution_from_data:
            x0 = self.manifold_getter(
                batch.batch,
                batch.atom_types_initial,
                batch.frac_coords_initial,
                batch.lengths_initial,
                batch.angles_initial,
                split_manifold=True,
            )[0]
        else:
            x0 = None

        if self.cfg.integrate.get("compute_traj_velo_norms", False):
            recon, norms_a, norms_f, norms_l = self.gen_sample(
                batch.batch,
                dim_coords,
                num_steps=num_steps,
                x0=x0,
                return_x0=False,
            )
            norms = {"norms_a": norms_a, "norms_f": norms_f, "norms_l": norms_l}
        else:
            recon = self.gen_sample(
                batch.batch,
                dim_coords,
                num_steps=num_steps,
                x0=x0,
                return_x0=False,
            )
            norms = {}
        atom_types, frac_coords, lattices = self.manifold_getter.flatrep_to_crystal(
            recon, dims, mask_a_or_f
        )
        lengths, angles = lattices_to_params_shape(lattices)
        out = {
            "atom_types": atom_types,
            "frac_coords": frac_coords,
            "lattices": lattices,
            "lengths": lengths,
            "angles": angles,
            "num_atoms": batch.num_atoms,
            "input_data_batch": batch,
        }
        out.update(norms)
        return out

    def compute_gen_trajectory(
        self,
        batch: Data,
        dim_coords: int = 3,
        num_steps: int = 1_000,
    ) -> dict[str, torch.Tensor | Data]:
        *_, dims, mask_a_or_f = self.manifold_getter.from_empty_batch(
            batch.batch, dim_coords, split_manifold=False
        )

        export_traj_vs = self.cfg.integrate.get("export_traj_vs", False)
        x0 = getattr(batch, "x0", None)
        if isinstance(x0, torch.Tensor) and x0.ndim == 1:
            x0 = x0.unsqueeze(0)
        if self.cfg.integrate.get("compute_traj_velo_norms", False):
            sample_out = self.gen_sample(
                batch.batch,
                dim_coords,
                num_steps=num_steps,
                x0=x0,
                entire_traj=True,
            )
            if export_traj_vs:
                recon, traj_vs, norms_a, norms_f, norms_l = sample_out
            else:
                recon, norms_a, norms_f, norms_l = sample_out
                traj_vs = None
            norms = {"norms_a": norms_a, "norms_f": norms_f, "norms_l": norms_l}
        else:
            sample_out = self.gen_sample(
                batch.batch, dim_coords, num_steps=num_steps, x0=x0, entire_traj=True
            )
            if export_traj_vs:
                recon, traj_vs = sample_out
            else:
                recon = sample_out
                traj_vs = None
            norms = {}

        atom_types, frac_coords, lattices = [], [], []
        lengths, angles = [], []
        frac_velocities = []
        for recon_step in recon:
            a, f, l = self.manifold_getter.flatrep_to_crystal(
                recon_step, dims, mask_a_or_f
            )
            lns, angs = lattices_to_params_shape(l)
            atom_types.append(a)
            frac_coords.append(f)
            lattices.append(l)
            lengths.append(lns)
            angles.append(angs)
        if traj_vs is not None:
            max_num_atoms = mask_a_or_f.shape[-1]
            s = dims.a
            e = dims.a + dims.f
            for v_step in traj_vs:
                v_frac_dense = v_step[:, s:e].reshape(-1, max_num_atoms, 3)
                frac_velocities.append(v_frac_dense[mask_a_or_f])
        out = {
            "atom_types": torch.stack(atom_types, dim=0),
            "frac_coords": torch.stack(frac_coords, dim=0),
            "lattices": torch.stack(lattices, dim=0),
            "lengths": torch.stack(lengths, dim=0),
            "angles": torch.stack(angles, dim=0),
            "num_atoms": batch.num_atoms,
            "input_data_batch": batch,
        }
        if frac_velocities:
            out["frac_velocities"] = torch.stack(frac_velocities, dim=0)
        out.update(norms)
        return out

    def compute_prediction(
        self,
        batch: Data,
        dim_coords: int = 3,
        num_steps: int = 1_000,
    ) -> dict[str, torch.Tensor | Data]:
        *_, dims, mask_a_or_f = self.manifold_getter.from_only_atom_types(
            batch.batch, batch.atom_types, dim_coords, split_manifold=False
        )
        if self.cfg.integrate.get("compute_traj_velo_norms", False):
            recon, norms_a, norms_f, norms_l = self.pred_sample(
                batch.batch, batch.atom_types, dim_coords, num_steps=num_steps
            )
            norms = {"norms_a": norms_a, "norms_f": norms_f, "norms_l": norms_l}
        else:
            recon = self.pred_sample(
                batch.batch, batch.atom_types, dim_coords, num_steps=num_steps
            )
            norms = {}
        atom_types, frac_coords, lattices = self.manifold_getter.flatrep_to_crystal(
            recon, dims, mask_a_or_f
        )
        lengths, angles = lattices_to_params_shape(lattices)
        out = {
            "atom_types": atom_types,
            "frac_coords": frac_coords,
            "lattices": lattices,
            "lengths": lengths,
            "angles": angles,
            "num_atoms": batch.num_atoms,
            "input_data_batch": batch,
        }
        out.update(norms)
        return out

    def validation_step(self, batch: Data, batch_idx: int):
        return self.shared_eval_step(
            batch,
            batch_idx,
            stage="val",
            compute_loss=True,
            compute_nll=self.cfg.val.compute_nll,
        )

    def validation_epoch_end(self, outputs: list[Any]):
        out = {}
        for key, val_metric in self.val_metrics.items():
            val_metric_value = (
                val_metric.compute()
            )  # get val accuracy from current epoch
            if key in self.val_metrics_best:
                # Skip updating physics best metrics only when physics is enabled but not started.
                is_phys_metric = key in [
                    "unscaled_loss_r",
                    "unscaled_loss_distortion",
                    "loss_phys",
                    "unscaled_loss_phys",
                ]
                skip_phys_best = (
                    self.use_physical_loss
                    and is_phys_metric
                    and self.current_epoch < self.phys_delay_epochs
                )
                if not skip_phys_best:
                    val_metric_best = self.val_metrics_best[key]
                    val_metric_best.update(val_metric_value)
                    self.log(
                        f"val/best/{key}",
                        val_metric_best.compute(),
                        on_epoch=True,
                        prog_bar=True,
                        sync_dist=True,
                    )
            val_metric.reset()
            out[key] = val_metric_value

        if "loss" in out:
            warm_mode = self.use_physical_loss and self.phys_monitor_start_epoch > 0
            loss_postwarm = out["loss"]
            loss_prewarm = out["loss"]
            if warm_mode:
                if self.current_epoch < self.phys_monitor_start_epoch:
                    # Before monitor-start (delay + warmup), keep post-warm metric large but decreasing.
                    # This prevents early stopping/checkpoint selection from consuming patience too early.
                    loss_postwarm = torch.tensor(
                        1e6 + float(self.phys_monitor_start_epoch - self.current_epoch),
                        device=out["loss"].device,
                    )
                else:
                    # After monitor-start, keep pre-warm metric large and increasing.
                    # This freezes the pre-warm best checkpoint to epochs before monitor-start.
                    loss_prewarm = torch.tensor(
                        1e6
                        + float(self.current_epoch - self.phys_monitor_start_epoch + 1),
                        device=out["loss"].device,
                    )
            self.log(
                "val/loss_postwarm",
                loss_postwarm,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
                logger=True,
            )
            self.log(
                "val/loss_prewarm",
                loss_prewarm,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
                logger=True,
            )
            out["loss_postwarm"] = loss_postwarm
            out["loss_prewarm"] = loss_prewarm
        return out

    def test_step(self, batch: Any, batch_idx: int):
        return self.shared_eval_step(
            batch,
            batch_idx,
            stage="test",
            compute_loss=self.cfg.test.get("compute_loss", False),
            compute_nll=self.cfg.test.get("compute_nll", False),
        )

    def test_epoch_end(self, outputs: list[Any]):
        for key, test_metric in self.test_metrics.items():
            metric_value = test_metric.compute()
            self.log(
                f"test/{key}",
                metric_value,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
                logger=True,
            )
            test_metric.reset()

    def predict_step(self, batch: Any, batch_idx: int):
        if not hasattr(batch, "frac_coords"):
            if "null" in self.cfg.model.manifold_getter.atom_type_manifold:
                if self.cfg.integrate.get("entire_traj", False):
                    raise NotImplementedError()
                else:
                    return self.compute_prediction(
                        batch,
                        dim_coords=self.cfg.data.get("dim_coords", 3),
                        num_steps=self.cfg.integrate.get("num_steps", 1_000),
                    )
            else:
                if self.cfg.integrate.get("entire_traj", False):
                    return self.compute_gen_trajectory(
                        batch,
                        dim_coords=self.cfg.data.get("dim_coords", 3),
                        num_steps=self.cfg.integrate.get("num_steps", 1_000),
                    )
                else:
                    return self.compute_generation(
                        batch,
                        dim_coords=self.cfg.data.get("dim_coords", 3),
                        num_steps=self.cfg.integrate.get("num_steps", 1_000),
                    )
        else:
            # not generating or predicting new structures
            if self.cfg.integrate.get("entire_traj", False):
                return self.compute_recon_trajectory(
                    batch,
                    num_steps=self.cfg.integrate.get("num_steps", 1_000),
                )
            else:
                return self.compute_reconstruction(
                    batch,
                    num_steps=self.cfg.integrate.get("num_steps", 1_000),
                )

    def configure_optimizers(self):
        optimizer = hydra.utils.instantiate(
            self.cfg.optim.optimizer,
            params=self.parameters(),
            _convert_="partial",
        )
        if self.cfg.optim.get("lr_scheduler", None) is not None:
            lr_scheduler = hydra.utils.instantiate(
                self.cfg.optim.lr_scheduler,
                optimizer,
            )
            if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                return {
                    "optimizer": optimizer,
                    "lr_scheduler": {
                        "scheduler": lr_scheduler,
                        "interval": "epoch",
                        "monitor": self.cfg.optim.monitor,
                        "frequency": self.cfg.optim.frequency,
                    },
                }
            elif isinstance(lr_scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
                return {
                    "optimizer": optimizer,
                    "lr_scheduler": {
                        "scheduler": lr_scheduler,
                        "interval": self.cfg.optim.interval,
                    },
                }
            else:
                raise NotImplementedError("unsuported lr_scheduler")
        else:
            return {"optimizer": optimizer}
