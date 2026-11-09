# -*- coding: utf-8 -*-
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

Training loss interface integrating differentiable descriptors.
"""
from typing import List, Optional

try:
    import torch
except ImportError:
    torch = None

from .physics_loss import (
    soft_local_distortion_index_batched,
    soft_r_parameter_batched,
)


def descriptor_guidance_loss_batched(
    lattices: "torch.Tensor",
    frac_coords_dense: "torch.Tensor",
    species_probs_dense: "torch.Tensor",
    atom_mask: "torch.Tensor",
    mask_na: "torch.Tensor",
    mask_tm: "torch.Tensor",
    mask_o: "torch.Tensor",
    *,
    target_r: Optional[float] = 1.62,
    weight_r: float = 1.0,
    target_distortion: Optional[float] = None,
    weight_distortion: float = 0.0,
    n_bins: int = 12,
    eps: float = 1e-6,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    """Fully-vectorized batched physical guidance loss (no Python loop).

    All computation is parallelized over the batch dimension B.

    Args:
        lattices:            [B, 3, 3]
        frac_coords_dense:   [B, max_N, 3]  padded fractional coordinates
        species_probs_dense: [B, max_N, K]  padded atom-type probabilities
        atom_mask:           [B, max_N] bool  True = real atom
        mask_na/tm/o:        [K]  precomputed element indicator vectors
    Returns:
        (total_loss, loss_r, loss_distortion) — all scalar tensors.
        Individual component losses are returned for logging; only total_loss
        should be used for backprop.
    """
    if torch is None:
        raise RuntimeError("PyTorch required")

    device, dtype = frac_coords_dense.device, frac_coords_dense.dtype
    zero = torch.zeros(1, device=device, dtype=dtype).squeeze(0)

    loss_r = zero
    if target_r is not None and weight_r != 0:
        r = soft_r_parameter_batched(
            lattices,
            frac_coords_dense,
            species_probs_dense,
            atom_mask,
            mask_na,
            mask_tm,
            n_bins=n_bins,
            eps=eps,
        )  # [B]
        loss_r = weight_r * ((r - target_r) ** 2).mean()

    loss_distortion = zero
    if target_distortion is not None and weight_distortion != 0:
        distort = soft_local_distortion_index_batched(
            lattices,
            frac_coords_dense,
            species_probs_dense,
            atom_mask,
            mask_tm,
            mask_o,
            eps=eps,
        )  # [B]
        loss_distortion = (
            weight_distortion * ((distort - target_distortion) ** 2).mean()
        )

    total = loss_r + loss_distortion
    return total, loss_r, loss_distortion
