# -*- coding: utf-8 -*-
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details.

Differentiable architecture for computing descriptor losses.
"""
from typing import Dict, List, Optional, Tuple, Union

try:
    import torch
except ImportError:
    torch = None

# Default exclusion set for layered-oxide descriptors
DEFAULT_TM_EXCLUDE = ("Na", "O")


def _get_type_masks(
    species_list: List[str],
) -> Tuple[
    Optional["torch.Tensor"], Optional["torch.Tensor"], Optional["torch.Tensor"]
]:
    if torch is None:
        return None, None, None
    K = len(species_list)
    mask_o = torch.zeros(K, dtype=torch.float32)
    mask_na = torch.zeros(K, dtype=torch.float32)
    mask_tm = torch.zeros(K, dtype=torch.float32)
    for k, sym in enumerate(species_list):
        if sym == "O":
            mask_o[k] = 1.0
        elif sym == "Na":
            mask_na[k] = 1.0
        elif sym not in DEFAULT_TM_EXCLUDE:
            mask_tm[k] = 1.0
    return mask_o, mask_na, mask_tm


def soft_r_parameter(
    lattice: "torch.Tensor",
    frac_coords: "torch.Tensor",
    species_probs: "torch.Tensor",
    species_list: List[str],
    n_bins: int = 12,
    sigma_frac: float = 0.08,
    eps: float = 1e-6,
) -> "torch.Tensor":
    if torch is None:
        raise RuntimeError("PyTorch required")
    device, dtype = frac_coords.device, frac_coords.dtype
    mask_o, mask_na, mask_tm = _get_type_masks(species_list)
    if mask_o is None:
        return torch.tensor(float("nan"), device=device, dtype=dtype)
    mask_o = mask_o.to(device=device, dtype=dtype)
    mask_na = mask_na.to(device=device, dtype=dtype)
    mask_tm = mask_tm.to(device=device, dtype=dtype)

    # Compute d_001 plane distance: V / |a x b|
    cross_ab = torch.linalg.cross(lattice[0], lattice[1])
    volume = torch.abs(torch.dot(cross_ab, lattice[2]))
    plane_distance = volume / (torch.norm(cross_ab, p=2) + eps)

    frac_c = frac_coords[:, 2]

    p_o = (species_probs @ mask_o).clamp(0, 1)
    p_na = (species_probs @ mask_na).clamp(0, 1)
    p_tm = (species_probs @ mask_tm).clamp(0, 1)

    bin_edges = torch.linspace(0, 1, n_bins + 1, device=device, dtype=dtype)
    gap_length = (1.0 / n_bins) * plane_distance
    sum_na = torch.zeros(1, device=device, dtype=dtype)
    sum_tm = torch.zeros(1, device=device, dtype=dtype)

    for b in range(n_bins):
        z_lo, z_hi = bin_edges[b], bin_edges[b + 1]
        mid = (z_lo + z_hi) * 0.5
        soft_in = torch.exp(-((frac_c - mid) ** 2) / (2 * sigma_frac**2))
        n_na_b = (p_na * soft_in).sum()
        n_tm_b = (p_tm * soft_in).sum()
        total = n_na_b + n_tm_b + eps
        sum_na = sum_na + gap_length * (n_na_b / total)
        sum_tm = sum_tm + gap_length * (n_tm_b / total)

    r = sum_na / (sum_tm + eps)
    return r.squeeze(0)


def soft_local_distortion_index(
    lattice: "torch.Tensor",
    frac_coords: "torch.Tensor",
    species_probs: "torch.Tensor",
    species_list: List[str],
    eps: float = 1e-6,
) -> "torch.Tensor":
    if torch is None:
        raise RuntimeError("PyTorch required")
    device, dtype = frac_coords.device, frac_coords.dtype
    mask_o, mask_na, mask_tm = _get_type_masks(species_list)
    if mask_tm is None or mask_o is None:
        return torch.tensor(0.0, device=device, dtype=dtype)
    mask_tm = mask_tm.to(device=device, dtype=dtype)
    mask_o = mask_o.to(device=device, dtype=dtype)

    p_tm = (species_probs @ mask_tm).clamp(0, 1)
    p_o = (species_probs @ mask_o).clamp(0, 1)

    N = frac_coords.shape[0]
    delta_frac = frac_coords.unsqueeze(1) - frac_coords.unsqueeze(0)
    delta_frac = delta_frac - torch.round(delta_frac)
    delta_cart = torch.matmul(delta_frac, lattice)
    dist = torch.norm(delta_cart, dim=-1)

    eye = torch.eye(N, device=device, dtype=dtype)
    dist = dist + eye * 1000.0

    score = dist - 100.0 * p_o.unsqueeze(0)
    k = min(6, N - 1)
    if k < 6:
        return torch.tensor(0.0, device=device, dtype=dtype)

    _, topk_idx = torch.topk(score, k, dim=-1, largest=False)
    topk_dist = torch.gather(dist, 1, topk_idx)
    topk_p_o = torch.gather(p_o.unsqueeze(0).expand(N, -1), 1, topk_idx)

    l_bar = topk_dist.mean(dim=-1, keepdim=True)
    d_i = torch.mean(torch.abs(topk_dist - l_bar), dim=-1) / (l_bar.squeeze(-1) + eps)
    w_i = p_tm * topk_p_o.mean(dim=-1)

    sum_w = w_i.sum() + eps
    expected_distortion = (w_i * d_i).sum() / sum_w
    return expected_distortion


# ---------------------------------------------------------------------------
# Fully-vectorized batched variants (no Python for-loop over structures)
# ---------------------------------------------------------------------------


def soft_r_parameter_batched(
    lattices: "torch.Tensor",
    frac_coords_dense: "torch.Tensor",
    species_probs_dense: "torch.Tensor",
    atom_mask: "torch.Tensor",
    mask_na: "torch.Tensor",
    mask_tm: "torch.Tensor",
    n_bins: int = 12,
    sigma_frac: float = 0.08,
    eps: float = 1e-6,
) -> "torch.Tensor":
    """Batched soft R-parameter computation with no Python loop over structures.

    Args:
        lattices:            [B, 3, 3]  lattice matrices
        frac_coords_dense:   [B, max_N, 3]  padded fractional coordinates
        species_probs_dense: [B, max_N, K]  padded atom-type probability vectors
        atom_mask:           [B, max_N]  bool  True = real atom, False = padding
        mask_na:             [K]  precomputed Na indicator vector
        mask_tm:             [K]  precomputed TM indicator vector
    Returns:
        r: [B]  layer-spacing ratio per structure
    """
    device, dtype = frac_coords_dense.device, frac_coords_dense.dtype
    mask_na = mask_na.to(device=device, dtype=dtype)
    mask_tm = mask_tm.to(device=device, dtype=dtype)
    atom_mask_f = atom_mask.to(dtype=dtype)  # [B, max_N]

    # [B] d_001 = V / |a×b|
    cross_ab = torch.linalg.cross(lattices[:, 0, :], lattices[:, 1, :])  # [B, 3]
    volume = torch.abs((cross_ab * lattices[:, 2, :]).sum(-1))  # [B]
    plane_distance = volume / (cross_ab.norm(dim=-1) + eps)  # [B]

    # [B, max_N] soft atom-type probabilities (zero for padded positions)
    p_na = (species_probs_dense @ mask_na).clamp(0, 1) * atom_mask_f  # [B, max_N]
    p_tm = (species_probs_dense @ mask_tm).clamp(0, 1) * atom_mask_f  # [B, max_N]

    frac_c = frac_coords_dense[:, :, 2]  # [B, max_N]

    # Bin midpoints: [n_bins]
    bin_edges = torch.linspace(0, 1, n_bins + 1, device=device, dtype=dtype)
    mids = (bin_edges[:-1] + bin_edges[1:]) * 0.5  # [n_bins]

    # Gaussian soft assignment: [B, max_N, n_bins]
    soft_in = torch.exp(
        -((frac_c.unsqueeze(2) - mids[None, None, :]) ** 2) / (2 * sigma_frac**2)
    )

    # [B, n_bins] weighted counts
    n_na = (p_na.unsqueeze(2) * soft_in).sum(1)  # [B, n_bins]
    n_tm = (p_tm.unsqueeze(2) * soft_in).sum(1)  # [B, n_bins]
    total = n_na + n_tm + eps

    gap_length = (plane_distance / n_bins).unsqueeze(1)  # [B, 1]
    sum_na = (gap_length * (n_na / total)).sum(1)  # [B]
    sum_tm = (gap_length * (n_tm / total)).sum(1)  # [B]

    return sum_na / (sum_tm + eps)  # [B]


def soft_local_distortion_index_batched(
    lattices: "torch.Tensor",
    frac_coords_dense: "torch.Tensor",
    species_probs_dense: "torch.Tensor",
    atom_mask: "torch.Tensor",
    mask_tm: "torch.Tensor",
    mask_o: "torch.Tensor",
    k_neighbors: int = 6,
    eps: float = 1e-6,
) -> "torch.Tensor":
    """Batched soft local distortion index with no Python loop over structures.

    Args:
        lattices:            [B, 3, 3]
        frac_coords_dense:   [B, max_N, 3]
        species_probs_dense: [B, max_N, K]
        atom_mask:           [B, max_N] bool
        mask_tm:             [K]
        mask_o:              [K]
    Returns:
        distortion: [B]
    """
    device, dtype = frac_coords_dense.device, frac_coords_dense.dtype
    mask_tm = mask_tm.to(device=device, dtype=dtype)
    mask_o = mask_o.to(device=device, dtype=dtype)
    B, max_N = atom_mask.shape
    atom_mask_f = atom_mask.to(dtype=dtype)  # [B, max_N]

    if max_N - 1 < k_neighbors:
        return torch.zeros(B, device=device, dtype=dtype)

    p_tm = (species_probs_dense @ mask_tm).clamp(0, 1) * atom_mask_f  # [B, max_N]
    p_o = (species_probs_dense @ mask_o).clamp(0, 1) * atom_mask_f  # [B, max_N]

    # Pairwise fractional displacement with PBC: [B, max_N, max_N, 3]
    delta_frac = frac_coords_dense.unsqueeze(2) - frac_coords_dense.unsqueeze(1)
    delta_frac = delta_frac - torch.round(delta_frac)

    # Convert to Cartesian: [B, max_N, max_N, 3]
    # delta_cart[b,i,j] = delta_frac[b,i,j] @ lattices[b]
    delta_cart = torch.einsum("bijn,bnm->bijm", delta_frac, lattices)
    dist = delta_cart.norm(dim=-1)  # [B, max_N, max_N]

    # Mask self-interactions and padded atoms
    eye = torch.eye(max_N, device=device, dtype=dtype).unsqueeze(0)  # [1, max_N, max_N]
    pad = (~atom_mask).to(dtype=dtype)  # [B, max_N]
    dist = dist + eye * 1000.0 + pad.unsqueeze(2) * 1000.0 + pad.unsqueeze(1) * 1000.0

    # Select k nearest neighbors weighted toward O atoms
    score = dist - 100.0 * p_o.unsqueeze(1)  # [B, max_N, max_N]
    _, topk_idx = torch.topk(score, k_neighbors, dim=-1, largest=False)  # [B, max_N, k]

    topk_dist = torch.gather(dist, 2, topk_idx)  # [B, max_N, k]
    p_o_exp = p_o.unsqueeze(1).expand(B, max_N, max_N)
    topk_p_o = torch.gather(p_o_exp, 2, topk_idx)  # [B, max_N, k]

    l_bar = topk_dist.mean(dim=-1, keepdim=True)  # [B, max_N, 1]
    d_i = topk_dist.sub(l_bar).abs().mean(dim=-1) / (
        l_bar.squeeze(-1) + eps
    )  # [B, max_N]
    w_i = p_tm * topk_p_o.mean(dim=-1)  # [B, max_N]

    sum_w = w_i.sum(dim=-1) + eps  # [B]
    return (w_i * d_i).sum(dim=-1) / sum_w  # [B]
