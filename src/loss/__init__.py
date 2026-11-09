# -*- coding: utf-8 -*-
"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""
from .loss_pl_interface import descriptor_guidance_loss_batched
from .physics_eval import (
    calculate_descriptors_from_arrays,
    calculate_descriptors_from_cif,
    calculate_descriptors_from_structure,
    calculate_r_parameter,
    calculate_local_distortion_index,
)
from .physics_loss import _get_type_masks, soft_local_distortion_index, soft_r_parameter

__all__ = [
    "calculate_descriptors_from_structure",
    "calculate_descriptors_from_cif",
    "calculate_descriptors_from_arrays",
    "calculate_r_parameter",
    "calculate_local_distortion_index",
    "descriptor_guidance_loss_batched",
    "soft_r_parameter",
    "soft_local_distortion_index",
]
