"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""

import torch


def mask_2d_to_batch(mask_2d: torch.BoolTensor) -> torch.LongTensor:
    ids = torch.arange(mask_2d.size(0), device=mask_2d.device)
    return ids.unsqueeze(-1).expand(-1, mask_2d.size(1))[mask_2d]
