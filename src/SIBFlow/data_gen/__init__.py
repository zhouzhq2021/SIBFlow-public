"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""

import math

NUM_ATOMIC_TYPES: int = 100
NUM_ATOMIC_BITS = math.floor(math.log2(NUM_ATOMIC_TYPES)) + 1
