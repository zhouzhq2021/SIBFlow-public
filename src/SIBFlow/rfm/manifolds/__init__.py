"""Copyright (c) SIBFlow contributors for modifications to this file; upstream portions are Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE and NOTICE for licensing and attribution details."""

from SIBFlow.rfm.manifolds.analog_bits import MultiAtomAnalogBits
from SIBFlow.rfm.manifolds.euclidean import EuclideanWithLogProb
from SIBFlow.rfm.manifolds.flat_torus import (
    FlatTorus01FixFirstAtomToOrigin,
    FlatTorus01FixFirstAtomToOriginWrappedNormal,
)
from SIBFlow.rfm.manifolds.null import NullManifoldWithDeltaRandom
from SIBFlow.rfm.manifolds.product import ProductManifoldWithLogProb
from SIBFlow.rfm.manifolds.simplex import (
    FlatDirichletSimplex,
    MultiAtomFlatDirichletSimplex,
)
