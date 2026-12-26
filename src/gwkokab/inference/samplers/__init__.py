# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Adapters presenting a likelihood in the form each sampler backend expects.

:func:`~gwkokab.inference.samplers.factory.get_likelihood_fn` picks the adapter for a
sampler and a data representation.
"""

from .base import (
    FlowMCPoissonLikelihood as FlowMCPoissonLikelihood,
    NumpyroPoissonLikelihood as NumpyroPoissonLikelihood,
    SamplerLikelihood as SamplerLikelihood,
)
from .factory import get_likelihood_fn as get_likelihood_fn
from .flowMC_analytical_gwalk import (
    FlowMCAnalyticalGWalkPoissonLikelihood as FlowMCAnalyticalGWalkPoissonLikelihood,
)
from .flowMC_discrete import (
    FlowMCDiscretePoissonLikelihood as FlowMCDiscretePoissonLikelihood,
)
from .numpyro_analytical_gwalk import (
    NumpyroAnalyticalGWalkPoissonLikelihood as NumpyroAnalyticalGWalkPoissonLikelihood,
)
from .numpyro_discrete import (
    NumpyroDiscretePoissonLikelihood as NumpyroDiscretePoissonLikelihood,
)
