# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Factory for fetching the correct likelihood class based on the specified sampler
backend and analysis type.
"""

from typing import Literal, Type

from gwkokab.inference.base import SamplerLikelihood
from gwkokab.inference.flowMC_analytical_gwalk_poisson_likelihood import (
    FlowMCAnalyticalGWalkPoissonLikelihood as FlowMCAnalyticalGWalkPoissonLikelihood,
)
from gwkokab.inference.flowMC_discrete_poisson_likelihood import (
    FlowMCDiscretePoissonLikelihood as FlowMCDiscretePoissonLikelihood,
)
from gwkokab.inference.numpyro_analytical_gwalk_poisson_likelihood import (
    NumpyroAnalyticalGWalkPoissonLikelihood as NumpyroAnalyticalGWalkPoissonLikelihood,
)
from gwkokab.inference.numpyro_discrete_poisson_likelihood import (
    NumpyroDiscretePoissonLikelihood as NumpyroDiscretePoissonLikelihood,
)
from gwkokab.utils.logging.exceptions import LoggedValueError


def get_likelihood_fn(
    sampler_name: Literal["flowMC", "numpyro"],
    analysis_type: Literal["discrete", "analytical_gwalk"],
) -> Type[SamplerLikelihood]:
    """Fetch the likelihood class for a sampler backend and analysis type.

    The 2x2 of ``(sampler backend, data representation)`` maps onto the four concrete classes
    of :mod:`gwkokab.inference`. The sampler is chosen at runtime from ``sampler_cfg.json``
    rather than by the console script, which is why this dispatch exists.

    Parameters
    ----------
    sampler_name : Literal["flowMC", "numpyro"]
        Which sampler backend will consume the likelihood.
    analysis_type : Literal["discrete", "analytical_gwalk"]
        Whether events are represented by posterior samples or by Gaussian summaries.

    Returns
    -------
    Type[~gwkokab.inference.base.SamplerLikelihood]
        The matching likelihood class; instantiating it gives the callable the sampler
        runs.

    Raises
    ------
    LoggedValueError
        If ``sampler_name`` is not recognised.
    """
    if sampler_name == "flowMC":
        if analysis_type == "analytical_gwalk":
            return FlowMCAnalyticalGWalkPoissonLikelihood
        return FlowMCDiscretePoissonLikelihood
    if sampler_name == "numpyro":
        if analysis_type == "analytical_gwalk":
            return NumpyroAnalyticalGWalkPoissonLikelihood
        return NumpyroDiscretePoissonLikelihood

    raise LoggedValueError(
        f"Unsupported sampler_name '{sampler_name}' or analysis_type '{analysis_type}'."
    )
