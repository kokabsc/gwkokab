# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""NumPyro model over per-event Gaussian summaries.

The counterpart of
:mod:`~gwkokab.inference.samplers.numpyro_discrete` for the analytical
GWalk data representation, where each event is a mean and covariance rather than a
cloud of posterior samples.
"""

from collections.abc import Callable
from typing import Any, Dict, Optional, Tuple

from jaxtyping import Array
from numpyro.distributions import Distribution

from gwkokab.inference.likelihoods.poisson import AnalyticalGWalkPoissonLikelihood
from gwkokab.inference.samplers.base import NumpyroPoissonLikelihood
from gwkokab.models.utils import JointDistribution


__all__ = ["NumpyroAnalyticalGWalkPoissonLikelihood"]


class NumpyroAnalyticalGWalkPoissonLikelihood(NumpyroPoissonLikelihood):
    r"""NumPyro model for the analytical GWalk data representation.

    Calling an instance with the event data as keyword arguments -- ``samples_stack``,
    ``ln_offsets`` and ``pmean_kwargs`` -- draws the hyper-parameters and registers the
    likelihood as a ``factor`` site, with each event's integral evaluated over points
    resampled from its Gaussian summary. Non-finite likelihoods are always mapped to
    :math:`-\infty`.

    Parameters
    ----------
    dist_fn : Callable[..., Distribution]
        Builds the population model from the sampled variables and the constants.
    priors : JointDistribution
        Joint prior over the sampled variables, ordered as ``variables_index`` says.
    variables : Dict[str, Distribution]
        The sampled variables and their priors.
    constant_params : Dict[str, Any]
        Hyper-parameters frozen by the prior configuration rather than sampled.
    variables_index : Dict[str, int]
        Maps each variable name to its position in the flat parameter vector. This is
        the ordering recorded as ``variables_index`` in the output HDF5.
    poisson_mean_estimator : Callable
        Estimator of :math:`\mu(\Lambda)`, returning ``(mean, variance)``. See
        :mod:`gwkokab.inference.poisson_mean`.
    variance_cut_threshold : Optional[float]
        Threshold above which the Monte Carlo variance of the estimate is penalised by
        :func:`~gwkokab.inference.likelihoods.poisson.variance_tapering_fn`.
        :data:`None` disables the penalty.
    """

    def __init__(
        self,
        dist_fn: Callable[..., Distribution],
        priors: JointDistribution,
        variables: Dict[str, Distribution],
        constant_params: Dict[str, Any],
        variables_index: Dict[str, int],
        poisson_mean_estimator: Callable[..., Tuple[Array, Array]],
        variance_cut_threshold: Optional[float] = None,
    ) -> None:
        super().__init__(
            likelihood=AnalyticalGWalkPoissonLikelihood(
                poisson_mean_estimator, variance_cut_threshold
            ),
            dist_fn=dist_fn,
            priors=priors,
            variables=variables,
            variables_index=variables_index,
            constants=constant_params,
        )
