# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""FlowMC log-posterior over per-event Gaussian summaries.

The counterpart of
:mod:`~gwkokab.inference.samplers.flowMC_discrete` for the analytical
GWalk data representation, where each event is a mean and covariance rather than a
cloud of posterior samples.
"""

from collections.abc import Callable
from typing import Any, Dict, Optional, Tuple

from jaxtyping import Array
from numpyro.distributions import Distribution

from gwkokab.inference.likelihoods.poisson import AnalyticalGWalkPoissonLikelihood
from gwkokab.inference.samplers.base import FlowMCPoissonLikelihood
from gwkokab.models.utils import JointDistribution


__all__ = ["FlowMCAnalyticalGWalkPoissonLikelihood"]


class FlowMCAnalyticalGWalkPoissonLikelihood(FlowMCPoissonLikelihood):
    r"""FlowMC log-posterior for the analytical GWalk data representation.

    Calling an instance as ``log_posterior(x, data)`` evaluates
    :math:`\log\pi(\Lambda) + \log\mathcal{L}(\Lambda)`, with each event's integral
    evaluated over points resampled from its Gaussian summary. ``data`` is keyed
    ``samples_stack``, ``ln_offsets`` and ``pmean_kwargs``. There are no ``where_fns``
    here, so no validity check beyond mapping non-finite values to :math:`-\infty`.

    Parameters
    ----------
    dist_fn : Callable[..., Distribution]
        Builds the population model from the sampled variables and the constants.
    priors : JointDistribution
        Joint prior over the sampled variables, ordered as ``variables_index`` says.
    variables : Dict[str, Distribution]
        Unused here; flowMC takes its priors from ``priors`` as a joint distribution
        rather than site by site.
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
        variables: Optional[Dict[str, Distribution]],
        constant_params: Dict[str, Any],
        variables_index: Dict[str, int],
        poisson_mean_estimator: Callable[..., Tuple[Array, Array]],
        variance_cut_threshold: Optional[float] = None,
    ) -> None:
        del variables
        super().__init__(
            likelihood=AnalyticalGWalkPoissonLikelihood(
                poisson_mean_estimator, variance_cut_threshold
            ),
            dist_fn=dist_fn,
            priors=priors,
            variables_index=variables_index,
            constants=constant_params,
        )
