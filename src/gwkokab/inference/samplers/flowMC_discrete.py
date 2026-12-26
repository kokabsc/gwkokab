# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""FlowMC log-posterior over per-event posterior samples.

The (flowMC, discrete) cell of the likelihood matrix:
:class:`~gwkokab.inference.samplers.base.FlowMCPoissonLikelihood` supplies the sampler side and
:class:`~gwkokab.inference.likelihoods.poisson.DiscretePoissonLikelihood` the data
side. This module only fixes that pairing and the constructor signature the analysis
drivers call.
"""

from collections.abc import Callable
from typing import Dict, List, Optional, Tuple

from jaxtyping import Array
from numpyro.distributions import Distribution

from gwkokab.inference.likelihoods.poisson import DiscretePoissonLikelihood
from gwkokab.inference.samplers.base import FlowMCPoissonLikelihood
from gwkokab.models.utils import JointDistribution


__all__ = ["FlowMCDiscretePoissonLikelihood"]


class FlowMCDiscretePoissonLikelihood(FlowMCPoissonLikelihood):
    r"""FlowMC log-posterior for the discrete data representation.

    Calling an instance as ``log_posterior(x, data)`` evaluates
    :math:`\log\pi(\Lambda) + \log\mathcal{L}(\Lambda)`, with each event's integral
    a Monte Carlo average over its posterior samples. ``data`` is keyed ``data_group``,
    ``log_ref_priors_group``, ``masks_group``, ``pmean_kwargs`` and ``N_pes``.

    Parameters
    ----------
    dist_fn : Callable[..., Distribution]
        Builds the population model from the sampled variables and the constants.
    priors : JointDistribution
        Joint prior over the sampled variables, ordered as ``variables_index`` says.
    variables : Dict[str, Distribution]
        Unused here; flowMC takes its priors from ``priors`` as a joint distribution
        rather than site by site.
    variables_index : Dict[str, int]
        Maps each variable name to its position in the flat parameter vector. This is
        the ordering recorded as ``variables_index`` in the output HDF5.
    poisson_mean_estimator : Callable
        Estimator of :math:`\mu(\Lambda)`, returning ``(mean, variance)``. See
        :mod:`gwkokab.inference.poisson_mean`.
    where_fns : Optional[List[Callable[..., Array]]]
        Extra validity predicates on the hyper-parameters, beyond the prior support.
        Points failing any of them get :math:`-\infty`. :data:`None` skips the check
        entirely.
    constants : Dict[str, Array]
        Hyper-parameters frozen by the prior configuration rather than sampled.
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
        variables_index: Dict[str, int],
        poisson_mean_estimator: Callable[..., Tuple[Array, Array]],
        where_fns: Optional[List[Callable[..., Array]]],
        constants: Dict[str, Array],
        variance_cut_threshold: Optional[float] = None,
    ) -> None:
        del variables
        super().__init__(
            likelihood=DiscretePoissonLikelihood(
                poisson_mean_estimator, variance_cut_threshold
            ),
            dist_fn=dist_fn,
            priors=priors,
            variables_index=variables_index,
            constants=constants,
            where_fns=where_fns,
        )
