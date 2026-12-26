# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""NumPyro model over per-event posterior samples.

The (NumPyro, discrete) cell of the likelihood matrix:
:class:`~gwkokab.inference.samplers.base.NumpyroPoissonLikelihood` supplies the sampler side and
:class:`~gwkokab.inference.likelihoods.poisson.DiscretePoissonLikelihood` the data
side.
"""

from collections.abc import Callable
from typing import Dict, List, Optional, Tuple

from jaxtyping import Array
from numpyro.distributions import Distribution

from gwkokab.inference.likelihoods.poisson import DiscretePoissonLikelihood
from gwkokab.inference.samplers.base import NumpyroPoissonLikelihood
from gwkokab.models.utils import JointDistribution


__all__ = ["NumpyroDiscretePoissonLikelihood"]


class NumpyroDiscretePoissonLikelihood(NumpyroPoissonLikelihood):
    r"""NumPyro model for the discrete data representation.

    Calling an instance with the event data as keyword arguments -- ``data_group``,
    ``log_ref_priors_group``, ``masks_group``, ``pmean_kwargs`` and ``N_pes`` -- draws
    the hyper-parameters and registers the likelihood as a ``factor`` site, with each
    event's integral a Monte Carlo average over its posterior samples.

    The population model is built with ``validate_args=True``, so out-of-support
    hyper-parameters become rejected proposals rather than silent NaNs.

    Parameters
    ----------
    dist_fn : Callable[..., Distribution]
        Builds the population model from the sampled variables and the constants.
    priors : JointDistribution
        Joint prior over the sampled variables, ordered as ``variables_index`` says.
    variables : Dict[str, Distribution]
        The sampled variables and their priors.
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
        variables: Dict[str, Distribution],
        variables_index: Dict[str, int],
        poisson_mean_estimator: Callable[..., Tuple[Array, Array]],
        where_fns: Optional[List[Callable[..., Array]]],
        constants: Dict[str, Array],
        variance_cut_threshold: Optional[float] = None,
    ) -> None:
        super().__init__(
            likelihood=DiscretePoissonLikelihood(
                poisson_mean_estimator, variance_cut_threshold
            ),
            dist_fn=dist_fn,
            priors=priors,
            variables=variables,
            variables_index=variables_index,
            constants=constants,
            where_fns=where_fns,
            validate_args=True,
        )

    def guard(self, log_likelihood: Array, params: Dict[str, Array]) -> Array:
        r"""Screen the log-likelihood, but only when there are ``where_fns``.

        Without ``where_fns`` the value is passed through untouched, NaN included:
        NumPyro's samplers reject a NaN potential energy themselves.

        Parameters
        ----------
        log_likelihood : Array
            The scalar log likelihood.
        params : Dict[str, Array]
            The hyper-parameters it was evaluated at, keyed by name.

        Returns
        -------
        Array
            The screened log likelihood.
        """
        if not self.where_fns:
            return log_likelihood
        return super().guard(log_likelihood, params)
