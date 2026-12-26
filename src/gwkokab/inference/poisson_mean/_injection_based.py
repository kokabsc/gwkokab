# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""Poisson mean from a found-injection campaign.

Rather than modelling the sensitivity, this estimator reweights the recovered
injections of a search campaign. Each found injection carries the density it was
drawn from, so importance sampling gives

.. math::
    \mu(\Lambda) = \frac{T_{\text{obs}}}{N_{\text{total}}}
    \sum_{i \in \text{found}} \frac{p(\omega_i \mid \Lambda)}{\pi(\omega_i)},

with :math:`N_{\text{total}}` the number of injections *generated*, not found -- the
ones that were missed contribute zero. The injection file is read by
:class:`gwio.LVKInjectionLoader`, which decides which injections were found, derives
the analysis coordinates, and carries the draw density :math:`\pi` onto them.
"""

from typing import Any, List, Optional, Tuple

import gwio
import jax
import numpy as np
from jax import nn as jnn, numpy as jnp
from jaxtyping import Array, PRNGKeyArray
from loguru import logger

from gwkokab.models.utils import ScaledMixture
from gwkokab.physics.parameters import gwio_names
from gwkokab.utils.logging.exceptions import LoggedValueError

from ._base import PoissonMeanEstimator


__all__ = ["InjectionPoissonMean"]


#: What counts as found where the configuration does not say: an inverse false alarm
#: rate above one year in any pipeline, or, for the injections whose pipelines report
#: no rate (O1 and O2), an SNR above ten.
DEFAULT_DETECTION = {"ifar_threshold_yr": 1.0, "snr_threshold": 10.0}


class InjectionPoissonMean(PoissonMeanEstimator):
    """Poisson mean estimator from a sensitivity injection campaign.

    The injection file is read once at build time by :class:`gwio.LVKInjectionLoader`:
    the found injections are selected, the coordinates named by ``parameters`` are
    derived from the ones the campaign drew in, and the draw density is carried onto
    them, Jacobians included. Everything that does not depend on the population is
    therefore precomputed, and kept in ``call_kwargs``: the injection samples, their log
    draw densities and the campaign's analysis time.

    The sensitivity is tabulated rather than functional, so ``log_sensitivity_fn`` is
    :data:`None`.

    Parameters
    ----------
    key : PRNGKeyArray
        Unused; accepted so every estimator shares one constructor signature.
    parameters : List[str]
        Names of the event coordinates, in the order the population model expects them.
    filename : str
        Path to the HDF5 injection file.
    batch_size : Optional[int], optional
        Chunk size for evaluating the population density over the injections. Defaults
        to :data:`None`, meaning no chunking.
    **injection_cfg : Any
        Further fields of :class:`gwio.LVKInjectionConfig`, other than ``file`` and
        ``parameters``, which are ``filename`` and ``parameters`` here: ``detection``,
        ``draw_prior``, ``cuts``, ``columns`` and the rest. ``detection`` defaults to :data:`DEFAULT_DETECTION`, and ``draw_prior`` to
        the density over ``parameters``.

    Raises
    ------
    LoggedValueError
        If ``injection_cfg`` names ``file``, if :mod:`gwio` refuses
        the file or the configuration -- no injection found, a missing column, no
        density defined over ``parameters`` -- or if the draw density is not over
        ``parameters``.
    """

    batch_size: Optional[int]
    total_injections: Array

    def __init__(
        self,
        key: PRNGKeyArray,
        parameters: List[str],
        filename: str,
        batch_size: Optional[int] = None,
        **injection_cfg: Any,
    ) -> None:
        del key  # Unused.

        if "file" in injection_cfg:
            raise LoggedValueError(
                "'file' cannot be set in the injection configuration: the injection "
                "file is 'filename'."
            )

        names = gwio_names(parameters)
        config = {"detection": DEFAULT_DETECTION, "draw_prior": {}, **injection_cfg}
        try:
            injections = gwio.LVKInjectionLoader(
                file=filename, parameters=names, **config
            ).load()
        except gwio.GWIOError as error:
            raise LoggedValueError(str(error)) from error

        if injections.log_draw_prior is None:
            raise LoggedValueError(
                "The injections were loaded without their draw density, which the "
                "Poisson mean divides by; do not set 'draw_prior' to null."
            )
        beyond = [p for p in injections.draw_prior_parameters if p not in names]
        if beyond:
            raise LoggedValueError(
                "The draw density is over {}, which are not parameters of the "
                "analysis; leave 'draw_prior.coordinates' as 'parameters'.",
                beyond,
            )
        uncovered = [p for p in names if p not in injections.draw_prior_parameters]
        if uncovered:
            logger.warning(
                "The draw density says nothing of {}: they are read as plain columns "
                "and taken to have been drawn uniformly with unit density.",
                uncovered,
            )
        for note in injections.metadata["notes"]:
            logger.info("Injection draw density: {}", note)

        samples = jnp.asarray(injections.samples)
        log_weights = np.asarray(injections.log_draw_prior)
        analysis_time_years = injections.analysis_time_yr
        total_injections = injections.total_generated

        logger.debug("Analysis time (years): {}", analysis_time_years)
        logger.debug(
            "Kept {} out of {} injections, found by {}",
            samples.shape[0],
            total_injections,
            injections.metadata["detection"],
        )

        self.batch_size = batch_size
        self.total_injections = total_injections
        self.call_kwargs = {
            "samples": samples,
            "log_weights": log_weights,
            "T_obs": analysis_time_years,
        }

    def __call__(  # type: ignore[override]
        self,
        scaled_mixture: ScaledMixture,
        samples: Array,
        log_weights: Array,
        T_obs: float,
    ) -> Tuple[Array, Array]:
        r"""Estimate the Poisson mean and its Monte Carlo variance by importance
        sampling.

        Injections where the population density vanishes contribute :math:`-\infty` to the
        log sum and are masked out of the reduction, so they cost nothing rather than
        poisoning the gradient.

        Parameters
        ----------
        scaled_mixture : ScaledMixture
            The population model, evaluated at each found injection.
        samples : Array
            The found injections, with parameters along the last axis.
        log_weights : Array
            Log draw density :math:`\log\pi` of each found injection.
        T_obs : float
            Analysis time of the campaign, in years.

        Returns
        -------
        tuple[Array, Array]
            The expected number of detections and the variance of that estimate.
        """
        model_log_prob = jax.lax.map(
            scaled_mixture.log_prob,
            samples,
            batch_size=self.batch_size,
        )

        log_prob = model_log_prob - log_weights

        safe_log_prob = jnp.where(
            jnp.isneginf(log_prob) | jnp.isnan(log_prob),
            -jnp.inf,
            log_prob,
        )

        logsumexp_log_prob = jnn.logsumexp(
            safe_log_prob,
            where=~jnp.isneginf(safe_log_prob),
            axis=-1,
        )

        logsumexp_log_prob2 = jnn.logsumexp(
            2.0 * safe_log_prob,
            where=~jnp.isneginf(safe_log_prob),
            axis=-1,
        )

        term2 = jnp.exp(
            2.0 * jnp.log(T_obs)
            - 3.0 * jnp.log(self.total_injections)
            + 2.0 * logsumexp_log_prob
        )
        term1 = jnp.exp(
            2.0 * jnp.log(T_obs)
            - 2.0 * jnp.log(self.total_injections)
            + logsumexp_log_prob2
        )
        # See equation 9 and 11 of https://arxiv.org/abs/2406.16813
        variance = term1 - term2

        # (T / n_total) * exp(log Σ exp(log p(θ_i|λ) - log w_i))
        mean = (T_obs * jnp.exp(logsumexp_log_prob)) / self.total_injections

        return mean, variance
