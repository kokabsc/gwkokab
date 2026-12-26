# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""The inhomogeneous-Poisson log-likelihood.

This is where the actual likelihood arithmetic lives; the modules alongside it only
adapt these classes to a sampler backend. The likelihood is

.. math::
    \log\mathcal{L}(\Lambda) \propto -\mu(\Lambda)
    + \sum_{n=1}^N \log \int \ell_n(\lambda)\,\rho(\lambda\mid\Lambda)
    \,\mathrm{d}\lambda

where :math:`\rho(\lambda\mid\Lambda) =
\mathrm{d}N/\mathrm{d}V\,\mathrm{d}t\,\mathrm{d}\lambda` is the merger rate
density of a population parameterised by :math:`\Lambda`, :math:`\mu(\Lambda)` is
the expected number of detections for that population, and :math:`\ell_n(\lambda)`
is the likelihood for the :math:`n`-th observed event's parameters.

:class:`PoissonLikelihood` owns everything the data representations share -- the
Poisson mean, the observation-time term and the variance taper -- and leaves the sum
over events to :meth:`PoissonLikelihood.events_log_likelihood`. The two concrete
classes differ only in how they evaluate that per-event integral:
:class:`DiscretePoissonLikelihood` averages over each event's posterior samples,
reweighted by the PE prior they were drawn under, while
:class:`AnalyticalGWalkPoissonLikelihood` uses samples resampled from the event's
Gaussian summary and their log offsets. A new data representation is one subclass
overriding one method.

All of them optionally subtract a variance-tapering penalty, so that hyper-parameters
where the Monte Carlo estimate is too noisy to trust are pushed away from rather than
silently accepted.

The classes are :class:`equinox.Module` s: immutable dataclasses that are also
pytrees, so an instance can be closed over or passed through ``jit``/``vmap``/``grad``
like any other JAX value, and rebuilt with one field swapped via
:func:`equinox.tree_at`.
"""

import abc
from collections.abc import Callable
from typing import Any, Dict, Optional, Tuple

import equinox as eqx
import jax
from jax import numpy as jnp
from jaxtyping import Array
from numpyro.distributions.distribution import Distribution


__all__ = [
    "AnalyticalGWalkPoissonLikelihood",
    "DiscretePoissonLikelihood",
    "PoissonLikelihood",
    "variance_tapering_fn",
]


def variance_tapering_fn(variance: Array, threshold: Array) -> Array:
    r"""Tapering function that penalizes high variance values more aggressively as they
    exceed the threshold.

    This is a modified implementation of the original variance tapering function
    available in Equation (12) of
    `PixelPop: High Resolution Nonparameteric Inference of Gravitational-Wave Populations in Multiple Dimensions <https://arxiv.org/abs/2406.16813>`_

    .. math::

        \mathcal{T}[\sigma^2_{\ln \hat{\mathcal{L}}}]=100(\sigma^2_{\ln \hat{\mathcal{L}}}-\sigma^2_{\mathrm{threshold}})^2

    Parameters
    ----------
    variance : Array
        Variance of the Poisson likelihood estimator.
    threshold : Array
        Threshold above which the variance will be penalized.

    Returns
    -------
    Array
        Tapering factor that can be applied to the log-likelihood to penalize high variance values.
    """
    return jnp.where(
        variance < threshold,
        jnp.zeros_like(variance),
        100.0 * jnp.square(variance - threshold),
    )


class PoissonLikelihood(eqx.Module):
    r"""Inhomogeneous-Poisson log-likelihood, up to the sum over events.

    Calling an instance evaluates

    .. math::
        \log\mathcal{L}(\Lambda) = -\mu(\Lambda) + N\log T_{\mathrm{obs}}
        + \sum_{n=1}^N \log \int \ell_n(\lambda)\,\rho(\lambda\mid\Lambda)
        \,\mathrm{d}\lambda - \mathcal{T}[\sigma^2]

    where the sum over events and its Monte Carlo variance come from
    :meth:`events_log_likelihood`, which subclasses implement for their data
    representation, and the taper :math:`\mathcal{T}` is applied only when
    ``variance_cut_threshold`` is set.

    Parameters
    ----------
    poisson_mean_estimator : Callable
        Estimator of :math:`\mu(\Lambda)`, returning ``(mean, variance)``. See
        :mod:`gwkokab.inference.poisson_mean`.
    variance_cut_threshold : Optional[float]
        Threshold above which the Monte Carlo variance of the estimate is penalised by
        :func:`~gwkokab.inference.likelihoods.poisson.variance_tapering_fn`.
        :data:`None` disables the penalty.
    """

    poisson_mean_estimator: Callable[..., Tuple[Array, Array]]
    variance_cut_threshold: Optional[float] = None

    @abc.abstractmethod
    def events_log_likelihood(
        self, model_instance: Distribution, **event_data: Any
    ) -> Tuple[Array, Array, int]:
        r"""Sum of the per-event log integrals for one data representation.

        Parameters
        ----------
        model_instance : Distribution
            The population model at the current hyper-parameters.
        **event_data : Any
            The event data, in whatever layout the subclass defines.

        Returns
        -------
        Tuple[Array, Array, int]
            The scalar :math:`\sum_n \log \int \ell_n\,\rho\,\mathrm{d}\lambda`, the
            Monte Carlo variance of that estimate, and the number of events.
        """
        raise NotImplementedError

    def __call__(
        self,
        model_instance: Distribution,
        pmean_kwargs: Dict[str, Any],
        **event_data: Any,
    ) -> Array:
        """Evaluate the log-likelihood of a population model.

        Parameters
        ----------
        model_instance : Distribution
            The population model at the current hyper-parameters.
        pmean_kwargs : Dict[str, Any]
            Extra arguments for the Poisson mean estimator; must include ``T_obs``.
        **event_data : Any
            The event data, forwarded to :meth:`events_log_likelihood`.

        Returns
        -------
        Array
            The scalar log-likelihood.
        """
        events_log_likelihood, events_variance, n_events = self.events_log_likelihood(
            model_instance, **event_data
        )

        # μ = E_{Ω|Λ}[VT(ω)]
        expected_rate, expected_rate_variance = self.poisson_mean_estimator(
            model_instance, **pmean_kwargs
        )

        # log L(ω) = -μ + Σ log ∫ ℓ_n(λ) ρ(λ|Λ) dλ + N log T_obs
        log_likelihood = (
            events_log_likelihood
            - expected_rate
            + n_events * jnp.log(pmean_kwargs["T_obs"])
        )

        if self.variance_cut_threshold is not None:
            total_variance = jnp.nan_to_num(
                events_variance + expected_rate_variance,
                nan=jnp.inf,
                posinf=jnp.inf,
                neginf=jnp.inf,
            )
            log_likelihood -= variance_tapering_fn(
                total_variance, self.variance_cut_threshold
            )

        return log_likelihood


class DiscretePoissonLikelihood(PoissonLikelihood):
    r"""Poisson log-likelihood from per-event posterior samples.

    Each event's integral is a Monte Carlo average over its posterior samples, divided
    by the PE prior they were drawn under:

    .. math::
        \int \ell_n(\lambda)\,\rho(\lambda\mid\Lambda)\,\mathrm{d}\lambda
        \approx \frac{1}{M_n} \sum_{i=1}^{M_n}
        \frac{\rho(\lambda_{n,i}\mid\Lambda)}{\pi_{n,i}}

    Events are processed in buckets of similar sample count -- see
    :mod:`gwkokab.analysis.utils.jenks` -- so each bucket is one padded, rectangular
    array. Padding is masked out twice over: the padded coordinates are replaced by a
    point known to be in the support before the model is evaluated, so no NaN is
    produced, and their contributions are then masked to :math:`-\infty` so they add
    nothing to the sum.

    Parameters
    ----------
    poisson_mean_estimator : Callable
        Estimator of :math:`\mu(\Lambda)`, returning ``(mean, variance)``. See
        :mod:`gwkokab.inference.poisson_mean`.
    variance_cut_threshold : Optional[float]
        Threshold above which the Monte Carlo variance of the estimate is penalised by
        :func:`~gwkokab.inference.likelihoods.poisson.variance_tapering_fn`.
        :data:`None` disables the penalty.
    """

    def events_log_likelihood(  # type: ignore[override]
        self,
        model_instance: Distribution,
        data_group: Tuple[Array, ...],
        log_ref_priors_group: Tuple[Array, ...],
        masks_group: Tuple[Array, ...],
        N_pes: Tuple[Array, ...],
    ) -> Tuple[Array, Array, int]:
        r"""Sum the per-event log integrals over every bucket.

        Parameters
        ----------
        model_instance : Distribution
            The population model at the current hyper-parameters.
        data_group : Tuple[Array, ...]
            One padded array of posterior samples per bucket of events.
        log_ref_priors_group : Tuple[Array, ...]
            Log PE prior :math:`\log\pi_{n,i}` of each sample, bucketed to match.
        masks_group : Tuple[Array, ...]
            Boolean masks marking the real samples in each bucket, as opposed to
            padding.
        N_pes : Tuple[Array, ...]
            Number of real posterior samples :math:`M_n` per event, bucketed to match.

        Returns
        -------
        Tuple[Array, Array, int]
            The summed log integrals, the variance of the per-event Monte Carlo
            estimates, and the number of events.
        """
        n_events = sum([masks_group.shape[0] for masks_group in data_group])

        total_log_likelihood = -jnp.sum(
            jnp.asarray([jnp.log(N_pe).sum() for N_pe in N_pes])
        )  # - Σ log(M_i)
        pe_variance = jnp.zeros(())

        # Σ log Σ exp (log p(ω|data_n) - log π_n)
        for batched_data, batched_log_ref_priors, batched_mask, N_pe in zip(
            data_group, log_ref_priors_group, masks_group, N_pes
        ):
            feasible_point = model_instance.support.feasible_like(batched_data[0])

            safe_data = jnp.where(
                batched_mask[..., jnp.newaxis],
                batched_data,
                feasible_point,
            )

            # log p(ω|data_n)
            batch_model_log_prob: Array = model_instance.log_prob(safe_data)

            # log p(ω|data_n) - log π_n
            log_prob = batch_model_log_prob - batched_log_ref_priors
            log_prob = jnp.where(batched_mask, log_prob, -jnp.inf)

            # log Σ exp (log p(ω|data_n) - log π_n)
            log_prob_sum = jax.nn.logsumexp(log_prob, axis=-1)
            log_prob_sum_2 = jax.nn.logsumexp(2.0 * log_prob, axis=-1)

            total_log_likelihood += log_prob_sum.sum(axis=0, initial=0.0)

            pe_variance += (
                jnp.exp(log_prob_sum_2 - 2.0 * log_prob_sum) - 1.0 / N_pe
            ).sum()

        return total_log_likelihood, pe_variance, n_events


class AnalyticalGWalkPoissonLikelihood(PoissonLikelihood):
    r"""Poisson log-likelihood from per-event Gaussian summaries.

    Each event is summarised by a mean and covariance rather than by a sample cloud;
    the samples here have been resampled from that summary, and ``ln_offsets`` carries
    the accompanying log weight. Samples falling outside the model's support are
    excluded from the reduction rather than contributing :math:`-\infty`.

    The resampled points carry no Monte Carlo variance estimate of their own, so only the
    Poisson mean's variance enters the taper.

    Parameters
    ----------
    poisson_mean_estimator : Callable
        Estimator of :math:`\mu(\Lambda)`, returning ``(mean, variance)``. See
        :mod:`gwkokab.inference.poisson_mean`.
    variance_cut_threshold : Optional[float]
        Threshold above which the Monte Carlo variance of the estimate is penalised by
        :func:`~gwkokab.inference.likelihoods.poisson.variance_tapering_fn`.
        :data:`None` disables the penalty.
    """

    def events_log_likelihood(  # type: ignore[override]
        self,
        model_instance: Distribution,
        samples_stack: Array,
        ln_offsets: Array,
    ) -> Tuple[Array, Array, int]:
        """Sum the per-event log integrals over the resampled points.

        Parameters
        ----------
        model_instance : Distribution
            The population model at the current hyper-parameters.
        samples_stack : Array
            Resampled event coordinates, of shape ``(n_events, n_samples,
            n_parameters)``.
        ln_offsets : Array
            Log weight of each resampled point.

        Returns
        -------
        Tuple[Array, Array, int]
            The summed log integrals, a zero variance, and the number of events.
        """
        mask = model_instance.support.check(samples_stack)

        # one event at a time, so the model only ever sees (n_samples, n_parameters)
        log_prob_model = jax.vmap(model_instance.log_prob)(samples_stack)

        total_log_likelihood = jnp.sum(
            jax.nn.logsumexp(log_prob_model + ln_offsets, axis=1, where=mask)
        )

        n_events, _, _ = samples_stack.shape

        return total_log_likelihood, jnp.zeros(()), n_events
