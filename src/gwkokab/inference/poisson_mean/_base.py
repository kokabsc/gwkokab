# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""Base classes for the Poisson mean estimators.

:class:`PoissonMeanEstimator` fixes the contract every estimator meets: calling an
instance with a :class:`~gwkokab.models.utils.ScaledMixture` returns the expected
number of detections :math:`\mu(\Lambda)` and the Monte Carlo variance of that
estimate. :class:`NeuralPoissonMean` adds everything the two neural estimators share
-- loading the network, reordering its inputs, and the Monte Carlo average over draws
from the population -- leaving a subclass to say only what the network's output
means.

The classes are :class:`equinox.Module` s: immutable dataclasses that are also
pytrees, so an estimator can be closed over or passed through ``jit``/``vmap``/``grad``
like any other JAX value.
"""

import abc
from collections.abc import Callable, Sequence
from typing import Any, Dict, List, Optional, Tuple, Union

import equinox as eqx
import jax
from jax import numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from gwkokab.models.utils import ScaledMixture
from gwkokab.utils.logging.exceptions import LoggedTypeError, LoggedValueError
from gwkokab.utils.neural.train import load_model


__all__ = ["NeuralPoissonMean", "PoissonMeanEstimator"]


class PoissonMeanEstimator(eqx.Module):
    r"""An estimator of the expected number of detections :math:`\mu(\Lambda)`.

    Subclasses implement :meth:`__call__`. Anything large that does not depend on the
    population -- an observing time, a table of injections -- is kept in
    ``call_kwargs`` and handed back to :meth:`__call__` as keyword arguments by the
    caller, rather than being read off ``self``. That way it travels with the event
    data as an argument of the compiled likelihood instead of being baked into the
    program as a constant.

    Parameters
    ----------
    call_kwargs : Dict[str, Any]
        Keyword arguments to splat into the estimator at call time.

    Notes
    -----
    The Monte Carlo variance is returned alongside the mean so the sampler can detect
    when the estimate is too noisy to trust; see the ``--variance-cut-threshold`` flag
    and Equations 9 and 11 of `arXiv:2406.16813 <https://arxiv.org/abs/2406.16813>`_.
    """

    call_kwargs: Dict[str, Any]

    def __hash__(self) -> int:
        """Hash by identity.

        :class:`equinox.Module` hashes its fields, which fails as soon as one of them is
        a dict or an array; hashing by identity keeps an estimator usable wherever a
        plain function was, such as under :func:`jax.jit`.

        Returns
        -------
        int
            The identity hash of this instance.
        """
        return object.__hash__(self)

    @abc.abstractmethod
    def __call__(
        self, scaled_mixture: ScaledMixture, **kwargs: Any
    ) -> Tuple[Array, Array]:
        """Estimate the Poisson mean and its Monte Carlo variance.

        Parameters
        ----------
        scaled_mixture : ScaledMixture
            The population model; its log scales supply the component rates.
        **kwargs : Any
            The entries of ``call_kwargs``.

        Returns
        -------
        Tuple[Array, Array]
            The expected number of detections and the variance of that estimate.
        """
        raise NotImplementedError

    @property
    def log_sensitivity_fn(self) -> Optional[Callable[[Array], Array]]:
        """The log sensitivity as a function of the event coordinates, if there is one.

        Returns
        -------
        Optional[Callable[[Array], Array]]
            :data:`None` here; estimators whose sensitivity is a function rather than a
            table override this.
        """
        return None

    def get_estimators(
        self,
    ) -> Tuple[
        Optional[Callable[[Array], Array]], "PoissonMeanEstimator", Dict[str, Any]
    ]:
        """The triple the analysis layer consumes.

        Returns
        -------
        Tuple[Optional[Callable[[Array], Array]], PoissonMeanEstimator, Dict[str, Any]]
            A triple of:

            - the log sensitivity function, exposed so it can be plotted or reused (or
              :data:`None` when the estimator has no such function);
            - the estimator itself, which maps a
              :class:`~gwkokab.models.utils.ScaledMixture` and the extra arguments below
              to ``(mean, variance)``;
            - ``call_kwargs``, to be splatted into the estimator at call time.
        """
        return self.log_sensitivity_fn, self, self.call_kwargs


class NeuralPoissonMean(PoissonMeanEstimator):
    r"""Poisson mean by Monte Carlo over draws from the population, with the
    sensitivity supplied by a neural regressor.

    .. math::
        \mu(\Lambda) = T_{\text{obs}} \sum_k \mathcal{R}_k Z_k
        \left\langle s(\omega) \right\rangle_{\omega \sim p_k},

    with the average taken over ``num_samples`` draws from each mixture component,
    :math:`s` the sensitivity whose logarithm :meth:`log_sensitivity` returns, and
    :math:`\log Z_k` the per-component factor :meth:`component_log_norm` returns.

    The network is loaded from ``filename`` and its inputs are reordered to match
    ``parameters``, so the caller's parameter order need not agree with the order the
    network was trained in.

    Parameters
    ----------
    key : PRNGKeyArray
        JAX random key, fixed at build time so the Monte Carlo draws are the same on
        every call and the estimator stays a deterministic function of the population.
    parameters : Sequence[str]
        Names of the event coordinates, in the order the population model produces them.
        Must be a superset of the network's inputs.
    filename : str
        Path to the HDF5 file holding the trained network.
    batch_size : Optional[int], optional
        Chunk size for evaluating the network. Defaults to :data:`None`, meaning no
        chunking.
    num_samples : int, optional
        Number of Monte Carlo samples drawn per component. Defaults to ``1000``.
    time_scale : Union[int, float, Array], optional
        Observing time :math:`T_{\text{obs}}`, in the same units the rates are expressed
        in. Defaults to ``1.0``. Returned as ``call_kwargs["T_obs"]``.

    Raises
    ------
    LoggedValueError
        If ``parameters`` is empty, ``batch_size`` is not positive, or the network
        expects a parameter that ``parameters`` does not supply.
    LoggedTypeError
        If ``parameters`` is not a sequence of strings, or ``batch_size`` is not an
        integer.
    """

    key: PRNGKeyArray
    network: Callable[[Array], Array]
    shuffle_indices: List[int]
    batch_size: Optional[int]
    num_samples: int

    def __init__(
        self,
        key: PRNGKeyArray,
        parameters: Sequence[str],
        filename: str,
        batch_size: Optional[int] = None,
        num_samples: int = 1_000,
        time_scale: Union[int, float, Array] = 1.0,
    ) -> None:
        if not parameters:
            raise LoggedValueError("parameters sequence cannot be empty")
        if not isinstance(parameters, Sequence):
            raise LoggedTypeError(
                f"parameters must be a Sequence, got {type(parameters)}"
            )
        if not all(isinstance(p, str) for p in parameters):
            raise LoggedTypeError("all parameters must be strings")
        if batch_size is not None:
            if not isinstance(batch_size, int):
                raise LoggedTypeError(
                    f"batch_size must be an integer, got {type(batch_size)}"
                )
            if batch_size < 1:
                raise LoggedValueError(
                    f"batch_size must be a positive integer, got {batch_size}"
                )

        names, network = load_model(filename)
        if any(name not in parameters for name in names):
            raise LoggedValueError(
                f"Model in {filename} expects parameters {names}, but received "
                f"{parameters}. Missing: {set(names) - set(parameters)}"
            )

        self.key = key
        self.network = network
        self.shuffle_indices = [parameters.index(name) for name in names]
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.call_kwargs = {"T_obs": time_scale}

    def network_output(self, x: Array) -> Array:
        """Evaluate the network at a set of event coordinates.

        Parameters
        ----------
        x : Array
            Event coordinates, with the parameters along the last axis in the order
            given by ``parameters``. They are reordered internally to the network's
            input order.

        Returns
        -------
        Array
            The raw network output, with its trailing singleton axis squeezed away.
        """
        x_new = x[..., self.shuffle_indices]
        return jnp.squeeze(
            jax.lax.map(self.network, x_new, batch_size=self.batch_size), axis=-1
        )

    @abc.abstractmethod
    def log_sensitivity(self, x: Array) -> Array:
        """Evaluate the log sensitivity at a set of event coordinates.

        Parameters
        ----------
        x : Array
            Event coordinates, with the parameters along the last axis in the order
            given by ``parameters``.

        Returns
        -------
        Array
            The log sensitivity, derived from :meth:`network_output`.
        """
        raise NotImplementedError

    @property
    def log_sensitivity_fn(self) -> Callable[[Array], Array]:
        """The log sensitivity, compiled.

        Returns
        -------
        Callable[[Array], Array]
            :meth:`log_sensitivity` wrapped in :func:`equinox.filter_jit`.
        """
        return eqx.filter_jit(self.log_sensitivity)

    def component_log_norm(self, scaled_mixture: ScaledMixture) -> Array:
        """Log of a per-component factor the sensitivity does not already carry.

        Parameters
        ----------
        scaled_mixture : ScaledMixture
            The population model.

        Returns
        -------
        Array
            Zero here; broadcastable against the mixture's log scales.
        """
        return jnp.zeros(())

    def __call__(  # type: ignore[override]
        self, scaled_mixture: ScaledMixture, T_obs: Array
    ) -> Tuple[Array, Array]:
        """Estimate the Poisson mean and its Monte Carlo variance.

        Parameters
        ----------
        scaled_mixture : ScaledMixture
            The population model; its log scales supply the component rates.
        T_obs : Array
            Observing time.

        Returns
        -------
        Tuple[Array, Array]
            The expected number of detections and the variance of that estimate.
        """
        num_samples = self.num_samples
        component_sample = scaled_mixture.component_sample(self.key, (num_samples,))
        # vmapping over components
        log_values = jax.vmap(self.log_sensitivity, in_axes=1)(component_sample)

        log_rates = scaled_mixture.log_scales + self.component_log_norm(scaled_mixture)

        mean_per_component = jnp.exp(log_rates + jax.nn.logsumexp(log_values, axis=-1))
        mean = (T_obs / num_samples) * jnp.sum(mean_per_component, axis=-1)

        term2 = jnp.exp(
            2.0 * jnp.log(T_obs)
            - 3.0 * jnp.log(num_samples)
            + 2.0 * log_rates
            + 2.0 * jax.nn.logsumexp(log_values, axis=-1)
        )
        term1 = jnp.exp(
            2.0 * jnp.log(T_obs)
            - 2.0 * jnp.log(num_samples)
            + 2.0 * log_rates
            + jax.nn.logsumexp(2.0 * log_values, axis=-1)
        )
        variance = jnp.sum(term1 - term2, axis=-1)
        return mean, variance
