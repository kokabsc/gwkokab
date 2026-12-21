# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Sampler-facing wrappers around a :class:`PoissonLikelihood`.

A sampler does not want a likelihood of a population *model*; it wants something it
can evaluate at a point in hyper-parameter space. The classes here bridge the two, one
per sampler backend, and are agnostic about the data representation -- that lives
entirely in the
:class:`~gwkokab.inference.poissonlikelihood_utils.PoissonLikelihood` they hold:

- :class:`FlowMCPoissonLikelihood` is a ``log_posterior(x, data)`` callable over a
  flat parameter vector, as flowMC expects.
- :class:`NumpyroPoissonLikelihood` is a NumPyro model: each hyper-parameter is drawn
  at its own named ``sample`` site and the likelihood enters as a ``factor``.

Both are :class:`equinox.Module` s, and every step of the evaluation is its own
method, so a variant is a subclass overriding the one step it changes.
"""

from collections.abc import Callable, Sequence
from typing import Any, Dict, List, Optional, Tuple

import equinox as eqx
import jax
import numpyro
from jax import numpy as jnp
from jaxtyping import Array
from numpyro.distributions import Distribution

from gwkokab.inference.poissonlikelihood_utils import PoissonLikelihood
from gwkokab.models.utils import JointDistribution, LazyJointDistribution


__all__ = [
    "FlowMCPoissonLikelihood",
    "NumpyroPoissonLikelihood",
    "SamplerLikelihood",
]


def _minus_inf_if_not_finite(value: Array) -> Array:
    r"""Map NaN and :math:`\pm\infty` to :math:`-\infty`.

    Parameters
    ----------
    value : Array
        A log-density.

    Returns
    -------
    Array
        ``value`` where it is finite and :math:`-\infty` elsewhere, so a sampler
        rejects the point rather than propagating NaN.
    """
    return jnp.nan_to_num(value, nan=-jnp.inf, posinf=-jnp.inf, neginf=-jnp.inf)


class SamplerLikelihood(eqx.Module):
    """What every sampler-facing likelihood shares: building the population model.

    Parameters
    ----------
    likelihood : ~gwkokab.inference.poissonlikelihood_utils.PoissonLikelihood
        The log-likelihood of a population model given the event data.
    dist_fn : Callable[..., Distribution]
        Builds the population model from the sampled variables and the constants.
    variables_index : Dict[str, int]
        Maps each variable name to its position among the sampled variables. This is
        the ordering recorded as ``variables_index`` in the output HDF5.
    constants : Dict[str, Any]
        Hyper-parameters frozen by the prior configuration rather than sampled.
    """

    likelihood: PoissonLikelihood
    dist_fn: Callable[..., Distribution]
    variables_index: Dict[str, int]
    constants: Dict[str, Any]

    def __hash__(self) -> int:
        """Hash by identity.

        :class:`equinox.Module` hashes its fields, which fails as soon as one of them is
        a dict or an array. Samplers key their compilation caches on the callable they
        are given -- flowMC stores it as static pytree metadata -- so it has to be
        hashable.

        Returns
        -------
        int
            The identity hash of this instance.
        """
        return object.__hash__(self)

    def build_model(self, params: Dict[str, Array], **kwargs: Any) -> Distribution:
        """Build the population model at a point in hyper-parameter space.

        Parameters
        ----------
        params : Dict[str, Array]
            The sampled hyper-parameters, keyed by name.
        **kwargs : Any
            Extra keyword arguments for ``dist_fn``, such as ``validate_args``.

        Returns
        -------
        Distribution
            The population model.
        """
        return self.dist_fn(**self.constants, **params, **kwargs)


class FlowMCPoissonLikelihood(SamplerLikelihood):
    r"""FlowMC log-posterior, for any data representation.

    flowMC works with an explicit flat parameter vector and a plain
    ``log_posterior(x, data)`` callable, so calling an instance maps the vector back to
    named hyper-parameters through ``variables_index``, builds the population model and
    adds the log prior to the log likelihood:

    .. math::
        \log p(\Lambda\mid\text{data}) = \log\pi(\Lambda) + \log\mathcal{L}(\Lambda)

    Non-finite values are mapped to :math:`-\infty`, so the sampler rejects such points
    rather than propagating NaN. flowMC compiles its own kernels around this callable;
    for use elsewhere, wrap it in :func:`jax.jit`.

    Parameters
    ----------
    likelihood : ~gwkokab.inference.poissonlikelihood_utils.PoissonLikelihood
        The log-likelihood of a population model given the event data.
    dist_fn : Callable[..., Distribution]
        Builds the population model from the sampled variables and the constants.
    priors : JointDistribution
        Joint prior over the sampled variables, ordered as ``variables_index`` says.
    variables_index : Dict[str, int]
        Maps each variable name to its position in the flat parameter vector.
    constants : Dict[str, Any]
        Hyper-parameters frozen by the prior configuration rather than sampled.
    where_fns : Optional[Sequence[Callable[..., Array]]]
        Extra validity predicates on the hyper-parameters, beyond the prior support.
        Points failing any of them get :math:`-\infty`. :data:`None` skips the
        validity check entirely, prior support included.
    """

    priors: JointDistribution
    where_fns: Optional[Sequence[Callable[..., Array]]]

    def __init__(
        self,
        likelihood: PoissonLikelihood,
        dist_fn: Callable[..., Distribution],
        priors: JointDistribution,
        variables_index: Dict[str, int],
        constants: Dict[str, Any],
        where_fns: Optional[Sequence[Callable[..., Array]]] = None,
    ) -> None:
        self.likelihood = likelihood
        self.dist_fn = dist_fn
        self.variables_index = variables_index
        self.constants = constants
        self.priors = priors
        self.where_fns = where_fns

    def map_params(self, x: Array) -> Dict[str, Array]:
        """Split the flat parameter vector into named hyper-parameters.

        Parameters
        ----------
        x : Array
            The flat parameter vector.

        Returns
        -------
        Dict[str, Array]
            The hyper-parameters, keyed by name.
        """
        return {
            name: jax.lax.dynamic_index_in_dim(x, i, keepdims=False)
            for name, i in self.variables_index.items()
        }

    def log_prior(self, x: Array) -> Array:
        r"""Evaluate :math:`\log\pi(\Lambda)`.

        Parameters
        ----------
        x : Array
            The flat parameter vector.

        Returns
        -------
        Array
            The scalar log prior.
        """
        return self.priors.log_prob(x)

    def log_likelihood(self, x: Array, data: Dict[str, Any]) -> Array:
        r"""Evaluate :math:`\log\mathcal{L}(\Lambda)`.

        Parameters
        ----------
        x : Array
            The flat parameter vector.
        data : Dict[str, Any]
            The event data: ``pmean_kwargs`` plus whatever the likelihood's
            :meth:`~gwkokab.inference.poissonlikelihood_utils.PoissonLikelihood.events_log_likelihood`
            takes.

        Returns
        -------
        Array
            The scalar log likelihood.
        """
        return self.likelihood(self.build_model(self.map_params(x)), **data)

    def is_valid(self, x: Array) -> Array:
        """Whether a point may be evaluated at all.

        The point must lie in the prior support, satisfy every ``where_fn``, and be
        finite.

        Parameters
        ----------
        x : Array
            The flat parameter vector.

        Returns
        -------
        Array
            A scalar boolean.
        """
        params = self.map_params(x)
        predicate = self.priors.support.check(x)
        for where_fn in self.where_fns or ():
            predicate = jnp.logical_and(predicate, where_fn(**self.constants, **params))
        return jnp.logical_and(jnp.all(jnp.isfinite(x)), predicate)

    def __call__(self, x: Array, data: Dict[str, Any]) -> Array:
        r"""Evaluate the log posterior at a point.

        Parameters
        ----------
        x : Array
            The flat parameter vector.
        data : Dict[str, Any]
            The event data; see :meth:`log_likelihood`.

        Returns
        -------
        Array
            The scalar log posterior, with non-finite values and, when ``where_fns`` is
            given, invalid points mapped to :math:`-\infty`.
        """
        # log p(ω|data) = log π(ω) + log L(ω)
        log_posterior = _minus_inf_if_not_finite(
            self.log_prior(x) + self.log_likelihood(x, data)
        )
        if self.where_fns is None:
            return log_posterior
        return jnp.where(self.is_valid(x), log_posterior, -jnp.inf)


class NumpyroPoissonLikelihood(SamplerLikelihood):
    """NumPyro model, for any data representation.

    Where :class:`FlowMCPoissonLikelihood` is a plain function of a flat vector, NumPyro
    needs a *model*: calling an instance draws each hyper-parameter at its own named
    ``sample`` site and registers the likelihood as a ``factor`` site named
    ``log_likelihood``. The site names are the hyper-parameter names sorted
    alphabetically, which is the same ordering ``variables_index`` records.

    When ``priors`` is a :class:`~gwkokab.models.utils.LazyJointDistribution`, the
    variables are sampled in two passes: the independent ones first, then the lazy ones
    in topological order, each built from the values it depends on. NumPyro needs this
    because every variable must be an individually named ``sample`` site.

    Parameters
    ----------
    likelihood : ~gwkokab.inference.poissonlikelihood_utils.PoissonLikelihood
        The log-likelihood of a population model given the event data.
    dist_fn : Callable[..., Distribution]
        Builds the population model from the sampled variables and the constants.
    priors : JointDistribution
        Joint prior over the sampled variables. Only consulted for the dependency
        structure of a lazy prior; the densities come from ``variables``.
    variables : Dict[str, Distribution]
        The sampled variables and their priors.
    variables_index : Dict[str, int]
        Maps each variable name to its position in the sorted list of variables.
    constants : Dict[str, Any]
        Hyper-parameters frozen by the prior configuration rather than sampled.
    where_fns : Optional[Sequence[Callable[..., Array]]]
        Extra validity predicates on the hyper-parameters. Points failing any of them
        get a log-likelihood of :math:`-\\infty`.
    validate_args : Optional[bool]
        Forwarded to ``dist_fn`` as ``validate_args`` unless :data:`None`, in which case
        ``dist_fn`` is called without it.
    """

    variables: Tuple[Tuple[str, Any], ...]
    where_fns: Optional[Sequence[Callable[..., Array]]]
    validate_args: Optional[bool]
    dependencies: Optional[Dict[int, Dict[str, int]]]
    partial_order: Optional[Sequence[int]]

    def __init__(
        self,
        likelihood: PoissonLikelihood,
        dist_fn: Callable[..., Distribution],
        priors: JointDistribution,
        variables: Dict[str, Distribution],
        variables_index: Dict[str, int],
        constants: Dict[str, Any],
        where_fns: Optional[Sequence[Callable[..., Array]]] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        self.likelihood = likelihood
        self.dist_fn = dist_fn
        self.variables_index = variables_index
        self.constants = constants
        self.variables = tuple(sorted(variables.items(), key=lambda item: item[0]))
        self.where_fns = where_fns
        self.validate_args = validate_args
        if isinstance(priors, LazyJointDistribution):
            self.dependencies = priors.dependencies
            self.partial_order = priors.partial_order
        else:
            self.dependencies = None
            self.partial_order = None

    def sample_variables(self) -> List[Array]:
        """Draw every hyper-parameter at its own ``sample`` site.

        Returns
        -------
        List[Array]
            The sampled values, in sorted-name order.
        """
        if self.partial_order is None or self.dependencies is None:
            return [
                numpyro.sample(parameter_name, prior_dist)
                for parameter_name, prior_dist in self.variables
            ]

        # first pass: everything that does not wait on another variable
        samples: List[Any] = [
            numpyro.sample(parameter_name, prior_dist)
            if isinstance(prior_dist, Distribution)
            else (parameter_name, prior_dist)
            for parameter_name, prior_dist in self.variables
        ]

        # second pass: the lazy ones, each built from the values it depends on
        for i in self.partial_order:
            kwargs = {k: samples[v] for k, v in self.dependencies[i].items()}
            parameter_name, prior_dist_fn = samples[i]
            if isinstance(prior_dist_fn, jax.tree_util.Partial):
                prior_dist = prior_dist_fn.func(
                    *prior_dist_fn.args, **prior_dist_fn.keywords, **kwargs
                )
            else:
                prior_dist = prior_dist_fn
            samples[i] = numpyro.sample(parameter_name, prior_dist)

        return samples

    def map_params(self, samples: Sequence[Array]) -> Dict[str, Array]:
        """Name the sampled values.

        Parameters
        ----------
        samples : Sequence[Array]
            The sampled values, in sorted-name order.

        Returns
        -------
        Dict[str, Array]
            The hyper-parameters, keyed by name.
        """
        return {name: samples[i] for name, i in self.variables_index.items()}

    def guard(self, log_likelihood: Array, params: Dict[str, Array]) -> Array:
        r"""Screen the log-likelihood before it is handed to NumPyro.

        Points failing a ``where_fn`` get :math:`-\infty`, and so does any non-finite
        value.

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
        for where_fn in self.where_fns or ():
            log_likelihood = jnp.where(
                where_fn(**self.constants, **params), log_likelihood, -jnp.inf
            )
        return _minus_inf_if_not_finite(log_likelihood)

    def __call__(self, **data: Any) -> None:
        """The NumPyro model: sample the hyper-parameters and score the data.

        Parameters
        ----------
        **data : Any
            The event data: ``pmean_kwargs`` plus whatever the likelihood's
            :meth:`~gwkokab.inference.poissonlikelihood_utils.PoissonLikelihood.events_log_likelihood`
            takes.

        Returns
        -------
        None
            The log-likelihood is registered with :func:`numpyro.factor` rather than
            returned.
        """
        params = self.map_params(self.sample_variables())

        model_kwargs = (
            {} if self.validate_args is None else {"validate_args": self.validate_args}
        )
        model_instance = self.build_model(params, **model_kwargs)

        log_likelihood = self.guard(self.likelihood(model_instance, **data), params)

        numpyro.factor("log_likelihood", log_likelihood)
