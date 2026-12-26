# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the sampler-facing base classes.

The four concrete likelihoods have their own test modules; what is pinned down here is
what makes the classes *reusable*: a new data representation is one
:class:`PoissonLikelihood` subclass that both sampler adapters accept unchanged, a
variant of an adapter is a subclass overriding one step, and instances behave as JAX
values -- hashable, jittable, and editable with :func:`equinox.tree_at`.
"""

import chex
import equinox as eqx
import jax
import pytest
from flowMC.resource.logPDF import LogPDF
from jax import numpy as jnp
from numpyro.distributions import Uniform
from numpyro.infer.util import log_density

from gwkokab.inference import (
    DiscretePoissonLikelihood,
    FlowMCPoissonLikelihood,
    NumpyroPoissonLikelihood,
    PoissonLikelihood,
    SamplerLikelihood,
)
from gwkokab.models.utils import JointDistribution


class _CountingLikelihood(PoissonLikelihood):
    """A third data representation: every event contributes ``log_prob`` at one
    point.
    """

    def events_log_likelihood(self, model_instance, points):
        return model_instance.log_prob(points).sum(), jnp.zeros(()), points.shape[0]


def _data(n_events=4, T_obs=1.0):
    return {"points": jnp.full((n_events, 2), 0.5), "pmean_kwargs": {"T_obs": T_obs}}


def _flowMC(likelihood, dist_fn, **kwargs):
    return FlowMCPoissonLikelihood(
        likelihood=likelihood,
        dist_fn=dist_fn,
        priors=JointDistribution(Uniform(0.0, 2.0)),
        variables_index={"log_scale": 0},
        constants={},
        **kwargs,
    )


def _numpyro(likelihood, dist_fn, **kwargs):
    return NumpyroPoissonLikelihood(
        likelihood=likelihood,
        dist_fn=dist_fn,
        priors=JointDistribution(Uniform(0.0, 2.0)),
        variables={"log_scale": Uniform(0.0, 2.0)},
        variables_index={"log_scale": 0},
        constants={},
        **kwargs,
    )


def test_poisson_likelihood_is_abstract(estimator):
    """The base class has no sum over events of its own."""
    with pytest.raises(TypeError, match="abstract"):
        PoissonLikelihood(estimator())


def test_base_supplies_rate_and_observation_time_terms(mixture, estimator):
    """A subclass only sums over events; ``-mu + N log T_obs`` comes from the base."""
    likelihood = _CountingLikelihood(estimator(mean=1.5))
    out = likelihood(mixture([0.75]), **_data(n_events=4, T_obs=2.0))
    chex.assert_trees_all_close(out, 4 * 0.75 - 1.5 + 4 * jnp.log(2.0))


def test_base_supplies_the_variance_taper(mixture, estimator):
    plain = _CountingLikelihood(estimator(variance=3.0))
    tapered = _CountingLikelihood(estimator(variance=3.0), variance_cut_threshold=1.0)
    model = mixture([0.75])
    chex.assert_trees_all_close(
        plain(model, **_data()) - tapered(model, **_data()), jnp.asarray(400.0)
    )


def test_custom_likelihood_drives_the_flowMC_adapter(model_factory, estimator):
    log_posterior = _flowMC(_CountingLikelihood(estimator()), model_factory())
    x = jnp.asarray([0.75])
    expected = 4 * 0.75 + Uniform(0.0, 2.0).log_prob(x[0])
    chex.assert_trees_all_close(log_posterior(x, _data()), expected)


def test_custom_likelihood_drives_the_numpyro_adapter(model_factory, estimator):
    model = _numpyro(_CountingLikelihood(estimator()), model_factory())
    value = jnp.asarray(0.75)
    density, trace = log_density(model, (), _data(), {"log_scale": value})
    chex.assert_trees_all_close(density, 4 * 0.75 + Uniform(0.0, 2.0).log_prob(value))
    assert list(trace) == ["log_scale", "log_likelihood"]


def test_both_adapters_share_one_likelihood_instance(model_factory, estimator):
    """The data representation is a component, not baked into the adapter."""
    likelihood = _CountingLikelihood(estimator())
    log_posterior = _flowMC(likelihood, model_factory())
    model = _numpyro(likelihood, model_factory())
    value = jnp.asarray(1.25)
    density, _ = log_density(model, (), _data(), {"log_scale": value})
    chex.assert_trees_all_close(log_posterior(value[jnp.newaxis], _data()), density)


def test_flowMC_step_can_be_overridden(model_factory, estimator):
    """Each step of the evaluation is a method, so a variant overrides just one."""

    class Tempered(FlowMCPoissonLikelihood):
        def log_likelihood(self, x, data):
            return 0.5 * super().log_likelihood(x, data)

    kwargs = dict(
        likelihood=_CountingLikelihood(estimator()),
        dist_fn=model_factory(),
        priors=JointDistribution(Uniform(0.0, 2.0)),
        variables_index={"log_scale": 0},
        constants={},
    )
    x = jnp.asarray([0.75])
    plain = FlowMCPoissonLikelihood(**kwargs)
    tempered = Tempered(**kwargs)
    chex.assert_trees_all_close(
        tempered(x, _data()) - tempered.log_prior(x),
        0.5 * (plain(x, _data()) - plain.log_prior(x)),
    )


def test_flowMC_is_valid_combines_support_where_fns_and_finiteness(
    model_factory, estimator
):
    log_posterior = _flowMC(
        _CountingLikelihood(estimator()),
        model_factory(),
        where_fns=[lambda **kwargs: kwargs["log_scale"] < 1.0],
    )
    assert bool(log_posterior.is_valid(jnp.asarray([0.5])))
    assert not bool(log_posterior.is_valid(jnp.asarray([1.5])))  # fails the where_fn
    assert not bool(log_posterior.is_valid(jnp.asarray([2.5])))  # outside the prior
    assert not bool(log_posterior.is_valid(jnp.asarray([jnp.nan])))


def test_numpyro_guard_maps_failures_to_minus_inf(model_factory, estimator):
    model = _numpyro(
        _CountingLikelihood(estimator()),
        model_factory(),
        where_fns=[lambda **kwargs: kwargs["log_scale"] < 1.0],
    )
    passing = {"log_scale": jnp.asarray(0.5)}
    failing = {"log_scale": jnp.asarray(1.5)}
    chex.assert_trees_all_close(model.guard(jnp.asarray(3.0), passing), 3.0)
    assert model.guard(jnp.asarray(3.0), failing) == -jnp.inf
    assert model.guard(jnp.asarray(jnp.nan), passing) == -jnp.inf


@pytest.mark.parametrize("build", [_flowMC, _numpyro])
def test_instances_hash_by_identity(model_factory, estimator, build):
    """Samplers key compilation caches on the callable, so it must be hashable even
    though it holds dicts and arrays.
    """
    dist_fn = model_factory()
    likelihood = _CountingLikelihood(estimator())
    first, second = build(likelihood, dist_fn), build(likelihood, dist_fn)
    assert isinstance(first, SamplerLikelihood)
    assert hash(first) == hash(first)
    assert len({first, second}) == 2


def test_flowMC_instance_survives_the_flowMC_resource(model_factory, estimator):
    """FlowMC stores the log-pdf as static pytree metadata of its ``LogPDF`` resource
    and passes that through ``filter_jit``; this is the path a real run takes.
    """
    log_posterior = _flowMC(_CountingLikelihood(estimator()), model_factory())
    resource = LogPDF(log_posterior, n_dims=1)

    @eqx.filter_jit
    def evaluate(resource, positions, data):
        return jax.vmap(resource, in_axes=(0, None))(positions, data)

    positions = jnp.asarray([[0.25], [0.75], [1.5]])
    expected = jnp.stack([log_posterior(x, _data()) for x in positions])
    chex.assert_trees_all_close(evaluate(resource, positions, _data()), expected)


def test_flowMC_instance_is_differentiable_under_jit(model_factory, estimator):
    log_posterior = _flowMC(_CountingLikelihood(estimator()), model_factory())
    grad = jax.jit(jax.grad(log_posterior))(jnp.asarray([0.75]), _data())
    chex.assert_trees_all_close(grad, jnp.asarray([4.0]))


def test_tree_at_swaps_a_component(estimator):
    """Instances are immutable; a variant is built by replacing one field."""
    likelihood = DiscretePoissonLikelihood(estimator())
    tapered = eqx.tree_at(
        lambda tree: tree.variance_cut_threshold,
        likelihood,
        1.0,
        is_leaf=lambda leaf: leaf is None,
    )
    assert likelihood.variance_cut_threshold is None
    assert tapered.variance_cut_threshold == 1.0
    assert tapered.poisson_mean_estimator is likelihood.poisson_mean_estimator
    with pytest.raises(AttributeError):
        likelihood.variance_cut_threshold = 2.0
