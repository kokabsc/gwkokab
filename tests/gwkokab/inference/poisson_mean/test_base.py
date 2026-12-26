# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Poisson mean estimator base classes.

The three concrete estimators have their own test modules; what is pinned down here is
the contract they share and what makes the classes reusable: a new estimator is one
subclass, a new reading of a network's output is one overridden method, and instances
behave as JAX values.
"""

import chex
import jax
import numpy as np
import pytest
from jax import numpy as jnp, random as jrd
from numpyro.distributions import Uniform

from gwkokab.inference import DiscretePoissonLikelihood
from gwkokab.inference.poisson_mean import (
    NeuralPoissonMean,
    NeuralVTPoissonMean,
    PoissonMeanEstimator,
)
from gwkokab.models.utils import JointDistribution, ScaledMixture
from gwkokab.physics.parameters import Parameters as P


PARAMETERS = [P.PRIMARY_MASS_SOURCE.value, P.SECONDARY_MASS_SOURCE.value]


def _mixture(log_scales):
    log_scales = jnp.asarray(log_scales, dtype=float)
    components = [
        JointDistribution(Uniform(0.0, 1.0), Uniform(0.0, 1.0))
        for _ in range(log_scales.shape[-1])
    ]
    return ScaledMixture(log_scales, components)


class _TotalRate(PoissonMeanEstimator):
    """A perfectly sensitive detector: every merger is seen."""

    def __call__(self, scaled_mixture, T_obs):
        return T_obs * jnp.exp(scaled_mixture.log_scales).sum(), jnp.zeros(())


class _HalfVT(NeuralPoissonMean):
    """A second reading of the same network: half the sensitive volume-time."""

    def log_sensitivity(self, x):
        return self.network_output(x) + jnp.log(0.5)


@pytest.mark.parametrize("cls", [PoissonMeanEstimator, NeuralPoissonMean])
def test_base_classes_are_abstract(cls):
    with pytest.raises(TypeError, match="abstract"):
        cls({})


def test_custom_estimator_meets_the_triple_contract():
    estimator = _TotalRate({"T_obs": 2.0})
    log_sensitivity, poisson_mean, kwargs = estimator.get_estimators()
    assert log_sensitivity is None
    assert poisson_mean is estimator
    assert kwargs == {"T_obs": 2.0}
    mean, variance = poisson_mean(_mixture([0.0, 1.0]), **kwargs)
    chex.assert_trees_all_close(mean, 2.0 * (1.0 + np.e))
    chex.assert_trees_all_close(variance, 0.0)


def test_custom_estimator_plugs_into_a_likelihood():
    """The inference classes accept any estimator through the same call."""
    estimator = _TotalRate({"T_obs": 1.0})
    data = {
        "data_group": (jnp.full((3, 5, 2), 0.5),),
        "log_ref_priors_group": (jnp.zeros((3, 5)),),
        "masks_group": (jnp.ones((3, 5), dtype=bool),),
        "N_pes": (jnp.full((3,), 5),),
    }
    out = DiscretePoissonLikelihood(estimator)(
        _mixture([0.75]), estimator.call_kwargs, **data
    )
    chex.assert_trees_all_close(out, 3 * 0.75 - np.exp(0.75))


def test_neural_subclass_overrides_only_the_sensitivity(linear_model_file):
    filename = linear_model_file(PARAMETERS, [0.0, 0.0], np.log(3.0))
    mixture = _mixture([0.0, 1.0])
    full = NeuralVTPoissonMean(jrd.key(0), PARAMETERS, filename, num_samples=32)
    half = _HalfVT(jrd.key(0), PARAMETERS, filename, num_samples=32)
    full_mean, full_variance = full(mixture, **full.call_kwargs)
    half_mean, half_variance = half(mixture, **half.call_kwargs)
    chex.assert_trees_all_close(half_mean, 0.5 * full_mean)
    chex.assert_trees_all_close(half_variance, 0.25 * full_variance, atol=1e-12)


def test_neural_log_sensitivity_fn_matches_the_method(linear_model_file):
    filename = linear_model_file(PARAMETERS, [1.0, -2.0], 0.5)
    estimator = NeuralVTPoissonMean(jrd.key(0), PARAMETERS, filename)
    x = jnp.asarray([[0.1, 0.2], [0.3, 0.4]])
    log_sensitivity, _, _ = estimator.get_estimators()
    chex.assert_trees_all_close(log_sensitivity(x), estimator.log_sensitivity(x))
    chex.assert_trees_all_close(log_sensitivity(x), x @ jnp.asarray([1.0, -2.0]) + 0.5)


def test_estimator_is_hashable_and_jittable(linear_model_file):
    """An estimator holds a dict and arrays, yet must stand in for a plain function."""
    filename = linear_model_file(PARAMETERS, [0.0, 0.0], np.log(3.0))
    estimator = NeuralVTPoissonMean(jrd.key(0), PARAMETERS, filename, num_samples=16)
    assert hash(estimator) == hash(estimator)

    def mean_of(log_scales):
        return estimator(_mixture(log_scales), **estimator.call_kwargs)[0]

    log_scales = jnp.asarray([0.0, 1.0])
    chex.assert_trees_all_close(jax.jit(mean_of)(log_scales), mean_of(log_scales))
    chex.assert_trees_all_close(
        jax.jit(estimator)(_mixture(log_scales), jnp.asarray(1.0))[0],
        mean_of(log_scales),
    )
