# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the class-level PRNG key and the sample coordinate transformers."""

import numpy as np
import pytest
from jax import numpy as jnp, random as jrd

from gwkokab.analysis.base.prng import PRNGKeyMixin
from gwkokab.analysis.data.sample_transformer import (
    IdentitySampleTransformer,
    SampleTransformer,
)
from gwkokab.utils.logging.exceptions import LoggedValueError


@pytest.fixture
def keyed():
    """A throwaway subclass, since ``PRNGKeyMixin`` keeps its key on the *class*."""

    class Keyed(PRNGKeyMixin):
        pass

    return Keyed


class TestPRNGKeyMixin:
    def test_seed_is_recorded(self, keyed):
        keyed.init_rng_seed(37)

        assert keyed().seed == 37

    def test_key_is_split_on_every_access(self, keyed):
        """Two reads must never hand out the same stream."""
        keyed.init_rng_seed(0)
        instance = keyed()

        first, second = instance.rng_key, instance.rng_key

        assert not jnp.array_equal(jrd.uniform(first, (4,)), jrd.uniform(second, (4,)))

    def test_the_key_is_shared_across_instances(self, keyed):
        """The key lives on the class, so two instances advance the same stream."""
        keyed.init_rng_seed(0)
        one, two = keyed(), keyed()

        from_two_instances = [one.rng_key, two.rng_key]

        keyed.init_rng_seed(0)
        instance = keyed()
        from_one_instance = [instance.rng_key, instance.rng_key]

        for a, b in zip(from_two_instances, from_one_instance):
            assert jnp.array_equal(a, b)

    def test_reseeding_reproduces_the_stream(self, keyed):
        keyed.init_rng_seed(11)
        expected = jrd.uniform(keyed().rng_key, (8,))

        keyed.init_rng_seed(11)
        assert jnp.array_equal(jrd.uniform(keyed().rng_key, (8,)), expected)

    def test_different_seeds_give_different_streams(self, keyed):
        keyed.init_rng_seed(1)
        first = jrd.uniform(keyed().rng_key, (8,))

        keyed.init_rng_seed(2)
        assert not jnp.array_equal(jrd.uniform(keyed().rng_key, (8,)), first)

    @pytest.mark.parametrize("seed", [1.0, "3", None])
    def test_non_integer_seed_is_rejected(self, keyed, seed):
        with pytest.raises(LoggedValueError, match="Expected an integer seed"):
            keyed.init_rng_seed(seed)

    def test_negative_seed_is_rejected(self, keyed):
        with pytest.raises(LoggedValueError, match="non-negative"):
            keyed.init_rng_seed(-1)


class TestSampleTransformer:
    def test_is_abstract(self):
        with pytest.raises(TypeError):
            SampleTransformer()  # type: ignore[abstract]

    def test_identity_leaves_samples_untouched(self):
        samples = np.arange(12.0).reshape(4, 3)

        transformed = IdentitySampleTransformer().transform(samples)

        np.testing.assert_allclose(transformed, samples)

    def test_identity_jacobian_is_zero_per_sample(self):
        samples = np.arange(12.0).reshape(4, 3)
        transformer = IdentitySampleTransformer()

        log_det = transformer.log_abs_det_jacobian(samples, samples)

        assert log_det.shape == (4,)
        np.testing.assert_allclose(log_det, 0.0)

    def test_default_check_accepts_everything(self):
        samples = np.arange(12.0).reshape(4, 3)

        checked = IdentitySampleTransformer().check(samples, samples)

        assert checked.shape == (4,) and checked.all()
