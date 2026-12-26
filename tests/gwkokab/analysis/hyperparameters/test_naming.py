# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the indexed hyper-parameter name expansion."""

import pytest

from gwkokab.analysis.hyperparameters.naming import expand_arguments


@pytest.mark.parametrize(
    ("arg", "n", "expected"),
    [
        ("physics", 3, ["physics_0", "physics_1", "physics_2"]),
        ("alpha_pl", 1, ["alpha_pl_0"]),
        ("log_rate", 0, []),
    ],
)
def test_expand_arguments(arg, n, expected):
    assert expand_arguments(arg, n) == expected
