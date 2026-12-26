# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""Provides implementation of various constraints using
:class:`~numpyro.distributions.constraints.Constraint`.

Two families live here. The *ordering* constraints (increasing, decreasing, their
strict and positive variants) apply to a whole vector and are what keep an ordered
set of hyper-parameters -- successive Gaussian means, the break points of a broken
power law -- from swapping places during sampling. The *mass* constraints encode the
sandwich :math:`m_\min \leq m_2 \leq m_1 \leq m_\max` in either mass coordinates.

:data:`all_constraint` and :data:`any_constraint` combine constraints, the former
slice-wise across the event axis, which is how
:class:`~gwkokab.models.utils.JointDistribution` derives its support from those of
its marginals. :data:`transform_constraint` pushes a support through a chain of
transforms, which is what
:class:`~gwkokab.models.utils.ExtendedSupportTransformedDistribution` uses.

Public names are lower-case aliases of the private classes: the parameterised ones
(:data:`mass_sandwich`, :data:`all_constraint`, ...) alias the class itself and must
be called, while the parameter-free ones (:data:`increasing_vector`, ...) alias a
singleton instance.
"""

from ._combinators import (
    all_constraint as all_constraint,
    any_constraint as any_constraint,
    transform_constraint as transform_constraint,
)
from ._mass import (
    mass_ratio_mass_sandwich as mass_ratio_mass_sandwich,
    mass_sandwich as mass_sandwich,
)
from ._ordered import (
    decreasing_vector as decreasing_vector,
    increasing_vector as increasing_vector,
    positive_decreasing_vector as positive_decreasing_vector,
    positive_increasing_vector as positive_increasing_vector,
    strictly_decreasing_vector as strictly_decreasing_vector,
    strictly_increasing_vector as strictly_increasing_vector,
)
