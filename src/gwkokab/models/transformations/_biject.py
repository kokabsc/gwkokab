# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""``biject_to`` rules for the constraints in :mod:`gwkokab.models.constraints`.

Importing this module is what registers them.
"""

from jax import numpy as jnp
from numpyro.distributions.transforms import (
    AbsTransform,
    AffineTransform,
    biject_to,
    ComposeTransform,
    OrderedTransform,
    PowerTransform,
    SigmoidTransform,
)

from ..constraints import (
    decreasing_vector,
    increasing_vector,
    mass_ratio_mass_sandwich,
    mass_sandwich,
    positive_decreasing_vector,
    positive_increasing_vector,
    strictly_decreasing_vector,
    strictly_increasing_vector,
)


@biject_to.register(type(positive_decreasing_vector))
@biject_to.register(type(decreasing_vector))
@biject_to.register(type(strictly_decreasing_vector))
def _transform_to_positive_ordered_vector(constraint):
    """Bijection from the unconstrained space to a positive, decreasing vector.

    Registered with :func:`~numpyro.distributions.transforms.biject_to` for
    :data:`~gwkokab.models.constraints.positive_decreasing_vector`,
    :data:`~gwkokab.models.constraints.decreasing_vector` and
    :data:`~gwkokab.models.constraints.strictly_decreasing_vector`.

    The chain takes an absolute value to reach the positive orthant, sorts into
    increasing order, and inverts elementwise, which reverses the order.

    Parameters
    ----------
    constraint : Constraint
        The constraint being bijected to. Unused; the transform is parameter-free.

    Returns
    -------
    ComposeTransform
        The bijection onto the constrained space.
    """
    return ComposeTransform([AbsTransform(), OrderedTransform(), PowerTransform(-1.0)])


@biject_to.register(type(positive_increasing_vector))
@biject_to.register(type(increasing_vector))
@biject_to.register(type(strictly_increasing_vector))
def _transform_to_positive_ordered_vector(constraint):
    """Bijection from the unconstrained space to a positive, increasing vector.

    Registered with :func:`~numpyro.distributions.transforms.biject_to` for
    :data:`~gwkokab.models.constraints.positive_increasing_vector`,
    :data:`~gwkokab.models.constraints.increasing_vector` and
    :data:`~gwkokab.models.constraints.strictly_increasing_vector`.

    The chain takes an absolute value to reach the positive orthant and then sorts into
    increasing order.

    Parameters
    ----------
    constraint : Constraint
        The constraint being bijected to. Unused; the transform is parameter-free.

    Returns
    -------
    ComposeTransform
        The bijection onto the constrained space.
    """
    return ComposeTransform([AbsTransform(), OrderedTransform()])


@biject_to.register(mass_sandwich)
def _transform_to_mass_sandwich(constraint):
    r"""Bijection from the unconstrained space onto a mass sandwich.

    Registered with :func:`~numpyro.distributions.transforms.biject_to` for
    :data:`~gwkokab.models.constraints.mass_sandwich`. The chain orders the pair
    decreasingly, squashes it into :math:`(0, 1)` with a sigmoid, and rescales onto
    :math:`[m_\min, m_\max]`, giving :math:`m_\min \leq m_2 \leq m_1 \leq m_\max`.

    Parameters
    ----------
    constraint : _MassSandwichConstraint
        The constraint being bijected to; supplies the mass bounds.

    Returns
    -------
    ComposeTransform
        The bijection onto the constrained space.
    """
    return ComposeTransform([
        AbsTransform(),
        OrderedTransform(),
        PowerTransform(-1.0),
        SigmoidTransform(),
        AffineTransform(loc=constraint.mmin, scale=constraint.mmax - constraint.mmin),
    ])


@biject_to.register(mass_ratio_mass_sandwich)
def _transform_to_mass_sandwich(constraint):
    r"""Bijection from the unconstrained space onto a mass-ratio mass sandwich.

    Registered with :func:`~numpyro.distributions.transforms.biject_to` for
    :data:`~gwkokab.models.constraints.mass_ratio_mass_sandwich`. As for
    :data:`~gwkokab.models.constraints.mass_sandwich`, except that the affine step
    rescales only the first coordinate onto :math:`[m_\min, m_\max]` and leaves the
    second in :math:`[0, 1]`, where the mass ratio lives.

    Parameters
    ----------
    constraint : _MassRatioMassSandwichConstraint
        The constraint being bijected to; supplies the mass bounds.

    Returns
    -------
    ComposeTransform
        The bijection onto the constrained space.
    """
    return ComposeTransform([
        AbsTransform(),
        OrderedTransform(),
        PowerTransform(-1.0),
        SigmoidTransform(),
        AffineTransform(
            loc=jnp.array([constraint.mmin, 0.0]),
            scale=jnp.array([constraint.mmax - constraint.mmin, 1.0]),
        ),
    ])
