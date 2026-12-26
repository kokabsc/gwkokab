# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Constraints keeping a pair of masses inside a mass window."""

from jax import numpy as jnp
from jaxtyping import Array
from numpyro.distributions.constraints import (
    Constraint,
)


class _MassSandwichConstraint(Constraint):
    r"""Constrain mass values to lie within a sandwiched interval.

    .. math::
        m_{\text{min}} \leq m_2 \leq m_1 \leq m_{\text{max}}

    Expects the last axis of the checked value to be :math:`(m_1, m_2)`.

    Parameters
    ----------
    mmin : float
        Minimum mass :math:`m_\min`.
    mmax : float
        Maximum mass :math:`m_\max`.
    """

    event_dim = 1

    def __init__(self, mmin: float, mmax: float):
        self.mmin = mmin
        self.mmax = mmax

    def __call__(self, x: Array) -> Array:
        r"""Check the sandwich constraint.

        Parameters
        ----------
        x : Array
            Values whose last axis is :math:`(m_1, m_2)`.

        Returns
        -------
        Array
            Boolean mask, true where
            :math:`0 < m_\min \leq m_2 \leq m_1 \leq m_\max`.
        """
        m1, m2 = jnp.unstack(x, axis=-1)
        mask = jnp.logical_and(jnp.less(0.0, self.mmin), jnp.less_equal(self.mmin, m2))
        mask = jnp.logical_and(mask, jnp.less_equal(m2, m1))
        mask = jnp.logical_and(mask, jnp.less_equal(m1, self.mmax))
        return jnp.asarray(mask, dtype=bool)

    def feasible_like(self, prototype: Array) -> Array:
        r"""Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            An array filled with the midpoint
            :math:`(m_\min + m_\max)/2`, which satisfies the sandwich with
            :math:`m_1 = m_2`.
        """
        return jnp.full(prototype.shape, (self.mmin + self.mmax) * 0.5)

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        Returns
        -------
        tuple
            The children and the auxiliary metadata, in the layout NumPyro's constraint
            registry expects.
        """
        return (self.mmin, self.mmax), (("mmin", "mmax"), dict())

    def eq(self, other: object, static: bool = False) -> bool:
        """Compare two constraints structurally.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.constraints.Constraint.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is a :class:`_MassSandwichConstraint` with the same bounds.
        """
        if not isinstance(other, _MassSandwichConstraint):
            return False
        return jnp.array_equal(self.mmin, other.mmin) & jnp.array_equal(
            self.mmax, other.mmax
        )


class _MassRatioMassSandwichConstraint(Constraint):
    r"""Constrain the primary mass and mass ratio to a sandwiched region.

    This is a transformed version of the :class:`_MassSandwichConstraint`, expressed in
    :math:`(m_1, q)` coordinates.

    .. math::
        \begin{align*}
            m_{\text{min}}             & \leq m_1 \leq m_{\max} \\
            \frac{m_{\text{min}}}{m_1} & \leq q   \leq 1
        \end{align*}

    Expects the last axis of the checked value to be :math:`(m_1, q)`.

    Parameters
    ----------
    mmin : float
        Minimum mass :math:`m_\min`.
    mmax : float
        Maximum mass :math:`m_\max`.
    """

    event_dim = 1

    def __init__(self, mmin: float, mmax: float):
        self.mmin = mmin
        self.mmax = mmax

    def __call__(self, x: Array) -> Array:
        r"""Check the sandwich constraint in mass-ratio coordinates.

        Parameters
        ----------
        x : Array
            Values whose last axis is :math:`(m_1, q)`.

        Returns
        -------
        Array
            Boolean mask, true where :math:`m_2 = m_1 q` satisfies
            :math:`0 < m_\min \leq m_2 \leq m_1 \leq m_\max`.
        """
        m1, q = jnp.unstack(x, axis=-1)
        m2 = jnp.multiply(m1, q)
        mask = jnp.logical_and(jnp.less(0.0, self.mmin), jnp.less_equal(self.mmin, m2))
        mask = jnp.logical_and(mask, jnp.less_equal(m2, m1))
        mask = jnp.logical_and(mask, jnp.less_equal(m1, self.mmax))
        return jnp.asarray(mask, dtype=bool)

    def feasible_like(self, prototype: Array) -> Array:
        r"""Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose last axis has size 2,
            holding :math:`(m_1, q)`.

        Returns
        -------
        Array
            An array with :math:`m_1` at the midpoint :math:`(m_\min + m_\max)/2` and
            :math:`q = m_\min/m_1`, the smallest admissible ratio.

        Raises
        ------
        AssertionError
            If ``prototype`` is scalar or its last axis is not of size 2.
        """
        assert prototype.ndim >= 1, "Prototype must have at least one dimension."
        assert prototype.shape[-1] == 2, (
            "Prototype must have last dimension of size 2 for mass and mass ratio."
        )
        shape = prototype.shape[:-1]
        m1 = (self.mmin + self.mmax) * 0.5
        q = jnp.clip(self.mmin / m1, 0.0, 1.0)
        m1 = jnp.broadcast_to(m1, shape)
        q = jnp.broadcast_to(q, shape)
        return jnp.stack((m1, q), axis=-1)

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        Returns
        -------
        tuple
            The children and the auxiliary metadata, in the layout NumPyro's constraint
            registry expects.
        """
        return (self.mmin, self.mmax), (("mmin", "mmax"), dict())

    def eq(self, other: object, static: bool = False) -> bool:
        """Compare two constraints structurally.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.constraints.Constraint.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is a :class:`_MassRatioMassSandwichConstraint` with the same bounds.
        """
        if not isinstance(other, _MassRatioMassSandwichConstraint):
            return False
        return jnp.array_equal(self.mmin, other.mmin) & jnp.array_equal(
            self.mmax, other.mmax
        )


mass_sandwich = _MassSandwichConstraint
mass_ratio_mass_sandwich = _MassRatioMassSandwichConstraint
