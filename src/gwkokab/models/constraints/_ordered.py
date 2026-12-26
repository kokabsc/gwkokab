# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Constraints on the ordering of a vector."""

from jax import numpy as jnp
from numpyro.distributions.constraints import (
    _SingletonConstraint,
    independent,
    positive,
)


class _IncreasingVector(_SingletonConstraint):
    r"""Constrain values to be increasing, i.e. :math:`\forall i<j,x_i\leq x_j`."""

    event_dim = 1

    def __call__(self, x):
        """Check that the last axis is increasing.

        Parameters
        ----------
        x : Array
            Values to check; the last axis is the vector.

        Returns
        -------
        Array
            Boolean mask of shape ``x.shape[:-1]``.
        """
        return jnp.all(x[..., 1:] >= x[..., :-1], axis=-1)

    def feasible_like(self, prototype):
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            An array of ones, which is (weakly) increasing.
        """
        return jnp.ones(prototype.shape, dtype=prototype.dtype)

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        The constraint is a stateless
        :class:`~numpyro.distributions.constraints._SingletonConstraint`, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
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
            :data:`True` if ``other`` is also a :class:`_IncreasingVector`.
        """
        return isinstance(other, _IncreasingVector)


class _DecreasingVector(_SingletonConstraint):
    r"""Constrain values to be decreasing, i.e. :math:`\forall i<j, x_i \geq x_j`."""

    event_dim = 1

    def __call__(self, x):
        """Check that the last axis is decreasing.

        Parameters
        ----------
        x : Array
            Values to check; the last axis is the vector.

        Returns
        -------
        Array
            Boolean mask of shape ``x.shape[:-1]``.
        """
        return jnp.all(x[..., 1:] <= x[..., :-1], axis=-1)

    def feasible_like(self, prototype):
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            An array of ones, which is (weakly) decreasing.
        """
        return jnp.ones(prototype.shape, dtype=prototype.dtype)

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        The constraint is a stateless
        :class:`~numpyro.distributions.constraints._SingletonConstraint`, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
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
            :data:`True` if ``other`` is also a :class:`_DecreasingVector`.
        """
        return isinstance(other, _DecreasingVector)


class _StrictlyIncreasingVector(_SingletonConstraint):
    r"""Constrain values to be strictly increasing, i.e. :math:`\forall i<j, x_i <
    x_j`.
    """

    event_dim = 1

    def __call__(self, x):
        """Check that the last axis is strictly increasing.

        Parameters
        ----------
        x : Array
            Values to check; the last axis is the vector.

        Returns
        -------
        Array
            Boolean mask of shape ``x.shape[:-1]``.
        """
        return jnp.all(x[..., 1:] > x[..., :-1], axis=-1)

    def feasible_like(self, prototype):
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            An array of ``1, 2, ..., n``.
        """
        return jnp.ones(prototype.shape, dtype=prototype.dtype) * jnp.arange(
            1, prototype.shape[-1] + 1, dtype=prototype.dtype
        )

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        The constraint is a stateless
        :class:`~numpyro.distributions.constraints._SingletonConstraint`, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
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
            :data:`True` if ``other`` is also a :class:`_StrictlyIncreasingVector`.
        """
        return isinstance(other, _StrictlyIncreasingVector)


class _StrictlyDecreasingVector(_SingletonConstraint):
    r"""Constrain values to be strictly decreasing, i.e. :math:`\forall i<j,x_i >
    x_j`.
    """

    event_dim = 1

    def __call__(self, x):
        """Check that the last axis is strictly decreasing.

        Parameters
        ----------
        x : Array
            Values to check; the last axis is the vector.

        Returns
        -------
        Array
            Boolean mask of shape ``x.shape[:-1]``.
        """
        return jnp.all(x[..., 1:] < x[..., :-1], axis=-1)

    def feasible_like(self, prototype):
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            An array of ``n, n-1, ..., 1``.
        """
        return jnp.ones(prototype.shape, dtype=prototype.dtype) * jnp.arange(
            prototype.shape[-1], 0, -1, dtype=prototype.dtype
        )

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        The constraint is a stateless
        :class:`~numpyro.distributions.constraints._SingletonConstraint`, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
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
            :data:`True` if ``other`` is also a :class:`_StrictlyDecreasingVector`.
        """
        return isinstance(other, _StrictlyDecreasingVector)


class _PositiveIncreasingVector(_SingletonConstraint):
    r"""Constrain values to be positive and increasing, i.e. :math:`\forall i<j,\ 0 <
    x_i \leq x_j`.
    """

    event_dim = 1

    def __call__(self, x):
        """Check that the last axis is positive and increasing.

        Parameters
        ----------
        x : Array
            Values to check; the last axis is the vector.

        Returns
        -------
        Array
            Boolean mask of shape ``x.shape[:-1]``.
        """
        return increasing_vector.check(x) & independent(positive, 1).check(x)

    def feasible_like(self, prototype):
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            An array of ones, which is positive and (weakly) increasing.
        """
        return jnp.ones(prototype.shape, dtype=prototype.dtype)

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        The constraint is a stateless
        :class:`~numpyro.distributions.constraints._SingletonConstraint`, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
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
            :data:`True` if ``other`` is also a :class:`_PositiveIncreasingVector`.
        """
        return isinstance(other, _PositiveIncreasingVector)


class _PositiveDecreasingVector(_SingletonConstraint):
    r"""Constrain values to be positive and decreasing, i.e. :math:`\forall i<j,\ x_i
    \geq x_j > 0`.
    """

    event_dim = 1

    def __call__(self, x):
        """Check that the last axis is positive and decreasing.

        Parameters
        ----------
        x : Array
            Values to check; the last axis is the vector.

        Returns
        -------
        Array
            Boolean mask of shape ``x.shape[:-1]``.
        """
        return decreasing_vector.check(x) & independent(positive, 1).check(x)

    def feasible_like(self, prototype):
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            An array of ones, which is positive and (weakly) decreasing.
        """
        return jnp.ones(prototype.shape, dtype=prototype.dtype)

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        The constraint is a stateless
        :class:`~numpyro.distributions.constraints._SingletonConstraint`, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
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
            :data:`True` if ``other`` is also a :class:`_PositiveDecreasingVector`.
        """
        return isinstance(other, _PositiveDecreasingVector)


increasing_vector = _IncreasingVector()
decreasing_vector = _DecreasingVector()
strictly_increasing_vector = _StrictlyIncreasingVector()
strictly_decreasing_vector = _StrictlyDecreasingVector()
positive_increasing_vector = _PositiveIncreasingVector()
positive_decreasing_vector = _PositiveDecreasingVector()
