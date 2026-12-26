# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Constraints built out of other constraints."""

from collections.abc import Sequence
from typing import Tuple, Union

from jax import lax, numpy as jnp
from jaxtyping import Array
from numpyro.distributions.constraints import (
    Constraint,
)
from numpyro.distributions.transforms import Transform


class _AllConstraint(Constraint):
    """Constrain disjoint slices of the event axis to satisfy their own constraints.

    Each constraint is paired with the slice of the event axis it governs, and a value
    is admissible only if every slice satisfies its own constraint. This is how
    :class:`~gwkokab.models.utils.JointDistribution` builds its support out of the
    supports of its marginals.

    Parameters
    ----------
    constraints : Sequence[Constraint]
        One constraint per slice.
    event_slices : Sequence[int | Tuple[int, int]]
        Position of each slice on the event axis: an ``int`` index for a scalar slice,
        a ``(start, stop)`` pair for a contiguous block. Must be the same length as
        ``constraints``.

    Raises
    ------
    AssertionError
        If ``constraints`` and ``event_slices`` have different lengths.
    """

    event_dim = -1

    def __init__(
        self,
        constraints: Sequence[Constraint],
        event_slices: Sequence[int | Tuple[int, int]],
    ):
        assert len(constraints) == len(event_slices), (
            f"Number of constraints ({len(constraints)}) must match the number of "
            f"event slices ({len(event_slices)})"
        )
        self.constraints = constraints
        self.event_slices = event_slices

    def __call__(self, x):
        """Check every slice against its own constraint.

        Parameters
        ----------
        x : Array
            Values whose last axis is the event axis.

        Returns
        -------
        Array
            Boolean mask, true where all slices satisfy their constraints.
        """
        mask = None
        for constraint, event_slice in zip(self.constraints, self.event_slices):
            if isinstance(event_slice, int):
                x_slice = lax.dynamic_index_in_dim(
                    x, event_slice, axis=self.event_dim, keepdims=False
                )
            else:
                x_slice = lax.dynamic_slice_in_dim(
                    x,
                    event_slice[0],
                    event_slice[1] - event_slice[0],
                    axis=self.event_dim,
                )
            if mask is None:
                mask = constraint.check(x_slice)
            else:
                mask = jnp.logical_and(mask, constraint.check(x_slice))
        return mask

    def feasible_like(self, prototype: Array) -> Array:
        """Produce a value satisfying every constraint, shaped like ``prototype``.

        Each slice's own ``feasible_like`` is evaluated and the results are concatenated
        back along the event axis, broadcasting scalar slices up to the prototype's rank.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            A feasible value with the same event layout as ``prototype``.
        """
        feasible_values = []
        for constraint, event_slice in zip(self.constraints, self.event_slices):
            if isinstance(event_slice, int):
                prototype_slice = lax.dynamic_index_in_dim(
                    prototype, event_slice, axis=self.event_dim, keepdims=False
                )
            else:
                prototype_slice = lax.dynamic_slice_in_dim(
                    prototype,
                    event_slice[0],
                    event_slice[1] - event_slice[0],
                    axis=self.event_dim,
                )
            feasible_values.append(constraint.feasible_like(prototype_slice))
        max_ndim = prototype.ndim
        feasible_values = [
            jnp.expand_dims(
                feasible_value, axis=tuple(range(feasible_value.ndim, max_ndim))
            )
            if feasible_value.ndim < max_ndim
            else feasible_value
            for feasible_value in feasible_values
        ]
        feasible_value = jnp.concatenate(feasible_values, axis=-1)
        return feasible_value

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        Returns
        -------
        tuple
            The children and the auxiliary metadata, in the layout NumPyro's constraint
            registry expects.
        """
        return (self.constraints,), (
            ("constraints",),
            {"event_slices": self.event_slices},
        )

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
            :data:`True` if ``other`` is an :class:`_AllConstraint` over an equal sequence of constraints.
        """
        if not isinstance(other, _AllConstraint):
            return False
        if len(self.constraints) != len(other.constraints):
            return False
        return all(
            constraint == other_constraint
            for constraint, other_constraint in zip(
                self.constraints, other.constraints, strict=True
            )
        )


class _AnyConstraint(Constraint):
    """Constrain values to satisfy at least one of the constraints.

    Unlike :class:`_AllConstraint`, every constraint is applied to the whole value
    rather than to a slice of it, and the masks are combined with a logical *or*.

    Parameters
    ----------
    constraints : Sequence[Constraint]
        The alternatives; at least one must be satisfied. Must be non-empty.
    """

    def __init__(self, constraints: Sequence[Constraint]):
        self.constraints = constraints

    def __call__(self, x):
        """Check the value against each alternative in turn.

        Parameters
        ----------
        x : Array
            Values to check.

        Returns
        -------
        Array
            Boolean mask, true where at least one constraint is satisfied.
        """
        mask = self.constraints[0].check(x)
        for constraint in self.constraints[1:]:
            mask |= constraint.check(x)
        return mask

    def feasible_like(self, prototype: Array) -> Array:
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            A value feasible under the *first* alternative, which suffices
            because only one alternative has to hold.
        """
        return self.constraints[0].feasible_like(prototype)

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        Returns
        -------
        tuple
            The children and the auxiliary metadata, in the layout NumPyro's constraint
            registry expects.
        """
        return (self.constraints,), (("constraints",), dict())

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
            :data:`True` if ``other`` is an :class:`_AnyConstraint` over an equal sequence of constraints.
        """
        if not isinstance(other, _AnyConstraint):
            return False
        if len(self.constraints) != len(other.constraints):
            return False
        return all(
            constraint == other_constraint
            for constraint, other_constraint in zip(
                self.constraints, other.constraints, strict=True
            )
        )


class _TransformedConstraint(Constraint):
    """The image of a constraint under a chain of transforms.

    A value is admissible if unwinding the transforms lands it in ``base_support``, and
    if every intermediate value lies in the corresponding transform's codomain. This is
    narrower than the codomain of the final transform alone, which is what NumPyro would
    otherwise report for a transformed distribution.

    Parameters
    ----------
    base_support : Constraint
        The constraint satisfied before any transform is applied.
    transforms : Union[Transform, Sequence[Transform]]
        The transform, or chain of transforms, applied to the base space in order.

    See Also
    --------
    gwkokab.models.utils.ExtendedSupportTransformedDistribution
    """

    def __init__(
        self,
        base_support: Constraint,
        transforms: Union[Transform, Sequence[Transform]],
    ):
        self.base_support = base_support
        if isinstance(transforms, Transform):
            self.transforms = (transforms,)
        else:
            self.transforms = tuple(transforms)

    def __call__(self, x: Array) -> Array:
        """Check values by unwinding the transform chain.

        Parameters
        ----------
        x : Array
            Values in the transformed space.

        Returns
        -------
        Array
            Boolean mask, true where ``x`` lies in every transform's codomain and
            its preimage lies in ``base_support``.
        """
        y = x
        mask = jnp.ones(x.shape[:-1], dtype=bool)
        for transform in reversed(self.transforms):
            mask = jnp.logical_and(mask, transform.codomain.check(y))
            y = transform.inv(y)
        mask = jnp.logical_and(mask, self.base_support.check(y))
        return mask

    def feasible_like(self, prototype: Array) -> Array:
        """Produce a value satisfying the constraint, shaped like ``prototype``.

        Parameters
        ----------
        prototype : Array
            Array whose shape and dtype to match.

        Returns
        -------
        Array
            A feasible value of ``base_support``, pushed forward through the
            transform chain.
        """
        fl = self.base_support.feasible_like(prototype)
        for transform in self.transforms:
            fl = transform(fl)
        return fl

    def tree_flatten(self):
        """Flatten the constraint into a JAX pytree.

        Returns
        -------
        tuple
            The children and the auxiliary metadata, in the layout NumPyro's constraint
            registry expects.
        """
        return (self.base_support, self.transforms), (
            ("base_support", "transforms"),
            dict(),
        )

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
            :data:`True` if ``other`` is a :class:`_TransformedConstraint` with an equal base support and
            transform chain.
        """
        if not isinstance(other, _TransformedConstraint):
            return False
        if len(self.transforms) != len(other.transforms):
            return False
        return self.base_support == other.base_support and all(
            transform == other_transform
            for transform, other_transform in zip(self.transforms, other.transforms)
        )


all_constraint = _AllConstraint
any_constraint = _AnyConstraint
transform_constraint = _TransformedConstraint
