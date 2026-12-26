# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Composition of transforms acting on disjoint slices of an event."""

from typing import Sequence, Tuple, Union

import jax
from jax import numpy as jnp
from jaxtyping import Array
from numpyro.distributions import constraints
from numpyro.distributions.transforms import (
    Transform,
)

from ..constraints import (
    all_constraint,
)


class BlockTransform(Transform):
    r"""A transform that applies multiple sub-transforms to disjoint slices of the event
    dimension.

    This class implements a block-separable transformation of the form

    .. math::

        T(x)
        = \big( T_1(x_{S_1}), \; T_2(x_{S_2}), \; \dots, \; T_K(x_{S_K}) \big),

    where each :math:`T_i` is a ``Transform`` and :math:`S_i` is a slice of the
    event dimension specified by ``event_slices``.  The slices must be
    pairwise disjoint so that no parameters or coordinates are shared between
    sub-transforms.

    Because each sub-transform acts independently on its own coordinate block,
    the Jacobian matrix has block-diagonal structure:

    .. math::

        J_T(x)
        =
        \begin{pmatrix}
            J_{T_1}(x_{S_1}) & 0 & \cdots & 0 \\
            0 & J_{T_2}(x_{S_2}) & \cdots & 0 \\
            \vdots & \vdots & \ddots & \vdots \\
            0 & 0 & \cdots & J_{T_K}(x_{S_K})
        \end{pmatrix}.

    Consequently, the log absolute determinant of the Jacobian factorizes:

    .. math::

        \log \left| \det J_T(x) \right|
        =
        \sum_{i=1}^K
        \log \left| \det J_{T_i}(x_{S_i}) \right|.

    Parameters
    ----------
    *transforms : Transform
        A sequence of sub-transforms :math:`T_1, \dots, T_K`. Each transform is
        applied independently to its corresponding slice of the input.
    event_slices : Sequence[Union[int, Tuple[int, int]]]
        A sequence specifying the slices :math:`S_i` of the event dimension.
        Each entry is either:
        - an integer ``j`` (interpreted as selecting ``x[..., j]``), or
        - a tuple ``(start, end)`` denoting the half-open interval
        :math:`[\mathrm{start}, \mathrm{end})`.

    Notes
    -----
    - The overall transformation is equivalent to a product of independent
      transforms acting on different subspaces.
    - No checks are performed to ensure that slices fully cover the event
      dimension or that the resulting concatenation is contiguous.

    Warning
    -------
    - ``event_slices`` **must be non-overlapping**. Overlapping slices violate
      the independence assumption and produce incorrect Jacobians.
    - Each sub-transform must be dimensionally compatible with the slice it
      receives.
    - If a slice misses part of the event dimension or overlaps with another,
      the forward and inverse mappings may not be valid.

    Examples
    --------
    >>> t1 = AffineTransform(loc=0.0, scale=1.0)
    >>> t2 = ExpTransform()
    >>> bt = BlockTransform(t1, t2, event_slices=[(0, 3), (3, 4)])
    >>> x = jnp.array([1.0, 2.0, 3.0, 0.5])
    >>> y = bt(x)
    >>> x_recovered = bt.inv(y)
    """

    def __init__(
        self,
        *transforms: Transform,
        event_slices: Sequence[Union[int, Tuple[int, int]]],
    ):
        self.event_slices = tuple(event_slices)
        self.transforms = transforms
        assert len(self.event_slices) == len(self.transforms), (
            "Number of event slices must match number of transforms."
            f"Got {len(self.event_slices)} slices and {len(self.transforms)} transforms."
        )

    @property
    def domain(self) -> constraints.Constraint:
        """Domain of the block transform.

        Returns
        -------
        constraints.Constraint
            An :func:`~gwkokab.models.constraints.all_constraint` requiring each slice to
            lie in the domain of its own sub-transform.
        """
        return all_constraint([t.domain for t in self.transforms], self.event_slices)

    @property
    def codomain(self) -> constraints.Constraint:
        """Codomain of the block transform.

        Returns
        -------
        constraints.Constraint
            An :func:`~gwkokab.models.constraints.all_constraint` requiring each slice to
            lie in the codomain of its own sub-transform.
        """
        return all_constraint([t.codomain for t in self.transforms], self.event_slices)

    @staticmethod
    def _block(x: Array, event_slice: Union[int, Tuple[int, int]]) -> Array:
        """Take the block of the event dimension that ``event_slice`` selects.

        Parameters
        ----------
        x : Array
            Array whose last axis is the event axis.
        event_slice : Union[int, Tuple[int, int]]
            A bare index, which drops the event axis, or a half-open ``(start, end)`` pair,
            which keeps it.

        Returns
        -------
        Array
            The selected block.
        """
        if isinstance(event_slice, int):
            return jax.lax.dynamic_index_in_dim(x, event_slice, axis=-1, keepdims=False)
        return jax.lax.dynamic_slice_in_dim(
            x, event_slice[0], event_slice[1] - event_slice[0], axis=-1
        )

    def _join(self, blocks: Sequence[Array]) -> Array:
        """Reassemble transformed blocks into a single event.

        A block selected by a bare index lost its event axis on the way in, so it is given
        back before the blocks are concatenated.

        Parameters
        ----------
        blocks : Sequence[Array]
            The transformed blocks, in the same order as ``event_slices``.

        Returns
        -------
        Array
            The blocks concatenated along the event axis.
        """
        return jnp.concatenate(
            [
                jnp.expand_dims(block, axis=-1)
                if isinstance(event_slice, int)
                else block
                for block, event_slice in zip(blocks, self.event_slices)
            ],
            axis=-1,
        )

    def __call__(self, x: Array) -> Array:
        """Apply each sub-transform to its own slice.

        Parameters
        ----------
        x : Array
            Values whose last axis is the event axis.

        Returns
        -------
        Array
            The transformed value, with the blocks reassembled.
        """
        return self._join([
            transform(self._block(x, event_slice))
            for transform, event_slice in zip(self.transforms, self.event_slices)
        ])

    def _inverse(self, y: Array) -> Array:
        """Apply the inverse of each sub-transform to its own slice.

        Parameters
        ----------
        y : Array
            Values in the codomain.

        Returns
        -------
        Array
            The preimage of ``y``.
        """
        return self._join([
            transform.inv(self._block(y, event_slice))
            for transform, event_slice in zip(self.transforms, self.event_slices)
        ])

    def log_abs_det_jacobian(self, x: Array, y: Array, intermediates=None):
        r"""Log absolute determinant of the block-diagonal Jacobian.

        Because the blocks are independent, the determinant factorises and the log
        determinant is the sum of the sub-transforms' contributions:

        .. math::
            \log\left|\det J_T(x)\right| =
            \sum_{i=1}^{K} \log\left|\det J_{T_i}(x_{S_i})\right|.

        An elementwise sub-transform reports one term per coordinate while one with an
        event dimension has already reduced its block, so any axes beyond the batch shape
        are summed away before the terms are added.

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Passed through to each sub-transform. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant, of the batch shape of ``x``.
        """
        batch_ndim = jnp.ndim(x) - 1
        log_detJ = 0.0
        for transform, event_slice in zip(self.transforms, self.event_slices):
            log_detJ_slice = transform.log_abs_det_jacobian(
                self._block(x, event_slice), self._block(y, event_slice), intermediates
            )
            # an elementwise sub-transform reports one term per coordinate, whereas one
            # with an event dimension has already reduced its block; sum away whatever
            # axes are left over so that every block contributes a batch-shaped term
            extra_ndim = jnp.ndim(log_detJ_slice) - batch_ndim
            if extra_ndim > 0:
                log_detJ_slice = jnp.sum(
                    log_detJ_slice,
                    axis=tuple(range(batch_ndim, jnp.ndim(log_detJ_slice))),
                )
            log_detJ += log_detJ_slice
        return log_detJ

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        Returns
        -------
        tuple
            The sub-transforms as children, with ``event_slices`` carried as static
            metadata.
        """
        return (self.transforms,), (
            ("transforms",),
            {"event_slices": self.event_slices},
        )

    def eq(self, value, static: bool = False):
        """Compare two block transforms structurally.

        Parameters
        ----------
        value : object
            The object to compare against.
        static : bool, optional
            Forwarded to each sub-transform's ``eq``. Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``value`` is a :class:`BlockTransform` with the same event
            slices and pairwise equal sub-transforms.
        """
        if not isinstance(value, BlockTransform):
            return False
        return self.event_slices == value.event_slices and all(
            t1.eq(t2, static=static)
            for t1, t2 in zip(self.transforms, value.transforms)
        )
