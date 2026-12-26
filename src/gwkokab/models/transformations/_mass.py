# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Changes of mass coordinates."""

from jax import numpy as jnp
from jaxtyping import Array
from numpyro.distributions import constraints
from numpyro.distributions.transforms import (
    Transform,
)

from gwkokab.physics.coordinates import (
    chirp_mass,
    delta_m,
    delta_m_to_symmetric_mass_ratio,
    m1_q_to_m2,
    m2_q_to_m1,
    mass_ratio,
    Mc_eta_to_m1_m2,
    symmetric_mass_ratio,
    total_mass,
)

from ..constraints import positive_decreasing_vector


class PrimaryMassAndMassRatioToComponentMassesTransform(Transform):
    r"""Transforms a primary mass and mass ratio to component masses.

    .. math::
        f: (m_1, q)\to (m_1, m_1q)

    .. math::
        f^{-1}: (m_1, m_2)\to (m_1, m_2/m_1)
    """

    domain = constraints.independent(
        constraints.interval(
            jnp.zeros((2,)), jnp.array([jnp.finfo(jnp.result_type(float)).max, 1.0])
        ),
        1,
    )
    r""":math:`\mathcal{D}(f) = \mathbb{R}^2_+\times[0, 1]`"""
    codomain = positive_decreasing_vector
    r""":math:`\mathcal{C}(f)=\{(m_1, m_2)\in\mathbb{R}^2_+\mid m_1\geq m_2>0\}`"""

    def __call__(self, x: Array):
        """Map the primary mass and mass ratio :math:`(m_1, q)` to the component masses
        :math:`(m_1, m_1 q)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m1, q = jnp.unstack(x, axis=-1)
        m2 = jnp.multiply(m1, q)
        m1m2 = jnp.stack((m1, m2), axis=-1)
        return m1m2

    def _inverse(self, y: Array):
        """Map the component masses :math:`(m_1, m_2)` back to the primary mass and mass
        ratio :math:`(m_1, m_2/m_1)`.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        m1, m2 = jnp.unstack(y, axis=-1)
        q = mass_ratio(m2=m2, m1=m1)
        m1q = jnp.stack((m1, q), axis=-1)
        return m1q

    def log_abs_det_jacobian(self, x: Array, y: Array, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = \ln(|m_1|)

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Accepted for API compatibility and ignored. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        m1 = x[..., 0]
        return jnp.log(jnp.abs(m1))

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        The transform is stateless, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
        """Compare two transforms.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.transforms.Transform.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is also a :class:`PrimaryMassAndMassRatioToComponentMassesTransform`. The transform is
            stateless, so type identity is enough.
        """
        if not isinstance(other, PrimaryMassAndMassRatioToComponentMassesTransform):
            return False
        return self.domain == other.domain


class ComponentMassesToChirpMassAndSymmetricMassRatio(Transform):
    r"""Transforms component masses to chirp mass and symmetric mass ratio.

    .. math::
        f: (m_1, m_2)\to \left(\frac{(m_1m_2)^{3/5}}{(m_1+m_2)^{1/5}}, \frac{m_1m_2}{(m_1+m_2)^{2}}\right)
    """

    domain = positive_decreasing_vector
    r""":math:`\mathcal{D}(f)=\{(m_1,m_2)\in\mathbb{R}^2_+\mid m_1\geq m_2>0\}`"""

    codomain = constraints.independent(
        constraints.interval(
            jnp.zeros((2,)), jnp.array([jnp.finfo(jnp.result_type(float)).max, 0.25])
        ),
        1,
    )
    r""":math:`\mathcal{C}(f) = \mathbb{R}^2_+\times[0, 0.25]`"""

    def __call__(self, x):
        r"""Map the component masses :math:`(m_1, m_2)` to the chirp mass and symmetric
        mass ratio :math:`(M_c, \eta)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m1, m2 = jnp.unstack(x, axis=-1)
        Mc = chirp_mass(m1=m1, m2=m2)
        eta = symmetric_mass_ratio(m1=m1, m2=m2)
        return jnp.stack((Mc, eta), axis=-1)

    def _inverse(self, y):
        r"""Map the chirp mass and symmetric mass ratio :math:`(M_c, \eta)` back to the
        component masses :math:`(m_1, m_2)`.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        Mc, eta = jnp.unstack(y, axis=-1)
        m1, m2 = Mc_eta_to_m1_m2(Mc=Mc, eta=eta)
        return jnp.stack((m1, m2), axis=-1)

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right)=\frac{6}{5}\ln(\eta)+\frac{1}{2}\ln(1-4\eta)-\ln(M_c)

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Accepted for API compatibility and ignored. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        Mc, eta = jnp.unstack(y, axis=-1)
        log_detJ = 1.2 * jnp.log(eta) + 0.5 * jnp.log1p(-4.0 * eta) - jnp.log(Mc)
        return log_detJ

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        The transform is stateless, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
        """Compare two transforms.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.transforms.Transform.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is also a :class:`ComponentMassesToChirpMassAndSymmetricMassRatio`. The transform is
            stateless, so type identity is enough.
        """
        if not isinstance(other, ComponentMassesToChirpMassAndSymmetricMassRatio):
            return False
        return self.domain == other.domain


class DeltaToSymmetricMassRatio(Transform):
    r"""Transforms delta to symmetric mass ratio.

    .. math::
        \eta = f(\delta) = \frac{1-\delta^2}{4}

    .. math::
        \delta = f^{-1}(\eta) = \sqrt{1-4\eta}
    """

    domain = constraints.unit_interval
    r""":math:`\mathcal{D}(f) = [0, 1]`"""
    codomain = constraints.interval(0.0, 0.25)
    r""":math:`\mathcal{C}(f) = [0, 0.25]`"""

    def __call__(self, x):
        r"""Map a fractional mass difference to a symmetric mass ratio.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        delta_sq = jnp.square(x)
        return jnp.multiply(jnp.subtract(1.0, delta_sq), 0.25)

    def _inverse(self, y):
        r"""Map a symmetric mass ratio back to a fractional mass difference.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        eta4 = jnp.multiply(4, y)
        return jnp.sqrt(jnp.subtract(1, eta4))

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = \ln(\delta) - \ln(2)

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Accepted for API compatibility and ignored. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        return jnp.subtract(jnp.log(x), jnp.log(2.0))

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        The transform is stateless, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
        """Compare two transforms.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.transforms.Transform.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is also a :class:`DeltaToSymmetricMassRatio`. The transform is
            stateless, so type identity is enough.
        """
        return isinstance(other, type(self))


class ComponentMassesToChirpMassAndDelta(Transform):
    r"""Transforms component masses to chirp mass and delta.

    .. math::
        f: (m_1, m_2) \to (M_c, \delta)
    """

    domain = positive_decreasing_vector
    r""":math:`\mathcal{D}(f)=\{(m_1,m_2)\in\mathbb{R}^2_+\mid m_1\geq m_2>0\}`"""

    codomain = constraints.independent(
        constraints.interval(
            jnp.zeros(2), jnp.array([jnp.finfo(jnp.result_type(float)).max, 1.0])
        ),
        1,
    )
    r""":math:`\mathcal{C}(f) = \mathbb{R}^2_+\times[0, 1]`"""

    def __call__(self, x):
        r"""Map the component masses :math:`(m_1, m_2)` to the chirp mass and fractional
        mass difference :math:`(M_c, \delta)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m1 = x[..., 0]
        m2 = x[..., 1]
        Mc = chirp_mass(m1=m1, m2=m2)
        delta = delta_m(m1=m1, m2=m2)
        return jnp.stack((Mc, delta), axis=-1)

    def _inverse(self, y):
        r"""Map the chirp mass and fractional mass difference :math:`(M_c, \delta)` back
        to the component masses :math:`(m_1, m_2)`.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        Mc, delta = jnp.unstack(y, axis=-1)
        eta = delta_m_to_symmetric_mass_ratio(delta_m=delta)
        m1, m2 = Mc_eta_to_m1_m2(Mc=Mc, eta=eta)
        return jnp.stack((m1, m2), axis=-1)

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = \ln(2M_c) - 2\ln(m_1+m_2)

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Accepted for API compatibility and ignored. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        m1, m2 = jnp.unstack(x, axis=-1)
        M = total_mass(m1=m1, m2=m2)
        log_Mc = jnp.log(y[..., 0])
        log_detJ = jnp.log(2.0)
        log_detJ = jnp.add(log_detJ, log_Mc)
        log_detJ = jnp.add(log_detJ, jnp.multiply(-2.0, jnp.log(M)))
        return log_detJ

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        The transform is stateless, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
        """Compare two transforms.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.transforms.Transform.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is also a :class:`ComponentMassesToChirpMassAndDelta`. The transform is
            stateless, so type identity is enough.
        """
        return isinstance(other, type(self))


class ComponentMassesToPrimaryMassAndMassRatio(Transform):
    r"""Transforms component masses and redshift to primary mass and mass ratio.

    .. math::
        f: (m_1, m_2) \to (m_1, q)

    .. math::
        f^{-1}: (m_1, q) \to (m_1, m_2)
    """

    domain = positive_decreasing_vector
    r""":math:`\mathcal{D}(f)=\{(m_1,m_2)\in\mathbb{R}^2_+\mid m_1\geq m_2>0\}`"""

    codomain = constraints.independent(
        constraints.open_interval(
            jnp.zeros(2), jnp.array([jnp.finfo(jnp.result_type(float)).max, 1.0])
        ),
        1,
    )
    r""":math:`\mathcal{C}(f) = \mathbb{R}^2_+\times(0, 1)`"""

    def __call__(self, x):
        """Map the component masses :math:`(m_1, m_2)` to the primary mass and mass
        ratio :math:`(m_1, m_2/m_1)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m1, m2 = jnp.unstack(x, axis=-1)
        q = mass_ratio(m1=m1, m2=m2)
        return jnp.stack((m1, q), axis=-1)

    def _inverse(self, y):
        """Map the primary mass and mass ratio :math:`(m_1, q)` back to the component
        masses :math:`(m_1, m_1 q)`.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        m1, q = jnp.unstack(y, axis=-1)
        m2 = m1_q_to_m2(m1=m1, q=q)
        return jnp.stack((m1, m2), axis=-1)

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = -\ln(|m_1|)

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Accepted for API compatibility and ignored. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        m1 = x[..., 0]
        return -jnp.log(jnp.abs(m1))

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        The transform is stateless, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
        """Compare two transforms.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.transforms.Transform.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is also a :class:`ComponentMassesToPrimaryMassAndMassRatio`. The transform is
            stateless, so type identity is enough.
        """
        return isinstance(other, type(self))


class ComponentMassesToMassRatioAndSecondaryMass(Transform):
    r"""Transforms component masses and redshift to mass ratio and secondary mass.

    .. math::
        f: (m_1, m_2) \to (q, m_2)

    .. math::
        f^{-1}: (q, m_2) \to (m_1, m_2)
    """

    domain = positive_decreasing_vector
    r""":math:`\mathcal{D}(f)=\{(m_1,m_2)\in\mathbb{R}^2_+\mid m_1\geq m_2>0\}`"""

    codomain = constraints.independent(
        constraints.interval(
            jnp.zeros(2), jnp.array([1.0, jnp.finfo(jnp.result_type(float)).max])
        ),
        1,
    )
    r""":math:`\mathcal{C}(f) = [0, 1]\times\mathbb{R}_+`"""

    def __call__(self, x):
        """Map the component masses :math:`(m_1, m_2)` to the mass ratio and secondary
        mass :math:`(m_2/m_1, m_2)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m1, m2 = jnp.unstack(x, axis=-1)
        q = mass_ratio(m1=m1, m2=m2)
        return jnp.stack((q, m2), axis=-1)

    def _inverse(self, y):
        """Map the mass ratio and secondary mass :math:`(q, m_2)` back to the component
        masses :math:`(m_2/q, m_2)`.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        q, m2 = jnp.unstack(y, axis=-1)
        m1 = m2_q_to_m1(m2=m2, q=q)
        return jnp.stack((m1, m2), axis=-1)

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = \ln(q) - \ln(m_1)

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Accepted for API compatibility and ignored. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        m1 = x[..., 0]
        q = y[..., 0]
        return jnp.log(q) - jnp.log(m1)

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        The transform is stateless, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
        """Compare two transforms.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.transforms.Transform.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is also a :class:`ComponentMassesToMassRatioAndSecondaryMass`. The transform is
            stateless, so type identity is enough.
        """
        return isinstance(other, type(self))


class ComponentMassesToTotalMassAndMassRatio(Transform):
    r"""Transforms component masses to total mass and mass ratio.

    .. math::
        f: (m_1, m_2) \to (M, q)
    """

    domain = positive_decreasing_vector
    codomain = constraints.independent(
        constraints.interval(
            jnp.zeros(2), jnp.array([jnp.finfo(jnp.result_type(float)).max, 1.0])
        ),
        1,
    )

    def __call__(self, x):
        """Map the component masses :math:`(m_1, m_2)` to the total mass and mass ratio
        :math:`(m_1 + m_2, m_2/m_1)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m1, m2 = jnp.unstack(x, axis=-1)
        M = total_mass(m1=m1, m2=m2)
        q = mass_ratio(m1=m1, m2=m2)
        return jnp.stack((M, q), axis=-1)

    def _inverse(self, y):
        """Map the total mass and mass ratio back to the component masses.

        Parameters
        ----------
        y : Array
            Values :math:`(M, q)` stacked along the last axis.

        Returns
        -------
        Array
            The component masses :math:`(M/(1+q), qM/(1+q))`. The division is guarded
            against :math:`q = -1`, which is outside the codomain but can be reached by an
            unconstrained sampler; infinity is returned there rather than a NaN gradient.
        """
        M, q = jnp.unstack(y, axis=-1)
        safe_q = jnp.where(q == -1.0, 1.0, q)
        m1 = jnp.where(q == -1.0, jnp.inf, M / (1 + safe_q))
        m2 = m1_q_to_m2(m1=m1, q=q)
        return jnp.stack((m1, m2), axis=-1)

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = \ln(1+q) - \ln(m_1)

        Parameters
        ----------
        x : Array
            Values in the domain.
        y : Array
            The corresponding values in the codomain.
        intermediates : Any, optional
            Accepted for API compatibility and ignored. Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        m1 = x[..., 0]
        q = y[..., 1]
        return jnp.log(1 + q) - jnp.log(m1)

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        The transform is stateless, so it has no
        children and no metadata.

        Returns
        -------
        tuple
            Two empty containers.
        """
        return (), ((), dict())

    def eq(self, other, static: bool = False):
        """Compare two transforms.

        Parameters
        ----------
        other : object
            The object to compare against.
        static : bool, optional
            Accepted for API compatibility with
            :meth:`numpyro.distributions.transforms.Transform.eq` and ignored.
            Defaults to :data:`False`.

        Returns
        -------
        bool
            :data:`True` if ``other`` is also a :class:`ComponentMassesToTotalMassAndMassRatio`. The transform is
            stateless, so type identity is enough.
        """
        return isinstance(other, type(self))
