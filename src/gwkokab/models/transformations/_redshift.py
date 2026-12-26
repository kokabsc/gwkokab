# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Transforms involving the redshift: detector-frame masses and distance."""

from jax import numpy as jnp
from numpyro.distributions import constraints
from numpyro.distributions.transforms import (
    Transform,
)

from gwkokab.physics.cosmology import Cosmology


class SourceMassAndRedshiftToDetectedMassAndRedshift(Transform):
    r"""Transforms source mass and redshift to detected mass and redshift.

    .. math::
        f: (m_{\text{source}}, z) \to (m_{\text{detected}}, z)
    """

    domain = constraints.independent(constraints.positive, 1)
    r""":math:`\mathcal{D}(f) = \mathbb{R}^2_+`"""
    codomain = constraints.independent(constraints.positive, 1)
    r""":math:`\mathcal{C}(f) = \mathbb{R}^2_+`"""

    def __call__(self, x):
        r"""Map the source-frame mass and redshift :math:`(m_{\text{source}}, z)` to the
        detector-frame mass and redshift :math:`(m_{\text{source}}(1+z), z)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m_source, z = jnp.unstack(x, axis=-1)
        m_detected = m_source * (1 + z)
        return jnp.stack((m_detected, z), axis=-1)

    def _inverse(self, y):
        r"""Map the detector-frame mass and redshift :math:`(m_{\text{detected}}, z)`
        back to the source-frame mass and redshift :math:`(m_{\text{detected}}/(1+z),
        z)`.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        m_detected, z = jnp.unstack(y, axis=-1)
        m_source = m_detected / (1 + z)
        return jnp.stack((m_source, z), axis=-1)

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = \ln(1+z)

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
        z = x[..., 1]
        return jnp.log1p(z)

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
            :data:`True` if ``other`` is also a :class:`SourceMassAndRedshiftToDetectedMassAndRedshift`. The transform is
            stateless, so type identity is enough.
        """
        return isinstance(other, type(self))


class ComponentMassesAndRedshiftToDetectedMassAndRedshift(Transform):
    r"""Transforms component masses and redshift to detected masses and redshift.

    .. math::
        f: (m_1, m_2, z) \to (m_{1, \text{detected}}, m_{2, \text{detected}}, z)
    """

    domain = constraints.independent(constraints.positive, 1)
    r""":math:`\mathcal{D}(f) = \mathbb{R}^3_+`"""
    codomain = constraints.independent(constraints.positive, 1)
    r""":math:`\mathcal{C}(f) = \mathbb{R}^3_+`"""

    def __call__(self, x):
        """Map the source-frame component masses and redshift :math:`(m_1, m_2, z)` to
        the detector-frame component masses and redshift :math:`(m_1(1+z), m_2(1+z),
        z)`.

        Parameters
        ----------
        x : Array
            Values in the domain, stacked along the last axis.

        Returns
        -------
        Array
            The transformed values, stacked along the last axis.
        """
        m1_source, m2_source, z = jnp.unstack(x, axis=-1)
        m1_detected = m1_source * (1 + z)
        m2_detected = m2_source * (1 + z)
        return jnp.stack((m1_detected, m2_detected, z), axis=-1)

    def _inverse(self, y):
        """Map the detector-frame component masses and redshift :math:`(m_1, m_2, z)`
        back to the source-frame component masses and redshift :math:`(m_1/(1+z),
        m_2/(1+z), z)`.

        Parameters
        ----------
        y : Array
            Values in the codomain, stacked along the last axis.

        Returns
        -------
        Array
            The preimage of ``y``, stacked along the last axis.
        """
        m1_detected, m2_detected, z = jnp.unstack(y, axis=-1)
        m1_source = m1_detected / (1 + z)
        m2_source = m2_detected / (1 + z)
        return jnp.stack((m1_source, m2_source, z), axis=-1)

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) = 2\ln(1+z)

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
        z = x[..., 2]
        return 2 * jnp.log1p(z)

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
            :data:`True` if ``other`` is also a :class:`ComponentMassesAndRedshiftToDetectedMassAndRedshift`. The transform is
            stateless, so type identity is enough.
        """
        return isinstance(other, type(self))


class RedshiftToLuminosityDistance(Transform):
    r"""Transforms redshift to luminosity distance.

    .. math::
        f: z \to D_L

    .. math::
        f^{-1}: D_L \to z

    .. math::
        \ln\left(|\mathrm{det}(J_f)|\right) = \ln\left(D_c + \frac{c(1+z)}{H_0 E(z)}\right)

    Both directions go through the cosmology's precomputed grid, so the transform is
    differentiable but only as accurate as that grid.

    Parameters
    ----------
    cosmology : Cosmology
        The cosmology supplying the distance/redshift relation.
    """

    domain = constraints.positive
    r""":math:`\mathcal{D}(f) = \mathbb{R}_+`"""
    codomain = constraints.positive
    r""":math:`\mathcal{C}(f) = \mathbb{R}_+`"""

    def __init__(self, cosmology: Cosmology) -> None:
        self.cosmology = cosmology

    def __call__(self, x):
        """Map a redshift to a luminosity distance.

        Parameters
        ----------
        x : Array
            Redshift.

        Returns
        -------
        Array
            Luminosity distance, in Mpc.
        """
        dL = self.cosmology.z_to_DL(x)
        return dL

    def _inverse(self, y):
        """Map a luminosity distance back to a redshift.

        Parameters
        ----------
        y : Array
            Luminosity distance, in Mpc.

        Returns
        -------
        Array
            Redshift.
        """
        z = self.cosmology.DL_to_z(y)
        return z

    def log_abs_det_jacobian(self, x, y, intermediates=None):
        r"""Log absolute determinant of the Jacobian of the forward map.

        .. math::
            \ln\left(|\mathrm{det}(J_f)|\right) =
            \ln\left(D_c(z) + (1+z)\frac{\mathrm{d}D_c}{\mathrm{d}z}\right)

        Parameters
        ----------
        x : Array
            Redshift.
        y : Array
            The corresponding luminosity distance. Unused; kept for API compatibility.
        intermediates : Any, optional
            Accepted for API compatibility and ignored.
            Defaults to :data:`None`.

        Returns
        -------
        Array
            The log absolute determinant of the Jacobian.
        """
        Dc = self.cosmology.z_to_Dc(x)
        dDcdz = self.cosmology.dDcdz(x)
        return jnp.log(Dc + (1.0 + x) * dDcdz)

    def tree_flatten(self):
        """Flatten the transform into a JAX pytree.

        Returns
        -------
        tuple
            The cosmology as the sole child, with no static metadata.
        """
        return (self.cosmology,), (("cosmology",), {})
