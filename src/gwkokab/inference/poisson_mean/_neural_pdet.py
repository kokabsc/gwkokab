# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""Poisson mean from a neural detection-probability regressor.

Like :mod:`~gwkokab.inference.poisson_mean._neural_vt`, but the network predicts the detection
probability :math:`p_{\text{det}}` rather than the sensitive volume-time, so the
redshift-dependent volume factor is not already folded in. When a component carries
a :class:`~gwkokab.models.redshift.PowerlawRedshiftModel`, its normalisation --
which is the comoving volume-time integral -- is multiplied back in explicitly:

.. math::
    \mu(\Lambda) = T_{\text{obs}} \sum_k \mathcal{R}_k Z_k
    \left\langle p_{\text{det}}(\omega) \right\rangle_{\omega \sim p_k}.
"""

from jax import numpy as jnp
from jaxtyping import Array

from gwkokab.models import PowerlawRedshiftModel
from gwkokab.models.utils import JointDistribution, ScaledMixture

from ._base import NeuralPoissonMean


__all__ = ["NeuralPdetPoissonMean"]


class NeuralPdetPoissonMean(NeuralPoissonMean):
    r"""Poisson mean estimator backed by a neural :math:`p_{\text{det}}` regressor.

    The network predicts :math:`p_{\text{det}}` itself, so this class takes its
    logarithm and restores the comoving volume-time factor per component. See
    :class:`~gwkokab.inference.poisson_mean._base.NeuralPoissonMean` for the constructor
    arguments and the estimate itself.
    """

    def log_sensitivity(self, x: Array) -> Array:
        r"""Evaluate the log detection probability at a set of event coordinates.

        Parameters
        ----------
        x : Array
            Event coordinates, with the parameters along the last axis in the order
            given by ``parameters``. They are reordered internally to the network's
            input order.

        Returns
        -------
        Array
            :math:`\log p_{\text{det}}`. Non-positive network outputs -- which the
            network is free to produce, being unconstrained -- map to :math:`-\infty`
            rather than NaN.
        """
        y_new = self.network_output(x)
        mask = jnp.less_equal(y_new, 0.0)
        safe_y_new = jnp.where(mask, 1.0, y_new)
        return jnp.where(mask, -jnp.inf, jnp.log(safe_y_new))

    def component_log_norm(self, scaled_mixture: ScaledMixture) -> Array:
        r"""Log comoving volume-time factor of each component.

        Components whose marginals include a
        :class:`~gwkokab.models.redshift.PowerlawRedshiftModel` contribute that model's
        log normalisation, restoring the factor that :math:`p_{\text{det}}` does not
        carry; other components contribute nothing extra.

        Parameters
        ----------
        scaled_mixture : ScaledMixture
            The population model.

        Returns
        -------
        Array
            One log factor per component, along the last axis.
        """
        redshift_log_norm = []
        for component_dist in scaled_mixture.component_distributions:
            if isinstance(component_dist, JointDistribution):
                for m_dist in component_dist.marginal_distributions:
                    if isinstance(m_dist, PowerlawRedshiftModel):
                        redshift_log_norm.append(m_dist.log_norm())
                        break
                else:
                    redshift_log_norm.append(jnp.zeros(()))
            else:
                redshift_log_norm.append(jnp.zeros(()))
        return jnp.stack(redshift_log_norm, axis=-1)
