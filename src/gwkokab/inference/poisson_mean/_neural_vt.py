# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""Poisson mean from a neural sensitive volume-time regressor.

The expected number of detections is estimated by Monte Carlo over samples drawn
from the population model itself:

.. math::
    \mu(\Lambda) = T_{\text{obs}} \sum_k \mathcal{R}_k
    \left\langle VT(\omega) \right\rangle_{\omega \sim p_k},

with the average taken over ``num_samples`` draws from each mixture component. The
:math:`VT` surface is supplied by a network trained with
:func:`gwkokab.utils.neural.train.train_regressor`.
"""

from jaxtyping import Array

from ._base import NeuralPoissonMean


__all__ = ["NeuralVTPoissonMean"]


class NeuralVTPoissonMean(NeuralPoissonMean):
    r"""Poisson mean estimator backed by a neural :math:`VT` regressor.

    The network predicts :math:`\log VT` directly, so its output is the log
    sensitivity as it stands. See
    :class:`~gwkokab.inference.poisson_mean._base.NeuralPoissonMean` for the constructor
    arguments and the estimate itself.
    """

    def log_sensitivity(self, x: Array) -> Array:
        r"""Evaluate the log sensitive volume-time at a set of event coordinates.

        Parameters
        ----------
        x : Array
            Event coordinates, with the parameters along the last axis in the order
            given by ``parameters``. They are reordered internally to the network's
            input order.

        Returns
        -------
        Array
            :math:`\log VT`, with the trailing singleton output axis squeezed away.
        """
        return self.network_output(x)
