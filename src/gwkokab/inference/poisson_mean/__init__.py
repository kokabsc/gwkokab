# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""Poisson mean (selection function) estimators.

The inhomogeneous-Poisson likelihood needs the expected number of detections
:math:`\mu(\Lambda)` for a population :math:`\Lambda` -- the integral of the population
density against the detection probability. Each class here is a
:class:`PoissonMeanEstimator`: calling an instance with a
:class:`~gwkokab.models.utils.ScaledMixture` returns :math:`\mu` and the Monte Carlo
variance of that estimate. They differ only in how the sensitivity enters:

- :class:`NeuralVTPoissonMean` -- a neural regressor for the sensitive
  volume-time :math:`VT`.
- :class:`NeuralPdetPoissonMean` -- a neural regressor for the detection
  probability :math:`p_{\text{det}}`.
- :class:`InjectionPoissonMean` -- Monte Carlo over a found-injection
  campaign, read by :mod:`kokab_core.data`.

Estimators are selected from ``pmean_cfg.json`` through
:mod:`gwkokab.analysis.inference_io`, which also supports a ``custom`` loader for
an estimator supplied by file path. A new estimator is a subclass of
:class:`PoissonMeanEstimator`, or of :class:`NeuralPoissonMean` when it is another
reading of a network's output.
"""

from ._base import (
    NeuralPoissonMean as NeuralPoissonMean,
    PoissonMeanEstimator as PoissonMeanEstimator,
)
from ._injection_based import InjectionPoissonMean as InjectionPoissonMean
from ._neural_pdet import NeuralPdetPoissonMean as NeuralPdetPoissonMean
from ._neural_vt import NeuralVTPoissonMean as NeuralVTPoissonMean
