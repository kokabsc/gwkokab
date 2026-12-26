# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Numerical building blocks.

- :mod:`~gwkokab.utils.numerics.kernel` -- smoothing kernels (the Planck taper window).
- :mod:`~gwkokab.utils.numerics.math` -- reparameterisation helpers and numerically
  stable reductions.
"""

from . import kernel as kernel, math as math
from .kernel import log_planck_taper_window as log_planck_taper_window
from .math import (
    beta_dist_concentrations_to_mean_variance as beta_dist_concentrations_to_mean_variance,
    beta_dist_mean_variance_to_concentrations as beta_dist_mean_variance_to_concentrations,
    cumtrapz as cumtrapz,
    logsubexp as logsubexp,
    truncnorm_logpdf as truncnorm_logpdf,
)
