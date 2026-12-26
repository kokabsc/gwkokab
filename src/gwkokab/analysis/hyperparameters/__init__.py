# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Naming, checking and assigning priors to population hyper-parameters.

- :mod:`~gwkokab.analysis.hyperparameters.checks` -- validity predicates, used as ``where_fns`` by the
  likelihoods.
- :mod:`~gwkokab.analysis.hyperparameters.naming` -- the ``<name>_<index>`` name expansion.
- :mod:`~gwkokab.analysis.hyperparameters.priors` -- turning ``prior_cfg.json`` into priors,
  constants, aliases and lazy priors.
- :mod:`~gwkokab.analysis.hyperparameters.regex` -- matching the regex keys of ``prior_cfg.json``
  against hyper-parameter names.
"""

from . import (
    checks as checks,
    naming as naming,
    priors as priors,
    regex as regex,
)
from .checks import (
    check_min_concentration_for_beta_dist as check_min_concentration_for_beta_dist,
)
from .naming import expand_arguments as expand_arguments
from .priors import get_processed_priors as get_processed_priors
from .regex import match_all as match_all
