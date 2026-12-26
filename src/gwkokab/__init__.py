# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""GWKokab: a JAX-based gravitational-wave population inference toolkit.

The top-level namespace re-exports the building blocks needed to assemble a
hierarchical population analysis:

- :mod:`~gwkokab.inference` -- inhomogeneous-Poisson log-likelihoods for the
  supported sampler backends and data representations, and the selection-function
  (Poisson mean) estimators.
- :mod:`~gwkokab.log` -- the run log every console script writes.
- :mod:`~gwkokab.models` -- NumPyro population models, constraints and transforms.
- :mod:`~gwkokab.physics` -- constants, cosmology, coordinate formulas, parameter
  names and measurement-error models.
- :mod:`~gwkokab.utils` -- file I/O, math helpers and the neural regressors.

The command-line drivers live in :mod:`gwkokab.analysis`; every user-facing entry
point is declared as a console script in :file:`pyproject.toml`.
The post-hoc console scripts live in :mod:`gwkokab.scripts`.
"""

from . import (
    inference as inference,
    log as log,
    models as models,
    physics as physics,
    utils as utils,
)
from .version import __version__ as __version__
