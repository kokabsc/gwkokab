# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The physics the population models are written in terms of.

- :mod:`~gwkokab.physics.errors` -- measurement-error models used to synthesise mock
  parameter estimation (PE) samples.
- :mod:`~gwkokab.physics.parameters` -- the spelling of the parameter names in
  :mod:`kokab_core.data`.
"""

from . import errors as errors, parameters as parameters
