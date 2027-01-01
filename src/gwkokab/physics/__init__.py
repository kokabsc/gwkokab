# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The physics the population models are written in terms of.

- :mod:`~gwkokab.physics.errors` -- measurement-error models used to synthesise mock
  parameter estimation (PE) samples.
- :mod:`~gwkokab.physics.parameters` -- the parameter-name enum and the relation graph
  used to derive one GW parameter from others.
"""

from . import errors as errors, parameters as parameters
