# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The physics the population models are written in terms of.

- :mod:`~gwkokab.physics.constants` -- physical and numerical constants.
- :mod:`~gwkokab.physics.coordinates` -- pure formulas relating gravitational-wave
  source parameters to one another.
- :mod:`~gwkokab.physics.cosmology` -- redshift/distance conversions and volume elements.
- :mod:`~gwkokab.physics.errors` -- measurement-error models used to synthesise mock
  parameter estimation (PE) samples.
- :mod:`~gwkokab.physics.parameters` -- the parameter-name enum and the relation graph
  used to derive one GW parameter from others.
"""

from . import (
    constants as constants,
    coordinates as coordinates,
    cosmology as cosmology,
    errors as errors,
    parameters as parameters,
)
