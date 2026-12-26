# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The model families, one package each.

- :mod:`~gwkokab.analysis.families.ecc_matters` -- a single component with eccentricity.
- :mod:`~gwkokab.analysis.families.multisource` -- one rate per formation channel.
- :mod:`~gwkokab.analysis.families.n_pls_m_gs` -- :math:`N` power laws plus :math:`M` Gaussians.
- :mod:`~gwkokab.analysis.families.subpopulation` -- one rate, split by branching fractions.
"""

from . import (
    ecc_matters as ecc_matters,
    multisource as multisource,
    n_pls_m_gs as n_pls_m_gs,
    subpopulation as subpopulation,
)
