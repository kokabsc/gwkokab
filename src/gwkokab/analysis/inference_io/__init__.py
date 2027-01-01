# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for the JSON configuration files an analysis reads.

An inference run is configured by four JSON files, one per command-line flag:

===================== ======================================= ==========================================
Flag                  Model                                   Purpose
===================== ======================================= ==========================================
``--data-loader-cfg`` :class:`DiscretePELoader` /             which event files, how to undo the PE prior
                      :class:`AnalyticalGWalkPELoader`
``--prior-cfg``       plain JSON                              population priors
``--pmean-cfg``       :class:`PoissonMeanEstimationLoader`    selection function
``--sampler-cfg``     :class:`SamplerConfig`                  which sampler and all its knobs
===================== ======================================= ==========================================

The loaders are :mod:`kokab_core.data` loaders -- :class:`DiscretePELoader` a
:class:`kokab_core.data.GWTCLoader`, :class:`AnalyticalGWalkPELoader` and
:class:`PoissonMeanEstimationLoader` each a :class:`kokab_core.data.Loader` -- built from the file
with the analysis supplying the parameters.

Every model sets ``extra="forbid"``, so a typo in a configuration file raises a
``ValidationError`` rather than being silently ignored. The ``gwk_*_cfg_template``
console scripts dump starter versions of each file.
"""

from ._analytical_gwalk import (
    AnalyticalGWalkPEConfig as AnalyticalGWalkPEConfig,
    AnalyticalGWalkPELoader as AnalyticalGWalkPELoader,
)
from ._discrete import (
    DiscretePEConfig as DiscretePEConfig,
    DiscretePELoader as DiscretePELoader,
)
from ._poisson_mean import PoissonMeanEstimationLoader as PoissonMeanEstimationLoader
from ._sampler import (
    FlowMCGlobalConfig as FlowMCGlobalConfig,
    NumpyroGlobalConfig as NumpyroGlobalConfig,
    NumpyroMCMCConfig as NumpyroMCMCConfig,
    NumpyroNUTSSamplerConfig as NumpyroNUTSSamplerConfig,
    SamplerConfig as SamplerConfig,
)
