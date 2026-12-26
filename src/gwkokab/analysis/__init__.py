# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

#
"""This namespace provides a comprehensive suite of models and utilities for population
analysis of compact binary coalescences (CBCs).

It includes command-line interfaces (CLIs) for generating mock posterior estimates,
conducting population analyses, and producing visualizations. A detailed list of
available models is accessible at :doc:`/autoapi/gwkokab/models/index`.
"""

from . import (
    base as base,
    data as data,
    families as families,
    hyperparameters as hyperparameters,
    inference_io as inference_io,
    samplers as samplers,
    synthetic as synthetic,
)
