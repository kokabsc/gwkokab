# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The data representations an analysis can read.

- :mod:`~gwkokab.analysis.data.analytical_gwalk_base` -- per-event Gaussian summaries.
- :mod:`~gwkokab.analysis.data.discrete_base` -- per-event posterior samples.
- :mod:`~gwkokab.analysis.data.jenks` -- bucketing events of unequal sample count into rectangular
  batches.
- :mod:`~gwkokab.analysis.data.sample_transformer` -- changes of coordinates applied as events are
  read.

The two ``*_base`` modules are not imported here: they need
:mod:`gwkokab.analysis.inference_io`, which itself needs
:mod:`gwkokab.analysis.data.sample_transformer`.
"""

from . import jenks as jenks, sample_transformer as sample_transformer
from .jenks import pad_and_stack as pad_and_stack
from .sample_transformer import (
    IdentitySampleTransformer as IdentitySampleTransformer,
    SampleTransformer as SampleTransformer,
)
