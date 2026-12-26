# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading and writing files.

- :mod:`~gwkokab.utils.io.hdf5` -- the HDF5 reader/writer pair and structured arrays.
- :mod:`~gwkokab.utils.io.json_io` -- JSON configuration files.
- :mod:`~gwkokab.utils.io.path` -- filesystem path normalisation.
"""

from . import hdf5 as hdf5, json_io as json_io, path as path
from .hdf5 import (
    from_structured as from_structured,
    read_attrs_from_hdf5 as read_attrs_from_hdf5,
    read_from_hdf5 as read_from_hdf5,
    to_structured as to_structured,
    write_to_hdf5 as write_to_hdf5,
)
from .json_io import read_json as read_json, write_json as write_json
from .path import normalize_path as normalize_path
