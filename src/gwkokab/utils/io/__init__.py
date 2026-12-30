# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading and writing files.

- :mod:`~gwkokab.utils.io.hdf5` -- the HDF5 reader/writer pair.
"""

from . import hdf5 as hdf5
from .hdf5 import (
    read_attrs_from_hdf5 as read_attrs_from_hdf5,
    read_from_hdf5 as read_from_hdf5,
    write_to_hdf5 as write_to_hdf5,
)
