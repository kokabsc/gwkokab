# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical parameter names and the relation graph that connects them.

- :class:`~gwkokab.physics.parameters.Parameters` -- the enum of parameter names.
- :class:`~gwkokab.physics.parameters.RelationMesh` -- derives one parameter from others.
"""

from ._names import gwio_names as gwio_names, Parameters as Parameters
from ._relations import (
    default_relation_mesh as default_relation_mesh,
    RelationMesh as RelationMesh,
)
