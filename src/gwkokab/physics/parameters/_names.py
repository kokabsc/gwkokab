# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical parameter names, and how :mod:`kokab_core.data` spells them.

:class:`~kokab_core.parameters.Parameters` is the single source of truth for how a
gravitational-wave source parameter is spelled on disk and in configuration files; it is
imported almost everywhere as ``from kokab_core.parameters import Parameters as P``.
"""

from collections.abc import Iterable

from kokab_core.parameters import Parameters as Parameters


#: The parameters :mod:`kokab_core.data` spells differently. There ``chirp_mass`` is the
#: detector-frame chirp mass, as in the GWTC releases, while here it is the source-frame
#: one; every other shared name agrees.
_DATA_SPELLINGS: dict[str, str] = {
    Parameters.CHIRP_MASS.value: "chirp_mass_source",
    Parameters.CHIRP_MASS_DETECTOR.value: "chirp_mass",
}


def data_names(parameters: Iterable[str]) -> tuple[str, ...]:
    """Spell parameter names the way :mod:`kokab_core.data` does.

    The loaders of :mod:`kokab_core.data` derive parameters and carry densities onto them by name,
    so a name has to mean there what it means here. The two vocabularies agree except
    on the chirp mass: :attr:`Parameters.CHIRP_MASS` is ``chirp_mass_source`` there, and
    :attr:`Parameters.CHIRP_MASS_DETECTOR` is ``chirp_mass``. A name :mod:`kokab_core.data` does
    not know is passed through, and is read as the column of that name.

    Parameters
    ----------
    parameters : Iterable[str]
        Parameter names, as :class:`Parameters` members or plain strings.

    Returns
    -------
    tuple[str, ...]
        The same parameters, in the same order, as :mod:`kokab_core.data` names them.
    """
    names = (p.value if isinstance(p, Parameters) else str(p) for p in parameters)
    return tuple(_DATA_SPELLINGS.get(name, name) for name in names)
