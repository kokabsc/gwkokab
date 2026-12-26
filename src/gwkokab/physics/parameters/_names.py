# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical parameter names, and how :mod:`gwio` spells them.

:class:`Parameters` is the single source of truth for how a gravitational-wave source
parameter is spelled on disk and in configuration files; it is imported almost
everywhere as ``from gwkokab.physics.parameters import Parameters as P``.
"""

import enum
from typing import Dict, Iterable, Tuple


class Parameters(str, enum.Enum):
    """Enumeration of common parameter names used in GWKokab.

    Each member's value is the string used for the parameter in data files, JSON
    configuration and column headers. The enum subclasses :class:`str`, and
    :meth:`__eq__`/:meth:`__hash__` are specialised so a member compares and hashes
    equal to its own value -- ``Parameters.REDSHIFT == "redshift"`` is :data:`True`, and
    a member and its string spelling index the same dictionary entry.
    """

    def __str__(self):
        """Return the parameter's string value.

        Returns
        -------
        str
            The enum member's value, e.g. ``"mass_1_source"``.
        """
        return str(self.value)

    def __hash__(self):
        """Hash the parameter by its string value.

        Returns
        -------
        int
            ``hash`` of the member's value, so a member and its string spelling collide in
            the same dictionary bucket.
        """
        return hash(self.value)

    def __eq__(self, other):
        """Compare equal to plain strings as well as to other members.

        Parameters
        ----------
        other : Any
            The object to compare against.

        Returns
        -------
        bool
            :data:`True` if ``other`` is this member's string value, or the member itself.
        """
        if isinstance(other, str):
            return self.value == other
        return super().__eq__(other)

    CHI_1 = "chi_1"
    CHI_2 = "chi_2"
    CHI_MINUS = "chiminus"
    CHIRP_MASS = "chirp_mass"
    CHIRP_MASS_DETECTOR = "chirp_mass_detector"
    CHIRP_MASS_SOURCE = "chirp_mass_source"
    COS_IOTA = "cos_iota"
    COS_TILT_1 = "cos_tilt_1"
    COS_TILT_2 = "cos_tilt_2"
    DELTA_M = "delta_m"
    DETECTION_TIME = "detection_time"
    ECCENTRICITY = "eccentricity"
    EFFECTIVE_SPIN = "chi_eff"
    LUMINOSITY_DISTANCE = "luminosity_distance"
    MASS_RATIO = "mass_ratio"
    MEAN_ANOMALY = "mean_anomaly"
    PHI_1 = "phi_1"
    PHI_12 = "phi_12"
    PHI_2 = "phi_2"
    PHI_ORB = "phi_orb"
    POLARIZATION_ANGLE = "psi"
    PRECESSING_SPIN = "chi_p"
    PRIMARY_MASS_DETECTED = "mass_1"
    PRIMARY_MASS_SOURCE = "mass_1_source"
    PRIMARY_SPIN_MAGNITUDE = "a_1"
    PRIMARY_SPIN_X = "spin_1x"
    PRIMARY_SPIN_Y = "spin_1y"
    PRIMARY_SPIN_Z = "spin_1z"
    REDSHIFT = "redshift"
    REDUCED_MASS = "reduced_mass"
    RIGHT_ASCENSION = "ra"
    SECONDARY_MASS_DETECTED = "mass_2"
    SECONDARY_MASS_SOURCE = "mass_2_source"
    SECONDARY_SPIN_MAGNITUDE = "a_2"
    SECONDARY_SPIN_X = "spin_2x"
    SECONDARY_SPIN_Y = "spin_2y"
    SECONDARY_SPIN_Z = "spin_2z"
    SIN_DECLINATION = "dec"
    SYMMETRIC_MASS_RATIO = "symmetric_mass_ratio"
    TOTAL_MASS = "total_mass"


#: The parameters :mod:`gwio` spells differently. There ``chirp_mass`` is the
#: detector-frame chirp mass, as in the GWTC releases, while here it is the source-frame
#: one; every other shared name agrees.
_GWIO_SPELLINGS: Dict[str, str] = {
    Parameters.CHIRP_MASS.value: "chirp_mass_source",
    Parameters.CHIRP_MASS_DETECTOR.value: "chirp_mass",
}


def gwio_names(parameters: Iterable[str]) -> Tuple[str, ...]:
    """Spell parameter names the way :mod:`gwio` does.

    The loaders of :mod:`gwio` derive parameters and carry densities onto them by name,
    so a name has to mean there what it means here. The two vocabularies agree except
    on the chirp mass: :attr:`Parameters.CHIRP_MASS` is ``chirp_mass_source`` there, and
    :attr:`Parameters.CHIRP_MASS_DETECTOR` is ``chirp_mass``. A name :mod:`gwio` does
    not know is passed through, and is read as the column of that name.

    Parameters
    ----------
    parameters : Iterable[str]
        Parameter names, as :class:`Parameters` members or plain strings.

    Returns
    -------
    Tuple[str, ...]
        The same parameters, in the same order, as :mod:`gwio` names them.
    """
    names = (p.value if isinstance(p, Parameters) else str(p) for p in parameters)
    return tuple(_GWIO_SPELLINGS.get(name, name) for name in names)
