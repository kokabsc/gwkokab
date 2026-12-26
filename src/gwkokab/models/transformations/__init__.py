# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

r"""Provides implementation of various transformations using
:class:`~numpyro.distributions.transforms.Transform`.

Most of these are *changes of mass coordinates*: a population model is naturally
written in one parameterisation -- :math:`(m_1, q)`, say -- while the data or the
selection function live in another, such as :math:`(m_1, m_2)` or
:math:`(M_c, \eta)`. Each transform supplies the forward and inverse maps together
with the log Jacobian determinant that keeps the density normalised across the
change. :class:`RedshiftToLuminosityDistance` does the same for the
redshift/distance pair, and :class:`BlockTransform` composes several transforms
that act on disjoint slices of one event vector.

The package also registers ``biject_to`` rules for the custom constraints defined in
:mod:`gwkokab.models.constraints`, so that samplers working in an unconstrained
space know how to reach an ordered vector or a mass sandwich.
"""

from . import _biject as _biject  # registers the ``biject_to`` rules
from ._block import BlockTransform as BlockTransform
from ._mass import (
    ComponentMassesToChirpMassAndDelta as ComponentMassesToChirpMassAndDelta,
    ComponentMassesToChirpMassAndSymmetricMassRatio as ComponentMassesToChirpMassAndSymmetricMassRatio,
    ComponentMassesToMassRatioAndSecondaryMass as ComponentMassesToMassRatioAndSecondaryMass,
    ComponentMassesToPrimaryMassAndMassRatio as ComponentMassesToPrimaryMassAndMassRatio,
    ComponentMassesToTotalMassAndMassRatio as ComponentMassesToTotalMassAndMassRatio,
    DeltaToSymmetricMassRatio as DeltaToSymmetricMassRatio,
    PrimaryMassAndMassRatioToComponentMassesTransform as PrimaryMassAndMassRatioToComponentMassesTransform,
)
from ._redshift import (
    ComponentMassesAndRedshiftToDetectedMassAndRedshift as ComponentMassesAndRedshiftToDetectedMassAndRedshift,
    RedshiftToLuminosityDistance as RedshiftToLuminosityDistance,
    SourceMassAndRedshiftToDetectedMassAndRedshift as SourceMassAndRedshiftToDetectedMassAndRedshift,
)
