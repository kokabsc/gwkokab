# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Measurement-error models for synthesising mock parameter estimation samples."""

from ._errors import (
    banana_error as banana_error,
    chi_eff_from_psi_and_eta_neglect_chi_a as chi_eff_from_psi_and_eta_neglect_chi_a,
    dpsi_from_dXeff_neglect_Xa as dpsi_from_dXeff_neglect_Xa,
    mock_spin_error as mock_spin_error,
    psi_from_chi_eff_and_eta_neglect_chi_a as psi_from_chi_eff_and_eta_neglect_chi_a,
    truncated_normal_error as truncated_normal_error,
)
