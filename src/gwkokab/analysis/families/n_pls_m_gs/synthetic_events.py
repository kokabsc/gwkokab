# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``synthetic_events_n_pls_m_gs`` console script.

Draws a synthetic population from the :math:`N` power-law plus :math:`M` Gaussian model,
using the model's own expected rate to decide how many events to draw and its selection
function to decide which survive. The first step of the end-to-end workflow.

See Also
--------
gwkokab.analysis.synthetic.synthetic_events : The population drawing machinery.
gwkokab.analysis.synthetic.synthetic_pe : The next step, which adds measurement error.
"""

from collections.abc import Callable

from gwkokab.analysis.families.n_pls_m_gs.common import (
    model_arg_parser,
    NPowerlawMGaussianCore,
)
from gwkokab.analysis.synthetic.synthetic_events import (
    injection_generator_parser,
    SyntheticEventsBase,
)
from gwkokab.log import run_log
from gwkokab.models import NPowerlawMGaussian
from gwkokab.models.utils import ScaledMixture


def main() -> None:
    """Console script entry point for ``synthetic_events_n_pls_m_gs``.

    Parses the command line, assembles a generator by mixing
    :class:`~gwkokab.analysis.families.n_pls_m_gs.common.NPowerlawMGaussianCore` with
    :class:`~gwkokab.analysis.synthetic.synthetic_events.SyntheticEventsBase`, seeds the PRNG,
    and writes the drawn population.
    """
    parser = injection_generator_parser()
    parser = model_arg_parser(parser)
    args = parser.parse_args()

    class NPowerlawMGaussianInjectionGenerator(
        NPowerlawMGaussianCore, SyntheticEventsBase
    ):
        """Population generator for the :math:`N` power-law plus :math:`M` Gaussian
        family.

        Defined inside :func:`main` because it exists only for the duration of one script run.
        Combines :class:`~gwkokab.analysis.families.n_pls_m_gs.common.NPowerlawMGaussianCore`, which
        names the parameters and hyper-parameters, with
        :class:`~gwkokab.analysis.synthetic.synthetic_events.SyntheticEventsBase`, which draws and
        saves the population.
        """

        def __init__(
            self,
            N_pl: int,
            N_g: int,
            use_beta_spin_magnitude: bool,
            use_spin_magnitude_mixture: bool,
            use_truncated_normal_spin_x: bool,
            use_truncated_normal_spin_y: bool,
            use_truncated_normal_spin_z: bool,
            use_chi_eff_mixture: bool,
            use_skew_normal_chi_eff: bool,
            use_truncated_normal_chi_p: bool,
            use_tilt: bool,
            use_eccentricity_mixture: bool,
            use_eccentricity_powerlaw: bool,
            use_powerlaw_redshift: bool,
            use_madau_dickinson_redshift: bool,
            use_cos_iota: bool,
            use_phi_12: bool,
            use_polarization_angle: bool,
            use_right_ascension: bool,
            use_sin_declination: bool,
            use_detection_time: bool,
            use_phi_1: bool,
            use_phi_2: bool,
            use_phi_orb: bool,
            use_mean_anomaly: bool,
            filename: str,
            model_fn: Callable[..., ScaledMixture],
            model_params_filename: str,
            poisson_mean_filename: str,
            derive_parameters: bool,
            n_buffer_events: int,
        ):
            """Configure both halves of the generator.

            The model and component arguments are forwarded to
            :class:`~gwkokab.analysis.families.n_pls_m_gs.common.NPowerlawMGaussianCore`, and the output,
            model parameters and selection-function arguments to
            :class:`~gwkokab.analysis.synthetic.synthetic_events.SyntheticEventsBase`. See those two
            constructors for the full parameter list.
            """
            NPowerlawMGaussianCore.__init__(
                self,
                N_pl=N_pl,
                N_g=N_g,
                use_beta_spin_magnitude=use_beta_spin_magnitude,
                use_spin_magnitude_mixture=use_spin_magnitude_mixture,
                use_truncated_normal_spin_x=use_truncated_normal_spin_x,
                use_truncated_normal_spin_y=use_truncated_normal_spin_y,
                use_truncated_normal_spin_z=use_truncated_normal_spin_z,
                use_chi_eff_mixture=use_chi_eff_mixture,
                use_skew_normal_chi_eff=use_skew_normal_chi_eff,
                use_truncated_normal_chi_p=use_truncated_normal_chi_p,
                use_tilt=use_tilt,
                use_eccentricity_mixture=use_eccentricity_mixture,
                use_eccentricity_powerlaw=use_eccentricity_powerlaw,
                use_powerlaw_redshift=use_powerlaw_redshift,
                use_madau_dickinson_redshift=use_madau_dickinson_redshift,
                use_cos_iota=use_cos_iota,
                use_phi_12=use_phi_12,
                use_polarization_angle=use_polarization_angle,
                use_right_ascension=use_right_ascension,
                use_sin_declination=use_sin_declination,
                use_detection_time=use_detection_time,
                use_phi_1=use_phi_1,
                use_phi_2=use_phi_2,
                use_phi_orb=use_phi_orb,
                use_mean_anomaly=use_mean_anomaly,
            )
            SyntheticEventsBase.__init__(
                self,
                filename=filename,
                model_fn=model_fn,
                model_params_filename=model_params_filename,
                poisson_mean_filename=poisson_mean_filename,
                derive_parameters=derive_parameters,
                n_buffer_events=n_buffer_events,
            )

    with run_log(
        "synthetic_events_n_pls_m_gs",
        seed=args.seed,
        model_params=args.model_params,
        pmean_cfg=args.pmean_cfg,
        output=args.output_filename,
    ):
        NPowerlawMGaussianInjectionGenerator.init_rng_seed(seed=args.seed)

        generator = NPowerlawMGaussianInjectionGenerator(
            N_pl=args.n_pl,
            N_g=args.n_g,
            use_beta_spin_magnitude=args.add_beta_spin_magnitude,
            use_spin_magnitude_mixture=args.add_spin_magnitude_mixture,
            use_truncated_normal_spin_x=args.add_truncated_normal_spin_x,
            use_truncated_normal_spin_y=args.add_truncated_normal_spin_y,
            use_truncated_normal_spin_z=args.add_truncated_normal_spin_z,
            use_chi_eff_mixture=args.add_chi_eff_mixture,
            use_skew_normal_chi_eff=args.add_skew_normal_chi_eff,
            use_truncated_normal_chi_p=args.add_truncated_normal_chi_p,
            use_tilt=args.add_tilt,
            use_eccentricity_mixture=args.add_eccentricity_mixture,
            use_eccentricity_powerlaw=args.add_eccentricity_powerlaw,
            use_powerlaw_redshift=args.add_powerlaw_redshift,
            use_madau_dickinson_redshift=args.add_madau_dickinson_redshift,
            use_cos_iota=args.add_cos_iota,
            use_phi_12=args.add_phi_12,
            use_polarization_angle=args.add_polarization_angle,
            use_right_ascension=args.add_right_ascension,
            use_sin_declination=args.add_sin_declination,
            use_detection_time=args.add_detection_time,
            use_phi_1=args.add_phi_1,
            use_phi_2=args.add_phi_2,
            use_phi_orb=args.add_phi_orb,
            use_mean_anomaly=args.add_mean_anomaly,
            filename=args.output_filename,
            model_fn=NPowerlawMGaussian,
            model_params_filename=args.model_params,
            poisson_mean_filename=args.pmean_cfg,
            derive_parameters=args.derive_parameters,
            n_buffer_events=args.n_buffer_events,
        )

        generator.from_inverse_transform_sampling()
