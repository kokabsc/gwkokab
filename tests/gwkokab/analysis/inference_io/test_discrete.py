# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the discrete (per-event posterior samples) data loader.

:class:`DiscretePELoader` is a :class:`kokab_core.data.GWTCLoader`, and the reading is
tested with :mod:`kokab_core.data`. What is checked here is what GWKokab adds: the
configuration's two conveniences, the translation of parameter names, the prior weights
the likelihood divides by -- since a sign error there tilts every posterior downstream
-- and the step in :class:`DiscreteBase` that turns a catalogue into padded buckets.
"""

import h5py
import kokab_core.data
import numpy as np
import pytest
from kokab_core.cosmology import default_cosmology
from kokab_core.data.priors import (
    aligned_spin_prior,
    chi_effective_prior,
    chirp_mass_jacobian,
)
from kokab_core.parameters import Parameters as P
from kokab_core.utils import to_structured, write_json
from pydantic import ValidationError

from gwkokab.analysis.data.discrete_base import DiscreteBase
from gwkokab.analysis.inference_io import DiscretePEConfig, DiscretePELoader
from gwkokab.analysis.inference_io._discrete import DEFAULT_DATASETS, SYNTHETIC_DATASET
from gwkokab.physics.parameters import data_names


DEFAULT_DATASET = SYNTHETIC_DATASET
MASSES_AND_REDSHIFT = (P.PRIMARY_MASS_SOURCE, P.SECONDARY_MASS_SOURCE, P.REDSHIFT)

COLUMNS = {
    P.PRIMARY_MASS_SOURCE: np.array([30.0, 40.0, 50.0, 60.0]),
    P.SECONDARY_MASS_SOURCE: np.array([15.0, 30.0, 25.0, 30.0]),
    P.REDSHIFT: np.array([0.1, 0.2, 0.3, 0.4]),
    P.EFFECTIVE_SPIN: np.array([0.1, -0.2, 0.3, 0.0]),
    P.CHI_1: np.array([0.2, 0.4, 0.6, 0.8]),
    P.PRIMARY_SPIN_MAGNITUDE: np.array([0.2, 0.4, 0.6, 0.8]),
    P.COS_TILT_1: np.array([0.5, -0.5, 0.1, 0.9]),
}


def _loader(config_path: str, parameters) -> DiscretePELoader:
    """Build the loader the way an analysis does."""
    return DiscretePELoader.from_json(config_path, parameters=data_names(parameters))


@pytest.fixture
def event_file(tmp_path):
    """Factory writing one synthetic event file in the layout the loader expects."""

    def _make(
        name: str = "event_0",
        dataset: str = DEFAULT_DATASET,
        columns=None,
        n_samples: int | None = None,
    ) -> str:
        columns = COLUMNS if columns is None else columns
        data = np.column_stack([
            np.tile(v, n_samples // v.size) if n_samples else v
            for v in columns.values()
        ])
        path = str(tmp_path / f"{name}.hdf5")
        with h5py.File(path, "a") as f:
            # rewriting the same event is how a test asks for a fresh loader
            if dataset in f:
                del f[dataset]
            f.create_dataset(
                dataset, data=to_structured(data, [str(k) for k in columns])
            )
        return path

    return _make


@pytest.fixture
def config(tmp_path):
    """Factory writing a loader config JSON and returning its path."""

    def _make(**overrides) -> str:
        cfg = {"pattern": str(tmp_path / "*.hdf5")}
        cfg.update(overrides)
        path = str(tmp_path / "loader.json")
        write_json(path, cfg)
        return path

    return _make


class TestConfiguration:
    def test_it_is_a_kokab_core_loader(self, event_file, config):
        event_file()

        loader = _loader(config(), (P.REDSHIFT,))

        assert isinstance(loader, kokab_core.data.GWTCLoader)
        assert isinstance(loader.config, DiscretePEConfig)
        assert isinstance(loader.config, kokab_core.data.GWTCConfig)
        assert (
            kokab_core.data.get_loader_class("gwkokab-discrete-pe") is DiscretePELoader
        )

    def test_events_come_sorted_by_name(self, event_file, config):
        event_file("event_1")
        event_file("event_0")

        catalog = _loader(config(), (P.REDSHIFT,)).load()

        assert catalog.names == ("event_0", "event_1")

    def test_regex_is_another_name_for_pattern(self, tmp_path, event_file):
        event_file()
        path = str(tmp_path / "loader.json")
        write_json(path, {"regex": str(tmp_path / "*.hdf5")})

        loader = _loader(path, (P.REDSHIFT,))

        assert loader.config.pattern == str(tmp_path / "*.hdf5")
        assert loader.load()["event_0"].samples.shape == (4, 1)

    def test_regex_and_pattern_together_are_rejected(self, event_file, config):
        event_file()

        with pytest.raises(ValidationError):
            _loader(config(regex="*.hdf5"), (P.REDSHIFT,))

    def test_a_pattern_matching_nothing_is_rejected(self, tmp_path):
        path = str(tmp_path / "loader.json")
        write_json(path, {"pattern": str(tmp_path / "no-such-*.hdf5")})

        with pytest.raises(ValidationError, match="no file matches the pattern"):
            _loader(path, (P.REDSHIFT,))

    def test_an_unknown_field_is_rejected(self, event_file, config):
        """``extra="forbid"`` is what turns a typo into an error instead of a silently
        ignored setting.
        """
        event_file()

        with pytest.raises(ValidationError):
            _loader(config(max_sample=10), (P.REDSHIFT,))

    def test_the_parameters_are_stated_once(self, event_file, config):
        """They are the analysis's to state, so a file that states them too is refused
        rather than silently overruled.
        """
        event_file()

        with pytest.raises(
            kokab_core.data.ConfigurationError, match="stated in one place"
        ):
            _loader(config(parameters=["redshift"]), (P.REDSHIFT,))

    def test_the_synthetic_dataset_is_tried_before_the_gwtc_ones(
        self, event_file, config
    ):
        event_file()

        loader = _loader(config(), (P.REDSHIFT,))

        assert loader.config.datasets == DEFAULT_DATASETS
        assert DEFAULT_DATASETS[0] == SYNTHETIC_DATASET
        assert loader.load()["event_0"].samples.shape == (4, 1)

    def test_the_chirp_masses_are_spelled_as_the_loaders_spell_them(
        self, event_file, config
    ):
        """GWKokab's ``chirp_mass`` is the source-frame one and :mod:`kokab_core.data`'s
        the detector-frame one, as in the GWTC releases; each is read from the column
        that holds it.
        """
        event_file(
            columns={
                "chirp_mass": np.array([30.0]),
                "chirp_mass_source": np.array([25.0]),
            }
        )

        event = _loader(config(), (P.CHIRP_MASS, P.CHIRP_MASS_DETECTOR)).load()[0]

        np.testing.assert_allclose(event.samples, [[25.0, 30.0]])


class TestPriorWeights:
    """Each prior must be the log density the likelihood is documented to divide by."""

    def _log_prior(self, event_file, config, parameters, **prior):
        event_file()
        return _loader(config(prior=prior), parameters).load()[0].log_prior

    def test_comoving_distance_prior(self, event_file, config):
        """Unnormalised, so it agrees with GWKokab's own cosmology up to a constant."""
        cosmo = default_cosmology()
        z = COLUMNS[P.REDSHIFT]

        log_prior = self._log_prior(
            event_file, config, MASSES_AND_REDSHIFT, distance="comoving"
        )

        difference = log_prior - (np.asarray(cosmo.logdVcdz(z)) - np.log1p(z))
        np.testing.assert_allclose(difference, difference[0], atol=1e-3)

    def test_euclidean_distance_prior(self, event_file, config):
        cosmo = default_cosmology()
        z = COLUMNS[P.REDSHIFT]

        log_prior = self._log_prior(
            event_file, config, MASSES_AND_REDSHIFT, distance="euclidean"
        )

        expected = 2.0 * np.log(np.asarray(cosmo.z_to_DL(z))) + np.log(
            np.asarray(cosmo.dDLdz(z))
        )
        np.testing.assert_allclose(log_prior, expected, rtol=1e-3)

    def test_flat_detector_components_mass_prior(self, event_file, config):
        """A prior flat in *detector*-frame components picks up ``(1 + z)^2`` on the way
        to source-frame masses.
        """
        z = COLUMNS[P.REDSHIFT]

        log_prior = self._log_prior(
            event_file, config, MASSES_AND_REDSHIFT, mass="flat-detector-components"
        )

        np.testing.assert_allclose(log_prior, 2.0 * np.log1p(z), rtol=1e-6)

    def test_flat_detector_chirp_mass_ratio_mass_prior(self, event_file, config):
        z = COLUMNS[P.REDSHIFT]
        m1 = COLUMNS[P.PRIMARY_MASS_SOURCE]
        q = COLUMNS[P.SECONDARY_MASS_SOURCE] / m1

        log_prior = self._log_prior(
            event_file,
            config,
            MASSES_AND_REDSHIFT,
            mass="flat-detector-chirp-mass-ratio",
        )

        expected = -(np.log(m1) - np.log1p(z) + np.log(chirp_mass_jacobian(q)))
        np.testing.assert_allclose(log_prior, expected, rtol=1e-6)

    def test_component_spin_prior_is_a_constant(self, event_file, config):
        log_prior = self._log_prior(
            event_file,
            config,
            (P.PRIMARY_SPIN_MAGNITUDE, P.COS_TILT_1),
            spin="component",
        )

        np.testing.assert_allclose(log_prior, np.full(4, -np.log(2.0)))

    def test_effective_spin_gets_the_isotropic_prior(self, event_file, config):
        chi_eff = COLUMNS[P.EFFECTIVE_SPIN]
        q = COLUMNS[P.SECONDARY_MASS_SOURCE] / COLUMNS[P.PRIMARY_MASS_SOURCE]

        log_prior = self._log_prior(
            event_file,
            config,
            (*MASSES_AND_REDSHIFT, P.EFFECTIVE_SPIN),
            spin="component",
        )

        np.testing.assert_allclose(
            log_prior, np.log(chi_effective_prior(chi_eff, q, 1.0)), rtol=1e-6
        )

    def test_aligned_spin_components_get_the_aligned_prior(self, event_file, config):
        chi_1 = COLUMNS[P.CHI_1]

        log_prior = self._log_prior(
            event_file, config, (*MASSES_AND_REDSHIFT, P.CHI_1), spin="component"
        )

        np.testing.assert_allclose(
            log_prior, np.log(aligned_spin_prior(chi_1, 1.0)), rtol=1e-6
        )


class _Analysis(DiscreteBase):
    """A :class:`DiscreteBase` with only what ``read_data`` reads."""

    def __init__(self, data_loader, n_buckets=None, threshold=3.0):
        self.data_loader = data_loader
        self.n_buckets = n_buckets
        self.threshold = threshold


class TestReadData:
    def test_a_catalogue_becomes_padded_buckets(self, event_file, config):
        event_file("event_0")
        event_file("event_1", n_samples=8)
        analysis = _Analysis(_loader(config(), (P.PRIMARY_MASS_SOURCE, P.REDSHIFT)))

        data, log_ref_priors, masks = analysis.read_data()

        assert sum(bucket.shape[0] for bucket in data) == 2
        assert all(bucket.shape[-1] == 2 for bucket in data)
        assert sorted(int(m.sum()) for mask in masks for m in mask) == [4, 8]
        assert len(log_ref_priors) == len(data) == analysis.n_buckets

    def test_no_prior_means_a_flat_weight(self, event_file, config):
        event_file()
        analysis = _Analysis(_loader(config(), (P.PRIMARY_MASS_SOURCE, P.REDSHIFT)))

        _, (log_ref_priors,), _ = analysis.read_data()

        np.testing.assert_allclose(log_ref_priors, np.zeros((1, 4)))

    def test_an_event_prior_overrides_the_default_for_that_event_only(
        self, event_file, config
    ):
        event_file("event_0")
        event_file("event_1")
        cfg = config(
            prior={"mass": "flat-detector-components"},
            events={"event_1": {"prior": None}},
        )
        analysis = _Analysis(_loader(cfg, MASSES_AND_REDSHIFT), n_buckets=1)

        _, (log_ref_priors,), _ = analysis.read_data()

        np.testing.assert_allclose(
            log_ref_priors[0], 2.0 * np.log1p(COLUMNS[P.REDSHIFT]), rtol=1e-6
        )
        np.testing.assert_allclose(log_ref_priors[1], np.zeros(4))

    def test_what_the_loader_refuses_is_logged(self, event_file, config):
        event_file()
        analysis = _Analysis(_loader(config(), (P.PRECESSING_SPIN,)))

        with pytest.raises(ValueError, match="has no column for 'chi_p'"):
            analysis.read_data()
