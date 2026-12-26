# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the analytical GWalk (per-event Gaussian summary) data loader."""

import gwio
import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from gwkokab.analysis.data.sample_transformer import IdentitySampleTransformer
from gwkokab.analysis.inference_io import (
    AnalyticalGWalkPEConfig,
    AnalyticalGWalkPELoader,
)
from gwkokab.utils.io.json_io import write_json
from gwkokab.utils.logging.exceptions import LoggedValueError


WAVEFORM = "GWKokabSyntheticAnalyticalGWalkPE"
COORDS = ["mass_1_source", "redshift"]


@pytest.fixture
def event_file(tmp_path):
    """Factory writing one event's Gaussian summary in the layout the loader reads."""

    def _make(name: str = "event_0", waveform: str = WAVEFORM, mu=(30.0, 0.2)) -> str:
        path = str(tmp_path / f"{name}.hdf5")
        with h5py.File(path, "w") as f:
            group = f.create_group(waveform)
            group.attrs["coords"] = COORDS
            group.create_dataset("mu", data=np.asarray(mu, dtype=float))
            group.create_dataset("cov", data=np.eye(2))
            group.create_dataset("limits", data=np.array([[5.0, 100.0], [0.0, 2.0]]))
            group.create_dataset("scale", data=np.ones(2))
        return path

    return _make


@pytest.fixture
def config(tmp_path):
    """Factory writing a loader config JSON and returning its path."""

    def _make(**overrides) -> str:
        cfg = {"regex": str(tmp_path / "*.hdf5")}
        cfg.update(overrides)
        path = str(tmp_path / "loader.json")
        write_json(path, cfg)
        return path

    return _make


def _loader(config_path: str, parameters=COORDS) -> AnalyticalGWalkPELoader:
    """Build the loader the way an analysis does."""
    return AnalyticalGWalkPELoader.from_json(config_path, parameters=parameters)


def test_it_is_a_gwio_loader(event_file, config):
    event_file()

    loader = _loader(config())

    assert isinstance(loader, gwio.Loader)
    assert isinstance(loader.config, AnalyticalGWalkPEConfig)
    assert isinstance(loader.config, gwio.LoaderConfig)
    assert (
        gwio.get_loader_class("gwkokab-analytical-gwalk-pe") is AnalyticalGWalkPELoader
    )


def test_one_entry_per_event_in_filename_order(event_file, config):
    event_file("event_1", mu=(40.0, 0.3))
    event_file("event_0")

    data = _loader(config()).load()

    assert [path.stem for path in data["event_paths"]] == ["event_0", "event_1"]
    np.testing.assert_allclose(data["mean"], [[30.0, 0.2], [40.0, 0.3]])
    np.testing.assert_allclose(data["lower_bound"][0], [5.0, 0.0])
    np.testing.assert_allclose(data["upper_bound"][0], [100.0, 2.0])
    assert data["cov"][0].shape == (2, 2)
    np.testing.assert_allclose(data["scale"][0], np.ones(2))


def test_a_regex_matching_nothing_is_rejected(tmp_path):
    path = str(tmp_path / "loader.json")
    write_json(path, {"regex": str(tmp_path / "no-such-*.hdf5")})

    with pytest.raises(ValidationError, match="no file matches the pattern"):
        _loader(path)


def test_an_unknown_field_is_rejected(event_file, config):
    event_file()

    with pytest.raises(ValidationError):
        _loader(config(default_wavefrom="typo"))


def test_the_parameters_are_stated_once(event_file, config):
    event_file()

    with pytest.raises(gwio.ConfigurationError, match="stated in one place"):
        _loader(config(parameters=COORDS))


def test_an_alternate_waveform_is_read_for_that_event_only(event_file, config):
    event_file("event_0")
    event_file("event_1", waveform="Other", mu=(40.0, 0.3))

    data = _loader(config(alternate_waveforms={"event_1": "Other"})).load()

    np.testing.assert_allclose(data["mean"][1], [40.0, 0.3])


def test_a_parameter_missing_from_the_coordinates_warns(event_file, config):
    event_file()

    with pytest.warns(UserWarning, match="missing required columns"):
        _loader(config(), parameters=["chi_eff"]).load()


def test_the_transform_defaults_to_the_identity(event_file, config):
    event_file()

    assert isinstance(_loader(config()).sample_transformer, IdentitySampleTransformer)


def test_a_non_finite_summary_is_rejected(event_file, config):
    event_file(mu=(np.nan, 0.2))

    with pytest.raises(LoggedValueError, match="non-finite values"):
        _loader(config()).load()


def test_a_non_finite_summary_can_be_dropped(event_file, config):
    event_file("event_0", mu=(np.nan, 0.2))
    event_file("event_1")

    with pytest.warns(UserWarning, match="Dropped event 'event_0'"):
        data = _loader(config(nonfinite="drop")).load()

    assert [path.stem for path in data["event_paths"]] == ["event_1"]
