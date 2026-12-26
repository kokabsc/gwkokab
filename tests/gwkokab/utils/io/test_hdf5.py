# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the structured-array conversions and the HDF5 reader/writer pair.

Event columns are named by the former; the output file and every post-hoc script go
through the latter. The HDF5 tests are mostly round-trips, because that pair is the only
contract holding the writer and the readers together.
"""

import json

import h5py
import numpy as np
import pytest
from jax import numpy as jnp

from gwkokab.utils.io.hdf5 import (
    from_structured,
    read_attrs_from_hdf5,
    read_from_hdf5,
    to_structured,
    write_to_hdf5,
)


class TestStructuredArrays:
    def test_round_trip(self):
        data = np.arange(12.0).reshape(4, 3)
        names = ["mass_1_source", "mass_2_source", "redshift"]

        recovered, recovered_names = from_structured(to_structured(data, names))

        np.testing.assert_allclose(recovered, data)
        assert list(recovered_names) == names

    def test_fields_are_named_columns(self):
        data = np.arange(6.0).reshape(3, 2)

        structured = to_structured(data, ["a", "b"])

        np.testing.assert_allclose(structured["a"], data[:, 0])
        np.testing.assert_allclose(structured["b"], data[:, 1])

    def test_fields_are_double_precision(self):
        structured = to_structured(np.zeros((2, 2), dtype=np.float32), ["a", "b"])

        assert all(structured.dtype[name] == np.float64 for name in ("a", "b"))

    def test_single_column(self):
        data = np.linspace(0.0, 1.0, 5).reshape(5, 1)

        recovered, names = from_structured(to_structured(data, ["z"]))

        np.testing.assert_allclose(recovered, data)
        assert list(names) == ["z"]


class TestHDF5RoundTrip:
    def test_data_round_trips_through_a_path(self, tmp_path):
        path = str(tmp_path / "out.hdf5")
        data = np.arange(10.0).reshape(5, 2)

        write_to_hdf5(path, "group/samples", data=data)

        np.testing.assert_allclose(read_from_hdf5(path, "group/samples"), data)

    def test_data_round_trips_through_an_open_file(self, tmp_path):
        """Passing a handle must not close it, so a caller can keep writing."""
        path = str(tmp_path / "out.hdf5")
        with h5py.File(path, "a") as f:
            write_to_hdf5(f, "a", data=np.zeros(3))
            write_to_hdf5(f, "b", data=np.ones(3))

        np.testing.assert_allclose(read_from_hdf5(path, "b"), np.ones(3))

    def test_jax_arrays_are_converted(self, tmp_path):
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(path, "samples", data=jnp.arange(6.0))

        np.testing.assert_allclose(read_from_hdf5(path, "samples"), np.arange(6.0))

    def test_writing_twice_replaces_the_dataset(self, tmp_path):
        """Reruns overwrite in place rather than failing on an existing name."""
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(path, "samples", data=np.zeros(4))
        write_to_hdf5(path, "samples", data=np.ones(7))

        np.testing.assert_allclose(read_from_hdf5(path, "samples"), np.ones(7))

    def test_attributes_round_trip(self, tmp_path):
        path = str(tmp_path / "out.hdf5")
        attrs = {
            "n_chains": 4,
            "step_size": 0.1,
            "use_dense_mass": True,
            "sampler_name": "numpyro",
        }

        write_to_hdf5(path, "sampler_cfg", attrs=attrs)

        assert read_attrs_from_hdf5(path, "sampler_cfg") == attrs

    def test_container_attributes_round_trip_as_json(self, tmp_path):
        """``dict``/``list``/``tuple`` values are JSON-encoded on the way in and decoded
        on the way out, which is what lets ``variables_index`` live in an attribute.
        """
        path = str(tmp_path / "out.hdf5")
        attrs = {"variables_index": {"alpha_pl_0": 0, "log_rate_0": 1}, "shape": [2, 3]}

        write_to_hdf5(path, "samples", data=np.zeros((2, 2)), attrs=attrs)
        recovered = read_attrs_from_hdf5(path, "samples")

        assert recovered["variables_index"] == attrs["variables_index"]
        assert recovered["shape"] == [2, 3]

    def test_tuples_come_back_as_lists(self, tmp_path):
        """JSON has no tuple, so the round trip is lossy in exactly this one way."""
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(path, "cfg", attrs={"bounds": (1.0, 2.0)})

        assert read_attrs_from_hdf5(path, "cfg")["bounds"] == [1.0, 2.0]

    def test_none_round_trips(self, tmp_path):
        """An unset config field is stored as an empty dataset, not dropped."""
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(path, "cfg", attrs={"seed": None})

        assert read_attrs_from_hdf5(path, "cfg")["seed"] is None

    def test_attributes_attach_to_an_existing_dataset(self, tmp_path):
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(path, "samples", data=np.zeros(3))
        write_to_hdf5(path, "samples", attrs={"unit": "solar mass"})

        np.testing.assert_allclose(read_from_hdf5(path, "samples"), np.zeros(3))
        assert read_attrs_from_hdf5(path, "samples")["unit"] == "solar mass"

    def test_attributes_alone_create_a_group(self, tmp_path):
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(path, "sampler_cfg/flowMC", attrs={"n_local_steps": 10})

        with h5py.File(path, "r") as f:
            assert isinstance(f["sampler_cfg/flowMC"], h5py.Group)

    def test_a_plain_string_attribute_that_is_not_json_survives(self, tmp_path):
        """Decoding is attempted on every string; a failure must leave it alone."""
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(path, "cfg", attrs={"label": "run-1"})

        assert read_attrs_from_hdf5(path, "cfg")["label"] == "run-1"

    def test_writing_nothing_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="Either `data` or `attrs`"):
            write_to_hdf5(str(tmp_path / "out.hdf5"), "samples")

    def test_reading_a_missing_dataset_is_rejected(self, tmp_path):
        path = str(tmp_path / "out.hdf5")
        write_to_hdf5(path, "samples", data=np.zeros(3))

        with pytest.raises(ValueError, match="not found"):
            read_from_hdf5(path, "absent")

    def test_reading_missing_attributes_is_rejected(self, tmp_path):
        path = str(tmp_path / "out.hdf5")
        write_to_hdf5(path, "samples", data=np.zeros(3))

        with pytest.raises(ValueError, match="not found"):
            read_attrs_from_hdf5(path, "absent")

    def test_attributes_read_through_an_open_group(self, tmp_path):
        path = str(tmp_path / "out.hdf5")
        write_to_hdf5(path, "cfg", attrs={"n": 3})

        with h5py.File(path, "r") as f:
            assert read_attrs_from_hdf5(f, "cfg")["n"] == 3

    def test_numpy_scalars_are_narrowed_to_python_types(self, tmp_path):
        """``read_attrs_from_hdf5`` exists so configs come back JSON-serializable."""
        path = str(tmp_path / "out.hdf5")

        write_to_hdf5(
            path,
            "cfg",
            attrs={"n": np.int64(3), "x": np.float32(0.5), "flag": np.bool_(True)},
        )
        recovered = read_attrs_from_hdf5(path, "cfg")

        assert type(recovered["n"]) is int
        assert type(recovered["x"]) is float
        assert type(recovered["flag"]) is bool
        json.dumps(recovered)
