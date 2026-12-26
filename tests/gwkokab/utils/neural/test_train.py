# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for :func:`gwkokab.utils.neural.train.train_regressor`."""

import warnings

import h5py
import matplotlib
import numpy as np
import pytest

from gwkokab import log
from gwkokab.utils.neural.train import load_model, train_regressor


matplotlib.use("Agg")

# Compiled here, quietly: see the note in ``tests/gwkokab/scripts/conftest.py``.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import glasbey  # noqa: F401


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    """Where the training log goes, in a log of its own."""
    monkeypatch.setenv("GWKOKAB_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("GWKOKAB_LOG_FILE", "train.log")
    monkeypatch.delenv("GWKOKAB_LOG_LEVEL", raising=False)
    log.stop()
    yield tmp_path / "train.log"
    log.stop()


def test_training_saves_a_network_and_logs_the_run(tmp_path, log_file):
    x = np.linspace(0.0, 1.0, 40)
    data_path = str(tmp_path / "data.hdf5")
    with h5py.File(data_path, "w") as f:
        f.create_dataset("x", data=x)
        f.create_dataset("y", data=2.0 * x + 1.0)
    checkpoint_path = str(tmp_path / "model.hdf5")

    with matplotlib.rc_context():
        train_regressor(
            input_keys=["x"],
            output_keys=["y"],
            width_size=4,
            depth=1,
            batch_size=16,
            data_path=data_path,
            checkpoint_path=checkpoint_path,
            epochs=8,
        )

    names, _ = load_model(checkpoint_path)
    assert list(names) == ["x"]

    text = log_file.read_text()
    assert "loss type" in text
    assert text.count("| loss ") == 8
    assert text.count("| val loss ") == 8
    assert "train_regressor finished in" in text
