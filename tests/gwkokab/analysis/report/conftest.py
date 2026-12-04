# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for the :mod:`gwkokab.analysis.report` tests.

The report is drawn from nothing but an ``inference_data.hdf5``, so testing it means
fabricating one. The two fixtures here write the two layouts the samplers leave behind
-- NumPyro's and flowMC's -- at a size that keeps the diagnostics cheap.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from gwkokab.analysis.core.utils import write_to_hdf5


# ``glasbey``, which the report imports for its palettes, pulls in ``colorspacious``,
# whose docstrings carry invalid escape sequences. The SyntaxWarning that raises is
# emitted when the module is *compiled*, so it only appears on a cold bytecode cache --
# a fresh install, which is to say every CI run -- and this project turns warnings into
# errors. Compile it once here, quietly, rather than inside a test.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import glasbey  # noqa: F401


N_CHAINS = 2
N_SAMPLES = 100
N_DIMS = 3

#: Four names over three dimensions: the two spin locations are aliases of one another.
VARIABLES_INDEX = {
    "alpha_pl_0": 0,
    "log_rate_0": 1,
    "spin_1z_loc_pl_0": 2,
    "spin_2z_loc_pl_0": 2,
}
LABELS = ["alpha_pl_0", "log_rate_0", "spin_1z_loc_pl_0"]


def _draws(seed: int, n_steps: int = N_SAMPLES) -> np.ndarray:
    """Independent normal draws shaped ``(N_CHAINS, n_steps, N_DIMS)``."""
    return np.random.default_rng(seed).normal(size=(N_CHAINS, n_steps, N_DIMS))


@pytest.fixture
def layout() -> SimpleNamespace:
    """The size and naming of the fabricated runs, for tests to compare against."""
    return SimpleNamespace(
        n_chains=N_CHAINS,
        n_samples=N_SAMPLES,
        n_dims=N_DIMS,
        variables_index=dict(VARIABLES_INDEX),
        labels=list(LABELS),
    )


@pytest.fixture
def numpyro_file(tmp_path) -> str:
    """An ``inference_data.hdf5`` as a NumPyro run writes it."""
    path = str(tmp_path / "numpyro_inference_data.hdf5")
    chains = _draws(0)
    write_to_hdf5(path, "sampler_cfg", attrs={"sampler_name": "numpyro"})
    write_to_hdf5(path, "variables_index", attrs=VARIABLES_INDEX)
    write_to_hdf5(path, "samples", data=chains.reshape(-1, N_DIMS))
    for c in range(N_CHAINS):
        write_to_hdf5(path, f"chains/chain_{c}", data=chains[c])
    return path


@pytest.fixture
def flowmc_file(tmp_path) -> str:
    """An ``inference_data.hdf5`` as a flowMC run writes it."""
    path = str(tmp_path / "flowmc_inference_data.hdf5")
    rng = np.random.default_rng(1)
    write_to_hdf5(
        path,
        "sampler_cfg",
        attrs={"sampler_name": "flowMC", "n_chains": N_CHAINS, "n_dims": N_DIMS},
    )
    write_to_hdf5(path, "variables_index", attrs=VARIABLES_INDEX)
    write_to_hdf5(path, "samples", data=_draws(2).reshape(-1, N_DIMS))
    write_to_hdf5(path, "loss", data=np.linspace(5.0, 1.0, 20))
    for sampler in ("global", "local"):
        for phase, n_steps in (("train", 30), ("prod", 40)):
            write_to_hdf5(
                path,
                f"acceptances/{sampler}/{phase}",
                data=rng.uniform(size=n_steps),
            )
    for phase, n_steps, seed in (("train", 30, 3), ("prod", 40, 4)):
        positions = _draws(seed, n_steps)
        for c in range(N_CHAINS):
            write_to_hdf5(
                path, f"chains/{phase}/chain_{c}/positions", data=positions[c]
            )
    return path
