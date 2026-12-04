# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``gwk_report`` console script, end to end.

The script is driven through ``generate_report(argv)`` over a fabricated
``inference_data.hdf5`` and judged by the page it leaves behind: which sections it has
for which sampler, and that the page is the *only* thing it leaves behind -- the script
used to run a notebook, which dropped a ``figs/`` folder in the working directory.
"""

import os
import re

import numpy as np
import pytest

from gwkokab.analysis.core.utils import write_to_hdf5
from gwkokab.analysis.report.generate_report import (
    _labels,
    _read_run,
    generate_report,
)


COMMON_SECTIONS = [
    "diagnostics",
    "trace-plot",
    "effective-sample-size",
    "split-gelman-rubin-diagnostic",
    "autocorrelation",
    "autocovariance",
]
FLOWMC_SECTIONS = [
    "acceptance-rates",
    "normalizing-flow-training-loss",
    "training-chains",
    "production-chains",
]
COMMON_FIGURES = [
    "figure-trace",
    "figure-effective-sample-size",
    "figure-gelman-rubin",
    "figure-autocorrelation",
    "figure-mean-autocorrelation",
    "figure-autocovariance",
    "figure-mean-autocovariance",
]


def _report(input_file, tmp_path, monkeypatch) -> str:
    """Run the script from an empty working directory and return the page it wrote."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    output = tmp_path / "out" / "report.html"

    generate_report(["-i", input_file, "-o", str(output)])

    # The page, and nothing beside it or in the directory the script ran from.
    assert os.listdir(output.parent) == ["report.html"]
    assert os.listdir(cwd) == []
    return output.read_text(encoding="utf-8")


def _headings(page: str) -> list[str]:
    return re.findall(r'<h2 id="([^"]+)"', page)


def _figures(page: str) -> list[str]:
    return re.findall(r'<div id="(figure-[^"]+)"', page)


def test_numpyro_report_has_the_common_sections_only(
    numpyro_file, layout, tmp_path, monkeypatch
):
    page = _report(numpyro_file, tmp_path, monkeypatch)

    assert _headings(page) == COMMON_SECTIONS
    assert _figures(page) == COMMON_FIGURES
    assert "<dt>Sampler</dt><dd>numpyro</dd>" in page
    assert f"<dt>Chains</dt><dd>{layout.n_chains}</dd>" in page
    assert f"<dt>Samples per chain</dt><dd>{layout.n_samples}</dd>" in page
    assert f"<dt>Sampled parameters</dt><dd>{layout.n_dims}</dd>" in page


def test_flowmc_report_adds_the_flowmc_sections(flowmc_file, tmp_path, monkeypatch):
    page = _report(flowmc_file, tmp_path, monkeypatch)

    assert _headings(page) == [
        "diagnostics",
        "trace-plot",
        *FLOWMC_SECTIONS,
        *COMMON_SECTIONS[2:],
    ]
    assert _figures(page) == [
        "figure-trace",
        "figure-acceptance-rates",
        "figure-loss",
        "figure-training-chains",
        "figure-production-chains",
        *COMMON_FIGURES[1:],
    ]
    assert "<dt>Sampler</dt><dd>flowMC</dd>" in page


def test_report_is_self_contained(numpyro_file, tmp_path, monkeypatch):
    page = _report(numpyro_file, tmp_path, monkeypatch)
    assert page.count("plotly.js v") == 1
    assert not re.search(r"<script[^>]*\ssrc=", page)


def test_diagnostics_table_lists_every_sampled_dimension_once(
    numpyro_file, layout, tmp_path, monkeypatch
):
    """An aliased pair shares a dimension and so a row, under the first of its names."""
    page = _report(numpyro_file, tmp_path, monkeypatch)
    table = re.search(r"<tbody>.*?</tbody>", page, re.S).group(0)

    assert re.findall(r"<tr><td>([^<]+)</td>", table) == layout.labels
    assert "spin_2z_loc_pl_0" not in page


def test_missing_input_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        generate_report(["-i", str(tmp_path / "absent.hdf5")])


def test_file_with_nothing_to_draw_is_an_error(layout, tmp_path):
    path = str(tmp_path / "empty.hdf5")
    write_to_hdf5(path, "sampler_cfg", attrs={"sampler_name": "numpyro"})
    write_to_hdf5(path, "variables_index", attrs=layout.variables_index)
    write_to_hdf5(path, "chains/chain_0", data=np.zeros((5, layout.n_dims)))

    with pytest.raises(ValueError, match="nothing to report"):
        generate_report(["-i", path, "-o", str(tmp_path / "report.html")])
    assert not (tmp_path / "report.html").exists()


def test_read_run_shapes_chains_as_steps_by_chains_by_dims(numpyro_file, layout):
    run = _read_run(numpyro_file)

    assert run.sampler_name == "numpyro"
    assert run.n_chains == layout.n_chains
    assert run.labels == layout.labels
    assert run.chains.shape == (layout.n_samples, layout.n_chains, layout.n_dims)
    assert run.acceptances is None and run.loss is None
    assert run.train_chains is None and run.prod_chains is None


def test_read_run_keeps_each_chain_together(tmp_path):
    """The flat samples are chain after chain; chain ``c`` must come back as column
    ``c``.
    """
    path = str(tmp_path / "ordered.hdf5")
    samples = np.repeat(np.arange(3.0), 5)[:, None] * np.ones((1, 2))
    write_to_hdf5(path, "sampler_cfg", attrs={"sampler_name": "flowMC", "n_chains": 3})
    write_to_hdf5(path, "variables_index", attrs={"a": 0, "b": 1})
    write_to_hdf5(path, "samples", data=samples)

    chains = _read_run(path).chains

    assert chains.shape == (5, 3, 2)
    for c in range(3):
        np.testing.assert_array_equal(chains[:, c], c)


def test_read_run_drops_the_remainder_of_uneven_samples(tmp_path):
    """FlowMC removes non-finite rows, so the samples need not divide by the chains."""
    path = str(tmp_path / "uneven.hdf5")
    write_to_hdf5(path, "sampler_cfg", attrs={"sampler_name": "flowMC", "n_chains": 3})
    write_to_hdf5(path, "variables_index", attrs={"a": 0, "b": 1})
    write_to_hdf5(path, "samples", data=np.zeros((32, 2)))

    assert _read_run(path).chains.shape == (10, 3, 2)


def test_read_run_reads_the_flowmc_extras(flowmc_file, layout):
    run = _read_run(flowmc_file)

    assert run.sampler_name == "flowMC"
    assert sorted(run.acceptances) == [
        "global_prod",
        "global_train",
        "local_prod",
        "local_train",
    ]
    assert run.loss.shape == (20,)
    assert run.train_chains.shape == (30, layout.n_chains, layout.n_dims)
    assert run.prod_chains.shape == (40, layout.n_chains, layout.n_dims)


def test_labels_take_the_first_alias_of_each_dimension(layout):
    assert _labels(layout.variables_index) == layout.labels


def test_labels_reject_a_dimension_without_a_name():
    with pytest.raises(ValueError, match="no parameter for dimensions"):
        _labels({"a": 0, "c": 2})
