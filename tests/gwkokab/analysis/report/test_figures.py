# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the report's figures, read back from the plotly objects they return.

Nothing is rendered: a figure is checked by what it holds -- how many traces, on which
axes, with which values -- which is what decides what a reader sees.
"""

import numpy as np
import pytest

from gwkokab.analysis.report import _figures


N_STEPS, N_CHAINS, N_DIMS = 50, 3, 4
LABELS = [f"theta_{i}" for i in range(N_DIMS)]
COLOURS = ["#111111", "#222222", "#333333", "#444444"]


@pytest.fixture
def values() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(N_STEPS, N_CHAINS, N_DIMS))


def test_chain_grid_has_a_line_per_chain_per_parameter(values):
    fig = _figures.chain_grid(values, LABELS, COLOURS)

    assert len(fig.data) == N_CHAINS * N_DIMS
    # Traces are added parameter by parameter, chain by chain.
    for i in range(N_DIMS):
        for c in range(N_CHAINS):
            trace = fig.data[i * N_CHAINS + c]
            np.testing.assert_allclose(trace.y, values[:, c, i], rtol=1e-6)
            assert trace.line.color == COLOURS[c]
            assert trace.name == f"Chain {c}"


def test_chain_grid_names_each_chain_once_in_the_legend(values):
    fig = _figures.chain_grid(values, LABELS, COLOURS)
    shown = [trace.name for trace in fig.data if trace.showlegend]
    assert shown == [f"Chain {c}" for c in range(N_CHAINS)]


def test_chain_grid_labels_rows_and_the_shared_axis(values):
    fig = _figures.chain_grid(values, LABELS, COLOURS, xlabel="Lag")

    y_titles = [
        fig.layout[f"yaxis{'' if i == 0 else i + 1}"].title.text for i in range(N_DIMS)
    ]
    assert y_titles == LABELS
    assert fig.layout[f"xaxis{N_DIMS}"].title.text == "Lag"
    assert tuple(fig.layout.xaxis.range) == (0, N_STEPS)
    assert fig.layout.height == max(250, 180 * N_DIMS)


def test_chain_grid_of_one_parameter():
    fig = _figures.chain_grid(np.zeros((10, 2, 1)), ["only"], COLOURS)
    assert len(fig.data) == 2
    assert fig.layout.height == 250


def test_arrays_are_stored_as_float32(values):
    """Half the bytes of float64 in the page, which the figures are most of."""
    fig = _figures.chain_grid(values, LABELS, COLOURS)
    assert all(trace.y.dtype == np.float32 for trace in fig.data)


def test_acceptance_rates_puts_training_above_production():
    train, prod = np.full(30, 0.25), np.full(40, 0.75)
    fig = _figures.acceptance_rates(train, train, prod, prod, COLOURS)

    assert [trace.yaxis for trace in fig.data] == ["y", "y", "y2", "y2"]
    assert [trace.showlegend for trace in fig.data] == [True, True, False, False]
    assert fig.layout.yaxis.title.text == "Training Phase"
    assert fig.layout.yaxis2.title.text == "Production Phase"
    # Both phases are drawn over the longer of the two.
    assert tuple(fig.layout.xaxis.range) == (0, 40)
    assert tuple(fig.layout.yaxis.range) == (0, 1)


def test_loss_curve_is_one_line():
    loss = np.linspace(5.0, 1.0, 20)
    fig = _figures.loss_curve(loss)
    assert len(fig.data) == 1
    np.testing.assert_allclose(fig.data[0].y, loss, rtol=1e-6)


def test_diagnostic_bars_can_be_logarithmic():
    ess = np.array([400.0, 1200.0, 9000.0, 50.0])
    fig = _figures.diagnostic_bars(LABELS, ess, COLOURS, ytitle="ESS", log_y=True)

    assert list(fig.data[0].x) == LABELS
    np.testing.assert_allclose(fig.data[0].y, ess)
    assert fig.layout.yaxis.type == "log"
    assert fig.layout.yaxis.title.text == "ESS"
    assert fig.layout.yaxis.range is None


@pytest.mark.parametrize(
    "rhat",
    [
        np.array([1.001, 1.004, 1.02, 1.3]),
        np.array([0.999, 1.0, 1.0005, 1.001]),
    ],
)
def test_diagnostic_bars_keep_the_reference_in_view(rhat):
    fig = _figures.diagnostic_bars(
        LABELS, rhat, COLOURS, ytitle="R-hat", reference=1.0, reference_label="ideal"
    )
    low, high = fig.layout.yaxis.range

    assert low <= 1.0
    assert low <= rhat.min()
    assert high >= rhat.max()
    assert fig.layout.yaxis.type == "linear"
    assert fig.layout.annotations[0].text == "ideal"


def test_mean_over_chains_averages_the_chains(values):
    fig = _figures.mean_over_chains(values, LABELS, COLOURS, ytitle="Mean")

    assert [trace.name for trace in fig.data] == LABELS
    for i, trace in enumerate(fig.data):
        np.testing.assert_allclose(trace.y, values[:, :, i].mean(axis=1), atol=1e-6)
    assert not fig.layout.shapes


def test_mean_over_chains_can_mark_zero(values):
    fig = _figures.mean_over_chains(
        values, LABELS, COLOURS, ytitle="Mean", zero_line="Zero"
    )
    assert len(fig.layout.shapes) == 1
    assert fig.layout.annotations[0].text == "Zero"
