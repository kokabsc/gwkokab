# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The figures of the report, each a function from arrays to a plotly figure.

None of these reads a file or writes one:
:mod:`~gwkokab.analysis.report.generate_report` reads the run and
:mod:`~gwkokab.analysis.report._page` puts the figures on the page.

Arrays are handed to plotly as ``float32`` and without an explicit ``x``: plotly
serialises a numpy array as base64 of its bytes, so this halves what a figure adds to
the page, and a trace is long -- one value per sampler step.
"""

from collections.abc import Sequence

import numpy as np
from plotly import graph_objects as go
from plotly.subplots import make_subplots


#: The frame every set of axes is drawn in.
GRID_STYLE = dict(
    showgrid=True,
    gridcolor="rgba(128, 128, 128, 0.5)",
    griddash="dot",
    mirror="all",
    ticks="inside",
    showline=True,
    linewidth=1,
    linecolor="black",
)

_LEGEND = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)


def _compact(values: np.ndarray) -> np.ndarray:
    """``values`` as a contiguous ``float32`` array, which is what goes in the page."""
    return np.ascontiguousarray(values, dtype=np.float32)


def chain_grid(
    values: np.ndarray,
    labels: Sequence[str],
    colours: Sequence[str],
    *,
    xlabel: str = "Iteration",
) -> go.Figure:
    """One row of axes per parameter, one line per chain, over a shared horizontal axis.

    This is the trace plot, and equally the per-chain autocorrelation and
    autocovariance, which have the same shape.

    Parameters
    ----------
    values : np.ndarray
        Shape ``(n_steps, n_chains, n_dims)``.
    labels : Sequence[str]
        The name of each of the ``n_dims`` parameters, used as its row's y-axis title.
    colours : Sequence[str]
        One colour per chain, at least ``n_chains`` of them.
    xlabel : str, optional
        The title of the shared horizontal axis, by default ``"Iteration"``.

    Returns
    -------
    go.Figure
        The figure, ``max(250, 180 * n_dims)`` pixels tall.
    """
    n_steps, n_chains, n_dims = values.shape
    values = _compact(values)

    fig = make_subplots(
        rows=n_dims,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=min(0.005, 1.0 / max(n_dims - 1, 1)),
    )
    for i in range(n_dims):
        for c in range(n_chains):
            fig.add_trace(
                # WebGL: a figure holds n_steps * n_chains * n_dims points, which is
                # hundreds of thousands to millions, far past what SVG draws smoothly.
                go.Scattergl(
                    y=values[:, c, i],
                    mode="lines",
                    line=dict(color=colours[c], width=1.5),
                    name=f"Chain {c}",
                    legendgroup=f"chain_{c}",
                    showlegend=i == 0,
                ),
                row=i + 1,
                col=1,
            )
        fig.update_yaxes(title_text=labels[i], **GRID_STYLE, row=i + 1, col=1)
        fig.update_xaxes(range=[0, n_steps], **GRID_STYLE, row=i + 1, col=1)
    fig.update_xaxes(title_text=xlabel, row=n_dims, col=1)
    fig.update_layout(
        height=max(250, n_dims * 180),
        plot_bgcolor="white",
        margin=dict(l=80, r=60, t=40, b=60),
        legend=_LEGEND,
    )
    return fig


def acceptance_rates(
    global_train: np.ndarray,
    local_train: np.ndarray,
    global_prod: np.ndarray,
    local_prod: np.ndarray,
    colours: Sequence[str],
) -> go.Figure:
    """FlowMC's acceptance rates, the training phase above the production phase.

    Parameters
    ----------
    global_train, local_train, global_prod, local_prod : np.ndarray
        The acceptance rate at every step of the global (normalizing-flow) and the
        local sampler, in each phase; each of shape ``(n_steps,)``.
    colours : Sequence[str]
        Two colours: the global sampler's, then the local sampler's.

    Returns
    -------
    go.Figure
        Two rows over a shared horizontal axis, 500 pixels tall.
    """
    colour_global, colour_local = colours[:2]
    max_len = max(map(len, (global_train, local_train, global_prod, local_prod)))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for row, (global_acc, local_acc) in enumerate(
        ((global_train, local_train), (global_prod, local_prod)), start=1
    ):
        for name, group, colour, rates in (
            ("Global Acceptance", "global", colour_global, global_acc),
            ("Local Acceptance", "local", colour_local, local_acc),
        ):
            fig.add_trace(
                go.Scatter(
                    y=_compact(rates),
                    name=name,
                    line=dict(color=colour),
                    legendgroup=group,
                    # One legend entry per sampler, not one per phase.
                    showlegend=row == 1,
                ),
                row=row,
                col=1,
            )
    fig.update_yaxes(
        title_text="Training Phase", range=[0, 1], **GRID_STYLE, row=1, col=1
    )
    fig.update_yaxes(
        title_text="Production Phase", range=[0, 1], **GRID_STYLE, row=2, col=1
    )
    fig.update_xaxes(range=[0, max_len], **GRID_STYLE, row=1, col=1)
    fig.update_xaxes(
        title_text="Iteration", range=[0, max_len], **GRID_STYLE, row=2, col=1
    )
    fig.update_layout(
        height=500,
        plot_bgcolor="white",
        margin=dict(l=60, r=50, t=40, b=50),
        legend=_LEGEND,
    )
    return fig


def loss_curve(loss: np.ndarray) -> go.Figure:
    """The normalizing flow's training loss at every update.

    Parameters
    ----------
    loss : np.ndarray
        Shape ``(n_updates,)``.

    Returns
    -------
    go.Figure
        A single line, 500 pixels tall.
    """
    fig = go.Figure(
        go.Scatter(
            y=_compact(loss),
            mode="lines",
            line=dict(width=2),
            showlegend=False,
            hoverinfo="y",
        )
    )
    fig.update_xaxes(title="Iteration", **GRID_STYLE)
    fig.update_yaxes(title="Loss", **GRID_STYLE)
    fig.update_layout(
        height=500,
        margin=dict(l=60, r=50, t=40, b=50),
        plot_bgcolor="white",
    )
    return fig


def diagnostic_bars(
    labels: Sequence[str],
    values: np.ndarray,
    colours: Sequence[str],
    *,
    ytitle: str,
    log_y: bool = False,
    reference: float | None = None,
    reference_label: str = "",
) -> go.Figure:
    """One bar per parameter of a per-parameter diagnostic, its value written above.

    Parameters
    ----------
    labels : Sequence[str]
        The name of each parameter.
    values : np.ndarray
        The diagnostic of each parameter, shape ``(n_dims,)``.
    colours : Sequence[str]
        One colour per parameter.
    ytitle : str
        The title of the vertical axis.
    log_y : bool, optional
        Whether the vertical axis is logarithmic, by default False.
    reference : float | None, optional
        A value to draw a dashed line at and to keep in view. With it the axis is
        cropped to the values rather than started at zero, so that departures from
        the reference -- thousandths, for an R-hat -- can be seen at all.
    reference_label : str, optional
        What the reference line is called.

    Returns
    -------
    go.Figure
        The bar chart, 450 pixels tall.
    """
    values = np.asarray(values, dtype=np.float64)
    fig = go.Figure(
        go.Bar(
            x=list(labels),
            y=values,
            marker_color=list(colours[: len(values)]),
            text=[f"{value:.3f}" for value in values],
            textposition="outside",
        )
    )
    fig.update_xaxes(**GRID_STYLE)
    fig.update_yaxes(type="log" if log_y else "linear", **GRID_STYLE)
    if reference is not None:
        fig.add_hline(
            y=reference,
            line_dash="dash",
            line_color="red",
            annotation_text=reference_label,
            annotation_position="top left",
        )
        highest = float(np.max(values))
        lowest = float(np.min(values))
        fig.update_yaxes(
            range=[
                min(reference, lowest - 0.25 * abs(lowest - reference)),
                highest + 0.25 * (highest - int(highest)),
            ]
        )
    fig.update_layout(
        height=450,
        yaxis_title=ytitle,
        plot_bgcolor="white",
        margin=dict(l=60, r=50, t=40, b=50),
        xaxis_tickangle=-45,
    )
    return fig


def mean_over_chains(
    values: np.ndarray,
    labels: Sequence[str],
    colours: Sequence[str],
    *,
    ytitle: str,
    xlabel: str = "Iteration",
    zero_line: str | None = None,
) -> go.Figure:
    """One line per parameter of a per-chain quantity averaged over the chains.

    Parameters
    ----------
    values : np.ndarray
        Shape ``(n_steps, n_chains, n_dims)``; the mean is taken over the chains.
    labels : Sequence[str]
        The name of each parameter, which is what its line is called in the legend.
    colours : Sequence[str]
        One colour per parameter.
    ytitle : str
        The title of the vertical axis.
    xlabel : str, optional
        The title of the horizontal axis, by default ``"Iteration"``.
    zero_line : str | None, optional
        If given, a dashed line is drawn at zero with this label.

    Returns
    -------
    go.Figure
        All the parameters on one set of axes, 600 pixels tall.
    """
    n_steps, _, n_dims = values.shape
    means = _compact(values.mean(axis=1))

    fig = go.Figure()
    for i in range(n_dims):
        fig.add_trace(
            go.Scatter(
                y=means[:, i],
                mode="lines",
                line=dict(color=colours[i], width=2.0),
                name=labels[i],
                showlegend=True,
            )
        )
    if zero_line is not None:
        fig.add_hline(
            y=0.0,
            line_dash="dash",
            line_color="red",
            annotation_text=zero_line,
            annotation_position="top left",
        )
    fig.update_yaxes(title_text=ytitle, **GRID_STYLE)
    fig.update_xaxes(title_text=xlabel, range=[0, n_steps], **GRID_STYLE)
    fig.update_layout(
        height=600,
        plot_bgcolor="white",
        margin=dict(l=80, r=60, t=40, b=60),
        legend=_LEGEND,
    )
    return fig
