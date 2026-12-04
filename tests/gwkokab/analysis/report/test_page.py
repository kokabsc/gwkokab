# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the page writer: one self-contained HTML file from a list of sections.

The page is checked as text. What matters is that it is whole -- plotly's library is in
it once and nothing is fetched -- that text read from a run cannot break out of the
markup, and that the navigation points at headings that exist.
"""

import re

import pytest
from plotly import graph_objects as go

from gwkokab.analysis.report._page import Section, Table, write_report


@pytest.fixture
def page(tmp_path) -> str:
    """A page of two sections, with text that needs escaping in every escaped slot."""
    path = write_report(
        tmp_path / "report.html",
        title="A <report> & more",
        about=[("Input <file>", "runs/a&b.hdf5")],
        sections=[
            Section(
                "Numbers & such",
                prose="<p>Kept <b>as written</b>.</p>",
                tables=[Table(("Parameter", "Value"), [("m<1>", "1.000")])],
            ),
            Section(
                "Trace plot",
                figures=[
                    ("first", go.Figure(go.Scatter(y=[1.0, 2.0]))),
                    ("second", go.Figure(go.Bar(y=[1.0, 2.0]))),
                ],
            ),
        ],
    )
    return path.read_text(encoding="utf-8")


def test_write_report_returns_the_path_it_wrote(tmp_path):
    path = tmp_path / "report.html"
    assert write_report(path, title="t", about=[], sections=[]) == path
    assert path.is_file()


def test_page_is_self_contained(page):
    """Plotly's library is inlined once, and nothing is fetched from a network."""
    head, body = page.split("</head>")
    assert head.count("plotly.js v") == 1
    assert "plotly.js v" not in body
    assert "cdn.plot.ly" not in body
    assert "unpkg" not in page
    assert not re.search(r"<script[^>]*\ssrc=", page)
    assert not re.search(r"<link[^>]*\shref=", page)


def test_text_is_escaped_and_prose_is_not(page):
    assert "<h1>A &lt;report&gt; &amp; more</h1>" in page
    assert "<title>A &lt;report&gt; &amp; more</title>" in page
    assert "<dt>Input &lt;file&gt;</dt><dd>runs/a&amp;b.hdf5</dd>" in page
    assert "<td>m&lt;1&gt;</td>" in page
    assert "Numbers &amp; such</h2>" in page
    assert '<div class="prose"><p>Kept <b>as written</b>.</p></div>' in page


def test_navigation_links_match_the_headings(page):
    headings = re.findall(r'<h2 id="([^"]+)"', page)
    assert headings == ["numbers-such", "trace-plot"]
    assert re.findall(r'<a href="#([^"]+)"', page) == headings


def test_every_figure_is_a_named_div_in_order(page):
    assert re.findall(r'<div id="(figure-[^"]+)"', page) == [
        "figure-first",
        "figure-second",
    ]


def test_table_has_a_header_and_a_row(page):
    assert "<thead><tr><th>Parameter</th><th>Value</th></tr></thead>" in page
    assert "<tbody><tr><td>m&lt;1&gt;</td><td>1.000</td></tr></tbody>" in page


@pytest.mark.parametrize(
    "title, anchor",
    [
        ("Trace plot", "trace-plot"),
        ("Split Gelman-Rubin diagnostic", "split-gelman-rubin-diagnostic"),
        ("  Odd -- title!  ", "odd-title"),
    ],
)
def test_section_anchor(title, anchor):
    assert Section(title).anchor == anchor
