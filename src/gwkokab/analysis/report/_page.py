# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The report as one HTML page, written directly.

A page is a list of :class:`Section`, each a heading with some prose, tables and plotly
figures under it. :func:`write_report` turns that into a single self-contained
file:
plotly's library is inlined once in the ``<head>`` and every figure is a ``<div>`` of
its own, so the page opens with no network and no folder beside it.
"""

import dataclasses
import html
import pathlib
import re
from collections.abc import Sequence
from typing import Any


SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
LINK = "#1b64be"

#: How much of the browser's width the page takes, whatever that width is.
PAGE_WIDTH = "94%"

STYLE = f"""
:root {{ color-scheme: light; --page-width: {PAGE_WIDTH}; }}
body {{ margin: 0; background: {SURFACE}; color: {TEXT};
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ width: var(--page-width); margin: 0 auto; padding: 32px 0 64px; }}
h1 {{ font-size: 24px; font-weight: 600; margin: 0 0 8px; }}
h2 {{ font-size: 18px; font-weight: 600; margin: 48px 0 16px; padding-top: 16px;
     border-top: 1px solid {GRID}; }}
h3 {{ font-size: 15px; font-weight: 600; margin: 20px 0 8px; }}
dl {{ display: grid; grid-template-columns: max-content 1fr; gap: 2px 16px;
     margin: 0 0 16px; font-size: 13px; color: {TEXT_SECONDARY}; }}
dd {{ margin: 0; color: {TEXT}; overflow-wrap: anywhere; }}
nav {{ display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 14px;
       margin: 16px 0 0; }}
nav a {{ color: {LINK}; text-decoration: none; white-space: nowrap; }}
nav a:hover {{ text-decoration: underline; }}
table {{ border-collapse: collapse; font-size: 14px; margin: 0 0 24px; }}
th, td {{ text-align: left; padding: 6px 24px 6px 0; border-bottom: 1px solid {GRID};
         font-variant-numeric: tabular-nums; }}
th {{ color: {TEXT_SECONDARY}; font-weight: 500; }}
.prose {{ max-width: 80ch; }}
.prose p, .prose ul {{ margin: 0 0 12px; }}
.prose ul {{ padding-left: 20px; }}
.prose math[display="block"] {{ margin: 16px 0; font-size: 17px; }}
.figure {{ min-width: 0; margin: 0 0 24px; }}
"""


@dataclasses.dataclass(frozen=True)
class Table:
    """Numbers that are read rather than drawn.

    Parameters
    ----------
    header : tuple[str, ...]
        The heading of each column.
    rows : Sequence[tuple[str, ...]]
        One tuple of cells per row, already formatted as text.
    """

    header: tuple[str, ...]
    rows: Sequence[tuple[str, ...]]


@dataclasses.dataclass(frozen=True)
class Section:
    """A heading of the page and what is under it.

    Parameters
    ----------
    title : str
        The heading; also what the navigation links are called.
    prose : str, optional
        HTML placed under the heading as it is, **without escaping** -- it is the
        report's own explanatory text, never something read from a file.
    tables : Sequence[Table], optional
        Tables, drawn before the figures.
    figures : Sequence[tuple[str, Any]], optional
        ``(name, figure)`` pairs, the figure a :class:`plotly.graph_objects.Figure`.
        The figure's ``<div>`` gets the id ``figure-<name>``.
    """

    title: str
    prose: str = ""
    tables: Sequence[Table] = ()
    figures: Sequence[tuple[str, Any]] = ()

    @property
    def anchor(self) -> str:
        """The section's ``id`` on the page: its title in lower-case kebab-case."""
        return re.sub(r"[^a-z0-9]+", "-", self.title.lower()).strip("-")


def _table(table: Table) -> str:
    """``table`` as an HTML ``<table>``, every cell escaped."""
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in table.header)
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in table.rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def write_report(
    path: pathlib.Path,
    *,
    title: str,
    about: Sequence[tuple[str, str]],
    sections: Sequence[Section],
) -> pathlib.Path:
    """Write every section's prose, tables and figures as one page at ``path``.

    The page is self-contained: plotly's library (some five megabytes) is inlined once
    in its head, so the file can be sent, kept and opened without a network connection
    or any file beside it. Each figure is as wide as the page and keeps the height its
    layout asks for.

    Parameters
    ----------
    path : pathlib.Path
        The file to write; replaced if it exists.
    title : str
        The page's heading and its ``<title>``.
    about : Sequence[tuple[str, str]]
        What the page is a report of, one ``(name, value)`` per line.
    sections : Sequence[Section]
        The headings in order, each with its prose, tables and figures.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    from plotly import io
    from plotly.offline import get_plotlyjs

    body = [f"<h1>{html.escape(title)}</h1>", "<dl>"]
    body += [
        f"<dt>{html.escape(name)}</dt><dd>{html.escape(value)}</dd>"
        for name, value in about
    ]
    body.append("</dl>")
    body.append(
        "<nav>"
        + "".join(
            f'<a href="#{section.anchor}">{html.escape(section.title)}</a>'
            for section in sections
        )
        + "</nav>"
    )
    for section in sections:
        body.append(f'<h2 id="{section.anchor}">{html.escape(section.title)}</h2>')
        if section.prose:
            body.append(f'<div class="prose">{section.prose}</div>')
        body += [_table(table) for table in section.tables]
        for name, figure in section.figures:
            drawn = io.to_html(
                figure,
                full_html=False,
                include_plotlyjs=False,
                div_id=f"figure-{name}",
                config={"responsive": True},
                default_width="100%",
            )
            body.append(f'<div class="figure">{drawn}</div>')
    page = (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n"
        f"<script>{get_plotlyjs()}</script>\n</head>\n<body>\n<main>\n"
        + "\n".join(body)
        + "\n</main>\n</body>\n</html>\n"
    )
    path.write_text(page, encoding="utf-8")
    return path
