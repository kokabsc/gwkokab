# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``gwk_report`` console script.

Reads a finished ``inference_data.hdf5`` and writes its diagnostics -- trace plots,
effective sample sizes, split R-hat, autocorrelation and, for a flowMC run, the
acceptance rates, the flow's training loss and the training and production chains -- as
one self-contained HTML page. The figures are drawn in this process and written straight
into the page; no notebook is executed and nothing but the page is written.

Because the sampler configuration round-trips through the output file, the report needs
nothing but that one HDF5 to reconstruct the run.
"""

import argparse
import dataclasses
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
from loguru import logger

from gwkokab.analysis.utils.literals import (
    CHAIN_GROUP_FORMAT,
    INFERENCE_OUTPUT_FILENAME,
    SAMPLES_GROUP_NAME,
)
from gwkokab.utils.io.hdf5 import read_attrs_from_hdf5, read_from_hdf5
from gwkokab.utils.logging.exceptions import LoggedFileNotFoundError, LoggedValueError

from ._page import Section, Table, write_report


#: The fewest samples a chain needs for the split R-hat and the effective sample size,
#: which halve each chain, to be defined.
_MIN_SAMPLES_FOR_DIAGNOSTICS = 4

_TRACE_PROSE = """
<p>The value of every parameter at every iteration, one line per chain. Chains that
have converged and mix well trace a stable band on top of one another, with no trend
or drift along the iterations.</p>
"""

_ESS_PROSE = """
<p>MCMC samples are dependent, because each is drawn from the one before it. The
effective sample size (ESS) estimates how many independent samples carry the same
information as the autocorrelated chains.</p>
<p>It is computed from the total number of samples across all chains, <i>N</i>, and
the autocorrelation at every lag, <i>ρ<sub>t</sub></i>:</p>
<math display="block"><mrow><mi>ESS</mi><mo>=</mo><mfrac><mi>N</mi><mrow><mn>1</mn>
<mo>+</mo><mn>2</mn><munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow>
<mi>∞</mi></munderover><msub><mi>ρ</mi><mi>t</mi></msub></mrow></mfrac></mrow></math>
<p>In practice NumPyro truncates the infinite sum where the noise in the
autocorrelation estimate dominates the signal (Geyer's initial monotone sequence
criterion).</p>
<h3>Interpretation</h3>
<ul>
<li><b>Higher is better:</b> the ESS is the true size of the sample for computing
posterior statistics such as means, medians or credible intervals.</li>
<li><b>Rule of thumb:</b> a total ESS above 400 is generally acceptable for stable
estimates of a mean and a variance; above 1000 is preferred for accurate tail and
quantile estimates, such as 95% intervals.</li>
<li><b>ESS against actual samples:</b> 4,000 samples with an ESS of 400 carry the
statistical weight of only 400 independent draws.</li>
</ul>
"""

_RHAT_PROSE = """
<p>The split Gelman-Rubin diagnostic judges convergence by comparing the variance
between independent chains with the variance within them. Each chain is first split in
half, so that a drift within a single chain is also detected, and then:</p>
<ul>
<li><i>W</i>, the within-chain variance, is the average variance of the split
chains.</li>
<li><i>B</i>, the between-chain variance, is the variance of the means of the split
chains, scaled by the chain length <i>N</i>.</li>
<li>The marginal posterior variance is a weighted average of the two:</li>
</ul>
<math display="block"><mrow><msup><mi>Var</mi><mo>+</mo></msup>
<mo stretchy="false">(</mo><mi>θ</mi><mo stretchy="false">)</mo><mo>=</mo><mfrac><mrow>
<mi>N</mi><mo>−</mo><mn>1</mn></mrow><mi>N</mi></mfrac><mi>W</mi><mo>+</mo><mfrac>
<mn>1</mn><mi>N</mi></mfrac><mi>B</mi></mrow></math>
<p>The diagnostic is the square root of the ratio of that variance to the within-chain
variance:</p>
<math display="block"><mrow><mover><mi>R</mi><mo>^</mo></mover><mo>=</mo><msqrt><mfrac>
<mrow><msup><mi>Var</mi><mo>+</mo></msup><mo stretchy="false">(</mo><mi>θ</mi>
<mo stretchy="false">)</mo></mrow><mi>W</mi></mfrac></msqrt></mrow></math>
<h3>Interpretation</h3>
<ul>
<li><b>R-hat ≈ 1.0 (ideal):</b> the between-chain variance matches the within-chain
variance. The chains have mixed and are likely sampling the same distribution.</li>
<li><b>R-hat above 1.01, or 1.05 (warning):</b> the chains have not converged. They
may be exploring different modes, or have not run long enough to forget where they
started. Do not use such samples for inference.</li>
</ul>
"""

_AUTOCORRELATION_PROSE = """
<p>Autocorrelation is the linear correlation of a chain with a lagged copy of itself:
at lag <i>k</i>, how well sample <i>θ<sub>t</sub></i> predicts sample
<i>θ<sub>t+k</sub></i>.</p>
<math display="block"><mrow><msub><mi>ρ</mi><mi>k</mi></msub><mo>=</mo><mfrac><mrow>
<mi>Cov</mi><mo stretchy="false">(</mo><msub><mi>θ</mi><mi>t</mi></msub><mo>,</mo><msub>
<mi>θ</mi><mrow><mi>t</mi><mo>+</mo><mi>k</mi></mrow></msub><mo stretchy="false">)</mo>
</mrow><mrow><mi>Var</mi><mo stretchy="false">(</mo><msub><mi>θ</mi><mi>t</mi></msub>
<mo stretchy="false">)</mo></mrow></mfrac></mrow></math>
<p>The first figure shows it for every chain of every parameter, the second its mean
over the chains.</p>
<h3>Interpretation</h3>
<ul>
<li><b>Lag 0</b> is always 1: a sample is perfectly correlated with itself.</li>
<li><b>Rapid decay to 0 (ideal):</b> in a healthy, fast-mixing chain the
autocorrelation drops steeply towards 0 as the lag grows, so successive samples
quickly become independent.</li>
<li><b>Slow decay:</b> an autocorrelation that stays high at large lags (say
<i>ρ</i><sub>20</sub> above 0.5) means the sampler takes small, sluggish steps. The
ESS is then low and much longer chains are needed.</li>
</ul>
"""

_AUTOCOVARIANCE_PROSE = """
<p>Autocovariance is the unscaled quantity behind autocorrelation. Rather than
dividing by the variance to get a coefficient between −1 and 1, it is the raw
covariance of the chain with its lagged self, where <i>μ</i> is the chain's mean:</p>
<math display="block"><mrow><msub><mi>γ</mi><mi>k</mi></msub><mo>=</mo><mi>E</mi>
<mo stretchy="false">[</mo><mo stretchy="false">(</mo><msub><mi>θ</mi><mi>t</mi></msub>
<mo>−</mo><mi>μ</mi><mo stretchy="false">)</mo><mo stretchy="false">(</mo><msub>
<mi>θ</mi><mrow><mi>t</mi><mo>+</mo><mi>k</mi></mrow></msub><mo>−</mo><mi>μ</mi>
<mo stretchy="false">)</mo><mo stretchy="false">]</mo></mrow></math>
<h3>Interpretation</h3>
<ul>
<li><b>Scale-dependent:</b> unlike autocorrelation, autocovariance carries the units
of the parameter.</li>
<li><b>Diagnostic use:</b> autocorrelation is easier to read because it is
standardized, but autocovariance is what both the ESS and the standard errors are
computed from.</li>
</ul>
"""


@dataclasses.dataclass(frozen=True)
class _Run:
    """What the report draws, as read from one ``inference_data.hdf5``.

    Every chain array has shape ``(n_steps, n_chains, n_dims)``. Whatever the file does
    not hold is ``None``, and the sections drawn from it are left out of the page.
    """

    path: Path
    sampler_name: str
    labels: list[str]
    n_chains: int
    chains: np.ndarray | None
    acceptances: dict[str, np.ndarray] | None = None
    loss: np.ndarray | None = None
    train_chains: np.ndarray | None = None
    prod_chains: np.ndarray | None = None


def _labels(variables_index: dict[str, int]) -> list[str]:
    """The name of each sampled dimension.

    Aliased parameters share one dimension; it is named after the first of them in the
    order the file lists them, which is alphabetical.

    Parameters
    ----------
    variables_index : dict[str, int]
        The ``variables_index`` attributes of the file: parameter name to dimension.

    Returns
    -------
    list[str]
        One name per dimension.

    Raises
    ------
    LoggedValueError
        If some dimension below the highest index has no parameter mapped to it.
    """
    labels: list[str | None] = [None] * (max(variables_index.values()) + 1)
    for name, index in variables_index.items():
        if labels[index] is None:
            labels[index] = name
    missing = [i for i, label in enumerate(labels) if label is None]
    if missing:
        raise LoggedValueError(
            "'variables_index' names no parameter for dimensions {}.", missing
        )
    return labels  # type: ignore[return-value]


def _optional(f: h5py.File, dataset_path: str) -> np.ndarray | None:
    """The dataset at ``dataset_path``, or ``None`` if ``f`` does not hold it."""
    try:
        return read_from_hdf5(f, dataset_path)
    except ValueError:
        return None


def _stacked(f: h5py.File, path_format: str, n_chains: int) -> np.ndarray | None:
    """Per-chain datasets stacked to ``(n_steps, n_chains, n_dims)``.

    ``None`` if any chain's dataset is missing or the chains differ in length.
    """
    per_chain: list[np.ndarray] = []
    for i in range(n_chains):
        chain = _optional(f, path_format.format(i=i))
        if chain is None:
            return None
        per_chain.append(chain)
    if not per_chain or len({chain.shape for chain in per_chain}) != 1:
        return None
    return np.stack(per_chain, axis=1)


def _acceptances(f: h5py.File) -> dict[str, np.ndarray] | None:
    """FlowMC's acceptance rates keyed ``<sampler>_<phase>``, e.g. ``global_train``.

    ``None`` unless the file holds all four: both samplers in both phases.
    """
    acceptances: dict[str, np.ndarray] = {}
    for sampler in ("global", "local"):
        for phase in ("train", "prod"):
            rates = _optional(f, f"acceptances/{sampler}/{phase}")
            if rates is None:
                return None
            acceptances[f"{sampler}_{phase}"] = rates
    return acceptances


def _read_run(path: Path) -> _Run:
    """Read everything the report draws from the inference output at ``path``.

    Parameters
    ----------
    path : Path
        An ``inference_data.hdf5`` written by a NumPyro or a flowMC analysis.

    Returns
    -------
    _Run
        The sampler's name, the parameters' names and the chains, plus flowMC's
        acceptance rates, training loss and per-phase chains where the file has them.
    """
    with h5py.File(path, "r") as f:
        sampler_cfg = read_attrs_from_hdf5(f, "sampler_cfg")
        sampler_name = str(sampler_cfg["sampler_name"])
        if sampler_name == "numpyro":
            n_chains = len(f["chains"].keys())
        else:
            n_chains = int(sampler_cfg["n_chains"])

        labels = _labels({
            name: int(index)
            for name, index in read_attrs_from_hdf5(f, "variables_index").items()
        })

        # The flat samples are chain after chain. flowMC drops the rows that hold a
        # -inf before writing them, so their count need not divide evenly: keep the
        # whole chains' worth, as the diagnostics need chains of one length.
        chains = None
        samples = _optional(f, SAMPLES_GROUP_NAME)
        if samples is not None and n_chains > 0 and len(samples) >= n_chains:
            n_per_chain = len(samples) // n_chains
            chains = np.swapaxes(
                samples[: n_per_chain * n_chains].reshape(n_chains, n_per_chain, -1),
                0,
                1,
            )

        if sampler_name != "flowMC":
            return _Run(path, sampler_name, labels, n_chains, chains)

        chain = CHAIN_GROUP_FORMAT.format(chain_id="{i}")
        return _Run(
            path,
            sampler_name,
            labels,
            n_chains,
            chains,
            acceptances=_acceptances(f),
            loss=_optional(f, "loss"),
            train_chains=_stacked(f, f"chains/train/{chain}/positions", n_chains),
            prod_chains=_stacked(f, f"chains/prod/{chain}/positions", n_chains),
        )


def _palette(size: int) -> list[str]:
    """``size`` colours that stay distinguishable under colour-vision deficiency."""
    import glasbey

    return list(glasbey.create_palette(palette_size=size, colorblind_safe=True))


def _sections(run: _Run) -> list[Section]:
    """The page's sections, in order, for what ``run`` holds.

    Parameters
    ----------
    run : _Run
        A run as read by :func:`_read_run`.

    Returns
    -------
    list[Section]
        The diagnostics table, the trace plot, flowMC's sections if it is a flowMC
        run, then the effective sample size, the split R-hat, the autocorrelation and
        the autocovariance. A section whose data the file lacks is left out.
    """
    from numpyro.diagnostics import (
        autocorrelation,
        autocovariance,
        effective_sample_size,
        split_gelman_rubin,
    )

    from . import _figures

    labels = run.labels
    chain_colours = _palette(max(run.n_chains, 2))
    dim_colours = _palette(max(len(labels), 2))
    sections: list[Section] = []
    chains = run.chains

    if chains is not None:
        sections.append(
            Section(
                "Trace plot",
                prose=_TRACE_PROSE,
                figures=[("trace", _figures.chain_grid(chains, labels, chain_colours))],
            )
        )

    if run.acceptances is not None:
        sections.append(
            Section(
                "Acceptance rates",
                figures=[
                    (
                        "acceptance-rates",
                        _figures.acceptance_rates(
                            run.acceptances["global_train"],
                            run.acceptances["local_train"],
                            run.acceptances["global_prod"],
                            run.acceptances["local_prod"],
                            chain_colours,
                        ),
                    )
                ],
            )
        )
    if run.loss is not None:
        sections.append(
            Section(
                "Normalizing flow training loss",
                figures=[("loss", _figures.loss_curve(run.loss))],
            )
        )
    for title, name, phase_chains in (
        ("Training chains", "training-chains", run.train_chains),
        ("Production chains", "production-chains", run.prod_chains),
    ):
        if phase_chains is not None:
            figure = _figures.chain_grid(phase_chains, labels, chain_colours)
            sections.append(Section(title, figures=[(name, figure)]))

    if chains is None or chains.shape[0] < _MIN_SAMPLES_FOR_DIAGNOSTICS:
        return sections

    # numpyro's diagnostics take (n_chains, n_steps, n_dims).
    by_chain = np.swapaxes(chains, 0, 1)
    ess = np.asarray(effective_sample_size(by_chain))
    rhat = np.asarray(split_gelman_rubin(by_chain))
    autocorr = np.swapaxes(np.asarray(autocorrelation(by_chain, axis=1)), 0, 1)
    autocov = np.swapaxes(np.asarray(autocovariance(by_chain, axis=1)), 0, 1)

    sections.insert(
        0,
        Section(
            "Diagnostics",
            tables=[
                Table(
                    ("Parameter", "Effective sample size", "Split R-hat"),
                    [
                        (label, f"{ess[i]:.0f}", f"{rhat[i]:.3f}")
                        for i, label in enumerate(labels)
                    ],
                )
            ],
        ),
    )
    sections.append(
        Section(
            "Effective sample size",
            prose=_ESS_PROSE,
            figures=[
                (
                    "effective-sample-size",
                    _figures.diagnostic_bars(
                        labels,
                        ess,
                        dim_colours,
                        ytitle="Effective Sample Size",
                        log_y=True,
                    ),
                )
            ],
        )
    )
    sections.append(
        Section(
            "Split Gelman-Rubin diagnostic",
            prose=_RHAT_PROSE,
            figures=[
                (
                    "gelman-rubin",
                    _figures.diagnostic_bars(
                        labels,
                        rhat,
                        dim_colours,
                        ytitle="Gelman-Rubin Diagnostic",
                        reference=1.0,
                        reference_label="R-hat = 1.0 (Ideal)",
                    ),
                )
            ],
        )
    )
    sections.append(
        Section(
            "Autocorrelation",
            prose=_AUTOCORRELATION_PROSE,
            figures=[
                (
                    "autocorrelation",
                    _figures.chain_grid(autocorr, labels, chain_colours, xlabel="Lag"),
                ),
                (
                    "mean-autocorrelation",
                    _figures.mean_over_chains(
                        autocorr,
                        labels,
                        dim_colours,
                        ytitle="Mean Autocorrelation",
                        xlabel="Lag",
                        zero_line="Zero Autocorrelation",
                    ),
                ),
            ],
        )
    )
    sections.append(
        Section(
            "Autocovariance",
            prose=_AUTOCOVARIANCE_PROSE,
            figures=[
                (
                    "autocovariance",
                    _figures.chain_grid(autocov, labels, chain_colours, xlabel="Lag"),
                ),
                (
                    "mean-autocovariance",
                    _figures.mean_over_chains(
                        autocov,
                        labels,
                        dim_colours,
                        ytitle="Mean Autocovariance",
                        xlabel="Lag",
                    ),
                ),
            ],
        )
    )
    return sections


def _about(run: _Run) -> list[tuple[str, str]]:
    """What the page is a report of: the file, the sampler and the size of the run."""
    about = [
        ("Inference data", str(run.path)),
        ("Sampler", run.sampler_name),
        ("Chains", str(run.n_chains)),
    ]
    if run.chains is not None:
        about.append(("Samples per chain", str(run.chains.shape[0])))
    about.append(("Sampled parameters", str(len(run.labels))))
    return about


def generate_report(argv: Sequence[str] | None = None) -> None:
    """Console script entry point for ``gwk_report``.

    Parses ``-i``/``--input-data`` and ``-o``/``--output-html``, reads the inference
    output and writes the report as one self-contained HTML page.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        The command line to parse; ``sys.argv[1:]`` when None.

    Raises
    ------
    LoggedFileNotFoundError
        If the input file does not exist.
    LoggedValueError
        If the input file holds nothing the report can draw.
    """
    parser = argparse.ArgumentParser(
        description="Generate an HTML report of an inference run from its output file."
    )
    parser.add_argument(
        "-i",
        "--input-data",
        default=INFERENCE_OUTPUT_FILENAME,
        help=f"Path to the inference output (default: {INFERENCE_OUTPUT_FILENAME}).",
    )
    parser.add_argument(
        "-o",
        "--output-html",
        default="report.html",
        help="Path for the generated HTML file (default: report.html).",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input_data).resolve()
    if not input_path.is_file():
        raise LoggedFileNotFoundError(
            "Inference data file '{}' does not exist.", input_path
        )

    run = _read_run(input_path)
    sections = _sections(run)
    if not sections:
        raise LoggedValueError(
            "'{}' holds no samples and no chains, so there is nothing to report.",
            input_path,
        )

    output_path = Path(args.output_html).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(
        output_path,
        title="GWKokab inference report",
        about=_about(run),
        sections=sections,
    )
    logger.info(
        "Wrote '{}': {} figures under {} headings.",
        output_path,
        sum(len(section.figures) for section in sections),
        len(sections),
    )
