# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Data loader configuration for the analytical GWalk representation.

Each event file holds a Gaussian summary -- a mean vector, a covariance matrix, per-
coordinate limits and scales -- rather than a cloud of posterior samples.
:class:`AnalyticalGWalkPELoader` is a :class:`gwio.Loader`; its configuration,
:class:`AnalyticalGWalkPEConfig`, resolves which files to read, which waveform group to
read them from, and which optional :class:`~gwkokab.analysis.data.sample_transformer.SampleTransformer`
to apply as the samples are drawn from those summaries.

The ``gwk_analytical_gwalk_data_loader_cfg_template`` console script dumps a starter
configuration.
"""

import glob
import warnings
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple, Optional, Self

import gwio
import h5py
import numpy as np
from loguru import logger
from pydantic import Field, model_validator

from gwkokab.analysis.data.sample_transformer import (
    IdentitySampleTransformer,
    SampleTransformer,
)
from gwkokab.utils.io.json_io import write_json
from gwkokab.utils.logging.exceptions import (
    LoggedImportError,
    LoggedKeyError,
    LoggedUserWarning,
    LoggedValueError,
)


def _data_loader_cfg_template() -> None:
    """Console script entry point: dump a starter data loader configuration.

    Writes a JSON file with every recognised field present and empty, so it can be
    filled in rather than written from scratch.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Creates a template configuration for Analytical GWalk data loader.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output",
        "-o",
        default="analytical_gwalk_data_loader_cfg_template.json",
        help="Output JSON filename",
    )
    args = parser.parse_args()

    cfg = {
        "regex": "",
        "transform_module_path": None,
        "default_waveform": "GWKokabSyntheticAnalyticalGWalkPE",
        "alternate_waveforms": {},
    }
    write_json(args.output, cfg)


def _load_transform(path: Optional[str]) -> SampleTransformer:
    """Load the sample transformer named by a Python file path.

    Parameters
    ----------
    path : Optional[str]
        Path to a Python file defining a ``Transform`` class that subclasses
        :class:`~gwkokab.analysis.data.sample_transformer.SampleTransformer`. :data:`None` selects the
        identity transform.

    Returns
    -------
    SampleTransformer
        An instance of the module's ``Transform``, or
        :class:`~gwkokab.analysis.data.sample_transformer.IdentitySampleTransformer`.

    Raises
    ------
    LoggedImportError
        If the file cannot be loaded as a module.

    Warns
    -----
    LoggedUserWarning
        If the module has no ``Transform`` attribute, in which case the identity
        transform is used.
    """
    if path is None:
        return IdentitySampleTransformer()

    import importlib.util

    spec = importlib.util.spec_from_file_location("custom_module", path)
    if spec is None or spec.loader is None:
        raise LoggedImportError(f"Could not load spec for module at {path}")

    custom_module = importlib.util.module_from_spec(spec)  # type: ignore
    spec.loader.exec_module(custom_module)  # type: ignore

    if custom_module is None:
        warnings.warn(
            "No module provided. Using identity transform.",
            LoggedUserWarning,
        )
        return IdentitySampleTransformer()

    if not hasattr(custom_module, "Transform"):
        warnings.warn(
            "The custom module must have a 'Transform' method. Using identity transform.",
            LoggedUserWarning,
        )
        return IdentitySampleTransformer()

    transform_cls: type[SampleTransformer] = getattr(custom_module, "Transform")
    return transform_cls()


class AnalyticalGWalkPEFileData(NamedTuple):
    """The contents of one analytical GWalk event file."""

    coords: list[str]
    """Names of the coordinates the summary is expressed in, in column order."""

    cov: np.ndarray
    """Covariance matrix of the Gaussian summary."""

    limits: np.ndarray
    """Per-coordinate lower and upper bounds, outside which draws are rejected."""

    mu: np.ndarray
    """Mean vector of the Gaussian summary."""

    scale: np.ndarray
    """Per-coordinate scale factors, applied before sampling to keep the covariance
    numerically well conditioned.
    """


class AnalyticalGWalkPEConfig(gwio.LoaderConfig):
    """The configuration of :class:`AnalyticalGWalkPELoader`.

    A :class:`gwio.LoaderConfig`, so it carries ``parameters`` and ``nonfinite``, is
    frozen, forbids unknown fields, and is read from and written to JSON the way every
    :mod:`gwio` configuration is.
    """

    regex: str
    """A glob matching the event files, one per event."""

    parameter_aliases: dict[str, str] = Field(default_factory=dict)
    """Mapping of internal parameter names to the coordinate names used in the files."""

    default_waveform: str = "GWKokabSyntheticAnalyticalGWalkPE"
    """Name of the HDF5 group holding an event's summary."""

    alternate_waveforms: dict[str, str] = Field(default_factory=dict)
    """Mapping of event names to the group that event's summary is read from instead."""

    transform_module_path: Optional[str] = None
    """Path to a Python file defining a ``Transform`` class, a
    :class:`~gwkokab.analysis.data.sample_transformer.SampleTransformer` applied as
    samples are drawn from the summaries.

    :data:`None` selects the identity transform.
    """

    @model_validator(mode="after")
    def _names_its_events(self) -> Self:
        if not self.event_files():
            raise ValueError(f"no file matches the pattern '{self.regex}'")
        return self

    def event_files(self) -> tuple[Path, ...]:
        """The event files the glob matches, sorted."""
        return tuple(map(Path, sorted(glob.glob(self.regex))))


@gwio.register_loader("gwkokab-analytical-gwalk-pe")
class AnalyticalGWalkPELoader(
    gwio.Loader[AnalyticalGWalkPEConfig, dict[str, list[Any]]]
):
    """Loader for Analytical GWalk PE (Parameter Estimation) summaries.

    A :class:`gwio.Loader` configured by :class:`AnalyticalGWalkPEConfig`: where a
    :class:`gwio.CatalogLoader` reads an event's posterior samples, this reads its
    Gaussian summary -- mean, covariance, limits and scales.

    An analysis builds it with
    ``AnalyticalGWalkPELoader.from_json(path, parameters=parameters)``, the file holding
    every field but the parameters.
    """

    config_class = AnalyticalGWalkPEConfig

    @cached_property
    def sample_transformer(self) -> SampleTransformer:
        """The transform the configuration's ``transform_module_path`` names, applied as
        samples are drawn from the summaries.
        """
        return _load_transform(self.config.transform_module_path)

    @classmethod
    def load_file(
        cls, filename: Path | str, waveform_name: str
    ) -> AnalyticalGWalkPEFileData:
        """Loads a single event's Gaussian summary.

        Parameters
        ----------
        filename : Path | str
            Path to the event file.
        waveform_name : str
            Name of the HDF5 group holding the summary.

        Returns
        -------
        AnalyticalGWalkPEFileData
            NamedTuple containing the summary and metadata from the file.
        """
        logger.info(f"Loading file '{filename}' with waveform '{waveform_name}'.")
        with h5py.File(filename, "r") as f:
            if waveform_name not in f:
                raise LoggedKeyError(
                    f"Waveform '{waveform_name}' not found in file '{filename}'. "
                    "Available waveforms: " + ", ".join(f.keys())
                )
            group = f[waveform_name]
            cov = group["cov"][()]
            mu = group["mu"][()]
            limits = group["limits"][()]
            coords = group.attrs["coords"].tolist()
            try:
                scale = group["scale"][()]
            except KeyError:
                warnings.warn(
                    f"'scale' dataset not found in '{filename}'. Defaulting to ones.",
                    LoggedUserWarning,
                )
                scale = np.ones_like(mu)

        return AnalyticalGWalkPEFileData(
            coords=coords,
            cov=cov,
            limits=limits,
            mu=mu,
            scale=scale,
        )

    def load(self) -> dict[str, list[Any]]:
        """Loads Analytical GWalk PE data from disk.

        Reads the mean, covariance, limits and scales of each event the configuration
        names, and checks that the configured ``parameters`` are among its coordinates.
        An event whose mean, covariance or scales hold a non-finite value is refused
        under ``nonfinite="raise"`` and left out, with a warning, under ``"drop"``.

        Returns
        -------
        dict[str, list[Any]]
            One list per key, with an entry per event kept: ``mean``, ``cov``,
            ``lower_bound``, ``upper_bound``, ``scale``, and under ``event_paths`` the
            file each came from.

        Raises
        ------
        LoggedValueError
            If a file has no coordinates, a non-positive scale, or, under
            ``nonfinite="raise"``, a non-finite value; or if no event is left.
        """
        config = self.config
        event_paths = config.event_files()
        logger.info(f"Starting load of {len(event_paths)} events.")
        logger.info(f"Target physical parameters: {config.parameters}")

        posterior_columns = [
            config.parameter_aliases.get(p, p) for p in config.parameters
        ]

        kept_paths: list[Path] = []
        data_list: list[AnalyticalGWalkPEFileData] = []

        for event_path in event_paths:
            event_name = event_path.stem

            waveform_name = config.alternate_waveforms.get(
                event_name, config.default_waveform
            )
            df = self.load_file(event_path, waveform_name=waveform_name)

            if df.coords is None:
                raise LoggedValueError(
                    f"File '{event_path}' is missing 'coords' attribute. Cannot proceed."
                )
            if not all(np.all(np.isfinite(x)) for x in (df.mu, df.cov, df.scale)):
                if config.nonfinite == "raise":
                    raise LoggedValueError(
                        f"File '{event_path}' holds non-finite values in its mean, "
                        "covariance or scales; set nonfinite='drop' to leave the "
                        "event out."
                    )
                warnings.warn(
                    f"Dropped event '{event_name}': non-finite values in its mean, "
                    "covariance or scales.",
                    LoggedUserWarning,
                )
                continue
            if np.any(df.scale <= 0):
                raise LoggedValueError(
                    f"File '{event_path}' contains non-positive scale values, which are invalid."
                )

            self._validate_columns(df.coords, event_path, posterior_columns)

            kept_paths.append(event_path)
            data_list.append(df)

        if not data_list:
            raise LoggedValueError("Every event holds a non-finite value.")

        logger.success(f"Finished loading {len(data_list)} events.")

        mean_stack = [data.mu.flatten() for data in data_list]
        cov_stack = [data.cov for data in data_list]
        lower_bound = [data.limits[..., 0].flatten() for data in data_list]
        upper_bound = [data.limits[..., 1].flatten() for data in data_list]
        scale_stack = [data.scale.flatten() for data in data_list]

        return {
            "cov": cov_stack,
            "event_paths": kept_paths,
            "lower_bound": lower_bound,
            "mean": mean_stack,
            "scale": scale_stack,
            "upper_bound": upper_bound,
        }

    def _validate_columns(
        self, coords: list[str], event: Path | str, columns: list[str]
    ):
        """Warns when a requested parameter is not among a file's coordinates."""
        missing = set(columns) - set(coords)
        if missing != set():
            warnings.warn(
                f"File '{event}' is missing required columns: {missing}. "
                "Use transform to map existing columns to the required ones or check the file format.",
                LoggedUserWarning,
            )
