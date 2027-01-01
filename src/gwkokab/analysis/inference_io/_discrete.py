# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Data loader for the discrete representation.

Each event file holds a set of parameter estimation samples. Reading them is the job of
:mod:`kokab_core.data`: :class:`DiscretePELoader` is a :class:`kokab_core.data.GWTCLoader`, and
``data_loader_cfg.json`` holds the fields of its configuration,
:class:`DiscretePEConfig` -- which files, which HDF5 dataset within each, how many
samples to keep, and which PE prior those samples were drawn under, with per-event
overrides for the events whose analysis differed. The one field the file leaves out is
``parameters``, which the running analysis supplies.

The ``gwk_discrete_data_loader_cfg_template`` console script dumps a starter
configuration.
"""

from typing import Annotated

import kokab_core.data
from kokab_core.data.gwtc import GWTC_DATASETS
from kokab_core.utils import write_json
from pydantic import AliasChoices, Field


#: Where ``synthetic_discrete_pe`` writes an event's samples.
SYNTHETIC_DATASET = "GWKokabSyntheticDiscretePE/posterior_samples"

#: The datasets an event file is read at when the configuration names none, in order
#: of preference: the synthetic layout first, then those of the GWTC releases.
DEFAULT_DATASETS: tuple[str, ...] = (SYNTHETIC_DATASET, *GWTC_DATASETS)


def _data_loader_cfg_template() -> None:
    """Console script entry point: dump a starter data loader configuration.

    Writes a JSON file with the fields most configurations set, so it can be filled in
    rather than written from scratch. :class:`kokab_core.data.GWTCConfig` documents the
    rest.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Creates a template configuration for discrete data loader.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output",
        "-o",
        default="discrete_data_loader_cfg_template.json",
        help="Output JSON filename",
    )
    args = parser.parse_args()

    cfg = {
        "pattern": "",
        "datasets": list(DEFAULT_DATASETS),
        "columns": {},
        "max_samples": None,
        "prior": None,
        "events": {},
    }
    write_json(args.output, cfg)


class DiscretePEConfig(kokab_core.data.GWTCConfig):
    """The configuration of :class:`DiscretePELoader`: a
    :class:`kokab_core.data.GWTCConfig` with two conveniences for the files GWKokab
    writes and reads.
    """

    pattern: str | None = Field(
        default=None, validation_alias=AliasChoices("pattern", "regex")
    )
    """A glob standing in for ``files``.

    ``regex`` is accepted as another name for it, the key
    :class:`~gwkokab.analysis.inference_io.AnalyticalGWalkPEConfig` uses, so one
    file can configure both data loaders.
    """

    #: The tables a file may hold, in order of preference. Defaults to
    #: :data:`DEFAULT_DATASETS`, so the output of ``synthetic_discrete_pe`` is read
    #: without naming its dataset.
    datasets: Annotated[tuple[str, ...], Field(min_length=1)] = DEFAULT_DATASETS


@kokab_core.data.register_loader("gwkokab-discrete-pe")
class DiscretePELoader(kokab_core.data.GWTCLoader):
    """Loader for discrete PE (parameter estimation) samples.

    A :class:`kokab_core.data.GWTCLoader` configured by :class:`DiscretePEConfig`. Everything else
    is inherited: :meth:`~kokab_core.data.CatalogLoader.load` returns a :class:`kokab_core.data.Catalog` of
    events, each with its samples over the configured ``parameters`` and, where a
    ``prior`` is configured, the log prior density they were drawn under.

    An analysis builds it with
    ``DiscretePELoader.from_json(path, parameters=data_names(parameters))``, the file
    holding every field but the parameters.
    """

    config_class = DiscretePEConfig
