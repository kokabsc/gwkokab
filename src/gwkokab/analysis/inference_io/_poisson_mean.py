# Copyright 2023 The GWKokab Authors
# SPDX-License-Identifier: Apache-2.0

"""Selection-function configuration: ``pmean_cfg.json``.

Every loader here is a :class:`kokab_core.data.Loader` whose ``load`` builds a Poisson
mean estimator, and every configuration a :class:`kokab_core.data.LoaderConfig`. The
file's ``estimator_type`` picks one of four loaders, each of which validates the knobs
its estimator accepts and then calls into :mod:`gwkokab.inference.poisson_mean`. The
``custom`` loader is the escape hatch: it imports a Python file by path and calls its
``custom_poisson_mean_estimator(key, parameters, filename, **kwargs)``, so an estimator
can be supplied without modifying the package.

The file leaves out two things the running analysis supplies: the ``parameters``, a
field of the configuration, and the random ``key``, which is no part of a configuration
and is held by the loader.
"""

import os
from collections.abc import Callable, Mapping
from typing import (
    Any,
    ClassVar,
    Literal,
    Self,
    TypeVar,
)

import kokab_core.data
from jaxtyping import Array, PRNGKeyArray
from kokab_core.utils import read_json
from pydantic import Field, field_validator, PositiveFloat, PositiveInt

from gwkokab.inference.poisson_mean import (
    InjectionPoissonMean,
    NeuralPdetPoissonMean,
    NeuralVTPoissonMean,
)


#: What a Poisson mean loader loads: the log sensitivity function (or :data:`None`),
#: the estimator, and the extra arguments to splat into it.
Estimators = tuple[
    Callable[[Array], Array] | None,
    Callable[..., Array],
    dict[str, Any],
]


class PoissonMeanConfig(kokab_core.data.LoaderConfig):
    """What every Poisson mean configuration holds.

    A :class:`kokab_core.data.LoaderConfig`, so it is frozen and rejects unrecognised fields: a
    typo in the configuration file is an error rather than a silent no-op.
    """

    estimator_type: str
    """Which estimator the file configures; each subclass admits one value."""

    filename: str
    """Path to the file the estimator reads -- a trained network, or an injection
    set.
    """


class NeuralPoissonMeanConfig(PoissonMeanConfig):
    """The knobs the two neural estimators share."""

    estimator_type: Literal["neural_vt", "neural_pdet"]

    batch_size: PositiveInt | None = None
    """Chunk size for evaluating the network.

    Defaults to :data:`None`.
    """

    num_samples: PositiveInt = 1_000
    """Monte Carlo samples drawn per mixture component.

    Defaults to ``1000``.
    """

    time_scale: PositiveFloat = 1.0
    """Observing time.

    Defaults to ``1.0``.
    """


class NeuralVTPoissonMeanConfig(NeuralPoissonMeanConfig):
    """Configuration for ``estimator_type: "neural_vt"``."""

    estimator_type: Literal["neural_vt"]
    """The value selecting this configuration."""


class NeuralPdetPoissonMeanConfig(NeuralPoissonMeanConfig):
    """Configuration for ``estimator_type: "neural_pdet"``."""

    estimator_type: Literal["neural_pdet"]
    """The value selecting this configuration."""


class InjectionPoissonMeanConfig(PoissonMeanConfig):
    """Configuration for ``estimator_type: "injection"``."""

    estimator_type: Literal["injection"]
    """The value selecting this configuration."""

    batch_size: PositiveInt | None = None
    """Chunk size for evaluating the population density over the injections.

    Defaults to :data:`None`.
    """

    injections: dict[str, Any] = Field(default_factory=dict)
    """How the injection file is read: fields of
    :class:`kokab_core.data.LVKInjectionConfig` other than ``file``, ``parameters`` and
    ``nonfinite``, such as ``detection``, ``draw_prior`` and ``cuts``.

    Defaults to an empty dictionary, which finds injections by an inverse false alarm
    rate above one year or, where a run reports no rate, an SNR above ten.
    """

    @field_validator("injections")
    @classmethod
    def _stated_once(cls, injections: dict[str, Any]) -> dict[str, Any]:
        """Refuse the :mod:`kokab_core.data` fields this configuration states itself."""
        stated_elsewhere = sorted({"file", "parameters", "nonfinite"} & set(injections))
        if stated_elsewhere:
            raise ValueError(
                f"{stated_elsewhere} cannot be set under 'injections': the file is "
                "'filename', the parameters are those of the analysis, and "
                "'nonfinite' is set beside 'injections'"
            )
        return injections


class CustomPoissonMeanConfig(PoissonMeanConfig):
    """Configuration for ``estimator_type: "custom"``."""

    estimator_type: Literal["custom"]
    """The value selecting this configuration."""

    python_module_path: str
    """Path to a Python file defining ``custom_poisson_mean_estimator(key, parameters,
    filename, **kwargs)``.
    """

    kwargs: dict[str, Any]
    """Extra keyword arguments forwarded to that function."""


ConfigT = TypeVar("ConfigT", bound=PoissonMeanConfig)


class PoissonMeanEstimationLoader(kokab_core.data.Loader[ConfigT, Estimators]):
    """The loader of a ``pmean_cfg.json``, and the base of the four that read one.

    A :class:`kokab_core.data.Loader` whose :meth:`load` builds a Poisson mean estimator.
    :meth:`read_from_json` is the way in: the file's ``estimator_type`` selects the
    subclass that validates the rest of it.

    Parameters
    ----------
    config : PoissonMeanConfig | Mapping[str, Any] | None
        The configuration, as an instance of ``config_class`` or a mapping of its
        fields. Omit it to give the fields as keywords.
    key : PRNGKeyArray
        JAX random key for the estimator. It comes from the running analysis and is
        not part of the configuration.
    **fields : Any
        The configuration's fields, where ``config`` is omitted.
    """

    #: The ``estimator_type`` a subclass reads; :data:`None` on this base.
    estimator_type: ClassVar[str | None] = None

    _estimator_loaders: ClassVar[dict[str, type["PoissonMeanEstimationLoader"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.estimator_type is not None:
            PoissonMeanEstimationLoader._estimator_loaders[cls.estimator_type] = cls

    def __init__(
        self,
        config: ConfigT | Mapping[str, Any] | None = None,
        /,
        *,
        key: PRNGKeyArray,
        **fields: Any,
    ) -> None:
        super().__init__(config, **fields)
        self.key = key

    @classmethod
    def from_json(  # type: ignore[override]
        cls, path: str | os.PathLike[str], *, key: PRNGKeyArray, **overrides: Any
    ) -> Self:
        """The loader a JSON file configures; see
        :meth:`kokab_core.data.Loader.from_json`.

        ``key`` is passed to the loader; ``overrides`` are fields supplied beside the
        file, the ``parameters`` of the analysis among them.
        """
        return cls(cls.config_class.from_json(path, **overrides), key=key)  # type: ignore[arg-type]

    @classmethod
    def read_from_json(
        cls, config_path: str, key: PRNGKeyArray, parameters: tuple[str, ...]
    ) -> "PoissonMeanEstimationLoader":
        """Parse a ``pmean_cfg.json`` with the loader its ``estimator_type`` names.

        The random key and the parameter names are not part of the configuration file --
        they come from the running analysis -- so they are supplied here.

        Parameters
        ----------
        config_path : str
            Path to the JSON configuration file.
        key : PRNGKeyArray
            JAX random key for the estimator.
        parameters : tuple[str, ...]
            Names of the event coordinates, in the order the population model produces them.

        Returns
        -------
        PoissonMeanEstimationLoader
            The loader the file selects, holding the validated configuration.

        Raises
        ------
        ValueError
            If the file cannot be read as a JSON object, has a missing or unrecognised
            ``estimator_type``, or states ``parameters`` itself.
        ValidationError
            If the file has a missing required field, or an extra one.
        """
        try:
            estimator_type = read_json(config_path).get("estimator_type")
            loader_class = cls._estimator_loaders.get(estimator_type)
            if loader_class is None:
                raise ValueError(
                    f"'{config_path}' has 'estimator_type' {estimator_type!r}; it is "
                    f"one of {sorted(cls._estimator_loaders)}."
                )
            return loader_class.from_json(
                config_path, key=key, parameters=tuple(str(p) for p in parameters)
            )
        except kokab_core.data.LoaderError as error:
            raise ValueError(str(error)) from error

    def get_estimators(self) -> Estimators:
        """Build the Poisson mean estimator the configuration describes.

        Another name for :meth:`load`.

        Returns
        -------
        Estimators
            The log sensitivity function (or :data:`None`), the estimator, and the extra
            arguments to splat into it. See :mod:`gwkokab.inference.poisson_mean`.
        """
        return self.load()


class NeuralVolumeTimeSensitivityPoissonMeanLoader(
    PoissonMeanEstimationLoader[NeuralVTPoissonMeanConfig]
):
    """Loader for ``estimator_type: "neural_vt"`` -- a neural sensitive volume-time
    regressor.

    Validates the knobs of :class:`~gwkokab.inference.poisson_mean.NeuralVTPoissonMean` and builds
    it.
    """

    config_class = NeuralVTPoissonMeanConfig
    estimator_type = "neural_vt"

    def load(self) -> Estimators:
        """Build the estimator, a
        :class:`~gwkokab.inference.poisson_mean.NeuralVTPoissonMean`.

        Returns
        -------
        Estimators
            The triple described in :mod:`gwkokab.inference.poisson_mean`.
        """
        config = self.config
        return NeuralVTPoissonMean(
            key=self.key,
            parameters=config.parameters,
            filename=config.filename,
            batch_size=config.batch_size,
            num_samples=config.num_samples,
            time_scale=config.time_scale,
        ).get_estimators()


class NeuralVolumeProbabilityOfDetectionPoissonMeanLoader(
    PoissonMeanEstimationLoader[NeuralPdetPoissonMeanConfig]
):
    """Loader for ``estimator_type: "neural_pdet"`` -- a neural detection-probability
    regressor.

    Validates the knobs of :class:`~gwkokab.inference.poisson_mean.NeuralPdetPoissonMean` and
    builds it.
    """

    config_class = NeuralPdetPoissonMeanConfig
    estimator_type = "neural_pdet"

    def load(self) -> Estimators:
        """Build the estimator, a
        :class:`~gwkokab.inference.poisson_mean.NeuralPdetPoissonMean`.

        Returns
        -------
        Estimators
            The triple described in :mod:`gwkokab.inference.poisson_mean`.
        """
        config = self.config
        return NeuralPdetPoissonMean(
            key=self.key,
            parameters=config.parameters,
            filename=config.filename,
            batch_size=config.batch_size,
            num_samples=config.num_samples,
            time_scale=config.time_scale,
        ).get_estimators()


class GWTCInjectionLoader(PoissonMeanEstimationLoader[InjectionPoissonMeanConfig]):
    """Loader for ``estimator_type: "injection"`` -- reweighted sensitivity injections.

    Validates the knobs of :class:`~gwkokab.inference.poisson_mean.InjectionPoissonMean` and
    builds it; the injection file itself is read by :class:`kokab_core.data.LVKInjectionLoader`.
    """

    config_class = InjectionPoissonMeanConfig
    estimator_type = "injection"

    def load(self) -> Estimators:
        """Build the estimator, a
        :class:`~gwkokab.inference.poisson_mean.InjectionPoissonMean`.

        Returns
        -------
        Estimators
            The triple described in :mod:`gwkokab.inference.poisson_mean`.

        Raises
        ------
        ValidationError
            If ``injections`` is not a valid :class:`kokab_core.data.LVKInjectionConfig`.
        """
        config = self.config
        return InjectionPoissonMean(
            key=self.key,
            parameters=config.parameters,
            filename=config.filename,
            batch_size=config.batch_size,
            nonfinite=config.nonfinite,
            **config.injections,
        ).get_estimators()


class CustomPoissonMeanEstimationLoader(
    PoissonMeanEstimationLoader[CustomPoissonMeanConfig]
):
    """Loader for ``estimator_type: "custom"`` -- an estimator supplied by path.

    The escape hatch for a selection function the package does not implement.
    """

    config_class = CustomPoissonMeanConfig
    estimator_type = "custom"

    def load(self) -> Estimators:
        """Import the module by path and call its estimator factory.

        Returns
        -------
        Estimators
            The triple described in :mod:`gwkokab.inference.poisson_mean`, as the custom function
            returns it.

        Raises
        ------
        ImportError
            If the file at ``python_module_path`` cannot be loaded as a module.
        ValueError
            If the module has no ``custom_poisson_mean_estimator`` attribute.
        """
        import importlib.util

        config = self.config
        spec = importlib.util.spec_from_file_location(
            "custom_module", config.python_module_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Could not load spec for module at {config.python_module_path}"
            )

        custom_module = importlib.util.module_from_spec(spec)  # type: ignore
        spec.loader.exec_module(custom_module)  # type: ignore

        if not hasattr(custom_module, "custom_poisson_mean_estimator"):
            raise ValueError(
                "The custom module must have a 'custom_poisson_mean_estimator' function."
            )
        return custom_module.custom_poisson_mean_estimator(
            self.key,
            config.parameters,
            config.filename,
            **dict(config.kwargs),
        )
