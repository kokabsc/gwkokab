# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Requires `uv` and GNU `make`. `make install` always uninstalls first, then installs editable with `GWKOKAB_DEV_BUILD=1`.

```bash
make install PIP_FLAGS=--upgrade EXTRA=cpu GROUP=dev,test,docs  # EXTRA: cpu|cuda12|cuda13|tpu; GROUP: dev|test|docs
prek run --all-files                        # lint/format (prek, NOT pre-commit; config in prek.toml)
pytest tests                                # full suite
pytest tests/gwkokab/models/test_distributions.py -k test_dist_shape   # one file / one test
make docs                                   # reinstalls, then sphinx html into docs/build
pytest docs --doctest-glob='*.md' --doctest-glob='*.rst'  # doctests in docs (CI runs this)
GWKOKAB_DEV_BUILD=0 uv build                # release build (omits git-hash version suffix)
```

Note: `CONTRIBUTING.md` shows `pytest -n auto`, but `pytest-xdist` is not a declared dependency — drop `-n auto` unless you install it.

CI (`.github/workflows/ci.yml`) runs prek → tests (py3.11 & 3.14) → docs, with `JAX_ENABLE_X64=1`, `JAX_PLATFORMS=cpu`, `XLA_FLAGS=--xla_force_host_platform_device_count=4`. CI installs with `uv sync --extra cpu --group dev --group test` and runs `uv run pytest tests`, not `make install`. `pyproject.toml` sets `filterwarnings = ["error", ...]`, so a new warning anywhere in the import chain fails tests; the test job has a 10-minute timeout, so keep new tests CPU-cheap.

## Architecture

Everything is in `src/gwkokab/`. Apart from `__init__.py`, `version.py`, `log.py` and `py.typed`, no file sits directly in the root or in an area: the path is `gwkokab/<area>/<module>/<file>.py` (one deeper for `analysis/families/<family>/`). Imports point one way, `utils` ← `physics` ← `models` ← `inference` ← `analysis` (`log.py` imports none of them, and any of them may import it):

- `utils/` — `io` (HDF5, JSON, paths), `numerics`, `neural` (the regressors behind the neural estimators).
- `physics/` — `constants`, `coordinates` (pure formulas), `cosmology`, `errors` (measurement error), `parameters`.
- `models/` — NumPyro/JAX population models, constraints and transforms.
- `inference/` — `likelihoods`, `samplers` (the flowMC/NumPyro adapters), `poisson_mean` (selection-function estimators).
- `analysis/` — the CLI drivers that assemble a full hierarchical inference run from JSON config, plus `inference_io` (Pydantic config parsing).
- `scripts/` — standalone post-hoc utility CLIs (plotting, HDF5 surgery, flowMC/NumPyro tuning helpers).

Every user-facing entry point is a console script declared in `pyproject.toml`'s `[project.scripts]`; there is no `__main__`.

### The analysis matrix

An analysis is the product of three independent axes, composed by multiple inheritance:

1. **Model family** (`analysis/families/<family>/`): `n_pls_m_gs`, `ecc_matters`, `multisource`, `subpopulation`. Each has a `common.py` defining `<Family>Core` with two key properties — `parameters` (the event coordinates read from data) and `model_parameters` (the flat list of population hyper-parameter names).
2. **Data representation** (`analysis/data/`): `discrete_base.py` (per-event posterior samples, bucketed) or `analytical_gwalk_base.py` (per-event Gaussian summaries — mean/covariance — resampled). Selected by which module you run: `discrete_<family>` vs `analytical_gwalk_<family>`.
3. **Sampler backend** (`analysis/samplers/`): `flowMC_base.py` or `numpyro_base.py`. Chosen *at runtime* from `sampler_cfg.json`'s `sampler_name`, not by the entry point.

So `analysis/families/n_pls_m_gs/discrete.py` defines `NPowerlawMGaussianDiscreteAnalysis(NPowerlawMGaussianCore, DiscreteBase)` and then two trivial subclasses that mix in `FlowMCBase` or `NumpyroBase`. The sampler mixin supplies `driver()`; the data-representation base supplies `run()` and `read_data()`, and builds the data loader. `main()` picks the class after reading the sampler config.

Likelihoods are picked by `inference/samplers/factory.py::get_likelihood_fn(sampler_name, analysis_type)`, which maps the 2×2 to four `equinox.Module` classes, one per module in `inference/samplers/` (`FlowMCDiscretePoissonLikelihood`, …). Each is a thin subclass pairing a sampler adapter from `inference/samplers/base.py` (`FlowMCPoissonLikelihood`: `log_posterior(x, data)`; `NumpyroPoissonLikelihood`: a NumPyro model taking the data as keyword arguments) with the pure math in `inference/likelihoods/poisson.py` (`PoissonLikelihood` and its `DiscretePoissonLikelihood` / `AnalyticalGWalkPoissonLikelihood` subclasses, which differ only in `events_log_likelihood`): the inhomogeneous-Poisson log-likelihood `-μ(Λ) + Σ_n log Σ_k [p(ω_k|Λ)/π_k]`, with optional variance tapering when `--variance-cut-threshold` is set.

`AnalysisBase.run()` sequence: `classify_model_parameters()` → `read_data()` → build the Poisson-mean estimator → build `logpdf` via `likelihood_fn` → `driver()`.

### Priors: regex, aliases, constants, lazy

`prior_cfg.json` is **not** parameter-name-keyed; keys are regexes matched against `model_parameters` by `analysis/hyperparameters/regex.py::match_all`, then processed in `analysis/hyperparameters/priors.py::get_processed_priors`. A value can be:

- a dict with `"dist"` → an instantiated NumPyro/GWKokab prior (`{"dist": "Uniform", "low": 0.0, "high": 10.0}`),
- a number → a **constant** (frozen with `lax.stop_gradient`, not sampled),
- a string naming another parameter → an **alias** (tied parameter, shares one sampled dimension),
- a dict whose *field values* are strings → a **lazy prior**: becomes a `jax.tree_util.Partial` plus a dependency map, so a prior's hyper-parameters are themselves sampled.

`analysis_base.py::_classify_model_parameters` splits these four kinds, topologically sorts lazy dependencies (cycle-checked), and builds either a `JointDistribution` or a `LazyJointDistribution` over the sorted variable names. Sampled dimensions are ordered by `sorted(variables.keys())` — that ordering is what `variables_index` in the output HDF5 records, and it is how chains map back to parameter names.

Hyper-parameter names follow `<name>_<component>_<index>`. The component tag is family-specific: `pl`/`g` (power-law, Gaussian) for `n_pls_m_gs` and `ecc_matters`; `spl`/`bpl`/`gpl`/`gg` for `multisource`; `spl`/`bpl`/`gpl` for `subpopulation`. So `alpha_pl_0`, `mmax_pl_1`, `spin_1z_loc_g_0`, `log_rate_2`. `analysis/hyperparameters/naming.py::expand_arguments` generates the indexed forms.

### Configuration I/O

Four JSON files, all Pydantic models with `extra="forbid"` (a typo raises `ValidationError` rather than being ignored) — see `analysis/inference_io/` and `docs/source/inference_io/`:

| Flag | Model | Purpose |
| --- | --- | --- |
| `--data-loader-cfg` | `DiscretePEConfig` / `AnalyticalGWalkPEConfig` | which event files, how to undo the PE prior |
| `--prior-cfg` | (plain JSON, see above) | population priors |
| `--pmean-cfg` | `PoissonMeanEstimationLoader` | selection function; `estimator_type` ∈ `neural_vt`, `neural_pdet`, `injection`, `custom` |
| `--sampler-cfg` | `SamplerConfig` → `NumpyroGlobalConfig` \| `FlowMCGlobalConfig` | which sampler and all its knobs |

The `gwk_*_cfg_template` console scripts dump starter versions of these.

Reading event data is delegated to `kokab_core.data`, and both data loaders are `kokab_core.data` loaders: `DiscretePELoader` subclasses `kokab_core.data.GWTCLoader` (its `DiscretePEConfig` subclasses `kokab_core.data.GWTCConfig`, defaulting `datasets` to the synthetic layout plus the GWTC ones and accepting `regex` for `pattern`), and `AnalyticalGWalkPELoader` subclasses `kokab_core.data.Loader` (config: `AnalyticalGWalkPEConfig(kokab_core.data.LoaderConfig)`). The family `main()`s pass the `--data-loader-cfg` *path*; `DiscreteBase`/`AnalyticalGWalkBase` build the loader in `__init__` with `Loader.from_json(path, parameters=...)`, since `parameters` belong to the analysis, and `DiscreteBase.read_data` turns the returned `kokab_core.data.Catalog` into padded buckets. `InjectionPoissonMean` reads through `kokab_core.data.LVKInjectionLoader`. `kokab_core.data` errors are re-raised as `ValueError`. `physics/parameters/_names.py::data_names` translates the one spelling that differs — GWKokab's `chirp_mass` is source-frame, `kokab_core.data`'s is detector-frame.

The `--pmean-cfg` loaders in `inference_io/_poisson_mean.py` are `kokab_core.data.Loader` subclasses too (configs subclass `kokab_core.data.LoaderConfig`): `PoissonMeanEstimationLoader` is the base, its `read_from_json(path, key, parameters)` returns the subclass registered for the file's `estimator_type` (the `key` is held by the loader, not the config), and `load()` / `get_estimators()` builds an `equinox.Module` estimator from `inference/poisson_mean/` and returns its `(log_sensitivity_fn, estimator, call_kwargs)` triple: `neural_vt` → `NeuralVTPoissonMean`, `neural_pdet` → `NeuralPdetPoissonMean`, `injection` → `InjectionPoissonMean` (with an `injections` dict of `kokab_core.data.LVKInjectionConfig` fields). All subclass `PoissonMeanEstimator` in `inference/poisson_mean/_base.py`; the two neural ones share `NeuralPoissonMean` and differ only in `log_sensitivity` / `component_log_norm`. `custom` loads `python_module_path` by file path and calls its `custom_poisson_mean_estimator(key, parameters, filename, **kwargs)`.

### Output

Everything lands in one HDF5 file named by `analysis/base/literals.py` (`inference_data.hdf5`): `constants`, `variables_index`, `sampler_cfg/*`, `samples`, and `chains/chain_<n>`. Sampler configs round-trip (`write_to_hdf5` / `read_from_hdf5`), so post-hoc scripts reconstruct the run from the file alone. `gwk_report` (`analysis/report/generate_report.py`) reads that file and writes one self-contained HTML page directly — no notebook, no kernel: `_figures.py` holds pure array → plotly-figure functions, `_page.py::write_report` inlines plotly.js once in the `<head>` and writes each figure as a `<div id="figure-<name>">` under its section heading. flowMC-only sections (acceptance rates, flow loss, training/production chains) appear only when the file has that data.

### Models

Models are NumPyro `Distribution` subclasses. Central abstraction is `models/utils/_scaledmixture.py::ScaledMixture` — a mixture whose components carry `log_scales` (log rates); the Poisson-mean estimators expect a `ScaledMixture` so rates and shapes are inferred jointly.

Hybrid models (`models/hybrids/`) are built compositionally: `_ncombination.py` holds `create_*` factories (one per physical parameter block), which `_npowerlawmgaussian.py`, `_multisource.py`, `_subpopulation.py` combine into a per-component `JointDistribution` and then into a `ScaledMixture`. Adding a physical parameter to a family means touching four places: a `create_*` factory, the `_build_*_distributions` wiring, the family's `model_parameters`/`parameters` properties in `analysis/families/<family>/common.py`, and its `--add-*` CLI flag in `model_arg_parser`.

`models/constraints/` and `models/transformations/` add custom NumPyro constraints/transforms (mass sandwiches, ordered vectors, mass-coordinate changes); `models/transformations/_biject.py` registers them with `biject_to`, which only happens because the package `__init__.py` imports it.

### Parameters and coordinate changes

`kokab_core.parameters` defines the `Parameters` str-enum (imported everywhere as `from kokab_core.parameters import Parameters as P`), and `physics/parameters/` holds `data_names`, its spelling in `kokab_core.data`. `kokab_core.relations` defines a `RelationMesh`: a rule graph over GW parameters (`(m1, m2) → chirp_mass`, `(chi1, cos_tilt_1) → spin_1z`, `z ↔ luminosity_distance`, …) with a `resolve()` that derives every reachable parameter from whatever is present. That is what backs the `--derive-parameters` flag on the synthetic-data CLIs. Pure formulas live in `physics/coordinates/`.

### Logging and errors

Uses `loguru`, configured in `log.py` (adapted from GWFlex; keep its license header). The analysis and synthetic-data CLIs do their work inside `with run_log("<script name>", **settings):`, opened after `parse_args()` so `--help` leaves no log; `train_regressor` does the same. It writes to the terminal and to a file, records the environment once per process, and ends with the elapsed time or the traceback. Only records emitted from `gwkokab` modules are kept. `log.Progress` reports a long loop in about a hundred lines. Raise built-in exceptions and warn with `warnings.warn(message, UserWarning)`: Python shows both on the terminal as usual, and `run_log` copies every warning issued inside it, and the traceback of whatever escapes it, into the log file. Do not also log a message you are about to raise or warn with.

Runtime env vars: `GWKOKAB_LOG_LEVEL` (default `INFO`; the file keeps at least `DEBUG`), `GWKOKAB_LOG_DIR` (`./logs`), `GWKOKAB_LOG_FILE` (default `gwkokab_<script>_<timestamp>.log`), `GWKOKAB_DEBUG` (adds source paths to log lines), `GWKOKAB_DEFAULT_COSMOLOGY` (default `Planck15`), `GWKOKAB_DEV_BUILD` (appends git hash to `__version__`).

### End-to-end workflow

See `docs/source/examples/ecc_plus_spin/` for a complete worked run: `synthetic_events_<family>` (draw a population) → `synthetic_discrete_pe` or `synthetic_analytical_gwalk_pe` (add measurement error, write per-event files; the error models are `physics/errors/`'s `banana_error` / `truncated_normal_error` / `mock_spin_error`, wired per-parameter by `synthetic_pe.py::error_function_registry`) → `discrete_<family>` / `analytical_gwalk_<family>` (inference) → `gwk_report`.

## Testing

`tests/` mirrors `src/` one-to-one (`tests/gwkokab/models/mass/test_models.py` ↔ `src/gwkokab/models/mass/_models.py`). Several packages carry same-named modules, so test basenames collide; `--import-mode=importlib` in `addopts` is what makes that legal — do not drop it.

`tests/conftest.py` calls `numpyro.enable_validation(False)` at import: NumPyro >= 0.22 validates distribution arguments by default, and with `filterwarnings = ["error"]` its out-of-support `log_prob` warning would fail every test that integrates over a grid or mixes components with different supports. Tests that check validation pass `validate_args=True` explicitly.

Shared fixtures live in five conftests and are worth reusing before writing new setup:

- `tests/gwkokab/conftest.py` — `linear_model_file` (writes an HDF5 network that is exactly an affine map, so Poisson means have closed forms), `injections_file`.
- `models/conftest.py` — `pytree_roundtrip` (flatten/unflatten a distribution, i.e. what a `jit`/`vmap` boundary does), `trapz_1d`, `trapz_nd` (normalization checks).
- `models/hybrids/conftest.py` — `hyper_parameters`: feed it a family's `core.model_parameters` and get a physically sensible value for every name, keyed by *role* (the part before the component tag), so it stays valid as component counts change. Passing `core.model_parameters` also catches drift between the analysis layer and the model factory.
- `inference/conftest.py` — `mixture`, `normal_mixture`, `estimator`, `model_factory` (recording doubles), `discrete_data`, `analytical_data`.
- `scripts/conftest.py` — `run_main(main, *argv)` drives a console script's `main()` through a fake `sys.argv`; `samples_file`/`compound_file` fabricate the two `inference_data.hdf5` layouts. Autouse fixtures force the `Agg` backend and isolate pyplot state.

Style is `pytest.mark.parametrize` plus plain asserts, with `chex` for array/shape assertions in the numerics-heavy files. Because warnings are errors, a dependency that warns at *import* must be pre-imported quietly in a conftest (see the `glasbey` note in `scripts/conftest.py`).

## Conventions

- Every source file starts with `# Copyright 2023 The GWKokab Authors` and `# SPDX-License-Identifier: Apache-2.0`.
- `__init__.py` re-exports use the explicit `from .x import y as y` form (required for the strict re-export rules the docs/type-checkers rely on). Public modules are also re-exported as `from . import x as x`.
- numpydoc-style docstrings; docformatter wraps at 88. Ruff: line length 88, double quotes, isort with `order-by-type = false`, `combine-as-imports`, two blank lines after imports, `None` last in unions (`X | None`, `RUF036`).
- Type annotations: import abstract types (`Callable`, `Sequence`, `Mapping`, `Iterable`, …) from `collections.abc`, never from `typing`. Write containers as the built-in generics `list`, `tuple`, `dict`, `set`, `type`, not `List`, `Tuple`, `Dict`, `Set`, `Type`, and unions as `X | Y` / `X | None`, not `Union` / `Optional`. `typing` is only for names with no such equivalent (`Any`, `Literal`, `Final`, `TypeVar`, `NamedTuple`, …). The same spelling applies in docstrings. Ruff does not enforce this bullet.
- Test files must be named `test_*.py` (enforced by the `name-tests-test` hook).
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`, `build:`).
- prek hooks also enforce: HTTPS-only URLs in markdown/yaml, no nested-bracket link pattern (the `no-bracket-links` hook in `prek.toml`), codespell, gitleaks, and JSON-schema validation of workflow/dependabot/readthedocs files.
- New CLI ⇒ add it to `[project.scripts]` in `pyproject.toml`.
