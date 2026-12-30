# `DiscretePELoader`

`DiscretePELoader` turns a glob pattern into a list of events, reads each event's
posterior samples out of an HDF5 file, optionally sub-samples them, and computes the log
of the reference prior that the original parameter-estimation run assumed. It is a
subclass of [`kokab_core.data`](https://github.com/kokabsc/kokab_core/tree/main/docs)'s `GWTCLoader`, and its configuration,
`DiscretePEConfig`, a subclass of
[`kokab_core.data.GWTCConfig`](https://github.com/kokabsc/kokab_core/blob/main/docs/configuration.md#catalogue-settings);
the configuration file holds every field but `parameters`, which the running analysis
supplies. It is the data side of the
[discrete likelihood](../examples/ecc_plus_spin/inference_from_posterior_samples.md),
where each event contributes a Monte Carlo sum over its samples

$$
\ln\mathcal{L}(\Lambda) \propto
\sum_{n=1}^{N}\ln\left[\frac{1}{M_n}\sum_{k=1}^{M_n}
\frac{\rho(\theta_{n,k}\mid\Lambda)}{\pi_n(\theta_{n,k})}\right]
$$

and the loader's job is to produce both $\theta_{n,k}$ and $\ln\pi_n(\theta_{n,k})$.

Analyses receive it through `--data-loader-cfg`.

## The minimal configuration

One key is required:

```json
{
    "pattern": "../data/event_*.hdf5"
}
```

That is a complete, working configuration. It says: every file matching the pattern is one
event, read its samples from the default dataset, keep all of them, and assume a flat
reference prior.

```python
from gwkokab.analysis.inference_io import DiscretePELoader

loader = DiscretePELoader.from_json(
    "data_loader_cfg.json",
    parameters=("mass_1_source", "mass_2_source", "redshift", "chi_eff"),
)
catalog = loader.load()
```

`load` returns a `kokab_core.data.Catalog` of $N$ events, indexed by position or by name. Each
`event.samples` has shape `(M_n, len(parameters))` with columns in exactly the order you
asked for, and `event.log_prior` has shape `(M_n,)`, or is `None` when no prior is
configured. The number of samples $M_n$ may differ between events; the analysis handles
that by [bucketing](../examples/ecc_plus_spin/inference_from_posterior_samples.md#buckets).

Downstream, the likelihood computes `model_log_prob - log_ref_priors`, and an event with
no prior is given zeros, which means "flat reference prior, nothing to divide out".

## Fields

The fields are those of `kokab_core.data.GWTCConfig`, whose
[own documentation](https://github.com/kokabsc/kokab_core/blob/main/docs/configuration.md#catalogue-settings)
is the full reference. The ones an analysis is most likely to set are described here,
along with the two places where `DiscretePEConfig` differs: `regex` is accepted as another
name for `pattern`, and `datasets` has a different default. `parameters` must **not**
appear in the file; it is supplied by the analysis.

### `pattern`

**Required**, unless `files` lists the event files explicitly. A **glob** pattern, not a
regular expression — it is passed to
[`glob.glob`](https://docs.python.org/3/library/glob.html#glob.glob), so `*`, `?` and
`[0-9]` work but `.*` and `+` do not. Events are ordered by name, and that order is the
event order used everywhere downstream.

`regex` is accepted as another name for this field, so a file that names its events the
way [`AnalyticalGWalkPELoader`](./analytical_gwalk_pe_loader.md) does can be shared
between the two. Giving both is an error.

If the pattern matches nothing, the configuration is rejected as it is read rather than
proceeding with an empty analysis:

```text
ValidationError: ... no file matches the pattern '../data/event_*.hdf5'
```

```{admonition} Event names
:class: note

Several fields below are keyed by *event name*. By default that is the first match of
`GW\d{6}(?:_\d{6})?` in the file's name, so
`IGWN-GWTC3p0-v1-GW190521_074359_PEDataRelease.h5` is the event `GW190521_074359`; a file
whose name has no such match is named by its stem, so `../data/event_0.hdf5` is `event_0`.
`event_name_regex` changes the rule. An override that names an event the catalogue does not
have is rejected when the configuration is read, with the list of events it does have.
```

### `datasets`

Default `["GWKokabSyntheticDiscretePE/posterior_samples",
"C01:Mixed/posterior_samples", "C00:Mixed/posterior_samples", "posterior_samples"]`: the
layout `synthetic_discrete_pe` writes, followed by those of the GWTC releases. HDF5 paths
to try, **in order of preference**; the first one present in a given file wins. This is
what makes a single configuration work across a heterogeneous catalogue: list every
convention your files might use and let the loader pick.

```json
{
    "pattern": "../data/*.h5",
    "datasets": [
        "PublicationSamples/posterior_samples",
        "C01:Mixed/posterior_samples"
    ]
}
```

The dataset is either an HDF5 **structured** (compound) array, whose field names are the
columns, or a group holding one 1-D dataset per column. Note that this field must be a
JSON *list* even when it holds a single entry.

If none of the listed datasets is found the loader tells you what the file actually
contains:

```text
ValueError: '../data/GW150914.h5' holds none of the dataset paths
['PublicationSamples/posterior_samples']; its top level holds ['C01:IMRPhenomXPHM', 'history']
```

### `columns`

Default `{}`. Maps **the parameter name** to **the column name in your files**, or to
several column names to try in order. The key is the parameter, the value is the file's
name — this direction is worth committing to memory, since getting it backwards produces
a confusing missing-column error naming parameters you thought you had provided.

```json
{
    "pattern": "../data/*.h5",
    "columns": {
        "mass_1_source": "mass_1_source_frame",
        "mass_2_source": "mass_2_source_frame",
        "chi_eff": ["chi_effective", "chi_eff"]
    }
}
```

The parameter names are those of
[`kokab_core.parameters.Parameters`](https://github.com/kokabsc/kokab_core/blob/main/docs/api/parameters.md), which
GWKokab uses too; the two read them alike except for the chirp mass: GWKokab's
`chirp_mass` (source frame) is `chirp_mass_source` there, and GWKokab's `chirp_mass_detector` is `chirp_mass`, as in the GWTC releases. The
loader translates the parameters of the analysis for you; in this file, use the `kokab_core.data`
spelling. A parameter `kokab_core.data` does not know, such as `eccentricity`, is read as the column
of that name.

A parameter that is requested but absent from a file is fatal:

```text
ValueError: 'posterior_samples' of '../data/GW150914.h5' has no column for 'chi_p'
(tried ['chi_p']); it has [...]. Map a parameter to its column in the configuration's `columns`
```

So is a sample that is not finite, unless `"nonfinite": "drop"` is set, which leaves such
rows out and logs how many there were.

### `max_samples`, `seed`

`max_samples` defaults to `null`, meaning keep every sample. Set it to a positive integer
to sub-sample each event down to at most that many samples. The cost of the discrete
likelihood is linear in the total number of samples, so this is the main knob for trading
accuracy against memory and speed — useful when a few events in the catalogue have far
more samples than the rest and inflate the padded array everyone else has to fit into.

```json
{
    "pattern": "../data/*.h5",
    "max_samples": 5000
}
```

Sub-sampling is without replacement and deterministic: the draw depends on `seed` and on
the event's name, so an event keeps the same samples whatever else is loaded beside it.
`seed` defaults to `0` and is independent of the analysis seed (`--seed`), so changing the
sampler's seed does not change the data. An event that already has fewer than `max_samples`
samples is left untouched.

```{admonition} Sub-sampling is not free of consequence
:class: caution

The Monte Carlo estimate of each event's marginal likelihood becomes noisier as $M_n$
falls, and that noise can pull the sampler towards spurious likelihood spikes. If you
sub-sample aggressively, consider also setting `--variance-cut-threshold` on the analysis
so that hyperparameter values with an unreliable estimate are penalised.
```

## Reference priors

`prior` serves one purpose: stating $\pi_n$, the prior the original
parameter-estimation run sampled under, so it can be divided out. It is evaluated **over
the parameters of the analysis**, Jacobians included, and is correct up to a constant.
[`kokab_core.data`'s page on priors](https://github.com/kokabsc/kokab_core/blob/main/docs/priors.md) derives each
term.

`prior` defaults to `null`, which the analysis takes as **a flat reference prior with no
Jacobian**, logging that it did. That is correct for synthetic catalogues generated by
`synthetic_discrete_pe`, where no PE prior was ever imposed. It is essentially never
correct for a real catalogue.

A stated prior takes exactly one of three routes: the named factors below, a `column` of
the file that already holds $\ln\pi$ over the loaded parameters, or `"flat": true`.

### `mass`

One of `"flat-detector-components"`, `"flat-detector-chirp-mass-ratio"` or
`"flat-source-components"`.

`"flat-detector-components"`
: The PE run was flat in the *detector-frame* component masses $(m_1^{\det}, m_2^{\det})$,
  which is the LVK default. Over source-frame masses that is $2\ln(1+z)$.

`"flat-detector-chirp-mass-ratio"`
: The PE run was flat in detector-frame chirp mass and mass ratio
  $(\mathcal{M}^{\det}, q)$.

`"flat-source-components"`
: The PE run was flat in the source-frame component masses.

The Jacobian to the parameterisation *you* are inferring in is included: over
$(m_1, q)$ the density gains $\ln m_1$, over $(\mathcal{M}, q)$ the chirp-mass Jacobian as
well. The masses among the parameters have to be one of the pairs `(mass_1, mass_2)`,
`(mass_1, mass_ratio)`, `(chirp_mass, mass_ratio)` or the same in the source frame; a
density over one mass alone is not defined, and is refused.

```{admonition} Source-frame masses need a distance
:class: important

A mass prior over a source-frame pair requires `redshift` or `luminosity_distance` to be
among the parameters of the analysis, since the source/detector frame conversion depends
on it.
```

### `spin`

`"component"` means the PE run drew spin magnitudes uniformly on $[0, a_{\max}]$, with
`spin_amax` defaulting to `1.0`, and orientations isotropically. What that contributes
depends on the spin parameters of the analysis: a constant over magnitudes and tilts; the
aligned spin prior for `chi_1` or `chi_2`; the effective-spin prior induced by isotropic
component spins for `chi_eff`, following
[`tcallister/effective-spin-priors`](https://github.com/tcallister/effective-spin-priors);
and the joint $(\chi_{\mathrm{eff}}, \chi_p)$ prior derived by Iwaya et al. (2024) for
`chi_eff` and `chi_p` together.

```{admonition} The spin prior is no longer implied
:class: important

These induced priors are applied **only** when `"spin": "component"` is stated. Asking for
`chi_eff` without it leaves the spin prior out of $\pi_n$ altogether.
```

### `distance`

One of `"comoving"` or `"euclidean"`.

`"comoving"`
: The PE run was uniform in comoving volume and source-frame time, contributing
  $\ln\frac{\mathrm{d}V_c}{\mathrm{d}z} - \ln(1+z)$.

`"euclidean"`
: The PE run was $\propto d_L^2$, the LVK default, contributing
  $2\ln d_L + \ln\frac{\mathrm{d}d_L}{\mathrm{d}z}$.

Both use the cosmology named by the prior's `cosmology` field, `"Planck15"` by default,
which is also GWKokab's default.

### Per-event overrides, and the difference between "absent" and `null`

`events` maps an event name to what that event does differently: a `dataset` that takes
the place of `datasets`, a `prior` that takes the place of the catalogue's. An event that
is not named falls back to the catalogue's settings; a `prior` set explicitly to `null`
overrides them with *no* prior. This is how you exempt one event from a catalogue-wide
setting:

```json
{
    "pattern": "../data/*.h5",
    "prior": {
        "mass": "flat-detector-components",
        "spin": "component",
        "distance": "euclidean"
    },
    "events": {
        "GW170817": {
            "dataset": "IMRPhenomPv2NRT_lowSpin_posterior/posterior_samples",
            "prior": {
                "mass": "flat-detector-components",
                "spin": "component",
                "distance": "comoving"
            }
        },
        "GW190521": {"prior": null}
    }
}
```

Here every event gets the LVK defaults, `GW170817` is read from its own dataset under a
comoving-volume distance prior, and `GW190521` — whose samples came from a re-analysis
with the prior already divided out — gets no reweighting at all. An event's `prior`
replaces the catalogue's whole, so it restates the factors that stay the same.

## A complete configuration

```json
{
    "pattern": "../data/*.h5",
    "max_samples": 5000,
    "datasets": [
        "PublicationSamples/posterior_samples",
        "C01:Mixed/posterior_samples"
    ],
    "columns": {
        "chi_eff": "chi_effective"
    },
    "prior": {
        "mass": "flat-detector-components",
        "spin": "component",
        "distance": "euclidean"
    },
    "events": {
        "GW190521": {"dataset": "NRSur7dq4/posterior_samples"}
    }
}
```

A template containing the fields most configurations set is produced with

```bash
gwk_discrete_data_loader_cfg_template -o data_loader_cfg.json
```

## Reading one file without a configuration

`kokab_core.data` reads a single event directly, which makes it handy for inspecting a file before
writing the configuration around it:

```python
import kokab_core.data

event = kokab_core.data.GWTCEventLoader(
    file="../data/event_0.hdf5",
    datasets=["GWKokabSyntheticDiscretePE/posterior_samples"],
    parameters=["mass_1_source", "mass_2_source", "redshift"],
).load()
print(event)
print(event["redshift"].mean())
```

It returns a `kokab_core.data.EventPosterior`, with the same first-match-wins semantics for
`datasets`.

## Common errors

| Message | Cause |
| --- | --- |
| `ValidationError: ... give files, or a pattern that matches some` | Neither `pattern` (or `regex`) nor `files` is given. |
| `ValidationError: ... no file matches the pattern ...` | The glob matched nothing; check the pattern and the working directory. |
| `ValidationError: ... Extra inputs are not permitted` | A misspelled key, or a field of the loader GWKokab had before `kokab_core.data`, such as `default_datasets` or `parameter_aliases`. |
| `ValueError: ... holds ['parameters'], which the caller supplies as well ...` | The file states `parameters`. |
| `ValueError: ... holds none of the dataset paths ...` | Wrong `datasets`; the message lists what the file does contain. |
| `ValueError: ... has no column for ...` | A requested parameter has no column; add a `columns` entry. |
| `ValueError: ... holds rows with non-finite values ...` | A sample is `nan` or infinite; set `"nonfinite": "drop"` to leave such rows out. |
| `ValueError: ... a density is only defined over one of the pairs ...` | A mass prior is set and the masses of the analysis are not a pair it is defined over. |
| `ValueError: ... needs the redshift ...` | A mass prior is set over source-frame masses and no distance is among the analysis parameters. |

## Migrating a configuration

The fields GWKokab's own loader took map onto `kokab_core.data`'s as follows.

| Before | Now |
| --- | --- |
| `regex` | `pattern` (`regex` still works) |
| `default_datasets` | `datasets` |
| `alternate_datasets: {event: dataset}` | `events: {event: {"dataset": dataset}}` |
| `parameter_aliases` | `columns` |
| `default_mass_prior`, `default_spin_prior`, `default_distance_prior` | `prior: {"mass": ..., "spin": ..., "distance": ...}` |
| `alternate_*_priors: {event: prior}` | `events: {event: {"prior": {...}}}` |

Event names are now found by `event_name_regex` rather than always being the file's stem,
the sub-sample is drawn from the configuration's `seed` rather than the analysis seed,
and the induced priors on `chi_eff`, `chi_p`, `chi_1` and `chi_2` are applied only under
`"spin": "component"`, where before they were applied whenever those parameters were
requested.

## See also

- [Population Inference from Posterior Samples](../examples/ecc_plus_spin/inference_from_posterior_samples.md) —
  this loader inside a complete analysis.
- [`AnalyticalGWalkPELoader`](./analytical_gwalk_pe_loader.md) — the same role for Gaussian summaries
  instead of samples.
- [`kokab_core.data`'s documentation](https://github.com/kokabsc/kokab_core/tree/main/docs) — every field of the
  configuration, and what each prior is.
