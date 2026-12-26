# Table of contents

1. [Overview](#overview)
2. [Files](#files)
3. [The .dataset descriptor](#dataset)
4. [The native Gaussian and Percival densities](#density)
5. [Baryonic feedback](#feedback)
6. [Intrinsic alignments](#intrinsic_alignments)
7. [Running an example](#running)

# Overview <a name="overview"></a>

Cocoa links this directory into `cobaya/likelihoods/des_3pcf`. The example
YAML selects both theory and likelihood:

```yaml
theory:
  camb:
    extra_args:
      halofit_version: mead2020
      dark_energy_model: ppf
  bihalofit: {}
likelihood:
  des_3pcf.joint_shear:
    data_file: des_y3_joint3_sim.dataset
```

The complete examples also specify cosmological parameters, nuisance
parameters and priors. CAMB is configured there; the likelihood never
starts a private CAMB calculation.

BiHalofit reads CAMB products through Cobaya and supplies the
`matter_bispectrum` product. A different theory block can supply that
same product; the likelihood has no BiHalofit import.

The Map3 model owns the bispectrum, source curves and cosmological
tables. A change in a photo-z shift rebuilds the model. A change in
intrinsic alignment keeps those tables and recomputes the projected
moments. A shear-calibration-only step reuses the uncalibrated moments
and applies one factor of $`1+m_i`$ for each source leg. This reuse
requires identical inputs. With the default table baseline it also
requires a baseline boost of one, and a model with paired feedback or an
internally refined table follows the full construction path. With
`baseline_mode: fit` in the `bihalofit` block, the fit curves and any
paired feedback arrays enter the comparison by value, so that model is
reused too.

`transform_options` in [joint_shear.yaml](joint_shear.yaml) passes
`aperture_method` to the aperture plan:

- `table` (default): contract each projected grid with a fixed table of
  the aperture weights, prepared once by the plan. The table holds no
  cosmology.
- `fft`: run the per-triplet FFT route, the reference for the table.

This setting is independent of `baseline_mode`
([the two settings](../README.md#theory)).

# Files <a name="files"></a>

| File | Purpose |
| --- | --- |
| [joint_shear.py](joint_shear.py) | Select the probe. |
| [joint_shear.yaml](joint_shear.yaml) | The scientific choices: source reconstruction, finite-triangle cuts, within-bin xi averaging, the Map3 side bins (`sas_theta_min_arcmin`, `sas_theta_max_arcmin`, `sas_ntheta`) and the scale cut `sas_theta_lower_cut_arcmin` that selects the side bins entering the Map3 rows. |
| [survey.py](survey.py) | Read the ASCII data vector, covariance, mask and source distributions named by the `.dataset`, and rebuild the row geometry from its keys (`survey_rows`). |
| [_cosmolike_prototype_base.py](_cosmolike_prototype_base.py) | The LSST Y1 phases: `initialize`, `get_requirements`, `set_cosmo_related`, `set_source_related`, `internal_get_datavector`, `compute_logp`. |
| [compression.py](compression.py) | Construct the optional fixed linear compressions (the production likelihood only reads a saved matrix) and compute the finite-simulation covariance factors (`finite_simulation_factors`, printed by `tests/test_compression.py` for the [project README's table](../README.md#covariance_factors)). |

The survey readers run once, in `initialize` (and in the survey tests).
Both probes use this project's compiled module.

The likelihood opens no FITS file: the FITS readers for the released
DES Y3 products live in `scripts/convert_desy3_fits.py`, the script
that writes these ASCII inputs ([input guide](../data/README.md)).

# The .dataset descriptor <a name="dataset"></a>

The `.dataset` uses the usual `key = value` format. It names local
source, measurement and covariance files, plus an optional mask and
compression. Synthetic data are fixed text inputs, prepared at the
stated fiducial; they are not regenerated at each sampled point. All
shipped examples use CosmoLike's IA normalization 0.01389 and redshift
pivot 0.62.

The ASCII files store no row geometry: the `.dataset` states it with
lsst_y1's key names plus `map3_radii_arcmin`, and the likelihood
rebuilds the rows from those keys
([the ASCII likelihood inputs](../data/README.md#ascii)).

Three keys select the likelihood density
([what "fixed Gaussian" and "Percival" mean](../README.md#percival)):

    mock_count:        N_s, the number of simulations the covariance was
                       estimated from (0 selects the fixed Gaussian)
    parameter_count:   n_p, the number of sampled parameters
    compression_file:  optional fixed compression matrix (an .npz file in
                       the format of compression.py)

The Percival exponent $`m`$ depends on $`n_p`$, so `parameter_count`
must equal the number of sampled parameters: it changes the shape of
the likelihood, not only its normalization. After
`ci.init_joint_data`, `ci.get_joint_exponent()` returns $`m`$.

The compression file records how its matrix was trained. The
likelihood refuses a compression file that records training on the
same simulations the covariance was estimated from; a matrix trained
on an independent covariance (such as the published MOPED matrix,
trained on the analytic DES Y3 covariance) may be treated as fixed.

# The native Gaussian and Percival densities <a name="density"></a>

The C++ `IP3PCF` singleton (the one object of that class in the
process, shared by every call) holds data, selection, covariance and
its factorization. It retains the two-/three-point cross-covariance.
Its Gaussian density includes the normalization needed for evidence;
Cobaya adds priors.

With `mock_count > 0`, it instead evaluates the normalized Percival
density, which assumes:

- a raw sample covariance from independent Gaussian mocks;
- data independent of those mocks;
- any compression trained independently of that covariance.

The supplied footprint mocks do not by themselves establish all of
those assumptions. Cases 1 and 6 use this density with the published mock
count; case 5 adds a separately prepared pilot compression and is a
methodological demonstration
([the six cases](../README.md#examples)).

`compression.py` constructs optional fixed linear transformations for
the compression study. The production likelihood reads its saved
matrix and row labels directly; it does not construct a Python
compression object. Native initialization applies the same
transformation to the data and both covariance axes; subsequent
predictions receive it before scoring. Compression is not required
for a joint forecast.

# Baryonic feedback <a name="feedback"></a>

For paired feedback, keep the absolute bispectrum producer and add
`bacco_bispectrum` in the theory section. Set
`external_baryon_response: true` in this likelihood. Its
`baryon_response` product supplies both ratios, $`P_H=R_P P_D`$ and
$`B_H=R_B B_D`$, where $`H`$ marks the hydrodynamical (feedback)
prediction and $`D`$ the dark-matter-only (DMO) one.

- The Map3 rows apply $`R_B`$ to the bispectrum and keep the DMO power
  in their quadratic IA terms.
- The $`\xi_\pm`$ rows receive the nonlinear power $`P_D R_P`$ once per
  point, through the same native setter that loads the ordinary power.
- The linear power of the TATT terms and the fixed covariance stay DMO.

The likelihood imports no BACCO module. See
[the commented setup in example 3](../EXAMPLE_EVALUATE3.yaml) and the
project README's [feedback section](../README.md#feedback), which also
covers the power-only route.

# Intrinsic alignments <a name="intrinsic_alignments"></a>

`initialize` selects the native TATT calculation once (`ci.init_IA`), and
`set_source_related` sends the amplitudes at every point: `DES_A1_1`,
`DES_A1_2`, `DES_A2_1`, `DES_A2_2` and `DES_BTA_1` to the two-point core
(`ci.set_nuisance_ia`) and, with the same values, to the IA record of the
Map3 model. NLA is the same calculation with `DES_A2_1`, `DES_A2_2` and
`DES_BTA_1` fixed to zero in the YAML.

The two calculations read the amplitudes in one convention, the TATT
expansion of [Blazek et al. 2019](https://arxiv.org/abs/1708.09247) and
of the [TATT/velocity-shear paper](https://arxiv.org/abs/2601.09133):
the Map3 model builds its vertices with that paper's weights
(`ia_coefficients` in the core's `cosmolike/3pcf/physics_3pcf.c`), so
the likelihood applies no factor.
[test_ia_convention.py](../tests/test_ia_convention.py) compares the
Map3 model's bispectra at the likelihood's record with the paper's
equations, and fails on a core that builds other weights.

`DES_CT_1` is the optional velocity-shear amplitude, in units of the
tidal-alignment coefficient: $`C_t = \texttt{DES\_CT\_1}\times C_1`$.
[params_source.yaml](params_source.yaml) fixes it to 0.

- The Map3 rows read it from the IA record (`ct`).
- The $`\xi_\pm`$ rows add `ci.velocity_shear_power_rows` to the E-mode
  spectra of `ci.shear_power_rows` before the xi transform. That native
  function ([interface.cpp](../interface/interface.cpp)) builds the four
  one-loop spectra from the core's linear power and projects them on the
  line-of-sight nodes, kernels and amplitudes of the core's own shear
  integral. The nodes match the core's when the last n(z) sample of
  every source bin is zero, as in the shipped DES Y3 setup
  (`zero_at_measured_edges`, `zmax = 3.1`, `DES_DZ_S*` at most 0.1). The spectra are kept until the core's cosmology tables
  change, so a point that changes nuisance parameters only reuses them
  (with `external_baryon_response: true` the installed nonlinear table
  changes at every point, and so they are rebuilt at every point). With
  `DES_CT_1 = 0` the function is not called.
- `velocity_shear_nk`, `velocity_shear_nq` and `velocity_shear_nmu` in
  [joint_shear.yaml](joint_shear.yaml) are the node counts of the
  one-loop integrals; `initialize` passes them to
  `ci.init_velocity_shear`.

The project README's
[intrinsic-alignment section](../README.md#intrinsic_alignments) gives
the steps that switch between NLA, TATT and TATT with velocity shear,
and the limits of the term.

# Running an example <a name="running"></a>

We assume users have run `conda activate cocoa`, use Bash, and are in
`cocoa/Cocoa` after `source start_cocoa.sh`.

**Step :one:**: evaluate case 3.

```bash
cobaya-run projects/des_3pcf/EXAMPLE_EVALUATE3.yaml
```

See the [project README](../README.md) for data provenance, Nautilus
examples and the remaining differences from the published analysis.
