# Physical and numerical checks

The tests are organized by the quantity being checked.

- [Data-vector checks](data_vector/README.md) cover the physical bispectra,
  angular transforms, interpolation and both aperture routes.
- [Covariance checks](covariance/README.md) cover halo preparation, joint
  cumulant terms, xi spin/noise factors, shared geometry and the
  production covariance driver.
- [Likelihood, forecast and driver checks](#python_cli) cover exact
  parameter keys, survey row ordering, derivatives, Fisher weighting and
  precision expansion.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  measure angular orders, interpolation and source choices, derivative
  steps, feedback responses and estimator conventions, with saved records
  in `studies/results/`. Run them separately from the routine tests.
- The [validation record](VALIDATION.md) holds the dated executed totals
  in each build mode, the environment they ran in, and the command flow
  that reproduces them.

1. [Running the checks](#running)
2. [Likelihood, forecast and driver checks](#python_cli)
3. [Build modes and thread ownership](#modes)
4. [What passing establishes](#scope)

## Running the checks <a name="running"></a>

The commands assume Cocoa is active, the component library has been built using the
[project instructions](../README.md#build), and the current directory is
`Cocoa/`. Most tests create small arrays without DES data products or a
Boltzmann solve. A few build the actual Cobaya model of a numbered
example, so they run CAMB at one point. The BACCO component checks also
use the installed paired emulator and weights; they do not download them
or run a survey forecast.

**Step :one:**: reserve parallel work for OpenMP and keep BLAS serial.

Linux:

```bash
export OMP_NUM_THREADS=4
export OMP_THREAD_LIMIT=4
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
```

macOS:

```bash
export OMP_NUM_THREADS=4
export OMP_THREAD_LIMIT=4
export OMP_PROC_BIND=disabled
export OMP_PLACES=cores
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
```

Set these variables before starting Python. The checks normally request
one OpenMP worker and use at most four for comparisons. BLAS remains at
one thread throughout, including in child processes. Run one test process
at a time; additional test processes would each have their own thread team.

**Step :two:**: run the small physical, numerical and driver checks.

```bash
python -m pytest -q projects/des_3pcf/tests
```

The tests use one worker for ordinary calculations and explicitly compare
one, two, three and four OpenMP workers for output ownership. They report test
results, not performance comparisons. The covariance references are
analytic formulas or independently organized contractions; the aperture
reference includes the hash of its pinned external source.

## Likelihood, forecast and driver checks <a name="python_cli"></a>

The Python files directly in `tests/` check the Cobaya likelihood, the
forecast arithmetic and the project drivers. Most run on small arrays the
tests build; the files named in the likelihood paragraph below evaluate
the actual Cobaya model of a numbered example.

**Input and configuration contracts.** `test_input_contracts.py` stops
invalid scientific inputs with a named diagnostic, and
`test_bacco_configuration.py` refuses invalid BACCO targets before a
forecast or sampler starts. `refusal_worker.py` runs one deliberately
invalid call in a separate Python process, so the required diagnostic and
exit status are observed rather than assumed.

**Likelihood on the Cobaya route.** `test_likelihood_calibration.py`
checks the per-row multiplicative shear calibration and bit-identical
restoration when a parameter point is revisited.
`test_bfmt_suppression.py` pins the likelihood's power-response read
against an independent interpolation and checks the end-to-end wiring of
the power-only feedback key; `test_bacco_cobaya.py` does the same for the
paired BACCO responses. `test_notebook_wrappers.py` checks that the
interface wrappers hold exactly the likelihood's joint vector and follow
parameter changes. `test_nautilus_examples.py` runs the shared Nautilus
driver on an analytic posterior and checks that every prior enters the
posterior exactly once. Theory tables and the background come from one
evaluation of one Cobaya model, so the supplied bispectrum table and the
background always share their redshifts and $`\Omega_{\rm m}(z)`$; no
separate cross-file check is needed.

**Sources and survey rows.** `test_prepare_demo_sources.py`,
`test_source_grids.py`, `test_survey.py` and `test_estimator_geometry.py`
cover demonstration source preprocessing, source and power-table
sampling, survey labels and radial binning.
`test_core_two_point_sequences.py` compares the restored DES Y3 two-point
bridge with independently initialized processes.

**Forecast arithmetic.** `test_forecast.py`, `test_fisher_comparison.py`,
`test_fixed_dark_energy.py`, `test_derivative_templates.py` and
`test_finite_sign_pair.py` check derivatives, joint information
accounting, fixed dark energy with varied nuisances, covariance-weighted
degeneracy and finite model distances on analytic examples.
`test_compression.py`, `test_inference.py`, `test_precision_components.py`
and `test_precision_notebook.py` cover local Fisher preservation under
compression, statistical selection and the known-component precision
examples. `test_fisher_derived_quantities.py`, `test_fisher_notebook.py`,
`test_fisher_cobaya_notebooks.py` and `test_fisher_accuracy.py` check actual
notebook cells and shared numerical functions, using small analytic inputs
without running physical forecasts.

**Study arithmetic and reuse.** `test_accuracy.py` and
`test_full_smaller_step_study.py` check the shared accuracy estimator,
exact half/quarter/double-step stencil reuse, QR/SVD nuisance projection,
weak directions and joint observable-block substitutions. The scientific
calculations are visible in `EXAMPLE_FISHER_ACCURACY.ipynb`.
`test_coupling_high_orders.py` compares the geometric coupling with
independent quadrature at the larger study orders.

**Model state and the core bridge.** `test_bridge_cache.py` changes
the intrinsic-alignment and feedback amplitudes, which belong to one
query, and requires a new prediction without preparing the model's power,
background, source and bispectrum tables again; physical scalar or table
changes must still rebuild them. `test_background_fraction.py` checks
which expansion history the matter fit and halo covariance use (the
pressureless $`H(z)`$ identity or an explicit provider table) and that an
earlier model keeps its own fraction. `test_supplied_baseline.py`
replaces the absolute matter bispectrum B with analytic tables and checks
off-grid values, that the tree-level, power and intrinsic-alignment
pieces stay unchanged, and that each covariance family scales with the
supplied B. `test_shared_variance.py` checks the shared smoothing through
the project adapter on a controlled spectrum: state ownership, input
selection and the numerical controls.
`test_bridge_background_analytic.py` compares the bridge's distance
derivative with the analytic geometry $`\chi=Lz/(1+qz)`$ and measures its
effect on the intrinsic-alignment projection. `test_bridge_sizes.py`
refuses table counts whose product overflows a C int before any array is
read, `test_bridge_source_count.py` checks that a reset forgets the
source-bin count of the old n(z) table, and `test_nz_table_bin_count.py`
checks that the n(z) readers refuse a table whose bin count differs from
the declared one.

**Joint data and inputs.** `test_joint_data_sequences.py` loads dataset
A, then a dataset B that differs in size, selected rows, compression and
mock count, then A again, and requires the result a fresh interpreter
gives for A alone, bit for bit; a refused dataset must leave no dataset.
`test_joint_input_checks.py` refuses a covariance whose two triangles
disagree, judged in correlation units so that a small Map3 block is
checked on its own scale, and a compression trained on the same
simulations as the finite-simulation covariance. `test_integer_inputs.py`
checks the integer types of the two routes of `xi_from_power`: the
notebook route converts any integer width after a range check, the
production route requires int32. `test_y3_scale_cut_mask.py` rebuilds
`data/des_y3_xi_scale_cut.mask` from the DES Y3 cosmic-shear scale cuts of
the CosmoSIS standard library and the released rows (227 ξ rows kept,
every Map3 row kept). `test_cnu_cache_and_inverse.py` checks shared
`cosmolike_notebook_utils` functions: `stable_inverse` keeps the
constrained directions when a parameter carries no information,
`cache_record` keeps the checksum of every input when two share a file
name, and `get_fom` refuses a Fisher matrix that is not positive
definite.

**Checks on the Cobaya model of an example.**
`test_synthetic_datavectors.py` evaluates cases 3 (NLA) and 4 (TATT) at
their fiducial points: the synthetic data vectors are the model's mean
there, so χ² must vanish; a nonzero value means the vectors are out of
date and `scripts/make_synthetic_datavectors.py` must be rerun.
`test_map_multipole_truncation.py` evaluates `EXAMPLE_EVALUATE3.yaml` once
per cutoff and checks that the default opening-angle cutoff
`map_mmax = 20` reproduces the vector with the cutoff 100 of the
published measurement within its bounds, and that the Legendre cutoff
`map_lmax = 20` stays within the bounds of 50.

**Timing controls.** `test_benchmark_scaling.py` runs the real timing
driver ([the timing guide](timing/README.md)) on two points at one and
two threads and checks its component accounting, recomputation guards and
cross-thread agreement. `test_scaling_plot.py` checks the timing display
using controlled numbers, never measured runtimes. `test_quadrature.py`
checks fixed quadrature measures, fine rules and oscillating integrals.

## Build modes and thread ownership <a name="modes"></a>

The default build retains strict floating-point arithmetic. Debug mode
uses the project Makefile's diagnostic flags. Rebuild after changing the
mode so that object files do not retain flags from the earlier build.

**Step :one:**: build the debug mode.

```bash
COSMOLIKE_DEBUG_MODE=1 make -C projects/des_3pcf/interface -f MakefileCosmolike -j1
```

**Step :two:**: run the same checks.

```bash
python -m pytest -q projects/des_3pcf/tests
```

**Step :three:**: restore the default build.

```bash
make -C projects/des_3pcf/interface -f MakefileCosmolike -j1
```

The Makefile keeps separate strict and debug object directories and
relinks the mode you select. Thread comparisons retain the same input
arrays and ordered sums.
There is no timing loop in the routine tests; timing runs are the
separate quiet-machine exercise of [the timing guide](timing/README.md).

## What passing establishes <a name="scope"></a>

Passing establishes agreement for the tested component inputs, including
complex signs, repeated field labels, output layout and caller-owned
memory. Independent references include the physical TATT components and
angular transforms as well as the covariance terms. The checks do not
establish a finite-catalogue covariance, Y3/Y6 publication reproduction
or survey Fisher accuracy. Those require the inputs and
refinements of the whole estimator. Whether shared smoothing may replace
the local variance reference is decided by the full-forecast acceptance
record in
[studies/shared_variance_validation.md](studies/shared_variance_validation.md).

## Matter-emulator support <a name="matter_emulator_support"></a>

[check_matter_emulator_support.py](check_matter_emulator_support.py) asks the
candidate Cobaya provider for the two matter fields required by this
project: total matter (`delta_tot`) and cold matter (`delta_nonu`, baryons
plus cold dark matter). It uses fixed neutrino mass 0.06 eV. This small
check precedes any random-cosmology accuracy comparison, because replacing
cold matter by total matter would change the physical model.

**Step :one:**: select the candidate code checkout.

```bash
export EMULATOR_CODE_DIR=/path/to/emulators_code
```

**Step :two:**: select its model-data checkout.

```bash
export EMULATOR_DATA_DIR=/path/to/emulators_data_lcdm
```

**Step :three:**: run from activated Cocoa. This small support check
uses one thread for each numerical library.

```bash
python projects/des_3pcf/tests/check_matter_emulator_support.py
```

The result is written to `chains/matter_emulator_prior/support.txt`.
The check explicitly enables `cold_power: eisenstein_hu`, using the project's
number of massive species. It verifies the linear-field interface at fixed
mass in flat LCDM. It does not establish the approximation's accuracy or
supply nonlinear cold power. Exit status 1 reports a missing required field.

## Cold-matter substitution error

`compare_cold_total_power.py` isolates the error of using total power where
the likelihood requests linear cold power. It uses CAMB in both runs,
retains the actual neutrino density and all other model choices, and keeps
the measurement covariance fixed. Each command starts a fresh process, so a
cached native table cannot conceal a changed spectrum. The three points are
the first example's fiducial and two changes of Omega_m to 0.25 and
0.40, all at mnu=0.06 eV. Other fiducial parameters stay fixed.

Run from activated Cocoa, first with the true cold spectrum:

```bash
python projects/des_3pcf/tests/compare_cold_total_power.py --mode exact --output projects/des_3pcf/chains/cold_total_mnu006
```

Then replace only cold power with total power:

```bash
python projects/des_3pcf/tests/compare_cold_total_power.py --mode total --output projects/des_3pcf/chains/cold_total_mnu006
```

The saved vectors, spectrum ratios, configuration and native/source revisions
remain under `chains/`. The reported distance is
$`\Delta d^{\mathsf T} C^{-1} \Delta d`$, the prediction difference
contracted with the covariance inverse, not the difference between two fits
to the observed data. For a finite-simulation likelihood it remains a
Gaussian covariance-distance diagnostic, not a change in that log-likelihood.

At the 24 November 2026 run, the first example's joint mean changed only
at rounding level: covariance distances were 6.94e-28, 9.76e-29 and 1.01e-25
at the fiducial and the two shifted matter densities. This is the NLA,
fixed-covariance example, with its native mask and MOPED transformation.
The cold table is handed to the core, but the active shear/Map3 mean does
not depend on the halo variance that consumes it. These numbers do not
validate substituting total power in a halo covariance or in another
observable that actively uses the cold field.

Applying the emulator's three-species Eisenstein-Hu ratio to these saved
CAMB total spectra gives maximum fractional cold-power residuals of
0.000300, 0.000324 and 0.000249 at the same three cosmologies, over the
saved k=0.0001--5 1/Mpc and z=0,0.5,1,2 samples. This checks the field
conversion even though this example's mean barely responds to that field.

- [Matter-spectrum emulator accuracy test](data_vector/README.md#matter-spectrum-emulator-accuracy-test)
  covers the fixed comparison and its plots.
- [FoM convergence](data_vector/README.md#fom-convergence)
  checks that the estimated Fisher figure of merit of $w_0$ and $w_a$
  changes by less than 1% between the two highest Map3 triangle-boost
  settings.
