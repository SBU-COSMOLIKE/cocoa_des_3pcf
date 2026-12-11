# Validation record

This page records the executed totals of the project tests in each build
mode, the environment they ran in, and the command flow that reproduces
them. What each check measures is in the sector guides: the
[test overview](README.md), the [data-vector guide](data_vector/README.md)
and the [covariance guide](covariance/README.md). Optional-study results
live with their saved records in the [studies guide](studies/README.md);
they are not counted here.

The records predate the 2026-11-24 case renumbering; their file names
have been updated, and their counts describe the four cases that existed
when each record was made.

1. [Executed totals](#totals)
2. [Reproducing the totals](#commands)
3. [What the totals do not establish](#limits)
4. [OpenMP timing run, 17 November 2026](#timing_totals)
5. [Input layout and shared Nautilus driver, 19 November 2026](#nautilus_layout)
6. [Native interfaces and Cobaya provider validation, 19 November 2026](#native_provider)
7. [Matched sampler examples, 19 November 2026](#sampler_examples)
8. [Notebook rendering, 19 November 2026](#notebooks)
9. [BACCO Cobaya integration, 19 November 2026](#bacco)
10. [Covariance build modes, 21 November 2026](#covariance_modes)
11. [Shared growth definition and the EMUL2 route, 1 December 2026](#emul2_growth)
12. [EMUL2 route accuracy on mead2020, 1 December 2026](#emul2_mead2020)
13. [Velocity shear in the two-point rows, 9 December 2026](#velocity_shear)
14. [One amplitude convention for both statistics, 9 December 2026](#ia_convention)

## Executed totals <a name="totals"></a>

The earlier strict collection ran on 2026-11-18 using Darwin arm64, Clang 19.1.7,
Python 3.11.12 and NumPy 1.26.3, at project commit `b821e2d` with core
commit `3b7ec85`. Compilation used one worker. BLAS used one thread
throughout. Ordinary calculations used one OpenMP worker; thread
comparisons used at most four. One test process ran at a time.

| Build mode | Most recent full collection |
|---|---|
| Strict (`-O3`, native instruction selection, the core's strict floating-point flags) | 883 passed, exit 0 (2026-11-19; details below) |
| Debug (`-O0`, undefined-behavior and floating-point-division sanitizers) | 502 passed, no sanitizer diagnostic (core checkpoint `6a7eae7`) |

The Python checks added between that debug checkpoint and the November 18
strict run also ran with the debug extension: the 44 source, survey,
CLI and provenance checks, and the 48 checks affected by the BACCO
neutrino and continuation change. The November 19 native migration has
not had a new sanitizer run. There is no AddressSanitizer result in
this record. Linux and other processor architectures remain untested.

## Reproducing the totals <a name="commands"></a>

The commands assume Cocoa is active, the component library is built with the
[project instructions](../README.md#build), the shell is Bash, the
current folder is `cocoa/Cocoa`, and the thread variables of the
[test environment](README.md#running) are set: serial BLAS and at most
four OpenMP workers. The
[build modes section](README.md#modes) explains the strict and debug
extensions and their separate object directories.

**Step :one:**: run the strict collection.

```bash
python -m pytest -q projects/des_3pcf/tests
```

**Step :two:**: build the debug extension with one compilation worker.

```bash
COSMOLIKE_DEBUG_MODE=1 make -C projects/des_3pcf/interface -f MakefileCosmolike -j1
```

**Step :three:**: run the same collection with the debug extension.

```bash
python -m pytest -q projects/des_3pcf/tests
```

**Step :four:**: restore the strict extension.

```bash
make -C projects/des_3pcf/interface -f MakefileCosmolike -j1
```

## What the totals do not establish <a name="limits"></a>

The totals establish the component checks described in the sector guides
at their controlled inputs; the
[test overview](README.md#scope) says what passing establishes. These
runs select no DES integration bounds, triangle grids, scale cuts or
nuisance priors, and no Y3/Y6 posterior reproduction or runtime speedup
is claimed by this record. The
[paper-target guide](../README.md#estimator) separates those survey
questions from agreement between shared numerical kernels.

## OpenMP timing run, 17 November 2026 <a name="timing_totals"></a>

The quiet-machine timing run of the
[dated timing record](timing/2026-11-17/README.md) also executed its
correctness checks. All twelve model/data-vector/thread-count blocks
passed the runtime check: the requested maximum OpenMP team was active
and every loaded BLAS pool had one thread. Every point, including each
warmup, gave identical float64 bits at 1, 4 and 8 threads, and
consecutive changed points gave different vectors.

| Check | Result |
|---|---|
| Control, plotting, source, cache and configuration checks | 46 passed |
| CAMB checks (transfer reuse against an independent fresh final-amplitude solve, opposite unit API) | 13 passed; linear, nonlinear and cold-matter powers agree within relative tolerance $`2\times10^{-10}`$ |

The measured times, interval definition and saved records are on the
dated timing page; the timing workload itself used the retired private
route and can no longer be rerun.

## Input layout and shared Nautilus driver, 19 November 2026 <a name="nautilus_layout"></a>

Checks used serial BLAS and `OMP_THREAD_LIMIT=6` (above the standard
four-worker environment), one numerical job at a time:

| Check | Result |
|---|---|
| Source processing, original-code configuration, public covariance, pixel window and CLI configuration tests | 40 passed; live upstream execution deselected |
| Shared Nautilus examples, likelihood priors/selection and scaling control/plot tests | 64 passed |
| Accuracy-result identities, Fisher screening and step-plot readers | 26 passed |
| Real `EXAMPLE_NAUTILUS3.py` through `5.py`, each with `--check` | All four exited successfully |
| Released files, processed source and relocated timing records against their recorded hashes | All 25 released files, the source and all 26 records match |

A real two-parameter analytic Nautilus run checked that independent
Gaussian priors were not counted twice, external correlated priors
entered once, and a repeated output prefix was refused without changing
its files. The four fiducial log likelihoods were respectively
7124.056851, 7124.056851, 6398.736620 and 1810.569075. These are
normalized likelihood densities, not best-fit statistics or
posterior-reproduction results.

## Native interfaces and Cobaya provider validation, 19 November 2026 <a name="native_provider"></a>

The full collection passed **883 tests in 309.71 s** with the strict
extension built against core `0b476c1`. BLAS used one worker, OpenMP
used at most six (above the standard four-worker environment), and
numerical jobs ran sequentially. The project uses one extension for xi
and Map3, native numerical preparation and IA decomposition, and the
ordinary Cobaya likelihood method sequence; CAMB and the matter
bispectrum are YAML theory components.

The [real Cobaya check](studies/cobaya_joint_check.py) loaded
`EXAMPLE_NAUTILUS3.yaml` and `EXAMPLE_NAUTILUS4.yaml` at their production
sampling, without starting a sampler. The covariance-weighted difference
from each fixed synthetic input was:

| Model | Reference residual $`\Delta\chi^2`$ |
|---|---|
| NLA | 5.89046386112555104e-08 |
| TATT | 5.53610663043381469e-08 |

In both models, separate changes of the intrinsic-alignment amplitude
$`A_1`$ by 0.01, the first source shift by 0.001 and $`\Omega_m`$ by
0.003 changed the vector and retained finite posterior values, and every
return to the fiducial restored the prediction bitwise. These are
regression and state-restoration checks against synthetic data, not
accuracy bounds or a reproduction of the measured DES posterior.

A targeted rerun of the CLI collection passed **26 tests in 36.25 s**,
including one joint TATT mean and calibration Fisher test collected
after the full run. Thus 884 distinct tests passed across the full run
and this targeted rerun; the complete 884-test collection was not rerun
as a single job. Static checks also passed: every project Python file
and notebook code cell parses, notebook structures validate, and the
Markdown pages render with resolving local links.

## Matched sampler examples, 19 November 2026 <a name="sampler_examples"></a>

The survey, geometry, sampler, compression and native-likelihood
collection passed **55 tests in 11.87 s** (serial BLAS, OpenMP at most
six, one numerical job at a time).

| Check | Result |
|---|---|
| NLA provider reference residual | $`\Delta\chi^2 = 5.89046386007120215\times10^{-8}`$ |
| TATT provider reference residual | $`\Delta\chi^2 = 5.53751267227229527\times10^{-8}`$ |
| Restoration after cosmology, IA and source-shift displacement | bitwise |
| `EXAMPLE_MCMC3.yaml` single evaluation | log likelihood 6398.3498025582367 |
| `EXAMPLE_MCMC4.yaml` single evaluation | log likelihood 1810.5690753417277 |

These are normalized densities and regression checks, not posterior
results. No DES chain, notebook or refreeze was run.

## Notebook rendering, 19 November 2026 <a name="notebooks"></a>

All nine notebooks exported to HTML without executing cells: every
Markdown cell and mathematical expression rendered without a MathJax
error, the width checks reported no overflow, the local links resolved,
and the code-cell hashes, outputs and execution counts remained
identical. The generated review artifacts are under the untracked
`chains/`; saved notebook results still come from their earlier
numerical runs.

## BACCO Cobaya integration, 19 November 2026 <a name="bacco"></a>

The project interface was rebuilt with the strict Makefile, one
compilation worker. The response/provider, configuration,
native-feedback, sampler-example and inference collection passed
**78 tests in 11.73 s**, including actual installed-network evaluations,
an independent offline/provider comparison, the massless-neutrino limit,
changes in all five feedback coordinates and in $`A_s`$, $`H_0`$ and the
neutrino mass, bitwise restoration, and retained-array checks.

```bash
python -m pytest -q projects/des_3pcf/tests/test_bacco_cobaya.py \
  projects/des_3pcf/tests/test_bacco_configuration.py \
  projects/des_3pcf/tests/data_vector/test_bacco_feedback.py \
  projects/des_3pcf/tests/data_vector/test_feedback.py \
  projects/des_3pcf/tests/test_nautilus_examples.py \
  projects/des_3pcf/tests/test_inference.py
```

The full joint check enabled the commented BACCO setup in numbered
example 2 at its production sampling. NLA and TATT each changed both xi
and Map3 when `eta_baccoemu`, `sigma8` or `dz1` changed, and restored
bitwise; the DMO bispectrum stayed unchanged by feedback-only changes,
and repeated likelihood calls did not accumulate suppression. The final
normalized log likelihoods were 7101.4805999763785 (NLA) and
7103.5167954646022 (TATT): integration checks against fixed
demonstration inputs, not posterior results.

```bash
python projects/des_3pcf/tests/studies/bacco_cobaya_joint_check.py
```

The ordinary gravity-only check also completed: the NLA and TATT
reference residuals were respectively
$`\Delta\chi^2 = 5.89046386007120215\times10^{-8}`$ and
$`5.53751267227229527\times10^{-8}`$, and changes in `a1`, `dz1` and
$`\Omega_m`$ restored the original prediction bitwise in both cases.

```bash
python projects/des_3pcf/tests/studies/cobaya_joint_check.py --threads 6 \
  --output projects/des_3pcf/chains/bacco_dmo_regression.txt
```

BLAS used one worker and OpenMP at most six (above the standard
four-worker environment), with numerical jobs run in sequence; the final
checks selected CPU JAX and single-worker Eigen/TensorFlow settings. The
plain-text run records remain under the untracked `chains/`. No
notebook, refreeze, Fisher forecast, sampler or timing improvement claim
came from this record.

## Covariance build modes, 21 November 2026 <a name="covariance_modes"></a>

The raw run record is
[covariance/build_modes.txt](covariance/build_modes.txt). With the
covariance bindings compiled in, 69 tests passed (quadrature, physical
covariance, numbered examples, sampler checks and actual likelihood
initialization); with the installation-default covariance-off build,
39 tests passed, and a covariance-on to covariance-off relink without
cleaning succeeded, leaving the installed extension covariance-off.

An actual `EXAMPLE_EVALUATE3.yaml` Cobaya run at production sampling
(OpenMP and BLAS at one thread) gave all 480 NLA mean entries finite
with normalized log likelihood 7124.056851076294, and the later
binding-visibility rebuild reproduced that vector bitwise. These are
runtime regression checks, not accuracy or posterior validations.

## Shared growth definition and the EMUL2 route, 1 December 2026 <a name="emul2_growth"></a>

The joint likelihood and the BiHalofit theory block read the growth
factor as $`D(z)=\sqrt{P_{\mathrm{L}}(z,k_D)/P_{\mathrm{L}}(0,k_D)}`$
at $`k_D=0.05\ \mathrm{Mpc}^{-1}`$ (the lsst_y1 definition), with
$`\chi(z)`$ and $`G(z)`$ sent to cosmolike on a dense redshift grid. A
one-time comparison evaluated every case on the CAMB route before and
after this definition change, scoring the prediction difference with the
project covariance after mask and compression:

| Point | $`\Delta\chi^2`$ |
|---|---|
| Cases 1 to 5 at the fiducial | $`9.4\times10^{-6}`$ to $`4.8\times10^{-5}`$ |
| Case 3 at $`H_0=72`$, $`\Omega_m=0.28`$, $`10^9A_s=2.4`$ | $`7.6\times10^{-5}`$ |

The spectrum-ratio and the $`\sigma_8`$-ratio growth differ by at most
$`2.8\times10^{-4}`$ in $`D`$, at z = 3.1. The comparison needs the
earlier code, so it cannot be rerun on the current files.

All 15 EMUL2 launchers (`mcmc/`, `min/`, `prof/`) exited 0 with
`--check`, and a one-point post-processing of an EMUL2 case-3 chain with
`post/EXAMPLE_POST3.yaml` exited 0. Two saved synthetic-data-vector
chi-square references (cases 3 and 4 of `test_synthetic_datavectors`)
are out of date against the shared growth definition and fail until they
are regenerated: the computed values moved from 0.30426 to 0.29935 and
from 0.29395 to 0.28912. The remaining likelihood and bihalofit
collections passed (224 tests), as did 72 further model-building tests.
These are regression and exit-status checks, not accuracy bounds or
posterior results. Records above this one name the root-level
`EXAMPLE_MCMC` and `EXAMPLE_NAUTILUS` files they ran; the sampler
examples live under `mcmc/`, `min/`, `prof/` and `post/`.

## EMUL2 route accuracy on mead2020, 1 December 2026 <a name="emul2_mead2020"></a>

The CAMB examples run `halofit_version: mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`, and the EMUL2 examples read the
`w0wa_mead2020` matter-power emulator, so both routes model the
nonlinear power with HMCode2020. The synthetic data vectors of cases 3
to 5 were regenerated at these settings
(`scripts/make_synthetic_datavectors.py`), and their fiducial chi-square
references are 0 exactly.

The study [emul2_route_accuracy.py](studies/emul2_route_accuracy.py)
evaluates each case on the CAMB route (`EXAMPLE_EVALUATE<n>.yaml`) and
on the shipped EMUL2 sampler route (`mcmc/EXAMPLE_EMUL2_MCMC<n>.yaml`,
with its support cuts) and scores the prediction difference as
$`\Delta\chi^2=\delta^{\mathsf T}C^{-1}\delta`$, where $`\delta`$ is the
difference between the two predictions after mask and compression and
$`C`$ the project covariance. The committed record is
[emul2_route_accuracy.json](studies/results/emul2_route_accuracy.json),
and `test_emul2_route_accuracy.py` reruns the points and requires every
value below 0.2:

| Point | $`\Delta\chi^2`$ (EMUL2 vs CAMB) |
|---|---|
| Case 1 fiducial (observed data, published setup) | 0.0062 |
| Case 2 fiducial | 0.043 |
| Case 3 fiducial (NLA synthetic) | 0.043 |
| Case 4 fiducial (TATT synthetic) | 0.041 |
| Case 5 fiducial (TATT synthetic) | 0.013 |
| Case 3 at $`H_0=62`$, $`\Omega_m=0.34`$, $`10^9A_s=1.6`$, $`n_s=0.99`$ | 0.021 |
| Case 3 at $`H_0=78`$, $`\Omega_m=0.24`$, $`10^9A_s=2.6`$, $`n_s=0.93`$, $`\Omega_b=0.055`$ | 0.018 |

These are route-equivalence measurements at fixed points, not accuracy
bounds on a posterior.

## Velocity shear in the two-point rows, 9 December 2026 <a name="velocity_shear"></a>

`DES_CT_1` adds the velocity-shear operator to the $`\xi_\pm`$ rows
(`ci.velocity_shear_power_rows` in `interface/interface.cpp`) and sets
the amplitude the Map3 model already carried
([intrinsic-alignment section](../README.md#intrinsic_alignments)). This
record ran in a Linux x86_64 container with four cores, not in a Cocoa
installation: GCC 13.3.0, Python 3.11.18, NumPy 1.26.3, SciPy 1.12.0,
Cobaya 3.6.2, CAMB 1.6.7 and FAST-PT 4.1.1, at project commit `03275e0`
plus this change and core commit `4fe7df1`, with BLAS at one thread. The
measurement scripts were not kept; the committed tests rerun the checks
named as tests below.

**Unchanged at `DES_CT_1 = 0`.** `EXAMPLE_EVALUATE3.yaml` and
`EXAMPLE_EVALUATE4.yaml`, as shipped and at one OpenMP thread, give the
same 480 float64 values before and after the change, with normalized
log likelihoods 7124.056851105746 and 7124.056851105559. With the
`DES_CT_1` block uncommented, the value 0 reproduces those vectors bit
for bit and a sampled 2.5 equals a fixed 2.5 bit for bit.

**Tests.** `test_velocity_shear.py`: 12 passed. The four loop spectra
agree with the FAST-PT values of `reference_velocity_shear_fastpt.json`
within $`2.8\times10^{-4}`$ at each of its 13 wavenumbers (test bound
$`10^{-3}`$), and the projection agrees with the Limber integral written
in the test within $`5.2\times10^{-5}`$ of each row's largest value
(test bound $`3\times10^{-4}`$). Three deliberate source changes were
each caught and then reverted: the factor of `P_tEtE` halved and the
factor $`-5`$ of the tidal-torquing term set to $`-4`$ (five tests
failed), and the cache-key comparison removed (the cache test failed).
Of the existing collections `test_nautilus_examples.py`,
`test_notebook_wrappers.py`, `test_joint_input_checks.py`,
`test_synthetic_datavectors.py` and `test_input_contracts.py`, 63 tests
passed; nine could not run in the container: six need the `emulrdrag`
component, two the `nautilus` package, and one the Git LFS object
`data/des_y3_moped_compression.npz`. No other collection was run.

**Agreement with a separate implementation.** The request for this work
came with a Python implementation of the same equations (NumPy
quadrature of the loop integrals, a cubic-spline table read and a
512-node line-of-sight rule of its own), which is not part of the
project. Both were evaluated on the model of `EXAMPLE_EVALUATE4.yaml`
with the observed DES Y3 $`n(z)`$. The columns are the largest
difference of the velocity-shear $`C_\ell`$ increment and of its
$`\xi_\pm`$ rows relative to the largest value, the $`\chi^2`$ of the
velocity-shear increment itself against the $`\xi_\pm`$ block of the
project covariance, and the $`\chi^2`$ of the difference between the two
implementations:

| Point | $`C_\ell`$ | $`\xi_\pm`$ | $`\chi^2`$ of the term | $`\chi^2`$ of the difference |
|---|---|---|---|---|
| Case-4 fiducial, `DES_CT_1 = 2.5` | $`4.8\times10^{-3}`$ | $`3.0\times10^{-3}`$ | 2.40 | $`7.3\times10^{-6}`$ |
| `DES_CT_1 = -2.5` | $`5.8\times10^{-3}`$ | $`4.4\times10^{-3}`$ | 2.49 | $`1.1\times10^{-5}`$ |
| `DES_CT_1 = 0.5` | $`5.2\times10^{-3}`$ | $`3.6\times10^{-3}`$ | 0.098 | $`3.4\times10^{-7}`$ |
| $`a_2=b_{\rm TA}=0`$ (NLA), `DES_CT_1 = 2.5` | $`8.3\times10^{-3}`$ | $`6.3\times10^{-3}`$ | 2.61 | $`2.0\times10^{-5}`$ |
| $`a_1=a_2=0.5`$, $`\eta_1=\eta_2=0`$, $`b_{\rm TA}=1`$, `DES_CT_1 = 2.5` | $`2.7\times10^{-3}`$ | $`1.1\times10^{-3}`$ | 16.8 | $`1.7\times10^{-5}`$ |
| Shifted source $`n(z)`$, `DES_CT_1 = 2.5` | $`1.6\times10^{-2}`$ | $`8.0\times10^{-4}`$ | 2.41 | $`1.0\times10^{-6}`$ |
| $`b_{\rm TA}`$ term alone, `DES_CT_1 = 1` | $`8.9\times10^{-3}`$ | $`7.1\times10^{-3}`$ | 0.43 | $`4.3\times10^{-6}`$ |
| $`a_2`$ term alone, `DES_CT_1 = 1` | $`5.0\times10^{-3}`$ | $`3.0\times10^{-3}`$ | 0.38 | $`1.1\times10^{-6}`$ |

The $`C_\ell`$ differences come from the two line-of-sight rules on the
tabulated $`n(z)`$ (the core's 96 Gauss-Legendre nodes at
`integration_accuracy: 0`) and from the table read (linear here, cubic
there): with 512 nodes and a linear read on both sides the first row
becomes $`5.8\times10^{-4}`$ over all multipoles and
$`1.6\times10^{-4}`$ for $`\ell\ge20`$.

**Convergence of the defaults.** Doubling `velocity_shear_nk`,
`velocity_shear_nq` and `velocity_shear_nmu` together changes the
$`\xi_\pm`$ increment by at most $`1.1\times10^{-4}`$ of its largest
value ($`\chi^2\le7\times10^{-8}`$). Raising `integration_accuracy` from
0 to 3 changes the increment by $`\chi^2=5.7\times10^{-6}`$; the same
change moves the core's own shear terms by $`\chi^2=5.1\times10^{-4}`$.

**Run time** (smallest of five, seconds, `ci.velocity_shear_power_rows`
at the multipoles and pairs of the likelihood):

| | New cosmology | Nuisance step |
|---|---|---|
| Native, four threads | 0.024 | 0.0033 |
| Native, one thread | 0.084 | 0.0093 |
| Python implementation, four threads | 0.187 | 0.0155 |
| Python implementation, one thread | 0.218 | 0.0178 |

For scale, `ci.shear_power_rows` took 0.027 s and
`ci.production.xi_from_power` 0.99 s at four threads, and one full
evaluation of case 4 about 44 s at one thread and 28 s at four. Case 3
took about 16.5 s at one thread with `DES_CT_1 = 0` and about 41 s with
a nonzero value, because the Map3 model then evaluates its second-order
vertices.

**Size of the term.** At the case-4 fiducial, `DES_CT_1 = 2.5` changes
individual $`\xi_\pm`$ rows by up to 7.6% (8.2% in case 3) and Map3 rows
by up to 1.5%. Through Cobaya the $`\xi_\pm`$ rows are quadratic in
`DES_CT_1` (third difference $`10^{-12}`$ of the first) and the Map3
rows linear (second difference $`3\times10^{-11}`$ of the first). The
joint $`\chi^2`$ between the case-4 vectors at `DES_CT_1 = 0` and 2.5
is 3.8, of which the $`\xi_\pm`$ block alone gives 2.4 and the Map3
block alone 0.002. The Map3 numbers of this paragraph and the Fisher
table below use the Map3 vertex weights of the
[convention record](#ia_convention).

**Fisher forecast.** Central differences of the Cobaya model with the
shared functions of `cosmolike_notebook_utils` (`simulations=796`, no
priors). Only `omegam`, `As_1e9` and the alignment parameters vary; the
steps are 0.003, 0.024, 0.01 to 0.03 for the alignment parameters and
0.25 for `DES_CT_1` around 0, and halving every step changed no
derivative by more than 0.08%. Marginalized 1$`\sigma`$ widths,
two-point rows / joint rows:

| Case | Parameter | `DES_CT_1` fixed | `DES_CT_1` free |
|---|---|---|---|
| 3 (NLA, $`a_1=-0.33`$) | `DES_CT_1` | | 5.5 / 4.3 |
| | `DES_A1_1` | 0.94 / 0.86 | 0.97 / 0.86 |
| | `DES_A1_2` | 8.2 / 7.0 | 10.4 / 7.6 |
| | `omegam` | 0.0398 / 0.0378 | 0.0406 / 0.0391 |
| 4 (TATT, $`a_1=-0.33`$, $`a_2=0.65`$, $`b_{\rm TA}=0.91`$) | `DES_CT_1` | | 63 / 48 |
| | `DES_BTA_1` | 2.5 / 2.2 | 17 / 12 |
| | `DES_A2_1` | 0.76 / 0.76 | 2.2 / 1.7 |
| | `DES_A1_1` | 0.97 / 0.85 | 1.03 / 0.86 |
| | `omegam` | 0.0411 / 0.0408 | 0.0427 / 0.0418 |

In the TATT case the data do not separate `DES_CT_1` from `DES_BTA_1`
and `DES_A2_1` at this fiducial: a chain there is bounded by the
`DES_CT_1` prior.

**Notebook wrappers.** With `EXAMPLE_EVALUATE4.yaml` as shipped,
`nw.datavector(DES_CT_1=0.0)` returns the shipped vector and
`DES_CT_1=1.0` is refused as a fixed parameter; with `DES_CT_1` given a
prior through `nw.configure(params=...)`, `nw.datavector`, `nw.xi`,
`nw.get_chi2` and `nw.map3_components` follow the keyword, and
`map3_components` takes the model's value when `velocity_shear` is left
out. All twelve numbered YAMLs parse with the commented block
uncommented, hold identical `DES_CT_1` entries in the EVALUATE and MCMC
files, and then list `DES_CT_1` among the sampled parameters.

**An observation on the core's TATT rows.** Two processes at the same
point can differ by up to $`2.4\times10^{-6}`$ in the $`\xi_\pm`$ rows
of the core's own TATT terms, because a change of one unit in the last
place of `As_1e9` moves them by $`3\times10^{-6}`$ (the Map3 rows by
$`3\times10^{-15}`$). Within one process the rows repeat bit for bit.
This precedes the change and is recorded here because it limits
cross-process bitwise comparisons.

**Not established here.** No run in a Cocoa installation, no EMUL2
route, no MCMC or Nautilus chain, no sanitizer build, and no check of a
posterior. The Fisher notebooks, the compression notebook and the
aperture-mass note were not re-executed or rebuilt; the note's sentence
that the likelihood always runs with $`C_t=0`$ predates `DES_CT_1`.

## One amplitude convention for both statistics, 9 December 2026 <a name="ia_convention"></a>

The sampled TATT amplitudes now mean the same in the $`\xi_\pm`$ rows
and in the Map3 rows: the convention of Blazek et al. (arXiv:1708.09247)
and of Gomes et al. (arXiv:2601.09133). Equation and figure numbers
below are those of the manuscript revision of 9 December 2026, and the
values quoted from its figures were read off the plotted curves by eye.
Sandbox, build and thread settings are those of the
[velocity-shear record](#velocity_shear).

**The change.** The Map3 model builds its second-order vertices with
the paper's weights, $`2C_2`$, $`2C_{1\delta}-\tfrac43C_2`$ and
$`-\tfrac45C_t`$, in `ia_coefficients` of the core's
`cosmolike/3pcf/physics_3pcf.c`; they were half of that. The likelihood
passes the sampled amplitudes to the Map3 model unchanged, and nothing
changes in the two-point code. With `DES_A2_1`, `DES_BTA_1` and
`DES_CT_1` at zero (cases 1, 2, 3 and 6) no row changes:
`data/des_y3_nla_synthetic.datavector` regenerated to within
$`3\times10^{-13}`$ of the tracked file, which was kept. The
measurements of this record were made on core commit `4fe7df1` with
the change as a local modification of that one function. The core's
branch `lowrank_fftlog` carries the three weights of the total from
commit `9fde248`; the last paragraphs of this record give the tests on
its commit `92b2494`.

**Bispectra against the paper's equations.** On twelve triangles with
sides between 0.02 and 0.6 $`h`$/Mpc at $`z=0.5`$, at the case-4
fiducial with `DES_CT_1 = 2.5`, the Map3 model's second-order IA
bispectra divided by the expressions of Eqs. 51, 52, 56 and 62 to 64:

| Vertex weights of the Map3 model | $`\delta\delta E`$ | $`\delta EE`$ | $`EEE`$ |
|---|---|---|---|
| $`C_2`$, $`C_{1\delta}-\tfrac23C_2`$, $`-\tfrac25C_t`$; each of the three terms alone | 0.500000 | 0.500000 | 0.500000 |
| $`2C_2`$, $`2C_{1\delta}-\tfrac43C_2`$, $`-\tfrac45C_t`$; all terms together | $`1\pm3.0\times10^{-7}`$ | $`1\pm6.1\times10^{-7}`$ | $`1\pm9.1\times10^{-7}`$ |

The first row was measured with the earlier weights for the
tidal-torquing, density-weighting and velocity-shear terms separately
(for $`EEE`$, the last two). The second row is
[test_ia_convention.py](test_ia_convention.py); its deviations grow as
one, two and three powers of $`C_1`$, which carries a growth factor read
back from the model's interpolated power. The linear (NLA) vertex needed
no change. The test fails on each of five one-line changes: in
`ia_coefficients`, the tidal-torquing weight back at $`C_2`$ (largest
relative difference 1.7), the density weighting back at
$`b_{\rm TA}C_1`$ (0.11) or the velocity shear back at
$`-\tfrac25C_t`$ (0.47); in the likelihood, `bta` doubled in the Map3
record (the record no longer equals the sampled point), or `ct` doubled
in the call of `ci.velocity_shear_power_rows` (400 $`\xi_\pm`$ rows,
up to $`1.6\times10^{-4}`$).

The tests that pin the Map3 vertices in
[data_vector/test_physics_model.py](data_vector/test_physics_model.py)
follow the weights: the equilateral identity is
$`B_{\delta\delta E}/P^2=-C_2/3-C_{1\delta}`$; the 80-digit evaluation
of the helicity contractions uses the paper's weights and agrees with
the model to $`2\times10^{-12}`$ as before; and the values saved from
fastnc are reproduced, to the $`5\times10^{-11}`$ of that test, with
half of the saved `a2`, `bta` and `ct`, since fastnc's tensor path at
that commit builds the half weights
([EXAMPLE_COMPARE_CODES.ipynb](../EXAMPLE_COMPARE_CODES.ipynb) prints
$`2.2\times10^{-15}`$ and $`1.6\times10^{-15}`$ of the largest saved
value for the two power modes).

**The paper's figures.** Evaluations through the notebook wrappers on
`EXAMPLE_EVALUATE4.yaml`, with every parameter not named at the case-4
fiducial, which is the paper's Table I. "Shipped bins" are the side
bins of [joint_shear.yaml](../likelihood/joint_shear.yaml); "paper
bins" set `sas_theta_min_arcmin: 0.5`, `sas_theta_max_arcmin: 200.0`,
`sas_ntheta: 25` and `sas_theta_lower_cut_arcmin: 0.0` through
`nw.configure(likelihood=...)`.

Change of the 14 arcmin Map3 row, in percent of the NLA row, when one
second-order amplitude is set to 1 on top of
$`a_1=\pm1`$, $`\eta_1=\eta_2=1`$ (Figs. 3 and 4):

| Triplet, $`a_1`$ | Amplitude set to 1 | Shipped bins | Paper bins | Paper's figure |
|---|---|---|---|---|
| 111, $`+1`$ | `DES_A2_1` | +2.19 | +3.30 | +3.4 |
| | `DES_BTA_1` | -1.24 | -1.86 | -1.9 |
| | `DES_CT_1` | +2.03 | +1.96 | +2.05 |
| 111, $`-1`$ | `DES_A2_1` | +2.28 | +3.43 | |
| | `DES_BTA_1` | +1.26 | +1.89 | +1.9 |
| 134, $`+1`$ | `DES_A2_1` | +2.54 | +3.46 | +3.4 |
| | `DES_BTA_1` | -1.33 | -1.82 | -1.8 |
| | `DES_CT_1` | +1.90 | +1.78 | |
| 134, $`-1`$ | `DES_A2_1` | +1.55 | +2.10 | +2.1 |
| | `DES_BTA_1` | +0.81 | +1.10 | +1.1 |

Map3 rows of triplet 111 at 7, 14, 25 and 40 arcmin, in percent of the
row without intrinsic alignment, at the Table I amplitudes (Fig. 7;
`DES_CT_1 = 2.5` in the last model):

| Model | Shipped bins | Paper bins | Paper's figure |
|---|---|---|---|
| NLA | 10.88, 9.28, 8.66, 8.55 | 11.09, 9.39, 8.75, 8.85 | 10.7, 9.0, 8.5, 8.5 |
| TATT minus NLA | 1.10, 1.54, 0.99, -0.79 | 2.42, 2.34, 2.85, 3.50 | 2.3, 2.4, 2.7, 3.5 |
| TATT with velocity shear minus TATT | -1.14, -1.02, -1.21, -1.62 | -1.03, -0.99, -1.13, -1.40 | -1.0, -1.1, -1.1, -1.3 |

Operators of triplet 111 from `nw.map3_components`, as aperture radius
in arcmin times the Map3 contribution, at 7 and 40 arcmin with the
paper bins (Fig. 5):

| Operator | This project | Paper's figure |
|---|---|---|
| Linear alignment | $`5.22\times10^{-10}`$, $`1.09\times10^{-10}`$ | $`5.3\times10^{-10}`$, $`1.1\times10^{-10}`$ |
| Tidal torquing | $`9.70\times10^{-11}`$, $`3.69\times10^{-11}`$ | $`1.05\times10^{-10}`$, $`3.7\times10^{-11}`$ |
| Density weighting | $`1.70\times10^{-11}`$, $`6.5\times10^{-12}`$ | $`1.9\times10^{-11}`$, $`6.6\times10^{-12}`$ |
| Velocity shear | $`-4.85\times10^{-11}`$, $`-1.74\times10^{-11}`$ | $`-5.3\times10^{-11}`$, $`-1.8\times10^{-11}`$ |

With the paper bins the Map3 rows reproduce the paper's figures to the
precision of reading them. With the shipped bins the second-order terms
differ, because the aperture integral then covers the side bins of the
DES Y3 measurement only; that is a difference of estimator, not of
convention. Before the change every second-order entry above was half
its present value.

The $`\xi_\pm`$ rows needed no change. In percent of the row without
intrinsic alignment at the Table I amplitudes (Fig. 8), at
$`\theta`$ = 2.8, 8.9, 22.3, 56 and 223 arcmin: $`\xi_+`$ of pair 11
gives 10.3, 9.6, 10.1, 9.8, 7.0 for NLA and 14.6, 7.2, 4.4, 6.5, 8.1 for
TATT; $`\xi_-`$ of pair 11 gives 25.0, 18.8, 11.1, 2.6, 1.6 for TATT;
$`\xi_+`$ of pair 14 gives 4.6, 0.7, 2.2, 5.5, 5.8 for TATT. These
follow the paper's curves.

**What moved.** At the case-4 fiducial the 80 Map3 rows change by up to
0.74%, and their difference from the NLA rows is 2.000000 times the
earlier one on every row. `data/des_y3_tatt_synthetic.datavector` holds
the new Map3 rows; its 400 $`\xi_\pm`$ rows are the tracked ones,
which this sandbox reproduces to $`1.0\times10^{-5}`$.
[EXAMPLE_IA_COMPONENTS.ipynb](../EXAMPLE_IA_COMPONENTS.ipynb) was
re-executed (4.5 minutes at four threads; sum of the operators against
the total $`3.5\times10^{-15}`$ of the largest row, first four
operators against the likelihood's rows $`4.9\times10^{-15}`$), and the
first section of
[EXAMPLE_COMPARE_CODES.ipynb](../EXAMPLE_COMPARE_CODES.ipynb), whose
later sections need the Git LFS pixel-window file.

The figure numbers of this record, and the Map3 effect size, the
$`\chi^2`$ difference and the Fisher table of the
[velocity-shear record](#velocity_shear), were computed with the
earlier core weights and `a2`, `bta` and `ct` entered doubled in the
Map3 record. That arrangement and the current one (the weights in the
core, the sampled amplitudes in the record) give the same bits for the
case-4 data vector at `DES_CT_1 = 0` and at 2.5 and for the operator
split of `nw.map3_components`, so the numbers were not recomputed.

**Tests.** With the core change built, `test_ia_convention.py`: 1
passed (about 70 s). `test_velocity_shear.py`: 12 passed. Of
`test_nautilus_examples.py`, `test_notebook_wrappers.py`,
`test_joint_input_checks.py`, `test_synthetic_datavectors.py` and
`test_input_contracts.py`, 63 passed and the same nine as in the
[velocity-shear record](#velocity_shear) could not run in the
container. The `data_vector` folder together with
`test_source_grids.py`, `test_bridge_background_analytic.py`,
`test_forecast.py`, `test_bridge_cache.py`,
`test_background_fraction.py`, `test_finite_sign_pair.py`,
`test_fisher_notebook.py`, `test_core_two_point_sequences.py`,
`test_supplied_baseline.py`, `test_bridge_sizes.py` and
`test_inference.py`: 458 passed, 11 skipped and 35 failed, and the
same 35 fail in this container on the unchanged core and project
(none of them among the tests named above; their causes were not
examined beyond four that need BACCOemu).

**On core commit `92b2494`.** The likelihood needs no factor there:
`test_ia_convention.py`, `test_velocity_shear.py`,
`test_notebook_wrappers.py` and `test_synthetic_datavectors.py` give 18
passed. In `ia_coefficients` of that commit the `operator_component`
branch still selects $`C_2`$, $`b_{\rm TA}C_1`$, $`-\tfrac23C_2`$ and
$`-\tfrac25C_t`$, so the operator diagnostics are half of their share
of the total. Of the collection above, 451 passed, 11 skipped and 42
failed: the same 35 as above; the two cases each of
`test_equilateral_operators`,
`test_components_close_after_interpolation_transform_and_aperture` and
`test_native_aperture_decomposition_closure_and_restoration` in
`data_vector/test_physics_model.py`, the first with a largest relative
difference of 0.5; and one case of `test_pixel_window.py` that
passes when run alone. With the four lines of that
branch at the weights of the total, as in the local modification, the
six pass. The stored outputs of
[EXAMPLE_IA_COMPONENTS.ipynb](../EXAMPLE_IA_COMPONENTS.ipynb) come from
that local modification; on `92b2494` its two closure checks were not
run.

**On core commit `45fc8a4`.** The `operator_component` branch selects
the weights of the total (from commit `ace4f57`).
`test_ia_convention.py`, `data_vector/test_physics_model.py`,
`test_synthetic_datavectors.py`, `test_notebook_wrappers.py` and
`test_velocity_shear.py`: 55 passed and 2 failed, the two cases of
`test_radial_projection_and_multipole_definition` that are among the 35
above. `EXAMPLE_EVALUATE3.yaml` and `EXAMPLE_EVALUATE4.yaml` give the
log likelihoods 7124.056851105746 and 7124.056851105559, and the Map3
rows of case 4 equal those of `data/des_y3_tatt_synthetic.datavector`
bit for bit. The aperture-mass notebook was re-executed there and its
note rebuilt: at the TATT point of case 4 the density-weighting and
tidal-torquing operators reach 0.23 and 1.32 percent of the gravity
term of the lowest-redshift triplet (0.12 and 0.70 in the earlier run,
which also used the Takahashi power spectrum), and the derived
$`\sigma_8`$ of case 3 is 0.7848146. `EXAMPLE_FISHER_IA.ipynb` was
re-executed there as well (80 minutes on four cores). Its numbers with
$`w_0,w_a`$ fixed move little: the joint $`(\Omega_m,S_8)`$ figures of
merit are 849 (NLA) and 791 (TATT), against 849 and 783 in the run of
27 November. With free dark energy they move much more, for NLA too:
the two-point $`\sigma(S_8)`$ of NLA is 0.295 against 0.156. The half
weights cannot change an NLA number; which of the changes of the YAML
since that run (HMCode-2020, the explicit CAMB settings) causes this
was not isolated.

On that Linux machine `np.geomspace` gives xi bin edges that differ
from those in the labels of `data/des_y3_moped_compression.npz` by up
to $`6\times10^{-16}`$ of their value, in 18 of the 21 edges, and
cases 1 and 6 stopped with "Compression input labels differ from
selected rows." With `labels_match` of `likelihood/compression.py`,
which accepts a difference of $`10^{-12}`$ in an angle and nothing
else, `EXAMPLE_EVALUATE1.yaml` and `EXAMPLE_EVALUATE6.yaml` give the
log likelihoods 1702.5679469332406 and 1702.577419083066.

**Not established here.** On a core older than `9fde248` every
second-order Map3 term is half its size, and `test_ia_convention.py`
and three tests of `data_vector/test_physics_model.py` fail there.
Which code and inputs
produced the paper's figures was not examined. The following were not
re-executed or rebuilt and hold results computed with the half weights:
the baryonic-feedback note and `EXAMPLE_FISHER_BACCO.ipynb`
(joint numbers at the TATT point), `EXAMPLE_FISHER_ACCURACY.ipynb` and
`EXAMPLE_COMPRESSION.ipynb` (case-4 and case-5 outputs). The case-4 and case-5 rows of the
[EMUL2 route table](#emul2_mead2020) were measured with the half
weights and were not rerun. The pilot compression of case 5 in
`chains/` must be retrained before case 5 is run. Other projects that
use the core's Map3 model were not checked. No run in a Cocoa
installation, no EMUL2 route and no chain.
