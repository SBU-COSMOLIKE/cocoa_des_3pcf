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
