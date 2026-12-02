# Physical mean, transform and aperture checks

These tests pin the physical bispectra, the angular transforms,
interpolation and both aperture routes against independent references.
Numerical accuracy is measured by the prediction difference

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d.
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, and $`C`$ is the measurement covariance. Numerical settings
pass when $`\Delta\chi^2 < 0.2`$ at every tested point. The
hybrid-emulator comparison is advisory: it reports distances without a
pass limit; every other check asserts its stated condition.

1. [Running the checks](#running)
2. [What the references measure](#measures)
3. [The aperture reference](#reference)
4. [Physical tables and angular transforms](#physics)
5. [The test files](#files)
6. [Photo-z convention checks](#photoz-conventions)
7. [Comparison with the original codes](#code_comparison)
8. [Matter-spectrum emulator accuracy test](#matter-spectrum-emulator-accuracy-test)
    1. [Emulator training range](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Regenerating the saved reference](#fisher_reference_regeneration)
9. [FoM convergence](#fom-convergence)
    1. [Measured FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
10. [Appendix](#appendix)
    1. [FAQ: How do the setting-sequence tests compare a notebook with a fresh process?](#state)
    2. [FAQ: Why do grouped SIMD outputs keep identical bits?](#simd)
    3. [FAQ: How are invalid inputs tested?](#refusals)
    4. [FAQ: How is the aperture reference kept without a generator?](#regenerate)

## Running the checks <a name="running"></a>

Use the [test environment](../README.md#running): BLAS has one thread,
OpenMP has at most four, and only one test process runs at a time. Set the
environment before Python starts; child processes inherit it.

The folder's `conftest.py` loads the project harness
([`../cocoa_test_utils.py`](../cocoa_test_utils.py)) and builds the
shared physical model that the test files reuse, one model per test
file. The test files load the harness by path under the module name
`des_3pcf_cocoa_test_utils`, bound to `u`, and import no other test
file.

**Step :one:**: run from an activated `Cocoa/` directory.

```bash
python -m pytest -q projects/des_3pcf/tests/data_vector
```

Pytest lists passed, failed and skipped checks at the end. A skipped
comparison has not been validated. Do not regenerate a reference to
silence an unexplained failure; the appendix
[FAQ](#regenerate) states when the aperture reference may change.

## What the references measure <a name="measures"></a>

Every independent reference in this folder answers one scientific
question about the C implementation:

| Reference | Scientific question |
|---|---|
| Pinned fastnc matter and nineteen IA components | Does the port preserve the upstream formulas and conventions? |
| Eighty-digit squeezed-triangle equations | Does stable double-precision geometry retain terms lost by squared-side cancellation? |
| Cartesian Gaussian shear moments | Are the natural-component signs, phases and ordered Fourier legs correct independently of fastnc? |
| Analytic and independently evaluated Mellin transforms | Are FFTLog normalization, Bessel order, taper and radial-bin averaging correct? |
| Pinned aperture kernels and direct complex contractions | Are unequal radii, mirrored terms, bin measures and component order correct? |

Source agreement is not an independent proof of a source formula. The
squeezed-triangle checks deliberately use unrearranged equations at
eighty digits, with the exact binary inputs that C receives. They cover
side ratios through $`10^{-12}`$, several opening angles, cyclic
relabelings and common power-of-two rescalings. The matter fit retains
its separate source-root accuracy allowance; the geometry tests do not
relax that comparison.

One pinned IA entry describes an intended 3:4:5 triangle and vanishes
analytically. The reference and port can give different signs to its
tiny floating-point remainder. That entry is checked against its
unsubtracted vertex amplitude times a roundoff bound. Every other pinned
IA entry keeps its original tolerance. This is different from increasing
a whole-array absolute tolerance until a discrepancy disappears.

## The aperture reference <a name="reference"></a>

The saved [reference weights](reference_aperture_weights.json) come from
the `_calculateT` method in fastnc commit
`7b2336ce37a909bed51f07f32a2a4f096e71b6ce`. The generator verifies the source
file's SHA256 before extracting that method. It adds the finite SAS bin
measure, mirrored-radius sum and factor one quarter. The file stores every
input coordinate, width and radius, plus its source and NumPy version.

The comparison includes equal and unequal radii, unequal side grids and
nonzero complex weights. The equal-radius upstream branch uses the
simplified Jarvis–Bernstein–Jain expression, while the C implementation
uses the general cyclic formula. Further checks exercise complex
contraction, angular rescaling, changed coordinates with unchanged array
dimensions, noncontiguous notebook inputs and repeated calls.

The reference tolerance is $`2\times10^{-12}`$ relative with an absolute
floor $`2\times10^{-15}`$. This permits rounding differences between the
complex arithmetic expressions while detecting normalization and phase
errors. It is not a survey likelihood tolerance. The stored reference is
never regenerated by the tests, and no generator ships; the appendix
[FAQ: How is the aperture reference kept without a generator?](#regenerate)
explains what the saved reference checks.

## Physical tables and angular transforms <a name="physics"></a>

The physical references pin the matter fit, all nineteen active
intrinsic-shape terms, the projected baseline/residual separation, the
NLA power and the full-filter aperture normalization. The saved physical
reference records the pinned fastnc source and conventions. Exact
source-reader comparisons stay separate from the production
uniform-table refinement.

The uniform-table refinement is compared with direct physical evaluation
at off-node triangles, ordered unequal legs, and squeezed and nearly
flattened limits, including the signed residuals. Near a zero crossing
the error is measured against a physical amplitude scale instead of
dividing by a vanishing answer.

Each transform check has an independent reference:

| Checked calculation | Independent reference |
|---|---|
| Angular coupling | Direct integration of its defining integral |
| Two-Bessel transforms | Analytic and independently evaluated Mellin transforms |
| Shear rotations | Cartesian Gaussian moments |
| Gamma recurrence at high order, including orders 97 and 103 | Direct complex log-Gamma values |

Unequal ordered TATT legs exercise both signs of angular mode. Selected
output bins, padding, radial-bin averaging, windows, array ownership and
worker counts have separate checks in the files below.

These tests establish the tested formulas and numerical transformations.
They do not fix a universal number of angular modes, Fourier nodes or
triangle samples for DES. The
[numerical guide](../../../../external_modules/code/cosmolike_core/cosmolike/3pcf/NUMERICS.md)
explains which controls must be refined independently.

## The test files <a name="files"></a>

| Test file | Calculation checked |
|---|---|
| `test_physics_model.py` | Matter fit, the nineteen intrinsic-shape terms, baseline/residual separation, NLA power and aperture normalization against analytic limits and the pinned fastnc reference. |
| `test_physics_squeezed.py` | Squeezed-triangle geometry against eighty-digit, unrearranged Decimal equations. |
| `test_ia_components.py` | Physical IA operators independently and through the aperture integral, including the equilateral torque-to-tensor identity. |
| `test_signed_baseline.py` | Signed NLA tables against direct radial projections, including a negative projected baseline. |
| `test_residual_scaling.py` | The signed TATT residual after dividing by the positive equal-side gravitational amplitude. |
| `test_shape_stretch.py` | The optional stretched PUV shape coordinate at well-conditioned coarse knots, with direct radial projection as the reference. |
| `test_mixed_psi_coordinate.py` | The mixed angular chart x = log ψ + ψ/s: physical-angle arrays versus interpolation cells, against an independent angular integral. |
| `test_pixel_window.py` | Three-leg pixel-window smoothing, input ownership and its sharp angular support. |
| `test_transform.py` | Angular and FFTLog transforms against NumPy/SciPy Mellin references and direct integration of the coupling integral. |
| `test_transform_physics.py` | Spin phases and normalization against exact polynomial-Gaussian moments of an analytic scalar bispectrum. |
| `test_transform_mode_schedule.py` | Bitwise ownership of the smallest angular-mode schedules, including the shared M = ±1 inverse transforms. |
| `test_aperture.py` | Finite-grid aperture weights against the pinned external kernel, plus complex multiplication, layout and linearity. |
| `test_combined_projection_modes.py` | Simultaneous signed-baseline and scaled-residual preparation keeps each GGG table with its source labels. |
| `test_grid_transform_reuse.py` | Which state a reused projected-grid interpolation map may keep, and which changes require a new map. |
| `test_multipole_lane_invariance.py` | Read the same multipole coefficient after adding a query or retaining another Legendre order. |
| `test_physics_lane_invariance.py` | Keep a projected triplet, angular order, NLA power coordinate or aperture filter while adding a neighboring output. |
| `test_physics_setting_sequences.py` | Notebook state transitions of the physical model compared bit for bit with fresh interpreters. |
| `test_transform_setting_sequences.py` | Long-lived transform/aperture state compared with fresh Python processes. |
| `test_physics_refusal.py` | Unsupported geometry and labels are refused before lossy conversions. |
| `test_transform_refusal.py` | Invalid transform inputs terminate before unaligned reads or FFT calls. |
| `test_feedback.py` | Paired matter feedback responses with exact constant-response predictions and the fixed-quadratic-IA approximation the model declares. |
| `test_baryon_scenarios.py` | Physical feedback preparation and the installed paired BACCO API: normalization, cold/total amplitude, triangle and ordering mistakes. |
| `test_bacco_feedback.py` | The BACCO neutrino closure, continuation and dynamic response cache, with analytic component sums. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the native reader of the prepared source redshifts and compare the cosmic-shear and joint predictions. |
| `test_bihalofit_python.py` | The Python BiHalofit equation against the C code on saved copies of every input, plus quadrature, special-function tails, the explicit background input, block-table layout and cache ownership. |
| `test_bihalofit_squeezed.py` | Very squeezed triangles with a nonzero gap: an 80-digit reconstruction of F2 from each route's own power values bounds the rounding the tree terms amplify. |
| `test_bihalofit_joint.py` | A supplied bispectrum B in a small fixed joint two- and three-point covariance metric: on a finer B table the $`\Delta\chi^2`$ against the archived full vector must fall, and stay below $`5\times10^{-5}`$, while the two-point rows stay bit for bit unchanged. |
| `test_piecewise_physics.py` | Power interpolation at the joins of the redshift grid pieces, on an analytic spectrum, with the Python and native piecewise growth preparation compared. |
| [test_emul2.py](test_emul2.py) | The pytest entry point of the [matter-spectrum emulator accuracy test](#matter-spectrum-emulator-accuracy-test), plus its joint-metric checks on a toy covariance. |

The lane-invariance pair tests whether the numerical answer depends on
how unrelated outputs are grouped for SIMD. A SIMD (single instruction,
multiple data) instruction computes several outputs at once, each in its
own "lane"; outputs left over at the end of a batch go through a scalar
"tail" loop. Each comparison preserves
the physical nodes and weights; only the output request changes, and the
result is required to match bitwise, including signed zero. The NLA
cases also pair a valid interpolation coordinate with an extrapolated
coordinate; the valid read must retain the same arithmetic. These are
rounding and indexing checks; changing integration resolution would
require an accuracy comparison instead of bitwise equality. The appendix
[FAQ: Why do grouped SIMD outputs keep identical bits?](#simd)
explains the compiler mechanism.

## Photo-z convention checks <a name="photoz-conventions"></a>

[**Mechanism**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz).
The source redshift file gives bin midpoints. The likelihood uses
shape-preserving cubic interpolation (PCHIP) to reconstruct the shifted
curves on a uniform 9,601-point grid. The cosmic-shear projection reads
this grid with the native linear interpolator and treats its redshifts
as sample points. Map3 uses the reconstructed grid directly.

The test uses the uncompressed joint vector at the fiducial point of
`EXAMPLE_EVALUATE3.yaml`. It changes the native cosmic-shear reader to a
cubic spline, Steffen interpolation or a left-edge reading. The
reconstructed curves and all 80 Map3 entries must remain identical.
Restoring the default after each change
must reproduce the joint vector bit for bit. The test measures
$`\Delta\chi^2`$ using the marginal covariance of the 400 shear entries,
then using the full 480-entry covariance including the shear–Map3
correlations.

| Native reader change | Shear $`\Delta\chi^2`$ | Joint $`\Delta\chi^2`$ |
| --- | ---: | ---: |
| Cubic spline | $`1.8\times10^{-9}`$ | $`2.8\times10^{-9}`$ |
| Steffen | $`2.3\times10^{-9}`$ | $`3.6\times10^{-9}`$ |
| Left edges | $`8\times10^{-4}`$ | $`1.3\times10^{-3}`$ |

The left-edge interpretation moves the native samples by half a grid
interval and produces the largest difference. All three alternatives stay
far below the numerical target $`\Delta\chi^2 < 0.2`$; on the dense
9,601-point grid, half a grid interval is a very small redshift shift.

Run from the activated `Cocoa/` directory.

**Step :one:** Set the thread counts.

- Linux

      export OMP_NUM_THREADS=1 COCOA_TEST_OMP_THREADS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=1 COCOA_TEST_OMP_THREADS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

BLAS loads with the one-thread cap. The prediction requests two native
OpenMP threads.

**Step :two:** Run the photo-z check.

```bash
python -m pytest -s projects/des_3pcf/tests/data_vector/test_photoz_conventions.py
```

## Comparison with the original codes <a name="code_comparison"></a>

The committed notebook outputs of
[EXAMPLE_COMPARE_CODES.ipynb](../../EXAMPLE_COMPARE_CODES.ipynb) use one
OpenMP worker, one thread for every BLAS library, and this transform
configuration:

    nfft: 32            # Fourier grid points
    lmax: 3             # Legendre truncation
    mmax: 5             # angular Fourier truncation
    opening angles: 7

The full-array diagnostics below belong to that configuration; the
smaller automated comparison tests in this folder keep their own
16-point values. Each value is a dimensionless maximum scaled
difference, not a percentage or a forecast error budget.

| Comparison | Maximum scaled difference | Interpretation |
| --- | ---: | --- |
| TATT untapered two-Bessel transform | 1.36e-14 | Matching finite operator |
| Main tapered two-Bessel transform | 1.47e-14 | Matching corrected operator |
| TATT angular-coupling table | 2.44e-4 | Demonstrated source rectangle bias |
| Natural components, matching 200-node interpolation | 4.34e-4 | Source integration bias remains |
| Natural components, exact C coupling | 3.37e-3 | Different interpolation rule |
| Equal-filter aperture integral | 1.16e-15 | Matching finite operator |
| Unequal-filter aperture integral | 7.58e-1 | Expected original branch error |
| Stored matter reference | 6.43e-6 | Includes the source fit's root error |
| Stored IA, linear-power prescription | 4.25e-15 | Saved reference, all 19 terms |
| Stored IA, nonlinear-power prescription | 1.69e-15 | Saved reference, all 19 terms |

The notebook keeps these cells with their outputs, including all five
figures. The measurements above were produced by live execution of the
original codes; the current notebook compares against saved JSON
references in this folder that record the source revisions, and the
project no longer imports or runs those codes.

The fastnc implementations are credited to Sunao Sugiyama and Rafael
Heringer Gomes. The `fast_map3.py` in 3pcf_integrator credits Mike
Jarvis and TreeCorr and carries its redistribution notice. The retired
live-execution route imported those files from local checkouts and
distributed no modified copies; it is kept in Git history.

The retired `tests/test_code_comparison.py`, kept in Git history,
checked source-hash refusal, missing-source reporting, thread settings
and real execution of the available original files, with equal-filter
agreement and a required unequal-filter difference. It retired with the
live-execution route; the comparison with saved reference files lives
in the notebook.

## Matter-spectrum emulator accuracy test <a name="matter-spectrum-emulator-accuracy-test"></a>

<a name="hybrid-emulator-accuracy-test"></a>

**Advisory:** this check measures emulator accuracy; it does not require
every tested cosmology to pass a numerical-convergence tolerance. It
reports large finite $`\Delta\chi^2`$ values and failed evaluations
separately. Missing CAMB reference predictions or no valid comparisons
still cause a test failure.

**Mechanism.** Evaluate CAMB and the EMUL2 candidate at the same saved
cosmologies and nuisance values. The candidate supplies its own
expansion, $`\sigma_8`$ and matter power (the full EMUL2 route);
`--matter-power-only` runs a diagnostic, never a pass/fail, that
emulates the matter power alone and keeps CAMB for the background.
Score the prediction differences with $`\Delta\chi^2`$, using the
benchmark mask and covariance.

The observed joint vector contains 16 MOPED shear modes and 80 Map3
measurements. The likelihood requests linear cold power. For CPL, the
candidate rescales Eisenstein–Hu growth by the square root of the ratio
of linear power in the CPL cosmology to its matched ΛCDM cosmology at
$`k=0.05\,\mathrm{Mpc}^{-1}`$.

### Emulator training range <a name="emulator_training_range"></a>

| Parameter | Range |
| --- | --- |
| Total matter density | $`0.2 < \Omega_m < 0.5`$ |
| Primordial amplitude | $`1 < 10^9 A_s \leq 3.5`$ |
| Hubble constant | $`H_0 < 85`$ km/s/Mpc |
| Dark energy today | $`w_0 > -2`$ |
| Dark energy at early times | $`w_0 + w_a < -0.4`$ |
| Physical baryon density | $`\Omega_b (H_0/100)^2 < 0.035`$ |

The CPL benchmark also carries the support caps of the EMUL2 examples, and
the test folds them into the same box:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The Fisher matrix, its bounded samples, the contours and the focused
points therefore stay inside the emulator range. Other sampled
coordinates retain the project priors. A supplied point table with a row
outside the box, caps included, is refused. Rows outside the other EMUL2
support cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, are
listed as not scored; random and focused draws outside them are drawn
again.

### Saved comparison figures <a name="emulator_figures"></a>

The saved model tables intersect these limits with the project priors.
Three of the 50 broad points, and none of the 25 focused points, have
spectral-index values beyond the range recorded by the installed
emulators' training-data scaling files; these are extrapolation checks.

CAMB uses one massive neutrino at 0.06 eV, `AccuracyBoost: 1.0`,
`k_per_logint: 0` and `kmax: 5.0`.
The broad table provides cosmological and nuisance coordinates. The focused
table holds nuisances at the benchmark fiducial.

The plot shows 50 broad draws as open symbols and 25 focused draws as filled
symbols. Solid and dashed curves enclose 68% and 95% of the saved bounded,
nuisance-marginalized Fisher distribution.

![DES 3PCF - Joint 2PCF + Map³](figures/emulator_precision_w0wa.png)

> [!NOTE]
> Pending (regeneration): the figure, the counts and the maxima below come
> from a run on the saved tables at Halofit `takahashi`, the CAMB block the
> CPL benchmark carried for that run.

The counts below give, for each saved table, how many points fall under
each $`\Delta\chi^2`$ threshold; every comparison gave a finite value.
They are quoted from the committed
[broad summary](figures/emulator_accuracy_w0wa_broad.txt) and
[focused summary](figures/emulator_accuracy_w0wa_focused.txt), verbatim
copies of the summaries of the 25 November 2026 CPL benchmark run (two
MPI ranks with four OpenMP threads each, the saved `w0wa` benchmark).

| Case | $`\Delta\chi^2<0.2`$ | $`<0.5`$ | $`<1`$ | $`<4`$ | Nonfinite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Broad (50) | 39 | 40 | 42 | 43 | 0 |
| Focused (25) | 25 | 25 | 25 | 25 | 0 |

The broad maximum was $`\Delta\chi^2=27417.0086`$ at draw 43 of
[the broad table](../fisher_reference/w0wa/prior_50.txt)
($`w_0=-0.975`$, $`w_a=-1.114`$, $`\Omega_m=0.420`$). The largest
focused distance was $`\Delta\chi^2=0.0107364756`$.

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The [frozen CPL inputs](../fisher_reference/w0wa/) record both tables,
numerical settings, mask, priors and ordinary CAMB Fisher geometry. The
run directory keeps the input settings and both model vectors under the
untracked `chains/`.

**Physics guard.** The benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse the benchmark if its
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

> [!NOTE]
> The saved reference in `tests/fisher_reference/w0wa/` records no
> physics, and its broad table holds points with $`n_s > 1.0625`$.
> E5 refuses it, with or without `--no-fisher`, until it is
> regenerated; see
> [Regenerating the saved reference](#fisher_reference_regeneration).

### Running the comparison <a name="emulator_running"></a>

The pytest entry is test E5 of `test_emul2.py` (E5 is the name the Cocoa
projects share for this hybrid-emulator study). It treats large prediction
errors as advisory. Missing CAMB predictions or absence of any valid
candidate comparison fail the test. Run from activated Cocoa.

```bash
python -m pytest projects/des_3pcf/tests/data_vector/test_emul2.py -k e5
```

For MPI, run from the main `Cocoa/` directory with the environment activated.

**Step :one:** Set four OpenMP threads and one BLAS thread per rank.
<a name="four_threads"></a>

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Run the comparison with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/des_3pcf/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_3pcf/tests/compare_emulator_camb.py --mpi --advisory

Use `--plot-only /path/to/run` to redraw a completed result. The
[archived ΛCDM figure](figures/emulator_precision.png), its committed
[broad](figures/emulator_accuracy_broad.txt) and
[focused](figures/emulator_accuracy_focused.txt) summaries (verbatim
from the 25 November 2026 ΛCDM benchmark run) and
[its benchmark inputs](../fisher_reference/) record the same comparison
for a ΛCDM benchmark. No test or driver reads that folder:
`compare_emulator_camb.py` and `check_fom_convergence.py` use the CPL
benchmark in `tests/fisher_reference/w0wa/`.

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of the CPL benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables anew:

| Table | How the run draws it |
| --- | --- |
| `prior_50.txt` | 50 uniform draws, seed 137, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25.txt` | 25 draws from the bounded samples of the new Fisher matrix, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables; only this
run replaces them.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The command below uses the macOS
launcher; on Linux, use the `mpirun` options of that section.

**Step :one:** Compute a candidate reference.

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_3pcf/tests/check_fom_convergence.py --mpi \
        --save-fisher-contours \
        --output projects/des_3pcf/chains/fisher_reference_candidate/w0wa

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step :two:** Review the candidate's tables and contours, then replace
the files of `tests/fisher_reference/w0wa/` with them.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** The candidate Fisher
setting is the first joint rung of the `--ladder` run:

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| Map3 `triangle_boost` | 1 | 1.25 |
| CAMB `AccuracyBoost` | 1 | 2 |
| CAMB `k_per_logint` | 0 (CAMB's own spacing) | 50 |

**How it differs from the examples.** The candidate Fisher setting
raises the CosmoLike controls, the Map3 triangle grid and CAMB together
(CAMB `AccuracyBoost` 1 → 2 and `k_per_logint` 0, CAMB's own spacing, →
50). This likelihood is Limber only, so it has no non-Limber early exit
to turn off.

### Measured FoM changes along the ladder <a name="fom_ladder_results"></a>

The ladder gives three FoM targets from one Fisher matrix:
$`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$ with $`w_0,w_a`$ marginalized;
and $`(10^9 A_s,\Omega_m)`$ in ΛCDM, with $`w_0=-1`$, $`w_a=0`$ fixed.
The column "MCMC settings as run → Fisher setting" compares the full
Fisher matrix at the MCMC settings exactly as an MCMC uses them with the
Fisher setting: it is the test of whether the MCMC settings are enough
for Fisher. The last step, between the two highest rungs, decides the
pass (below 1%).

| Probe | FoM pair | MCMC settings as run → Fisher setting | Examples → Fisher setting | Fisher setting → next rung | Last step |
| --- | --- | ---: | ---: | ---: | ---: |
| shear + Map3 | $`(w_0,w_a)`$ | | | | |
| shear + Map3 | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | | |
| shear + Map3 | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | | |

> [!NOTE]
> Every value cell of this table awaits the ladder run on the HMCode2020
> benchmark.

Fisher matrices never use the MCMC example settings as they are: the
accuracy controls, CAMB included, are raised to the Fisher setting. The
ladder raises CAMB and CosmoLike together, so it will not separate
CAMB's own share. The ladder run is pending, so no row is measured yet.
The [Fisher accuracy study](../studies/fisher_accuracy_validation.md)
has not yet accepted any setting as numerically converged: its
derivative steps and triangle grid still move the forecast.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
$`w_0`$ and $`w_a`$ after the nuisance parameters are allowed to vary.
It is the inverse area scale $`1/\sqrt{\det S_{ww}}`$ of the
marginalized forecast, where $`S`$ is the forecast parameter covariance
defined below and $`w`$ denotes the dark-energy pair. Gaussian priors
are included in the Fisher matrix, and prior bounds limit the stencil
positions. The example samples $`w_0`$ and $`w_0+w_a`$; this change of
variables has unit Jacobian determinant, so the ellipse area and the FoM
are the same.

All derivatives use a five-point stencil with a 2.5% relative step,
shortened near a prior boundary so that the stencil stays inside the
prior. A parameter whose fiducial value is zero uses its specified
absolute step or one tenth of its proposal width.

**Mechanism.** Compute all data-vector derivatives at the ordinary
settings. At higher accuracy, recompute only the derivatives expected to
contribute most to the numerical noise in the forecast. Use their
measured noise to estimate the fractional change in FoM at each
refinement.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision
$`P`$, the baseline calculation gives

```math
F_0=D^{\mathsf T}C^{-1}D+P,\qquad
S=F_0^{-1},\qquad
\mathrm{FoM}=[\det S_{ww}]^{-1/2}.
```

Here $`w`$ denotes the dark-energy pair; taking its 2×2 block from the
**full inverse** $`S`$ includes the marginalization over the other
parameters.

The numerical-noise model assumes centered, uncorrelated errors and
assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathsf T}C^{-1}e_j\rangle`$ to derivative $`j`$,
where $`e_j`$ is the derivative error. To first order the FoM then
changes by $`\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$
and $`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that
variance shared with the dark-energy pair. Noise therefore matters most
in the derivatives with large weights $`R_j^2\sigma_j^2`$. Fourth
differences of the model evaluations estimate $`a_j`$ at the fixed
parameter spacing: for a smooth prediction the fourth difference nearly
cancels, so what remains is mostly numerical jitter. The test refines
only the selected influential derivatives at each higher-accuracy
setting.

The reported estimate evaluates the small matrices
$`F_0 + \operatorname{diag}(a)`$ directly, rather than relying on the
first-order expansion above. For a setting $`q`$ relative to the
baseline setting 0, it uses

```math
\frac{\widehat{\mathrm{FoM}}_q}{\widehat{\mathrm{FoM}}_0}
=
\frac{\mathrm{FoM}[F_0+\mathrm{diag}(a^{(q)})]}
     {\mathrm{FoM}[F_0+\mathrm{diag}(a^{(0)})]}.
```

Only the baseline needs every model derivative. The other settings reuse
$`F_0`$ and measure the selected $`a_j`$ values. Both sides of the ratio
use the same selected derivatives; $`F_0`$ itself need not be
noise-free. This estimates convergence under the diagonal-noise model;
it does not establish the absolute FoM accuracy, and it does not measure
noise in the omitted derivatives or smooth shifts of any derivative. The
[Fisher accuracy study](../studies/fisher_accuracy_validation.md) found,
with uncompressed NLA vectors, a −6.7% FoM shift from replacing four
derivative columns at triangle boost 1.5 while the fourth-difference
estimate for those columns was $`+1.7\times10^{-3}`$%: smooth derivative
changes can move the FoM even when the numerical jitter estimate is
small.

### Quick screen <a name="fom_quick_screen"></a>

Higher and Highest raise only the Map3 triangle boost;
every CAMB, two-point and CosmoLike setting is held at the values of
[the saved CPL benchmark](../fisher_reference/w0wa/benchmark.yaml), and
CAMB supplies the cold-matter spectrum for that benchmark. The benchmark
sets `k_per_logint: 0`, which asks CAMB for its own optimized, irregular
k spacing, `AccuracyBoost: 1.0` and CAMB `kmax` 5 Mpc⁻¹. Highest+1
raises the triangle boost again and also sets the CosmoLike and CAMB controls to the floors of the
shared screen. The screen passes when the estimated FoM change between
the last two settings (Highest → Highest+1) is below 1% for each of the
three targets of the Result block.

Right after Default, the screen (and every `--ladder` run) reports
"MCMC (as run)": the full Fisher matrix at the example settings as an
MCMC runs them. This interface has no non-Limber early exit, so the row
is the Default calculation, not recomputed, and the row says so.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| Map3 `triangle_boost` | 1 | 1.25 | 1.5 | 1.75 |
| CosmoLike `accuracyboost` | 1 | 1 | 1 | 4 |
| CosmoLike `integration_accuracy` | 0 | 0 | 0 | 3 |
| CAMB `AccuracyBoost` | 1 | 1 | 1 | 4 |
| CAMB `k_per_logint` | 0 | 0 | 0 | 100 |

The entries below are estimated FoM changes between successive
settings, quoted from the committed
[FoM record](figures/fom_accuracy.tsv): a verbatim copy of
`fisher/fom_accuracy.tsv` from the 25 November 2026 joint run, whose
stages `default_accuracy`, `refined_accuracy` and
`confirmation_accuracy` are this table's default, higher and highest.

> [!NOTE]
> Pending (regeneration): the run below used the CPL benchmark at Halofit
> `takahashi`.

| Likelihood | Default → higher | Higher → highest |
| --- | ---: | ---: |
| Joint cosmic shear and Map3 | $`+3.8\times10^{-4}`$% | $`+1.0\times10^{-3}`$% |

The record has no Highest+1 setting; it shows that raising the triangle
boost alone changes the estimated FoM by much less than 1%.

### Running the FoM checks <a name="fom_running"></a>

Run from the main `Cocoa/` directory with the Cocoa environment
activated and the [four-thread settings](#four_threads), applied per MPI
rank.

**Step :one:** Run the check with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/des_3pcf/tests/check_fom_convergence.py --mpi

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_3pcf/tests/check_fom_convergence.py --mpi

The run directory contains `fisher/fom_accuracy.tsv`, the effective
settings, and the measured and omitted columns.

**Step :two:** Run the ladders behind the Result block, one per probe,
with fresh `--output` folders. Each run writes its rung table to
`fisher/fom_accuracy.tsv`. The commands below use the macOS launcher; on
Linux, use the `mpirun` options of Step :one:.

- shear + Map3

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/des_3pcf/tests/check_fom_convergence.py --mpi \
        --ladder joint \
        --output projects/des_3pcf/chains/fom_ladder/joint

## Appendix <a name="appendix"></a>

## :interrobang: FAQ: How do the setting-sequence tests compare a notebook with a fresh process? <a name="state"></a>

A reused object is compared with a separate process configured directly
at the requested state. The setting-sequence files of this folder and of
`../covariance/` hold these references. They grow and shrink dimensions,
change coordinates without changing sizes, interleave models they keep
alive, restore earlier settings and mutate caller or returned arrays.
Identical operations require identical float64 bits.

The project checks also change IA parameters, source shifts, calibration,
physical-table settings and global/stage accuracy controls behind the
outer Fisher cache. Changing a count must affect the intended stage
before its invalidation test can be considered informative. The ordinary
two-point bridge restores the state it declares after raw notebook calls and
refuses partial edits to its prepared settings.

## :interrobang: FAQ: Why do grouped SIMD outputs keep identical bits? <a name="simd"></a>

Strict floating-point flags alone do not remove one compiler
distinction: a scalar multiply-add can round once while explicit SIMD
products and sums round separately. The affected covariance and
multipole tails therefore use local rounding boundaries, so a value
computed in a vector lane and the same value computed in a scalar tail
round identically. Covariance tests add zero-measure nodes; multipole
tests append an unused query or keep one more Legendre order. These
operations move an existing output between scalar and vector paths
without changing its equation, and the outputs must retain identical
bits.

The physical projection checks apply the same criterion to
source-triplet, direct-multipole, NLA power and aperture-filter batches.
Both adapters and both power-reader conventions are exercised;
quadrature weights and nodes remain fixed in each comparison.

## :interrobang: FAQ: How are invalid inputs tested? <a name="refusals"></a>

Workspace dimensions enter checked `size_t` multiplication before
allocation. Notebook integer source labels are checked before conversion
to int32, so fractional values cannot be truncated into apparently valid
bin labels. Malformed-input tests require the intended diagnostic and
exit status in a child process; a loader failure or unrelated traceback
cannot pass them.

## :interrobang: FAQ: How is the aperture reference kept without a generator? <a name="regenerate"></a>

The frozen [reference weights](reference_aperture_weights.json) are the
reference. The file records its source commit
(`7b2336ce37a909bed51f07f32a2a4f096e71b6ce`), every input coordinate,
width and radius, and the NumPy version, and the tests read it without
running fastnc. No generator ships, because this project never imports or
runs the codes it was ported from; the saved file is the only record of
the upstream `_calculateT` values. A changed reference requires an
explained source or convention change; it must not hide a failed C
comparison. The core module keeps the source notices.
