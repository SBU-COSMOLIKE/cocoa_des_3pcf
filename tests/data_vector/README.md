# Physical mean, transform and aperture checks

These tests pin the physical bispectra, the angular transforms,
interpolation and both aperture routes against independent references.
Numerical accuracy is measured by the prediction difference

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d.
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, and $`C`$ is the measurement covariance. Numerical settings
pass when $`\Delta\chi^2 < 0.2`$ at every focused point against both the
combined reference and the finer setting, and the combined reference
agrees with the finer setting at every point. Broad ordinary misses are
reported for postprocessing decisions. The hybrid-emulator comparison is advisory:
it reports distances without a pass limit; the other checks assert their
stated conditions.

1. [Running the checks](#running)
2. [What the references measure](#measures)
3. [The aperture reference](#reference)
4. [Physical tables and angular transforms](#physics)
5. [The test files](#files)
6. [Photo-z convention checks](#photoz-conventions)
7. [Comparison with the original codes](#code_comparison)
8. [Numerical accuracy of the joint mean](#joint-numerical-accuracy)
    1. [Controls and coverage](#joint-accuracy-controls)
    2. [Focused, broad and held points](#joint-accuracy-points)
    3. [Running the joint accuracy check](#joint-accuracy-running)
9. [Matter-spectrum emulator accuracy test](#matter-spectrum-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
10. [FoM convergence](#fom-convergence)
    1. [Measured FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
11. [Appendices about test state and numerical settings](#appendix)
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

For the quick accuracy preflight, including the numbered settings,
collection and focused algebra tests, source its launcher:

```bash
source projects/des_3pcf/tests/data_vector/check_end_to_end.sh
```

The appendix's setting-sequence, SIMD and invalid-input checks run as
part of the pytest command above. The preflight prints a pass/fail
summary and writes individual logs under the printed
`chains/data_vector_tests/check-*/` folder; it does not run the
75-point numerical scan.

Pytest lists passed, failed and skipped checks at the end. A skipped
comparison has not been validated. Do not regenerate a reference to
silence an unexplained failure; the appendix
[FAQ](#regenerate) states when the aperture reference may change.

## What the references measure <a name="measures"></a>

Every independent reference in this folder answers one scientific
question about the C implementation:

| Reference | Scientific question |
|---|---|
| Pinned fastnc matter and nineteen IA components | Does the port preserve the upstream formulas, with the second-order IA vertex weights twice the upstream ones? |
| Eighty-digit squeezed-triangle equations | Does stable double-precision geometry retain terms lost by squared-side cancellation? |
| Cartesian Gaussian shear moments | Are the natural-component signs, phases and ordered Fourier legs correct independently of fastnc? |
| Analytic and independently evaluated Mellin transforms | Are FFTLog normalization, Bessel order, taper and radial-bin averaging correct? |
| Pinned aperture kernels and direct complex contractions | Are unequal radii, the reflected triangle, bin measures and component order correct? |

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
file's SHA256 before extracting that method. The radii sit with the
source bins: $`R_1`$ at the far end of $`d_2`$, $`R_2`$ at the far end of
$`d_3`$ and $`R_3`$ at the common vertex. The generator evaluates the
kernel in its vertex order $`(R_3,R_2,R_1)`$ and adds the finite SAS bin
measure in units of $`R_3`$, twice the direct kernel and the factor one
quarter. The factor two is the reflected triangle, which keeps each
radius at its vertex; it is not the mirror sum of fastnc's
`calculateMap3`, which exchanges radii two and three. The file stores
every input coordinate, width and radius, plus its source, method and
NumPy version.

The comparison includes equal and unequal radii, unequal side grids and
nonzero complex weights. Filter 0 has equal radii, so it does not depend
on the vertex order; filters 1 and 2 have unequal radii and test it. The
equal-radius upstream branch uses the simplified Jarvis–Bernstein–Jain
expression, while the C implementation uses the general cyclic formula.
Further checks exercise complex contraction, angular rescaling, changed
coordinates with unchanged array dimensions, noncontiguous notebook
inputs and repeated calls.

Two tests relabel the triangle vertices. In `test_aperture.py`, the
weights of every triangle must follow all six vertex permutations, with
their radii and conjugated components; the test allows only the
conjugation of a reversed orientation and the change of the logarithmic
bin factor $`d_2^2d_3^2`$. In `test_physics_model.py`, a TATT aperture
moment on equal side grids must stay the same, within the tolerance of
its small transform, when the first two source bins move with their
radii; the test checks the full signal and the TATT residual alone. Both
tests check the vertex and leg order only. The finite grid limits the
two sides that meet at the common vertex, so a finite moment need not
equal the unrestricted Fourier integral or keep its full permutation
symmetry.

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
reference records the pinned fastnc source and conventions. Its IA
values come from fastnc's tensor path, which builds each second-order
vertex with half the weight the port uses (`ia_coefficients` in the
core's `physics_3pcf.c`), so the test evaluates the port with half of
the saved `a2`, `bta` and `ct`. Exact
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
numerical guide (`cosmolike/3pcf/NUMERICS.md` in the CosmoLike core)
explains which controls must be refined independently.

## The test files <a name="files"></a>

| Test file | Calculation checked |
|---|---|
| `test_physics_model.py` | Matter fit, the nineteen intrinsic-shape terms, baseline/residual separation, NLA power and aperture normalization against analytic limits and the pinned fastnc reference. |
| `test_physics_model.py` | Squeezed-triangle geometry against eighty-digit, unrearranged Decimal equations. |
| `test_physics_model.py` | Physical IA operators independently and through the aperture integral, including the equilateral torque-to-tensor identity and a TATT aperture moment whose first two legs move with their radii. |
| `test_piecewise_physics.py` | Signed NLA tables against direct radial projections, including a negative projected baseline. |
| `test_piecewise_physics.py` | The signed TATT residual after dividing by the positive equal-side gravitational amplitude. |
| `test_combined_projection_modes.py` | The optional stretched PUV shape coordinate at well-conditioned coarse knots, with direct radial projection as the reference. |
| `test_combined_projection_modes.py` | The mixed angular chart x = log ψ + ψ/s: physical-angle arrays versus interpolation cells, against an independent angular integral. |
| `test_pixel_window.py` | Three-leg pixel-window smoothing, input ownership and its sharp angular support. |
| `test_transform.py` | Angular and FFTLog transforms against NumPy/SciPy Mellin references and direct integration of the coupling integral. |
| `test_transform.py` | Spin phases and normalization against exact polynomial-Gaussian moments of an analytic scalar bispectrum. |
| `test_multipole_lane_invariance.py` | Bitwise ownership of the smallest angular-mode schedules, including the shared M = ±1 inverse transforms. |
| `test_aperture.py` | Finite-grid aperture weights against the pinned external kernel, plus complex multiplication, layout, linearity and vertex permutations. |
| `test_aperture_table.py` | The fixed-table aperture route (`aperture_method: table`) against the FFT route on small NLA and TATT grids: the default and a misspelled method, table rebuilds after a new pixel window, weight or filter count, A/B/A sequences and 1 versus 8 workers bit for bit, the unordered-leg fallback, and a small synthetic sky scored with the DES covariance. |
| `test_aperture_table_focused.py` | Opt-in with `COCOA_TEST_APERTURE_FOCUSED=1`: cases 3 (NLA) and 4 (TATT) with CAMB at the 26 points of the saved w0wa Fisher reference (its center and 25 focused points); table and FFT moments from the same projected grids must give $`\Delta\chi^2 < 0.2`$ at every point. |
| `test_combined_projection_modes.py` | Simultaneous signed-baseline and scaled-residual preparation keeps each GGG table with its source labels. |
| `test_grid_transform_reuse.py` | Which state a reused projected-grid interpolation map may keep, and which changes require a new map. |
| `test_multipole_lane_invariance.py` | Read the same multipole coefficient after adding a query or retaining another Legendre order. |
| `test_multipole_lane_invariance.py` | Keep a projected triplet, angular order, NLA power coordinate or aperture filter while adding a neighboring output. |
| `test_physics_setting_sequences.py` | Notebook state transitions of the physical model compared bit for bit with fresh interpreters. |
| `test_transform_setting_sequences.py` | Long-lived transform/aperture state compared with fresh Python processes. |
| `test_physics_refusal.py` | Unsupported geometry and labels are refused before lossy conversions. |
| `test_transform_refusal.py` | Invalid transform inputs terminate before unaligned reads or FFT calls. |
| `test_feedback.py` | Paired matter feedback responses with exact constant-response predictions and the fixed-quadratic-IA approximation the model declares. |
| `test_baryon_scenarios.py` | Physical feedback preparation and the installed paired BACCO API: normalization, cold/total amplitude, triangle and ordering mistakes. |
| `test_bacco_feedback.py` | The BACCO neutrino closure, continuation and dynamic response cache, with analytic component sums. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the native reader of the prepared source redshifts and compare the cosmic-shear and joint predictions. |
| `test_bihalofit_python.py` | The Python BiHalofit equation against the C code on saved copies of every input, plus quadrature, special-function tails, the explicit background input, block-table layout and cache ownership. |
| `test_bihalofit_python.py` | `baseline_mode: fit`: the exported curves without a four-dimensional table, the recorded fallback to the table for `source_readers` or segmented curves, and the Cobaya theory contract in both modes. |
| `test_bihalofit_python.py` | Very squeezed triangles with a nonzero gap: an 80-digit reconstruction of F2 from each route's own power values bounds the rounding the tree terms amplify. |
| `test_bihalofit_joint.py` | A supplied bispectrum B in a small fixed joint two- and three-point covariance metric: on a finer B table the $`\Delta\chi^2`$ against the archived full vector must fall, and stay below $`5\times10^{-5}`$, while the two-point rows stay bit for bit unchanged. |
| [test_joint_accuracy.py](test_joint_accuracy.py) | Cheap checks of joint point coordinates, isolated controls, the retained-basis metric and its shear–Map3 cross term, MPI row order, all three accuracy gates and the refusal of out-of-date scans. |
| [check_accuracy.py](check_accuracy.py) | The slower numbered-example check: fixed joint draws, isolated native refinements, a combined reference and 75-point scoring. Run it through [run_end_to_end.sh](run_end_to_end.sh). |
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

**Mechanism** (the CosmoLike core README, section "Photo-z convention checks").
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
original codes; the notebook compares against saved JSON references
in this folder that record the source revisions, and the project does
not import or run those codes.

The fastnc implementations are credited to Sunao Sugiyama and Rafael
Heringer Gomes. The `fast_map3.py` in 3pcf_integrator credits Mike
Jarvis and TreeCorr and carries its redistribution notice. The project
distributes no modified copies of those files.

## Numerical accuracy of the joint mean <a name="joint-numerical-accuracy"></a>

The [joint accuracy driver](check_accuracy.py) compares the six numbered
`EXAMPLE_EVALUATE` configurations at fixed cosmology and nuisance draws.
Cases 1–5 fix $`w=-1`$ and $`w_a=0`$; case 6 varies dark energy. The driver
requires each example's CAMB block to use HMCode2020, $`N_\mathrm{eff}=3.046`$,
$`m_\nu=0.06`$ eV, `AccuracyBoost: 1.0`, `k_per_logint: 0` and `kmax: 5.0`.
It keeps the example's BiHalofit producer, dataset, likelihood, priors,
mask, compression and covariance. It writes diagnostics under `chains/`;
no production YAML is changed.

The test evaluates the full native prediction, then applies
`ci.select_joint_data_vector` to each route. Its $`C^{-1}`$ is the inverse
of the *retained joint covariance* returned by the same likelihood. The
driver also retains the shear contribution after applying that same
linear map. It reports the shear, Map3 and signed cross contributions;
only their full joint sum sets the limit. A mixed compression can put
shear and Map3 in the same retained mode, so subtracting two log
likelihoods or separating the covariance into probe blocks would give a
different test.

### Controls and coverage <a name="joint-accuracy-controls"></a>

The native `init_3pcf_accuracy` resolver recognizes **31 keys**, all with
default multiplier one. The table accounts for every key, grouped by
where it enters. The core control guide (`cosmolike/3pcf/README.md` in the CosmoLike core, section "Accuracy controls")
gives the count formulas and the meaning of each stage.

| Role in this check | Native `threepcf_accuracy` keys |
| --- | --- |
| Varied one at a time (10) | The ten controls in the next table |
| Global multipliers, held at example values (2) | `accuracy_boost`, `integration_accuracy_boost` |
| Shared variance tables, held (4) | `variance_mass_boost`, `variance_a_boost`, `variance_radius_boost`, `variance_inverse_boost` |
| Optional paired baryon response, off in these examples; the four axis keys must be one in Cobaya (5) | `feedback_table_boost`, `feedback_z_boost`, `feedback_k_boost`, `feedback_u_boost`, `feedback_v_boost` |
| Direct full-filter aperture route, outside this prepared route (2) | `aperture_ell_boost`, `aperture_phi_boost` |
| Halo profiles and covariance calculation, outside the fixed-mean score (8) | `profile_boost`, `profile_upsample_boost`, `covariance_ell_boost`, `covariance_window_boost`, `covariance_phi_boost`, `covariance_radius_boost`, `covariance_k_boost`, `covariance_mass_boost` |

Each isolated trial multiplies one resolved factor and leaves the other
30 alone. The combined reference uses every multiplier in the middle
column; the finer setting uses every multiplier in the next column.
Together with ordinary, these make 13 settings per case. A multiplier
changes its listed numerical quantity, with the global factors held at
the example's values. These are trial refinements, not measured
recommendations.

| Native key | Reference / isolated multiplier | Finer multiplier | Quantity refined |
| --- | ---: | ---: | --- |
| `xi_ell_boost` | 2 | 3 | Shear Fourier quadrature |
| `xi_theta_boost` | 2 | 3 | Shear within-bin angular quadrature |
| `chi_boost` | 2 | 4 | Gauss-Legendre order of the line-of-sight integral |
| `kernel_boost` | 2 | 3 | Source-window redshift grid |
| `source_boost` | 2 | 3 | Independent uniform source-density grid, when declared |
| `power_table_boost` | 1.5 | 2 | Dense physical-table interpolation ratio |
| `triangle_boost` | 1.25 | 1.5 | Coarse projected triangle coordinates |
| `multipole_boost` | 1.25 | 1.5 | Coarse projected multipole coordinates |
| `angular_boost` | 1.25 | 1.5 | Bispectrum angular quadrature |
| `fft_boost` | 1.25 | 1.5 | Minimum FFT length before angular alignment |

The remaining keys are not covered by the ten trials. The supplied B
table comes from the separate BiHalofit theory block, which has its own
`baseline_boost`, four coarse B axes, `fit_nz`, `table_boost`,
`variance_nodes`, `slope_nodes` and `radius_rtol`. The example uses
`variance_source: local`, so the four native shared-variance multipliers
do not refine that producer. The scan sends no multiplier to the
BiHalofit block either, so the supplied B table needs its
own producer-axis test. The feedback multipliers need the optional BACCO
route. The profile and covariance multipliers concern a newly computed
covariance, whereas this comparison fixes the dataset covariance.

Of the five feedback keys, only `feedback_table_boost` acts in Cobaya: the
likelihood applies it to the dense C reader of the response.
`feedback_z_boost`, `feedback_k_boost`, `feedback_u_boost` and
`feedback_v_boost` refine the coarse response axes only in a direct
`BaccoFeedback.prepare(..., accuracy=...)` call. In Cobaya the likelihood
refuses any of these four with a value other than one. It stops before it
resets the live native model, even with feedback off. To refine the coarse
BACCO grid in Cobaya, set `nz`, `nk`, `nu` and `nv` in
`theory.bacco_bispectrum.response_settings`.

Other resolutions sit outside `threepcf_accuracy`: the likelihood's
`integration_accuracy_ss`, `ell_internal`, `fpt_internal_boost`,
`power_nz`, `power_nk`, `source_nz`, `los_nz`, `kernel_nz`,
`table_boost`, `xi_ell.count` and `xi_theta_count`; the projection's
`nr`, `nu`, `nv`, `np`, `npu_log`, `npu_linear`, `nshape`, `nell`,
`npsi_log`, `npsi_linear`, `npsi`, `nmu_log` and `nmu_linear`; and the
BiHalofit/CAMB settings above. The scan holds their baseline values
fixed. Their resolved node counts can still rise when a scanned
multiplier applies. `projection_settings` also contains physical ranges,
interpolation choices and mode switches; changing those tests a
different calculation. The current examples fix `DES_CT_1=0`, so the
`velocity_shear_nk`, `velocity_shear_nq` and `velocity_shear_nmu` loop
counts are inactive here.

Suggested follow-up checks are an isolated scan of the active fixed
counts (especially `integration_accuracy_ss`, `power_nz`, `power_nk`,
`xi_ell.count`, the projection axes and BiHalofit's four B axes), then
the producer's variance and slope quadratures. The optional BACCO,
shared-variance and nonzero velocity-shear routes need separate point
sets and models before their keys can be judged. No such scan or
selection is recorded in this guide.

### Focused, broad and held points <a name="joint-accuracy-points"></a>

`draw` saves **25 focused and 50 broad** distinct joint draws with seed
10137 and CAMB $`0.6\le\sigma_8\le1`$. The first 25 broad points join
the focused points in `scan`; the other 25 are held for `nmodels`.
The focused points use the bounded Fisher proposal in
[`tests/fisher_reference/w0wa/`](../fisher_reference/w0wa/): 13 inside its
joint 68% region and 12 in the 68%–95% shell. The five ΛCDM cases
condition its $`w`$ and $`w_0+w_a`$ coordinates rather than sampling
new dark-energy parameters. Every point follows the case's active
Cobaya priors. For cases 4 and 5, `DES_A2_1`, `DES_A2_2` and `DES_BTA_1`
come from those priors because the shared Fisher proposal lacks them.
This common proposal is a sampling device, not a case-specific posterior
or a case-specific Fisher convergence result.

Each case uses one saved `points.npz` across all settings and both stages.
The scan compares ordinary and each isolated trial with the combined
reference, then compares ordinary and the reference directly with finer.
Its $`\Delta\chi^2<0.2`$ gate covers every focused ordinary-versus-reference
and ordinary-versus-finer point, and every focused and broad
reference-versus-finer point. The direct ordinary-versus-finer check
matters because two aligned shifts below 0.2 can sum to a shift above
0.2. Isolated-trial errors and broad ordinary misses are advisory;
the driver does **not** select new MCMC or postprocessing settings.
The `nmodels` stage extends all three comparison reports to 75 points, including
the held 25 broad draws. A broad miss alone does not change an MCMC
default. `scan_rank_seconds.txt` and `nmodels_rank_seconds.txt` describe
elapsed work by MPI rank; these timings do not choose settings.

The run stores `settings.yaml`, `points.npz`, prediction and score NPZ
files, and `scan.tsv`/`nmodels.tsv` for point counts, medians, maxima,
misses, worst-row indices, required/advisory flags and pass/fail status.
The score NPZ files hold the four per-point contributions for each
comparison. `settings.yaml` records configured controls before numerical
predictions; its creation is not an accuracy pass. The example, data files,
native extension and sources, BiHalofit theory, metric harness, test code
and Fisher proposal contribute to the input fingerprint. The saved scan
also carries that fingerprint and the exact point-file hash; `nmodels`
refuses out-of-date scan predictions before appending its held rows. Each
executed stage refuses a changed fingerprint; the launcher also refuses
a different case selection on resume. There are
no committed scan outcomes to quote here.

### Running the joint accuracy check <a name="joint-accuracy-running"></a>

From activated `Cocoa/`, set a positive OpenMP count and an MPI rank
count. The sourced launcher sets BLAS to one worker on each rank and
runs `check`, `draw`, `scan` and `nmodels` in order. It defaults to cases
1, 2, 3, 4 and 6. Case 5 requires the external compression chains named
by its example, so request it explicitly.

```bash
export OMP_NUM_THREADS=4
export COCOA_RANKS=2
source projects/des_3pcf/tests/data_vector/run_end_to_end.sh
```

To run only case 5 after its compression input is available:

```bash
source projects/des_3pcf/tests/data_vector/run_end_to_end.sh --case 5
```

The launcher prints the run folder under `projects/des_3pcf/chains/data_vector_tests/`.
Resume that folder with the same case selection:

```bash
source projects/des_3pcf/tests/data_vector/run_end_to_end.sh \
  --resume projects/des_3pcf/chains/data_vector_tests/RUN_NAME
```

**When a check fails.** A failed `scan` or `nmodels` step, for example a
failed accuracy verdict, prints a warning, and the launcher goes on with
the next step and the next case. Any other failed step stops the
launcher.

- `nmodels` still runs after a failed `scan` verdict, because `scan`
  saves `scan_predictions.npz` before it scores the points.
- When `scan` stops before it saves that file, `nmodels` of that case
  cannot run; the launcher records it as failed and goes on.
- A failed step stays unfinished in `progress.txt`, so `--resume` runs
  it again.
- The launcher returns status 1 while any failed step has not passed,
  including failures from before a `--resume`; `summary.txt` lists the
  status of every attempt.

`--with-regression` also runs the data-vector pytest sector;
`--with-fisher` adds the separate
w0wa FoM ladder. Neither option changes the 75-point accuracy protocol.
The [cheap control and metric checks](test_joint_accuracy.py) also run
with the routine pytest command above; they do not measure survey
accuracy. A full scan will require substantially more time than those
checks, and no numerical scan was run to write this guide.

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

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

| Parameter | Range |
| --- | --- |
| Total matter density | $`0.2 < \Omega_m < 0.475`$ |
| Scalar spectral index | $`0.89 \le n_s \le 1.04`$, within the example prior |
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

The December 19 comparison used the [saved CPL reference](../fisher_reference/w0wa/),
two MPI ranks and four OpenMP threads per rank. CAMB used one massive
neutrino at 0.06 eV, `AccuracyBoost: 1.0`, `k_per_logint: 0` and `kmax: 5.0`.
All 75 points passed the emulator support and CAMB $`\sigma_8`$ checks.
Each threshold column counts points with a smaller $`\Delta\chi^2`$.

| Sample | Below 0.2 | Below 0.5 | Below 1 | Below 4 | Median | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Broad](../fisher_reference/w0wa/prior_50.txt) | 44/50 | 45/50 | 46/50 | 48/50 | 0.01298 | 4.67689 |
| [Focused](../fisher_reference/w0wa/focused_25.txt) | 25/25 | 25/25 | 25/25 | 25/25 | 0.00153 | 0.00952 |

Both samples vary cosmology and nuisance parameters jointly. The
[focused selection](../fisher_reference/w0wa/focused_selection.json) uses
the prior-bounded covariance in all 17 coordinates. Thirteen draws are
inside the joint 68% contour and twelve are between 68% and 95%. The
four broad points above 1 remain in the comparison.

**Archived Takahashi run.** The earlier figure and its
[broad](figures/emulator_accuracy_w0wa_broad.txt) and
[focused](figures/emulator_accuracy_w0wa_focused.txt) summaries used
different points and a different nonlinear matter power model. In that
run the focused nuisance parameters were fixed. Open symbols show broad
points and filled symbols show focused points. The solid and dashed
curves enclose 68% and 95% of the earlier bounded Fisher distribution
after marginalizing over nuisance parameters.

![Archived DES 3PCF emulator comparison with Takahashi](figures/emulator_precision_w0wa.png)

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The [frozen CPL inputs](../fisher_reference/w0wa/) record both tables,
numerical settings, mask, priors and ordinary CAMB Fisher geometry. The
run directory keeps the input settings and both model vectors under the
untracked `chains/`.

**Physics guard.** The benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5 and the [FoM screen](#fom-convergence)
refuse the benchmark if its CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file and each difference.

The [saved physics](../fisher_reference/w0wa/reference.json) matches
the benchmark. The [EMUL2 baseline](../baseline_yamls/mcmc/EXAMPLE_EMUL2_MCMC6.yaml)
identifies the example the comparison uses.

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

Use `--plot-only /path/to/run` to redraw a completed result.
`compare_emulator_camb.py` and `check_fom_convergence.py` use the CPL
benchmark in `tests/fisher_reference/w0wa/`; ΛCDM is the plane
$`w_0 = -1`$, $`w_a = 0`$ of the same emulators, so it has no separate
benchmark.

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
The last step, between the two highest rungs, decides the
pass (below 1%).

| Probe | FoM pair | Examples → Fisher setting | Fisher setting → next rung | Last step |
| --- | --- | ---: | ---: | ---: |
| shear + Map3 | $`(w_0,w_a)`$ | | | |
| shear + Map3 | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | |
| shear + Map3 | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | |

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
$`F_0 + \mathrm{diag}(a)`$ directly, rather than relying on the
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

All Fisher derivatives run with both non-Limber early-exit tolerances
set to zero when the interface supports them. This keeps a small
parameter shift from changing where a projection stops. Ordinary
emulator and CAMB comparison vectors use the benchmark tolerances.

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
`fisher/fom_accuracy.tsv` from the joint run, whose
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

## Appendices about test state and numerical settings <a name="appendix"></a>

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
(`7b2336ce37a909bed51f07f32a2a4f096e71b6ce`), its method (the radius
order $`(R_3,R_2,R_1)`$, the bin measure in units of $`R_3`$, twice the
direct kernel and the factor one quarter), every input coordinate,
width and radius, and the NumPy version, and the tests read it without
running fastnc. No generator ships, because this project never imports or
runs the codes it was ported from; the saved file is the only record of
the upstream `_calculateT` values. A changed reference requires an
explained source or convention change; it must not hide a failed C
comparison. The radius order and the radii of the reflected triangle
matter only for unequal radii, so a change of either must leave the
equal-radius filter 0 unchanged bit for bit. The core module keeps the
source notices.
