DESIGN RECORD. Read before generating, measuring or analyzing GPTG
simulation maps, changing an ensemble or its scripts, or editing the
campaign's notes and notebooks. The standing rules are in SKILL.md,
"Map campaign: standing rules"; measured evidence is under
`tests/gptg_pilot/`.

# The point-transformed Gaussian (GPTG) map campaign

## 1. The model and its limits

`notes/gptg_simulations/` holds the undergraduate teaching note, its
executable notebook and the plain research scripts for Zhong et al.,
arXiv:2411.04759. The fit uses 32 supplied maps and produces four-bin
NSIDE512 maps with multipoles through 1024, saved under ignored
`chains/` folders. BLAS stays one; honor the user's current limit for
ducc0 native threads (large runs use eight). This is our
implementation, not an author-provided calibration. Compact
measurements, parameters and test results live under
`tests/gptg_pilot/`.

The fit uses a masked/noisy/smoothed convergence proxy and approximate
(E-minus-B)/fsky spectra, with explicit positive-semidefinite
adjustments. Noise is constant independent Gaussian per
pixel/source/component, estimated from high-ell masked B power. These
approximations and the unresolved producer conventions prevent
claiming a validated DES covariance. Source-bin-two uses the paper's
b = 0 family because the first unrestricted fit was nonmonotone. Never
normalize individual maps by their measured mean or variance. Preserve
map fluctuations and record finite harmonic projection and noise
assumptions.

The measurement scripts record 16 same-source raw moments for the
all-map comparison, and 60 raw/noise-corrected tomographic moments at
the two radii. These are fixed-center coarse diagnostics, not the
published finite-triangle catalogue estimator. Shape-noise subtraction
of aperture products is distinct from correcting powers of a noisy
sample covariance in PME.

The sixth-order empirical test treats all 64 saved measurement vectors
as a fixed discrete population and resamples with replacement. This
establishes conditional algebra tests, not additional independent
N-body skies. It uses known discrete-population covariance
(denominator 64) and ordinary sample covariances (denominator N-1).
Keep both polynomial-target and exact-inverse errors, and report when
higher order worsens RMS. More synthetic maps reduce sampling error
for the fitted model, not its calibration uncertainty or missing
physical correlations. Do not present raw array file counts as a known
count of independent cosmological realizations. Finite-population
resampling of saved vectors is a statistical control, not new
independent skies.

## 2. Storage and compute precision

Maps are stored float32 with float64 arithmetic (the standing rule).
The 64-map storage check at NSIDE512 and 30/60-arcminute apertures
found the covariance-weighted vector, variance and eigendirection
changes negligible for the tested use
(`tests/gptg_pilot/float32_storage_check.txt`). Keep the original
float64 pilot only as a small precision-test reference; new ensembles
use float32. Repeat the storage comparison when resolution, dynamic
range or observables change substantially; compare differences in
covariance-weighted units and matrix directions, because relative
errors of near-zero cubic moments are misleading.

Float32 file storage does not by itself validate float32 computation.
The computation tests and their records are under
`notes/gptg_simulations/` and `tests/gptg_pilot/compute_precision/`.

## 3. Ensemble design and identifiers

The comparison/validation design freezes the fitted model, uses
disjoint seed ranges, and keeps validation out of reference and order
tuning. The enlarged target is 30000 comparison + 10000 validation
maps (MPI flags `--comparison-count 30000 --validation-count 10000`);
`chains/gptg_ensemble_15000/` and both original seed starts are
retained. The validation quadratic/log-determinant score does not
identify the direct sample inverse as truth, and model validation
against N-body simulations remains separate from estimator validation
conditional on a fitted generator. `generate_ensemble.py` journals
each completed map and preserves a 50 GB disk reserve (the float32
payload is about 177 GB for 15000 four-bin footprint maps).

Measurement IDs are immutable: 0..9999 = comparison 0..9999 and
10000..14999 = validation 0..4999; the appended IDs 15000..34999 =
comparison 10000..29999 and 35000..39999 = validation 5000..9999. Do
not reinterpret existing saved vectors using a new split, and never
assume the TreeCorr/HPC selection's global IDs changed when generator
counts changed: update that selection explicitly before measuring all
40000. The verifier reads counts and seeds from `ensemble.yaml`; on
completion `verify_ensemble.py` checks all IDs, seeds, headers and
sizes, without a full pixel scan and without launching TreeCorr
measurements.

## 4. Generation: arithmetic modes and Metal transforms

The optional `--precision float32` uses single-precision map/harmonic
arrays with double-precision calibration and the original random
stream. `--point-device metal` uses MLX only for the nonlinear point
transformation; ducc0 spherical transforms and iterative inversion
remain on CPU. Do not describe this as full GPU map synthesis. The
default arithmetic remains float64 unless explicitly selected. MPI
records numerical-mode changes and preserves already saved maps.
`--point-batch 4` batches the four source-bin fields within one
realization; it is not independent-realization batching. It passed the
agreement checks but did not establish better throughput than the
single-field GPU path; the point-only route is retained for
comparison.

`gpu_scalar_sht.py` implements scalar latitude recurrences, exact ring
FFTs, the pixel adjoint and matrix-free CG normal equations on
MLX/Metal. `gpu_map_generation.py` keeps the nonlinear scalar mapping
on device, then returns coefficients to CPU ducc0 for spin-two shear.
Do not describe this as a GPU spin-two transform. Float32 arithmetic
is explicitly selected; frozen calibration and random draws remain
double precision, and measurements stay float64. The evidence - scalar
NSIDE512/lmax1024 accuracy, the adjoint identity, full noiseless maps,
forward and reversed 32-map MPI tests and the elapsed-time
comparisons - is under `tests/gptg_pilot/gpu_sht/`. Numerical
agreement is not a physical validation or a full TreeCorr covariance
comparison; repeat the gates for changed geometry or algorithm. The
teaching section of `notes/gptg_simulations/gptg_simulations.tex`
derives every stage with small examples; keep it consistent with the
actual backend - the normal residual is not the map residual, and
pixel-area scaling alone does not improve the normal matrix's
condition number.

Mixed production runs `mpiexec -n 5` with
`--threads 3 --precision float32 --gpu-workers 1 --gpu-pipeline`: one
coordinator, three CPU workers and one GPU worker, at most twelve
native transform CPU threads and BLAS = 1. Preserve saved maps, seeds,
numerical history and the per-map `arithmetic_workers.txt`. With
`--gpu-pipeline`, a single CPU consumer synthesizes shear and noise
for bin i while the main thread executes Metal scalar work for bin
i+1; coefficients cross into the consumer as owned NumPy arrays, GPU
context ownership stays on the main thread, noise draws remain serial
in source order, and all tasks finish before a map returns, including
on exceptions. Do not equate pipeline stage-time sums with elapsed
wall time: CPU and GPU stages overlap. Two GPU workers at the same
twelve-thread allocation were slower in both trial orders; one GPU
worker with pipeline overlap is the production choice
(`tests/gptg_pilot/gpu_sht/scheduling/`). Defaults stay sequential
unless the flag is selected. Preserve older timing records.

The Apple GPU SHT probe must distinguish actual device execution from
a CPU fallback. Torch's macOS limitation and S2FFT's MPS/DLPack
failure do not prove that a custom Metal spherical transform is
impossible; MLX FFT works.

## 5. NSIDE refinement and high multipoles

NSIDE refinement in `generate_ensemble_mpi.py` preserves the frozen
harmonic cutoff. The ten-map NSIDE2048/lmax1024 pilot is an
engineering check, not small-scale calibration. The RING footprint is
expanded through NESTED parent/child membership; pixel noise sigma
scales as NSIDE to hold angular noise power fixed. Keep float32 map
storage and the explicit arithmetic mode. Raising lmax requires fresh
memory and numerical checks; do not extrapolate low-bandlimit timing
as a production result. A new-resolution ensemble needs explicit
geometry support, harmonic-range and angular-truncation validation,
noise-area scaling and a one-worker memory check before expensive
production; a clean small-catalogue regression does not establish
those convergence tests.

Higher-multipole validation is recorded in the GPTG note and notebook
and in `tests/gptg_pilot/high_multipole_validation.txt` (measured
memory per process included). Distinguish sky ell from fastnc
triangle-angle L/M and from TreeCorr opening-angle n. The source
papers specify final NSIDE1024 maps and angle orders, not an
established map harmonic cutoff. The inspected theory pixel window is
not generation proof. The current fit does not deconvolve pixel
averaging; its PDF proxy uses Gaussian sigma = 10 arcmin (not FWHM),
separately from the spectrum fit. Do not silently extend that
calibration by changing lmax or NSIDE. At NSIDE2048, band-limited
L4096 tests pass while scalar L6143 fails the production iteration
limit; a nonlinear stress field can converge in the discrete fit and
still have projection error, and common-input grid refinements and
actual observable convergence are distinct requirements. The synthetic
four-bin L4096 kernel's measured per-process memory
(`high_multipole_validation.txt`) rules out the 90-worker allocation
for that case. Keep explicit OMP_NUM_THREADS values when importing map
support; use defaults only when the caller has supplied no setting.

## 6. Measurement: TreeCorr scheduling and HPC submission

Full-joint measurement, `scripts/measure_full_joint_mpi.py`, uses
TreeCorr 5.1.2 GGCorrelation, GGGCorrelation, toSAS and calculateMap3
for all pairs and triples; mpi4py/Open MPI supplies process
parallelism, and the TreeCorr build supports OpenMP, so count native
threads in the MPI CPU allocation. Scheduling uses a shared queue of
whole ready maps: each MPI worker owns its map through all unfinished
tomographic jobs, and rank zero checkpoints intermediate results
without releasing the worker. Existing finite rows and map IDs are
retained. Arrival-aware mode requires successful-rsync `.npy.ready`
markers. Do not revert to static strides or task-level dispatch.
`tests/gptg_pilot/test_map_dispatch.py` imports the script and drives
its run_coordinator and merge_shards with a fake communicator, clock
and printer passed as arguments, never TreeCorr, covering late
arrivals and partial resume; `test_generation_dispatch.py` does the
same for `generate_ensemble_mpi.py`'s run_coordinator and run_worker.

The measurement revision and smoke selection must match before
checkpoint resume or merge. Legacy final vectors cannot be corrected
from their saved aperture values: keep original files and use a fresh
output directory for a new measurement definition or input ensemble.
IDs refer to immutable input maps. The present runner is
NSIDE512-specific.

HPC submission follows LSST Y1: one standalone
`scripts/EXAMPLE_GPTG_TREECORR_UOFA.sbatch` containing the Slurm
directives, Cocoa activation, exported MPI environment and direct
mpirun command, never a Slurm file plus a shell launcher. The CPU-only
generation launcher is the single standalone
`scripts/EXAMPLE_GPTG_GENERATE_UOFA.sbatch`; it requires explicit
calibration, output and count keys, supports resume, and must never
have concurrent writers to one ensemble. `GPTG_MAP_DIR` selects an
absolute HPC folder (for example `chains/gptg`); the launcher passes
`--maps-dir` and outputs remain in its `full_joint_480` subfolder. HPC
launchers forward Cocoa's MPI keys and allocate one CPU per
measurement rank. Keep the selected folder identical on resubmission.

## 7. The shared-pixel map estimator and its limits

For the common-position, common-mask, common-weight, equal-radius map
estimator, recover mixed-source Map3 from auto correlations of field
sums and differences. The old mixed-catalogue LogMultipole route
retained coincident-pixel products whose finite Fourier
reconstruction leaked into nonzero opening angles. The auto
polarization cache holds only aperture values and is cleared per map.
Preserve the input shear sign exactly once. Do not apply this identity
to different source masks, weights or aperture radii without deriving
and testing their estimator normalization.

A fixed-A direct sample-block replacement can be indefinite even when
the original sample covariance is positive definite; compare the
conditional-regression construction as well. Distinct-pair raw
precision polynomials have the stated finite-target unbiasedness, but
their nonlinear fixed-A reconstruction does not inherit it. Pair-order
averaging can alter higher-order variance and supplies no additional
independent maps. Two successive precision corrections need matched
observables, a positive first reference, a newly computed residual and
attention to source-simulation parents reused in generator
calibration.

## 8. The fixed-block covariance experiment

The experiment takes the production G+SSC+cNG two-point block as exact
by assumption: do not fit, perturb or run robustness scans of that
block; correct only cross and three-point information. Match
observables: the 16-row map journal contains aperture moments, not
xi-plus/minus. `measure_joint_xip.py` measures four source-bin-four
xi-plus bins on saved GPTG maps; `analyze_fixed_block.py` joins the
cubic moments. The production DES Y3 example supplies the analytical
submatrix; record its survey inputs rather than claiming bin matching
alone matches all physics. `fixed_block_precision.py` uses distinct
independent pair factors. The raw finite polynomial is unbiased for
its finite target; its conditional reparameterization keeps A exactly
but is nonlinear and has no corresponding unbiasedness guarantee, so
evaluate it independently. Never invert a non-positive residual
precision or conceal a failed expansion by clipping eigenvalues.

The main fixed-block comparison must use all 480 entries, not the
former 16-entry or four-xi-bin exercises. `run_full_joint_mpi.py` runs
first-1000 measurement, analysis, next-500 measurement, then
independent validation, without running matrix analysis alongside the
eight active MPI workers. The fixed 80x80 starting reference is the
archived simulation covariance, not an analytical three-point
calculation; count that prior input in any simulation-saving claim.
State NSIDE512, equal pixel weights, the original-side-bin lower-edge
>= 8 cut, max_n = 100, 63 SAS bins and the unresolved exact
publication match. Do not interpret earlier small-vector performance
as a result for this matrix.

Large-scale saved-vector checks use auto-source Map3 only, a fixed
analytical A and xi lower-bin-edge cuts. The same-data hybrid is not
population truth. The Gaussian-reference residual radius can be below
one after large-scale cuts while the released-D reference remains
outside convergence even with positive conditional precisions; check
both convergence radius and positivity.

## 9. The physical-power benchmark ensemble

The map notebook prepares `chains/gptg_physical_l4096` with
`calibration.yaml`, `calibration.npz` and `indices_2048.npy`. Use
ordinary numbered Cobaya theory to supply the gravity-only target
shear power, convert it to convergence with the spherical spin factor,
and recompute the latent Gaussian spectra. Point functions are
prescribed from the committed pilot record, not validated
high-resolution DES distributions. Keep float64 arithmetic and float32
saved maps for this CPU-only ensemble.

The maps keep mnu = 0.06 eV. The full G+SSC+cNG analytical A may use
mnu = 0 with the same total Omega_m = 0.26, including the matter
assigned to neutrinos in the map model: do not subtract Omega_nu, and
do not implement massive-neutrino covariance support for this task. A
remains fixed by assumption; correct only B and D. Record source
shapes, noise, footprint and the massless approximation with the
analytical result.

The model passed theory-range, forward-correlation, common-sky grid
and full-kernel checks. The signal cutoff still changes some
small-scale xi means substantially, including rows surviving the
current public Y3 cuts; mean changes are not covariance-bias
measurements. This is a controlled band-limited estimator experiment,
not certified reproduction of the published small-scale covariance.
The ordinary analytical A retains its full signal range; do not
silently replace it by a truncated or simulation-estimated A. GPTG
point functions do not guarantee the physical halo-model connected
four-point function. Production launches are the PI's call; bounded
local pilots and the documented one-worker HPC pilot are separate. All
calibration and check code belongs in the existing companion notebook,
never in a calibration driver or another note. Saved map data stay
ignored; reproducible numerical evidence belongs in
`tests/gptg_pilot/`.

## 10. Notes, notebooks, comments and READMEs

The GPTG note layout follows the LSST Y1 x DESI Fisher machinery note:
one TeX source (`gptg_simulations.tex`, never split into additional
TeX files), one PDF and one companion notebook beside them, with
commented scientific analysis and figure cells. MPI programs, TreeCorr
measurements and production dependencies belong in `scripts/`; do not
accumulate small analysis .py files under `notes/`. Retire one-off
hardware probes instead of exposing internal exploration as a public
workflow. Notebook code explains inputs, array shapes, normalization,
each mathematical step and what each result establishes. Keep
exploratory development diaries in an ignored folder.

Source clipping for the demonstration is taught directly in
EXAMPLE_EVALUATE3.ipynb; do not recreate a preparation CLI. The
bundled source file remains the input; the notebook verifies its
samples and can write an optional copy under `chains/`.
`tests/test_prepare_demo_sources.py` executes the actual teaching
cells on hand-integrated curves and the bundled FITS.

Comments explain behavior without repeating changeable run settings:
do not hard-code ensemble sizes, allocated MPI worker counts or
wall-time limits in explanatory comments. Keep those values in the
executable options or Slurm directives, and describe the coordinator,
remaining workers, requested map count and configured time limit in
words. Scientific constants and exact file names may still need
explicit documentation. README instructions follow the same rule,
with documented environment variables for HPC login and storage
paths, never a developer's personal directory. Keep exact scientific
definitions, measured evidence and immutable resume-ID mappings where
needed.
