# Paper-reproduction targets

This page lists the published figures and inference results the project
aims to reproduce, the acceptance condition for each, and the inputs
still missing for an exact reproduction. The target lists are
specifications of open work, not completed reproductions: no entry here
is a measurement with a saved record, and the notebooks and saved
numerical checks must supply that evidence separately.

1. [Figure targets](#figures)
2. [Fisher comparisons built on these targets](#fisher)
3. [Baryonic feedback targets](#baryons)
4. [Y6 inputs](#y6)
5. [Remaining reproduction gaps](#gaps)

## Figure targets <a name="figures"></a>

| Publication target | Calculation with this project | Acceptance condition |
|---|---|---|
| 2601.09133, Figure 9 response mechanism | Compare both NLA and TATT sign choices in xi+ and Map3 | One no-IA reference; stated power, source and estimator choices; numerical refinement |
| 2601.09133, Figures 3–4 | Scan IA amplitudes for the two illustrated source triplets at 14 arcmin | Figure 3 uses eta1=eta2=1; distinguish Ct from Ct/C1 |
| 2601.09133, Figures 1–2 | Compare the real natural component Gamma0 at a 60-degree opening angle | Ordered source legs and side labels; paper Lmax=50, Mmax=100 followed by refinement |
| 2601.09133, Figures 5–6 | Separate operator contributions and numbers of intrinsic-shape fields | Verify component sum closure; projected field-placement diagnostics require an additional explicit calculation |
| 2503.03964, Figures 2, 4–5 | Compare the downloaded simulated mean and display the covariance blocks | Preserve labels; plotting an input covariance is not an independent covariance estimate |
| 2503.03964, Figure 7 | Evaluate the specified baryonic matter-bispectrum transfer | Match redshift, triangle shape, amplitude definition and suppression-only choice |
| 2503.03964, Figure 10 | Inject a matched power/bispectrum contaminant and examine inference bias | Supply both responses and the exact estimator selection before interpreting robustness |

These figure specifications come from the
[TATT paper, Sections II.6–III.2](https://arxiv.org/html/2601.09133v1#S3)
and the [methods paper, Sections III–V](https://arxiv.org/html/2503.03964v2#S3).

For the Figure 9 target, use `(A1,A2)=(-0.2,0.4)` and `(0.2,-0.4)` and
keep the other Table 1 parameters. The current joint implementation can
evaluate these E/B two-point and E-mode three-point responses. The TATT
paper motivates self-calibration but supplies no joint Fisher gain to use
as an acceptance number; a Fisher result from these examples is an
additional calculation.
[TATT paper, Table 1 and Figure 9](https://arxiv.org/html/2601.09133v1#S3)

For that comparison the Fisher driver prepares five means: a common no-IA
reference, two NLA sign choices and two TATT sign choices. The IA notebook
shows each model against that reference and evaluates the finite sign-pair
distance with all 480 rows. It subtracts the Map3 mean difference
predicted from the xi mean difference through $`C_{32}C_{22}^{-1}`$, then
weights the remaining difference by the conditional Map3 covariance. It
holds every other parameter fixed; it is not a marginalized significance.
The figure uses a maximum-reference normalization within each bin, while
the paper's pointwise denominator is a separate plotting convention.

[EXAMPLE_IA_COMPONENTS.ipynb](../../EXAMPLE_IA_COMPONENTS.ipynb) demonstrates
the projected operator/placement API. It carries the physical
density-weighting, torque and velocity-shear vertices, and all ordered
GGI/GII/III placements, through the same finite aperture calculation,
and checks their sum against the ordinary total. The torque split keeps
the $`-4C_2/3`$ part of the tensor density coefficient. Matching the
paper's Figures 5–6 still requires matching its estimator and numerical
inputs: with the paper's side bins the
[validation record](../VALIDATION.md#ia_convention) compares the four
operators of triplet 111 with Figure 5. The second-order vertices, the
velocity shear included, equal Eqs. 51, 52, 56 and 62 to 64 of the
manuscript revision of 9 December 2026
([test_ia_convention.py](../test_ia_convention.py)); the first arXiv
version numbers and prints its velocity-shear equations differently, and
no comparison with that version is made. The $`\xi_\pm`$ rows carry
the velocity shear through the same `DES_CT_1`.

## Fisher comparisons built on these targets <a name="fisher"></a>

The [Fisher guide](../../../../external_modules/code/cosmolike_core/cosmolike_notebook_utils/README.md#fisher) defines the local forecast, the
marginalization convention and the conditional Map3 information used to
compare xi-only and joint experiments. Use the same physical parameters,
calibration priors and xi selection in both experiments, and repeat at
several fiducial IA choices and with halved and doubled derivative steps.
A claimed improvement should survive numerical refinement and the stated
prior choices. Near prior boundaries, a local Fisher ellipse does not
replace posterior sampling.

The IA notebook also fixes $`w_0=-1`$ and $`w_a=0`$ at the saved fiducial
while keeping every other varied cosmological, IA, photo-z and
shear-calibration parameter. It selects the kept Fisher rows and columns
before inversion; selecting the covariance after inversion would still
marginalize dark energy. The saved Gaussian priors enter once. It reports
$`\sigma(S_8)`$, IA errors, and the $`(\Omega_m,S_8)`$ figure-of-merit
(FoM) ratio for each experiment; the FoM is the inverse area of a
parameter pair's marginalized error ellipse. This changes one assumption
toward the published LambdaCDM analysis; it does not reproduce its scale
cuts, likelihood or posterior gain.

The primary Y3 forecast varies all five TATT parameters alongside the
chosen cosmological and calibration parameters. Fixing the redshift
slopes or $`b_{\rm TA}`$ can be a separate diagnostic, clearly identified
as such. Use the [Fisher guide](../../../../external_modules/code/cosmolike_core/cosmolike_notebook_utils/README.md#fisher) for exact project parameter
keys. The examples select `signed_baseline=1`, interpolating a positive
gravity baseline and a signed NLA/gravity ratio; if another prepared
logarithmic projection rejects a negative baseline, report the affected
parameter range and use a supported evaluation path rather than silently
omitting derivative points. Refine the original power/source/redshift
sampling separately from the fine interpolation tables, because fine-grid
convergence only establishes the accuracy of reading the prepared
interpolant.

For an analytic-covariance forecast, disclose that nonlinear IA is present
in the mean while the implemented connected covariance is pure lensing.
Its halo-abundance response is not a complete SSC model, and the
massive-neutrino option uses a single-fluid effective-growth
approximation rather than the ordinary core's separate cold-matter halo
variance. These choices can be tested against external joint covariances
without calling a finite-triangle covariance a full-filter reference. A
live upstream analytic-covariance agreement remains a separate acceptance
item: independent published-equation tests and saved reference files do not
constitute a comparison to an unexecuted external backend.

## Baryonic feedback targets <a name="baryons"></a>

The present bispectrum parameter has the explicit meaning

```math
B(f_b)=B_{\rm gravity}\,[1+f_b(R_B-1)],
```

where $`R_B`$ is the implemented TNG-calibrated bispectrum transfer.
This follows the C provider and its documented conventions in
`external_modules/code/cosmolike_core/cosmolike/3pcf/physics_3pcf.c` and
`external_modules/code/cosmolike_core/cosmolike/3pcf/README.md`.
A constraint on $`f_b`$ is therefore a constraint on this specified
response amplitude. It is not automatically a constraint on an AGN heating
temperature, a gas-ejection radius, or an arbitrary feedback model.

The published baryon exercise injects OWLS-like power suppression and a
rescaled TNG bispectrum response to validate scale cuts. It does not fit
a feedback parameter. Its likelihood includes finite-simulation
uncertainty through the Percival prescription, which widens the
likelihood to account for the finite number of covariance simulations.
[Methods paper, Sections IV.1 and IV.3](https://arxiv.org/html/2503.03964v2#S4)

A physical joint feedback forecast needs a common family
$`R_P(k,z;f_b)`$ and $`R_B(k_1,k_2,k_3,z;f_b)`$, including how it affects
the IA power and bispectrum terms. The current ordinary-core adapter
rejects nonzero `fb` because this relation is not part of the model.
Setting `fb` only in Map3 and hiding it from xi would manufacture a zero
two-point derivative, answering a restricted template-amplitude question
instead of comparing feedback constraints from two and three points.

The [paired-response guide](../../../../external_modules/code/cosmolike_core/cosmolike/3pcf/README.md#paired-feedback) supplies a shared amplitude for
independently specified matter-power and matter-bispectrum responses,
with the quadratic IA terms and the covariance kept at DMO. The
[BACCO guide](../../../../external_modules/code/cosmolike_core/theory/bacco_bispectrum/README.md#bacco) connects the installed Burger2025 emulators to
the joint mean with five physical feedback coordinates. The older
bispectrum-only `fb` remains unsuitable as a joint feedback parameter.

## Y6 inputs <a name="y6"></a>

The pinned [Y6 data guide](https://github.com/rchgomes/desy6-3pcf/blob/fd59fe4fee694d359453d5f573d6a4a55a47a812/data/README.md)
states that measurement and emulator files are external. Its
[prior file](https://github.com/rchgomes/desy6-3pcf/blob/fd59fe4fee694d359453d5f573d6a4a55a47a812/config/priors/des-y6-priors.ini)
explicitly labels its calibration widths as placeholders. Its
[Map3 configuration](https://github.com/rchgomes/desy6-3pcf/blob/fd59fe4fee694d359453d5f573d6a4a55a47a812/config/common/map3.ini)
uses proposed radii 3, 5, 10, 20 and 40 arcmin, no current Map3 scale cut,
and `baryon_model=none`. These files specify a workflow, not an approved
Y6 likelihood or a feedback model.

The [Y6 backend](https://github.com/rchgomes/desy6-3pcf/blob/fd59fe4fee694d359453d5f573d6a4a55a47a812/desy6_3pcf/fastnc_backend.py#L166)
also offers Takahashi and BACCO matter-bispectrum options, but explicitly
rejects combining them with its TATT bispectrum mode. Their presence is
not evidence that a joint IA-plus-feedback inference has already been
defined. They are concrete candidates to inspect when choosing the common
feedback family described in the [baryon section](#baryons).

Measured sky data are unnecessary for a forecast centered on a theoretical
mean, but source distributions, noise levels, area or mask, selection,
and calibration assumptions are still required. Enter them as identified
Y6 inputs or explicitly chosen forecasts. Save the resolved configuration,
source-file hashes, row labels, covariance prescription, physical
conventions, derivative steps and refinement comparisons with each result.
The final acceptance record separates component accuracy, estimator
agreement, figure reproduction and parameter inference; passing an earlier
step supplies evidence for the next, not a replacement for it.

## Remaining reproduction gaps <a name="gaps"></a>

The pinned Y3 run uses an NLA mean, an emulator trained with the 8 arcmin
cut, MOPED compression and the Percival finite-simulation likelihood.
MOPED compresses the data vector to one number per parameter, built from
the derivative and covariance. The following items still separate this
project's forecasts from an exact reproduction of that run:

| Item | What is missing or different | Where it is recorded |
|---|---|---|
| Compression matrix | The pinned [MOPED configuration](https://github.com/rchgomes/3pcf_integrator/blob/d6098d326dcb03bc750adcc9627119f52d928944/config/moped.ini) references a matrix absent from the twelve-file manifest | [Compression guide](../../README.md#compression) |
| Trained emulator | The pinned run uses an emulator with the 8 arcmin cut; its files are absent from the manifest | [Pinned run](https://github.com/rchgomes/3pcf_integrator/blob/d6098d326dcb03bc750adcc9627119f52d928944/config/test-cosmogridc-simdv-joint-2pt-moped-run-796sims-february-Percival/des-y3-shear-2pt-map3-NLA-all.ini) |
| Scale-cut file | `examples/des-y3-scale-cuts.ini` is referenced but not in the manifest | [Y3 target](../../README.md#estimator) |
| Priors file | `examples/des-y3-priors.ini` is referenced but not in the manifest; the Gaussian widths above come from the publication | [Y3 target](../../README.md#estimator) |
| Dependency versions | Upstream CosmoSIS dependency versions are unrecorded | [Pins](../../README.md#estimator) |
| xi prediction geometry | Upstream xi is full-sky and bin-averaged with `ell_max=40000`; the present `XiEngine` uses flat-sky $`J_0/J_4`$ transforms | [Two-point configuration](https://github.com/rchgomes/3pcf_integrator/blob/d6098d326dcb03bc750adcc9627119f52d928944/config/cosmic-shear.ini) |
| Pixel window | The pinned direct reference names a window at nside 1024; this project applies a window only through its explicit option | [Estimator guide](../../README.md#estimator) |
| Finite-triangle estimator | The packed FITS products lack the original within-bin triangle weights | [Estimator guide](../../README.md#estimator) |
| Source reconstruction | The demonstration clipping and PCHIP construction is not the publication's calibrated treatment | [Fisher guide](../../../../external_modules/code/cosmolike_core/cosmolike_notebook_utils/README.md#fisher) |
| Map3 sign processing | The realization-level processing behind the covariance cross block is not recovered | [Observed section](../../README.md#estimator) |
| Posterior figure-of-merit benchmark | The published 83% posterior FoM improvement belongs to the MOPED-plus-Percival analysis; it is not an exact pass/fail number for a 480-row Gaussian TATT Fisher matrix | [Methods paper, Sections IV–V](https://arxiv.org/html/2503.03964v2#S4) |

Obtain the external products or rebuild their specified operations, and
measure the flat-sky difference with the same spectra and bin weights.
Compare pixel smoothing, full-sky versus flat-sky xi, pair weights,
finite triangle boundaries and side-bin averaging one at a time before
combining their residuals. Matching the count of 80 aperture rows is
insufficient to establish that two aperture estimators are the same
measurement.

For xi, increasing the ell-node count alone does not test the angular-bin
integral. The Bessel phase changes as multipole times angle, so
large-angle bins at high multipole can remain unresolved by a fixed
32-node angular rule. Reuse the same physical power spectra and compare
both individual refinements and the joint ell/theta refinement. Assess
the mean residual and the parameter-derivative residual in covariance
units; ratios near zero do not give a stable convergence criterion.
