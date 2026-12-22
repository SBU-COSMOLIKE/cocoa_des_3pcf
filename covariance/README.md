# Table of contents

1. [Overview](#overview)
2. [Running from the command line](#command_line)
3. [Configuration and saved archive](#inputs)
4. [Numerical refinement](#refinement)
5. [Files](#files)
6. [Appendices about covariance calculations](#appendix)
   1. [FAQ: Why is a Map3 covariance refused?](#map3_refusal)
   2. [FAQ: What would a finite-SAS covariance require?](#finite_sas)
      1. [Contraction instead of storage](#finite_sas_contraction)
      2. [Shape noise](#finite_sas_shape_noise)
      3. [Validation sequence](#finite_sas_validation)
      4. [Hybrid covariance](#finite_sas_hybrid)
   3. [FAQ: How is the shape noise computed?](#shape_noise)
   4. [FAQ: What does the driver not compute?](#retired)

# Overview <a name="overview"></a> <a name="model"></a>

[compute_covariance.py](compute_covariance.py) follows the LSST Y1
covariance layout: it reads one evaluate YAML, builds the Cobaya model
(CAMB, BiHalofit and `des_3pcf.joint_shear`), evaluates it once at
`sampler.evaluate.override`, and hands the evaluated likelihood to the
adapter [des_3pcf_covariance.py](des_3pcf_covariance.py), which calls
the C covariance kernels on the likelihood's own rows and physics
model. No sampler runs, and the likelihoods never read the matrix
written here.

The covariance the likelihoods read (`data/des_y3_joint.cov`) is the
released 796-simulation matrix described in
[the data guide](../data/README.md); it is estimated from simulations,
not computed from a Halofit power spectrum. A matrix computed here
follows the evaluate YAML, whose CAMB block sets
`halofit_version: mead2020`.

The compiled calculation returns the joint covariance of full-filter
aperture moments and the configured $`\xi_\pm`$ separation bins. A
full-filter aperture moment is the map estimator: the product of
convergence fields smoothed by compensated filters, averaged over
aperture centers, with no selection of triangles. The
core physical guide (`cosmolike/3pcf/COVARIANCE.md` in the CosmoLike core)
derives the six stored families: Gaussian, $`BB`$, $`PT`$, $`PB`$,
connected one-halo and halo-abundance response. The last is not a
complete super-sample covariance.

> [!WARNING]
> The driver computes only the $`\xi_\pm`$ rows, and `--xi-only` is
> required. The likelihood's Map3 mean uses the finite-SAS estimator,
> while the C covariance code implements only the full-filter
> estimator, so a Map3 covariance is refused until a finite-SAS
> covariance exists. See
> [why a Map3 covariance is refused](#map3_refusal).

The physical field is gravitational lensing, with the Gaussian
shape-noise matrix from the configuration. The connected halo model
contains no nonlinear intrinsic-alignment cumulants. Using this
covariance while varying an IA mean is an explicit fixed-covariance
approximation, which the configuration records as
`ia_covariance="gravitational_only"`.

The halo prescription treats the input as one clustering matter fluid.
The `neutrino_model` choice makes that explicit:

- `massless`: refuses a positive neutrino mass.
- `single_fluid_effective_growth`: permits the single-fluid
  approximation with massive-neutrino power and records it. It does
  not implement the ordinary core's cold-plus-baryon halo-formation
  prescription.

Fiducial multiplicative shear offsets $`m_i`$ must be zero for this
driver. Fisher variations of those offsets change the mean while
keeping the saved covariance fixed.

# Running from the command line <a name="command_line"></a> <a name="running"></a>

We assume users have run `conda activate cocoa`, use Bash, and are in
`cocoa/Cocoa`.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: enable covariance generation.

    unset IGNORE_COSMOLIKE_DES_3PCF_COVARIANCE

**Step :three:**: compile the project.

    source ./projects/des_3pcf/scripts/compile_des_3pcf.sh

**Step :four:**: select the number of OpenMP cores (below, we set it
to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :five:**: run the driver.

    python ./projects/des_3pcf/covariance/compute_covariance.py \
        ./projects/des_3pcf/EXAMPLE_EVALUATE_COVARIANCE.yaml --xi-only

The covariance-off build exposes `has_covariance=False`, and the
driver refuses it with the recompile instruction.

[EXAMPLE_EVALUATE_COVARIANCE.yaml](../EXAMPLE_EVALUATE_COVARIANCE.yaml)
is the EXAMPLE_EVALUATE3 fiducial with the shear offsets $`m_i`$ set
to zero and `single_fluid_effective_growth` declared for its
$`m_\nu=0.06`$ eV. Command options, one per flag:

- `--output`: override the YAML's `output` key (a `.npz` path).
- `--overwrite`: replace an existing archive; without it the driver
  refuses.
- `--save-terms`: also store the six covariance terms.
- `--xi-only`: compute only the $`\xi_\pm`$ rows (required; see
  [the FAQ](#map3_refusal)).

The driver prints the matrix size, the smallest eigenvalue and the
likelihood and covariance times. It does not clip eigenvalues or add
a diagonal term to make an unresolved matrix invertible.

# Configuration and saved archive <a name="inputs"></a>

The YAML's `covariance` block accepts one key, `neutrino_model`. Every
other choice is written out in the adapter's configuration: the DES Y3
survey area, the four source densities and ellipticity dispersions,
the circular survey window, the large-area and closed-form noise
modes, the halo-model constants and the quadrature grids. The saved
record therefore states exactly what ran. Changing a setting means
editing the adapter, whose comments give each field's units and
meaning.

The archive holds:

| Key | Contents |
| --- | --- |
| `covariance` | The unmodified sum of the six families. |
| `model_mean` | The noise-subtracted gravitational mean of this covariance model, which can differ from an IA mean saved by an evaluation. |
| `row_labels` | One label per matrix row. |
| `metadata` | A JSON string with the resolved settings, the SHA-256 digest of each input file named by its project-relative path, and the producing script. |
| `terms` (with `--save-terms`) | The six families, shape `[6,nrow,nrow]`, named `gaussian`, `bispectrum_squared`, `power_trispectrum_one_halo`, `power_bispectrum`, `connected_one_halo` and `halo_abundance_response`. |

It reads back with `numpy.load(path, allow_pickle=False)`. Omitting
`--save-terms` controls only the output file: the C calculation still
forms all six matrices before summing them, so the option does not
reduce peak memory or integral count.

# Numerical refinement <a name="refinement"></a>

The halo-profile and quadrature settings are fixed in
[des_3pcf_covariance.py](des_3pcf_covariance.py); refine them there
and recompute. Three controls refine different parts of the
calculation:

- **Halo-profile nodes.** Coarse nodes determine the sampled function:
  a natural cubic interpolator fills a dense uniform transformed-radius
  grid, and the hot xi endpoint reads use prepared cell indices and
  linear fractions. Refining only the dense grid (`profile_upsample`)
  cannot restore structure missed by coarse nodes, so refine the node
  spacing itself, especially where $`\ell_{\max}r`$ changes rapidly.
  The configuration includes zero and positive logarithmic nodes;
  resolving the inner halo profile needs close spacing near zero, which
  a uniform table over the full radial range does not provide.
  Logarithmic spacing covers a wide radial range; it does not itself
  resolve large-radius Bessel oscillations.
- **Quadrature rules.** The Fourier, angular, halo-mass, halo-offset
  and line-of-sight integrals each have separate fixed rules. The
  low-wave-number survey-window rule must resolve the footprint scale;
  it is distinct from the short-mode Fourier integration.
- **Shared factors.** The calculation shares source and
  aperture-radius factors where their mathematical dependence permits
  it; repeated angular-bin geometry does not require a separate Bessel
  calculation for every source pair.

The $`\xi_\pm`$ rows integrate their spectra on 2,048 logarithmic
multipoles between $`\ell = 1`$ and $`\ell = 30{,}000`$ and average each
separation bin over 64 annulus-area-weighted nodes, as
[des_3pcf_covariance.py](des_3pcf_covariance.py) records. Against a grid
of 4,096 multipoles and 128 nodes, the largest relative differences sit
in the outermost $`\xi_-`$ bins: 0.02547% on the diagonal of the total
matrix, 0.02550% on the Gaussian diagonal and 0.00445% in the stored
model mean across the ten source-bin pairs.

Check each returned family, their sum, its covariance modes and the
final marginalized errors under refinement. A positive matrix alone
does not establish accuracy, and a small negative eigenvalue is a
diagnostic to investigate. The
[test guide](../tests/covariance/README.md) lists independent physical
checks; the [validation record](../tests/VALIDATION.md) distinguishes
them from survey-size convergence.

# Files <a name="files"></a>

| File | Purpose |
| --- | --- |
| [compute_covariance.py](compute_covariance.py) | Command-line driver: evaluate the likelihood once and run the covariance calculation. |
| [des_3pcf_covariance.py](des_3pcf_covariance.py) | Survey adapter: the DES Y3 survey inputs, noise modes, halo constants and quadrature grids handed to the C kernels. |
| [EXAMPLE_EVALUATE_COVARIANCE.yaml](../EXAMPLE_EVALUATE_COVARIANCE.yaml) | The fiducial configuration read by the run command. |
| Core physical guide (`cosmolike/3pcf/COVARIANCE.md` in the CosmoLike core) | Derivation of the six covariance families. |

# Appendices about covariance calculations <a name="appendix"></a>

## FAQ: Why is a Map3 covariance refused? <a name="map3_refusal"></a>

The likelihood's Map3 mean uses the finite-SAS estimator: the measured
side-angle-side (SAS) triangle bins, two side lengths and their
opening angle, select the aperture integrand. The C covariance code
implements only the full-filter estimator, which keeps every triangle.
Selecting measured triangles changes the estimator whose fluctuations
the covariance describes, so pairing the full-filter covariance with
the finite-SAS mean would describe a different measurement. The driver
and the adapter both state this refusal before any numerical work.
The [next FAQ](#finite_sas) states what a matching covariance would
require.

The one published test of an analytic covariance against this
estimator family is
[Linke et al. 2023, Section 5.2.2](https://www.aanda.org/articles/aa/full_html/2023/04/aa45652-22/aa45652-22.html#S9),
made with TreeCorr's older `ruv` triangle binning. No analytic
covariance has been tested against the LogMultipole measurement behind
the DES Y3 vectors.

## FAQ: What would a finite-SAS covariance require? <a name="finite_sas"></a>

A finite-SAS covariance is a new estimator calculation, not a swap of
one radial filter. The full-filter expression separates into one
Fourier filter per field; restricting triangle sides couples those
fields and breaks that separation, and no replacement radial filter
restores it. Matching aperture radii and source bins alone does not
make a covariance describe the finite-SAS measurement.

Every covariance family involving a Map3 row changes. The physical
inputs (power spectra, bispectra, connected correlations and the halo
model) can stay; their integration against the estimator changes:

| Family | Change for the finite-SAS estimator |
| --- | --- |
| Gaussian Map3-Map3 pairings | Integrate the two selected triangle estimators, including spin phases, bin averaging and noise contractions. |
| Bispectrum products ($`BB`$) | Apply the finite triangle selection to both estimators. |
| Power times connected trispectrum ($`PT`$) | Apply the same selection and keep the appropriate contractions. |
| xi-Map3 power-bispectrum terms ($`PB`$) | Change the Map3-side estimator; retain the actual xi bin weights. |
| Connected one-halo terms | Recompute the one-halo estimator response for finite triangles, for both the five-field cross term and the six-field Map3 term. |
| Halo-abundance/long-mode response | Differentiate the finite-SAS observable under the adopted response model, then form its response covariance. |

The xi-xi block is unaffected by changing the Map3 estimator and keeps
the existing xi calculation's survey-window and weighting assumptions.
The pure Gaussian xi-Map3 cross covariance vanishes for zero-mean
Gaussian fields, because it contains an odd number of fields; a
nonzero cross block comes from non-Gaussian correlations and their
allowed signal and noise contractions. ($`BB`$ is not the Gaussian
covariance and is unrelated to the shear B mode; the
core physical guide (`cosmolike/3pcf/COVARIANCE.md` in the CosmoLike core)
distinguishes the families.)

A one-halo contribution makes the change concrete: the full-filter
code evaluates an aperture observable on a halo using products of
independently filtered profiles, while the finite-SAS version must
pass the same halo through the selected triangle measurement. Keeping
the old one-halo covariance would keep the old estimator even if the
Gaussian part were replaced correctly. For fixed measurement geometry,
the long-mode response is the aperture projection of the response of
the binned natural components; if selection or normalization itself
responds to the long mode, that is an additional response assumption
to specify.

### Contraction instead of storage <a name="finite_sas_contraction"></a>

The wanted answer is a covariance
of aperture rows, not a stored covariance of every intermediate
triangle bin. Let $`g`$ collect the real and imaginary parts of the
binned natural components in a fixed order (this real representation
avoids ambiguity between a complex covariance and complex
conjugation), and let the projection matrix $`T`$ give the measured
aperture vector $`y = Tg`$. For fixed weights,

```math
C_{yy}=T\,C_{gg}\,T^{\mathsf T},\qquad
C_{xy}=C_{xg}\,T^{\mathsf T},
```

where $`x`$ is the binned xi vector; building $`C_{gg}`$ alone does
not provide $`C_{xg}`$, which needs a separate five-field calculation.
In components,

```math
(C_{yy})_{ab}=\sum_{u,v}T_{au}\,(C_{gg})_{uv}\,T_{bv},
```

where $`u`$ and $`v`$ run over triangle bins, source combinations and
natural components, so the aperture weights can be applied while
accumulating each covariance integral, or the combined finite-triangle
estimator kernel can be integrated against the cumulant partitions:
the same linear contraction in a different order of computation. This
avoids an enormous dense intermediate matrix; it does not remove the
new derivation or guarantee a particular runtime, and any compression
or factorization of the new kernels needs an accuracy test. The
calculation must also retain the survey geometry: a
translation-invariant bispectrum covariance projected through aperture
filters is not automatically the covariance of a finite-survey
real-space estimator
([Linke et al. 2023](https://arxiv.org/abs/2212.04485)).

The implementation therefore:

- reuses the likelihood's prepared aperture projection in compiled
  code: component ordering, complex phases, source permutations, radii
  and integration weights, never a second copy of the finite-SAS
  weights;
- matches the measurement of each input correlation bin: the selected
  sides, opening angles, distinct-object rules, triangle weights and
  normalization;
- keeps the existing physical spectra, halo profiles and response
  machinery where their assumptions still apply;
- accumulates the requested Map3-Map3 and xi-Map3 entries directly, or
  in bounded batches of intermediate triangle bins;
- builds an explicit small $`C_{gg}`$ and $`C_{xg}`$ only for tests
  against the direct accumulation.

The selected sides must be read from the measurement itself: the third
side follows from the opening angle and any additional selection
actually imposed, so a statement like "all three sides between 8 and
80 arcmin" cannot be inferred from a two-side binning specification.
Sharing the projection makes the mean and the covariance consistent by
construction; it does not by itself prove that theoretical bin
averages equal TreeCorr's weighted catalogue averages, whose explicit
shear-projection and component conventions belong in the comparison
test
([TreeCorr GGG documentation](https://rmjarvis.github.io/TreeCorr/_build/html/ggg.html)).
If weights or normalization are estimated from a changing catalogue,
the fixed-matrix formula is conditional on that geometry; the
calculation states whether positions and weights are held fixed rather
than interchanging conditional and unconditional estimators.

### Shape noise <a name="finite_sas_shape_noise"></a>

The continuous-annulus expression of the
[shape-noise FAQ](#shape_noise) does not carry over to a finite-SAS
triangle bin. A weighted correlation bin has the schematic form

```math
\widehat\Gamma_u
=\frac{\sum_{t\in u} w_t\,q_t}{\sum_{t\in u} w_t},
```

where $`t`$ is a triangle, $`q_t`$ is the appropriately projected
product of three shears, and $`w_t`$ is its weight. Its covariance
contains a double sum over triangles even at fixed positions: noise
survives according to which galaxy or pixel indices are shared, which
source catalogues overlap, and which shear components are conjugated.
A raw triangle count is generally insufficient; weight-squared sums,
permutations and overlaps enter, and TreeCorr's default shot-noise
variances are not the full cross-bin, cross-component covariance. Two
defensible levels of implementation exist:

- a uniform continuous approximation: expected weighted counts and
  overlap integrals for an explicitly stated density and window,
  validated on uniform mock catalogues;
- a catalogue-conditioned calculation: the actual geometry, weighted
  normalizations and required overlap information, or the noise
  contribution estimated through independent shape rotations of a
  fixed catalogue; when maps replace galaxies, the map pixel weights
  and noise convention.

### Validation sequence <a name="finite_sas_validation"></a>

Before an expensive full run:

1. Projection identity: feed synthetic binned natural components into
   the shared mean projection and covariance projection, and compare
   explicit matrix contraction with the direct accumulation on a small
   grid, including unequal source bins, permutations and
   real/imaginary components.
2. Pure-noise catalogues: fixed positions and known shape-noise
   variance, first with uniform sampling and then with a mask, varying
   density, weights and source overlap, with distinct-object
   exclusions checked explicitly.
3. Gaussian signal with and without noise, at matched band limits and
   pixel windows: this isolates the Wick terms, and the zero-mean
   Gaussian xi-Map3 cross covariance must be consistent with zero
   within ensemble uncertainty. E and B noise components are tested
   rather than assuming the finite-range statistic has ideal
   full-filter E/B separation.
4. Connected-term tests: a controlled halo ensemble or a deterministic
   single-halo estimator calculation for the finite-SAS one-halo
   response, and finite differences of the same finite-SAS mean for
   the long-mode response under the specified response prescription.
5. Range and resolution limits: independently refine radial and
   angular binning and widen the triangle range; a comparison with the
   full-filter result is meaningful only when center windows,
   catalogue normalization, noise, object exclusions and boundary
   treatment also approach the same estimator.
6. Matched non-Gaussian ensembles: measure the actual chosen estimator
   on the generated and the downloaded map ensembles, with
   parent-aware uncertainty and supported angular scales for each
   resolution, comparing the cross block, conditional Map3 modes and
   inference results, not only variances.

Agreement with an ideal Gaussian test checks geometry and
contractions; agreement with non-Gaussian simulations additionally
tests the adopted physical covariance approximations. Neither test
replaces the other. No existing measurement set is this validation:
the measured aperture vectors of the
[comparison note](../notes/covariance_comparison/covariance_comparison.pdf)
are coarse squared and cubed aperture moments, not finite-SAS Map3.

### Hybrid covariance <a name="finite_sas_hybrid"></a>

Until the analytic finite-SAS covariance
exists, a simulation covariance measured with the same finite-SAS
estimator is a valid route, subject to its finite-simulation
uncertainty and physical assumptions, and a full-filter mean paired
with a full-filter covariance is a distinct, legitimate idealized
forecast. A full-filter covariance paired with the finite-SAS mean is
an approximation whose impact on the intended scales and inference
must be established by a matched comparison before use. A hybrid that
keeps the analytic xi-xi block $`A`$ and the simulation-estimated
cross and Map3 blocks,

```math
C_{\rm hybrid}=
\begin{pmatrix}
A&\widehat B\\
\widehat B^{\mathsf T}&\widehat D
\end{pmatrix},
```

is positive definite only when

```math
\widehat D-\widehat B^{\mathsf T}A^{-1}\widehat B>0.
```

With a large cross block and a limited number of independent parent
simulations, sampling noise can violate this condition. The repair is
a stated constrained estimator, a known-$`A`$ control or a shrinkage
procedure with its uncertainty accounted for, never hidden eigenvalue
clipping; the
[two-stage study](../notes/covariance_from_simulations/covariance_from_simulations.pdf)
derives the condition and the alternatives. A standard finite-mock
sample-covariance likelihood is not automatically valid for the
resulting hybrid. A positive full-filter model can also be
investigated as an approximate reference for correcting toward the
finite-SAS target; that use does not certify the reference's accuracy
and does not remove the need for matched finite-SAS simulation
measurements.

## FAQ: How is the shape noise computed? <a name="shape_noise"></a>

With per-component dispersion (the rms $`\sigma_{e,i}`$ of one
ellipticity component in source bin $`i`$), the diagonal white-noise
power is $`N_i=\sigma_{e,i}^2/n_i`$, where the source density $`n_i`$
is converted to inverse steradians. No extra factor of two belongs in
this definition. Both E and B noise contribute to the xi covariance
even when the signal is pure E.

The closed-form noise mode passes the actual xi bin edges. If two bins
have angular annulus areas $`\Omega_b,\Omega_c`$ and overlap
$`\Omega_{bc}`$, their same-kind pure-noise covariance is

```math
C^{NN}_{(ij,b),(kl,c)}=
\frac{2(N_{ik}N_{jl}+N_{il}N_{jk})\Omega_{bc}}
{A\Omega_b\Omega_c}.
```

It vanishes for a xi-plus/xi-minus pair and for disjoint annuli. This
expression integrates the white-noise delta function over continuous
uniform-area bins; only the signal-signal and signal-noise terms
retain the Fourier quadrature.

## FAQ: What does the driver not compute? <a name="retired"></a>

The driver always takes its rows, source distributions and fiducial
point from the evaluated `des_3pcf.joint_shear` likelihood. It
therefore does not provide:

- A covariance for any row set or survey other than the Y3
  likelihood's own rows, such as a DES Y6 forecast with user-chosen
  apertures, bins, source curves, area and noise. A forecast of that
  kind needs its own dataset and adapter configuration.
- A cross-bin noise matrix input, which would describe sample overlap
  between source bins; the shape noise here is diagonal in the source
  bins.
- Forecast row layouts assembled without a likelihood dataset.
