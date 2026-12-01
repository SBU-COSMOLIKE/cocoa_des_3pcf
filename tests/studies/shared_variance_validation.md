# Shared-variance acceptance for the joint forecasts

This record answers one question: may the shared CosmoLike smoothing
route replace the local reference variance calculation in the full NLA
and TATT forecasts? On refined CAMB inputs the acceptance comparisons
pass. The local route remains the default: these passes establish method
agreement at the tested inputs and resolutions, not a forecast guarantee,
and full paired forecasts remain necessary before any default change. The
authoritative acceptance statement is in
[shared smoothing controls](../../../../external_modules/code/cosmolike_core/cosmolike/3pcf/README.md#shared-smoothing).

1. [What the shared route supplies](#route)
2. [The saved records and their reader](#records)
3. [The acceptance criteria](#criteria)
4. [The first comparison, and why it failed](#first)
5. [The diagnosis](#diagnosis)
6. [The passing comparisons](#passing)
7. [Component checks](#components)

## What the shared route supplies <a name="route"></a>

The optional shared route supplies copied smoothing results from the
ordinary CosmoLike FFTLog engine to the C fit, the Python BiHalofit
producer and the analytic covariance. The local reference calculation
remains selected by default, and no stored survey reference was
regenerated for these comparisons.

## The saved records and their reader <a name="records"></a>

Every number below comes from a committed record in
[results/shared_variance/](results/shared_variance). The records are
byte copies of the comparison outputs;
[provenance.json](results/shared_variance/provenance.json) pins each
file with its source path, source revision and SHA-256 hash, and says
in one line what it holds.

The two producing scripts are stored beside the records as `.py.txt`
text. They ran against a build that is not part of this project, so
they are kept as evidence of the metrics and bounds, not as runnable
code.

The reader [shared_variance_records.py](shared_variance_records.py)
checks every file against provenance.json, recomputes each
comparison's maxima and pass decision from its per-parameter and
per-pair entries, and prints every number this page quotes:

```bash
python projects/des_3pcf/tests/studies/shared_variance_records.py
```

These records are the historical evidence for the acceptance, at the
source revisions cited in provenance.json. The Fisher arrays the
comparisons scored and the private build that produced them are not
retained, so the records document the accepted method agreement; they
do not freshly validate the current implementation.

## The acceptance criteria <a name="criteria"></a>

Every comparison keeps the full joint covariance and all 480 rows, and
repeats at finer shared sampling and at both derivative steps. "Whitened"
means expressed in measurement-error units: each vector is multiplied by
$`L^{-1}`$, where $`C=LL^{\mathsf T}`$ is the joint covariance, so a
change of 0.1% is 0.1% of the measurement uncertainty, not of the raw
amplitude. A figure of merit (FoM) is the inverse area of a parameter
pair's marginalized error ellipse.

| Quantity | Acceptance bound |
|---|---:|
| Mean change, $`\Delta\chi^2`$ | $`\le 0.01`$ |
| Every whitened derivative column, relative change | 0.1% |
| Every marginalized parameter error, relative change | 0.5% |
| Every parameter-pair FoM, relative change | 0.5% |

A failed criterion must be explained before the local duplicates are
retired. Evolving versus factorized power is a separate physical
comparison, not an accuracy refinement, and does not enter these bounds.

## The first comparison, and why it failed <a name="first"></a>

The first full NLA comparison
([nla_shared2_fisher_comparison.json](results/shared_variance/nla_shared2_fisher_comparison.json))
retained all 480 rows of the project's joint data vector, 400 two-point
$`\xi_\pm`$ rows and then 80 aperture rows
([the ASCII likelihood inputs](../../data/README.md#ascii)), with 17
parameters, the same covariance, two derivative spacings, and all
shared sampling controls doubled. Each derivative uses a five-point
stencil, a symmetric set of displaced evaluation points; the stencils
at steps $`h`$ and $`h/2`$ share their points at $`\pm h`$, so each
parameter adds six points to the one fiducial point, 103 in all. The
two-point rows at all 103 evaluated points were bitwise identical.
The mean difference was
$`\Delta\chi^2=2.1594\times10^{-4}`$, inside its bound. The derivative
and marginalization criteria failed:

| Quantity, largest change | At step $`h`$ | At step $`h/2`$ | Bound |
|---|---:|---:|---:|
| Whitened derivative column | 0.2822% | 0.2510% | 0.1% |
| Marginalized parameter error | 4.0321% | 2.0651% | 0.5% |
| Parameter-pair FoM | 5.2781% | 2.3896% | 0.5% |

Refining the shared sampling from baseline to twice baseline
([nla_shared1_to2_comparison.json](results/shared_variance/nla_shared1_to2_comparison.json))
also changed a pair FoM by up to 0.5953%, above the 0.5% criterion on
its own.

## The diagnosis <a name="diagnosis"></a>

The discrepancy traces to a normalization difference together with the
CAMB transfer sampling behind it. The legacy calculation renormalizes
the input power spectrum to its scalar $`\sigma_8`$; at the fiducial
that multiplier is 0.999686, the legacy renormalization recorded in
[results/bihalofit_joint_y3.json](results/bihalofit_joint_y3.json) for
the same fiducial power inputs (the reader prints it). Shared smoothing
instead preserves the input power amplitude.

As a diagnostic only, one comparison
([nla_refined_legacy_shared_normalized4_comparison.json](results/shared_variance/nla_refined_legacy_shared_normalized4_comparison.json))
retained the old renormalization as an explicit multiplier on the
shared route's linear power. At four-times shared sampling that
multiplier brought the NLA comparison within 0.0136% per derivative and
0.172% per parameter-pair FoM of the refined local reference at both
derivative steps (the quoted maxima are from the $`h/2`$ step); without
it, the FoM discrepancy persisted. The multiplier never enters the
production adapter.

Refining the input spectrum removes the multiplier instead of adopting
it. The check
([check_power_normalization.py.txt](results/shared_variance/check_power_normalization.py.txt))
recomputed the multiplier with

    CAMB AccuracyBoost: 2
    k_per_logint: 50          # transfer samples per log-k interval
    output samples: 1025 uniform log-k nodes

at nine points: the fiducial point and the four stencil points of each
of the parameters $`h`$ (the dimensionless Hubble constant) and
$`\Omega_\mathrm{m}`$, not the whole stencil. The recorded multipliers
([check_power_normalization.json](results/shared_variance/check_power_normalization.json))
differ from unity by at most $`1.41\times10^{-7}`$, so the shared route
keeps the supplied power amplitude with no correction.

## The passing comparisons <a name="passing"></a>

On the refined CAMB inputs the acceptance comparisons pass. The full
NLA comparison passes at four-times
([highaccuracy_nla_shared4_comparison.json](results/shared_variance/highaccuracy_nla_shared4_comparison.json))
and eight-times shared sampling
([highaccuracy_nla_shared8_comparison.json](results/shared_variance/highaccuracy_nla_shared8_comparison.json)),
and the four-times result also passes the same bounds against the
eight-times result
([highaccuracy_nla_refinement_comparison.json](results/shared_variance/highaccuracy_nla_refinement_comparison.json)).

The full TATT comparison at four-times shared sampling
([highaccuracy_tatt_shared4_comparison.json](results/shared_variance/highaccuracy_tatt_shared4_comparison.json)),
with 20 parameters, 121 evaluated points and bitwise identical
two-point rows, gives:

| Quantity, largest change | TATT, four-times sampling | Bound |
|---|---:|---:|
| Mean change, $`\Delta\chi^2`$ | $`1.55056\times10^{-8}`$ | 0.01 |
| Whitened derivative column | 0.00826% | 0.1% |
| Marginalized parameter error | 0.0541% | 0.5% |
| Parameter-pair FoM | 0.0581% | 0.5% |

There is no eight-times TATT refinement result yet.

## Component checks <a name="components"></a>

The strict private extension and its debug/UBSan counterpart each passed
the targeted component checks: shared snapshot ownership and accuracy
controls, Python/C BiHalofit equations, Cobaya provider integration and
CLI mean, Fisher and covariance calculations, including local/shared
variance and internal/supplied bispectrum combinations. A
configuration-only check verifies that evolving growth cannot be
mislabelled as `single_fluid_effective_growth`; the dated test totals are
in [VALIDATION.md](../VALIDATION.md).

The spectrum in the component tests is controlled, not a survey model.
They verify exact cache restoration, retained old outputs, correct units,
explicit factorized/evolving input selection and preservation of the
supplied power amplitude. The equation comparison retains the existing
$`2\times10^{-11}`$ relative allowance for C/Python arithmetic, and a
separate $`\sigma_8`$ scalar change with unchanged power and normalized
growth leaves the shared result fixed. Covariance checks preserve the
declared mass/redshift axes and smoothing density, and saved files retain
separate fit and halo input records.
