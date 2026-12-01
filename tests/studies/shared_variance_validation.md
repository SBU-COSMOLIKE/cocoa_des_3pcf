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
2. [The acceptance criteria](#criteria)
3. [The first comparison, and why it failed](#first)
4. [The diagnosis](#diagnosis)
5. [The passing comparisons](#passing)
6. [Component checks](#components)

## What the shared route supplies <a name="route"></a>

The optional shared route supplies copied smoothing results from the
ordinary CosmoLike FFTLog engine to the C fit, the Python BiHalofit
producer and the analytic covariance. The local reference calculation
remains selected by default, and no stored survey reference was
regenerated for these comparisons.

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

The first full NLA comparison retained 400 two-point and 80 aperture
rows, 17 parameters, the same covariance, and two derivative spacings,
with all shared sampling controls doubled. All two-point rows at all 103
evaluated points were bitwise identical, and the mean difference was
$`\Delta\chi^2=2.1594\times10^{-4}`$, inside its bound. The derivative
and marginalization criteria failed:

| Quantity, largest change | At step $`h`$ | At step $`h/2`$ | Bound |
|---|---:|---:|---:|
| Whitened derivative column | 0.2822% | 0.2510% | 0.1% |
| Marginalized parameter error | 4.0321% | 2.0651% | 0.5% |
| Parameter-pair FoM | 5.2781% | 2.3896% | 0.5% |

Refining the shared sampling from baseline to twice baseline also changed
a pair FoM by up to 0.5953%, above the 0.5% criterion on its own.

## The diagnosis <a name="diagnosis"></a>

The discrepancy traces to a normalization difference together with the
CAMB transfer sampling behind it. The legacy calculation renormalizes the
input power spectrum to its scalar $`\sigma_8`$; at the fiducial that
multiplier is about 0.999686. Shared smoothing instead preserves the
input power amplitude.

As a diagnostic only, the comparison retained the old renormalization as
an explicit multiplier on the shared route's linear power. At four-times
shared sampling that multiplier brought the NLA comparison within 0.014%
per derivative and 0.172% per parameter-pair FoM of the refined local
reference, at both derivative steps; without it, the FoM discrepancy
persisted. The multiplier never enters the production adapter.

Refining the input spectrum removes the multiplier instead of adopting
it. With

    CAMB AccuracyBoost: 2
    k_per_logint: 50          # transfer samples per log-k interval
    output samples: 1025 uniform log-k nodes

the multiplier is within $`1.5\times10^{-7}`$ of unity, so the shared
route keeps the supplied power amplitude with no correction.

## The passing comparisons <a name="passing"></a>

On the refined CAMB inputs the acceptance comparisons pass. The full NLA
comparison passes at four- and eight-times shared sampling. The full TATT
comparison at four-times shared sampling gives, with bitwise identical
two-point rows:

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
