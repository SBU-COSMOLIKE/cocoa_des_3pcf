# BiHalofit table refinement and the Y3 joint mean

This study measures the supplied-table errors of the BiHalofit bispectrum
route in a controlled four-row joint example, the accuracy of the fit's
own integrations, the squeezed-triangle regime, and a full 480-row DES Y3
mean comparison between the supplied and internal routes. The driver is
[bihalofit_refinement.py](bihalofit_refinement.py); the saved records are
[results/bihalofit_refinement.json](results/bihalofit_refinement.json),
[results/bihalofit_joint_y3.json](results/bihalofit_joint_y3.json) and
[results/bihalofit_cobaya_provider.json](results/bihalofit_cobaya_provider.json).

1. [What the equation tests establish](#equations)
2. [The refinement driver and its metric](#driver)
3. [Measured table errors](#tables)
4. [The fit's own integrations](#fit)
5. [The squeezed stress test](#squeezed)
6. [The 480-row DES Y3 mean comparison](#y3)
7. [The background control](#background)
8. [Limits of the physical calibration](#limits)
9. [Shared variance inputs](#shared)

## What the equation tests establish <a name="equations"></a>

The focused equation tests compare all four analytical components with
the installed pre-change C model, at three fit/read resolutions and in
both production and source-reference modes. They include flattened,
unequal and strongly squeezed triangles, permutation symmetry, the
tree-level equilateral limit and retained-input ownership. The first six
comparisons had a largest relative difference of $`3.8\times10^{-14}`$.

Their `2e-11` test allowance covers implementation arithmetic in this
controlled comparison; it is not an allowed survey prediction error.

## The refinement driver and its metric <a name="driver"></a>

The study driver [bihalofit_refinement.py](bihalofit_refinement.py)
writes and reloads every input before evaluating a four-row joint example
containing Map3, xi+, xi- and Map2. It fixes the full summed covariance,
including the two/three-point cross terms, and measures

```math
\Delta\chi^2=\Delta m^{\mathsf T}C^{-1}\Delta m.
```

It refines the full-bispectrum grid at fixed fit settings, then
investigates the fit quadrature and root separately. The synthetic data
$`m`$ of $`\Delta m`$ is the mean of a reference table refined twice more
in every axis than the finest level (33, 129, 65, 33 nodes), and its six
covariance terms give $`C`$. The driver writes both, with the inputs, to
`tests/data_vector/reference_bihalofit/` when it runs with `--freeze`;
`test_bihalofit_joint.py` reads that archive. Every native input
table, synthetic data vector, full covariance and mask has a saved hash.
The study refuses a non-positive-definite covariance rather than adding a
ridge or dropping modes.

The xi+, xi- and Map2 rows never read the bispectrum table, so within
one run the driver asserts that every refinement level reproduces them
exactly. Their difference from the archived reference mean is printed
and saved under `two_point_rows_vs_archive` as information; it is not a
check.

Its small source/power test input checks numerical integration of the
route; it does not establish DES convergence. A survey run must repeat
the test with its actual binning, scale cuts, covariance and parameter
points, then check derivatives and Fisher-information stability.

## Measured table errors <a name="tables"></a>

The quoted $`\Delta\chi^2`$ values are the committed record
[results/bihalofit_refinement.json](results/bihalofit_refinement.json).
It uses 41 matched fit/background redshifts, fixed coefficient-reader
boost 8, and full-table dense boost 2. The measured table errors are:

| Coarse nodes in z, ln r, ln u, v | $`\Delta\chi^2`$, full joint covariance |
| --- | --- |
| 5, 17, 9, 5 | 0.0393510 |
| 9, 33, 17, 9 | 0.00144530 |
| 17, 65, 33, 17 | 0.00000110388 |

Every number in the last column is the squared residual norm defined
above.

The record stores the SHA-256 hashes of the compiled extension and the
producer source that computed it, and it was run with four OpenMP
threads. The documented command rerun with a newer build prints
slightly different values, so a comparison must name which build it
quotes; a deliberate refresh replaces the record and its manifest entry
together ([how the saved records work](README.md#optional_studies)).

Within each run the xi+, xi- and Map2 rows remain identical across the
three table levels, and, with the archive written by the same build,
identical to the archived reference mean.

The permanent [joint test](../data_vector/test_bihalofit_joint.py)
requires the fine grid to improve on the medium grid and to stay below
0.00005, about three times the recorded fine-grid error. Its
[committed reference manifest](../data_vector/reference_bihalofit/manifest.json)
checks compressed inputs, synthetic data, full covariance and mask by
SHA-256 before the test reads them. The permanent test does not rebuild
its metric from mutable helper inputs. For this small input it is tighter
than the $`\Delta\chi^2 < 0.2`$ rule; it does not select production grids
for DES.

## The fit's own integrations <a name="fit"></a>

The fit's own integrations were varied separately, against a reference
rule with 4001 variance nodes, 8001 slope nodes and a relative radius
tolerance of $`10^{-10}`$:

| Fit rule, variance/slope nodes | Radius tolerance | Largest relative change of the queried full bispectrum |
|---|---:|---:|
| 1000 / 2000 (original) | $`10^{-5}`$ | $`1.545\times10^{-5}`$ |
| 2001 / 4001 (intermediate) | $`10^{-8}`$ | $`1.491\times10^{-8}`$ |

These are relative bispectrum changes, not covariance-weighted observable
errors. Tightening the root is therefore a distinct refinement from
increasing the new four-dimensional table.

## The squeezed stress test <a name="squeezed"></a>

The [squeezed stress test](../data_vector/test_bihalofit_python.py)
also samples short/middle side ratios of $`10^{-10}`$ and $`10^{-11}`$,
with nonzero gaps between the longer sides. In this regime the tree
formula combines large terms with opposite signs. Small rounding
differences in the two almost equal power values are amplified before the
terms cancel. The measured relative differences are:

| Compared quantity in the squeezed regime | Largest relative difference |
|---|---:|
| Production full bispectrum | $`6.21\times10^{-7}`$ |
| Source-cubic comparison | $`2.80\times10^{-6}`$ |
| Tree diagnostic | $`6.57\times10^{-5}`$ |

The one-halo piece still agreed near floating-point precision.

This test keeps the ordinary tight equation comparison unchanged. It
reconstructs the tree kernel independently at 80 decimal digits, using
each route's actual power values, and checks an error bound that includes
the propagated power rounding and the sizes of the unsubtracted terms.
The decimal arithmetic belongs only to validation. Full-table positivity
and a final observable comparison remain necessary: the stress test is
not a reason to ignore errors merely because a triangle is squeezed.

## The 480-row DES Y3 mean comparison <a name="y3"></a>

The [joint DES Y3 record](results/bihalofit_joint_y3.json) uses 400
two-point shear-correlation entries and 80 third-order aperture entries,
with the full fixed public simulation covariance. Every row is retained
by an all-one mask, including the two/three-point cross-covariance. The
simulated data vector, source reconstruction, power, Hubble rate, growth
and finite-triangle assumptions of that time are fixed across the
comparison.

In particular, the triangle model sampled two side lengths and their
included angle (side–angle–side, SAS): 10 side bins from 8 to 80 arcmin
and 63 angle bins. The likelihood now uses the measured side bins instead
([the estimator study](estimator_conventions.md)).

The baseline uses uniform ranges from 0 to 3.1 in redshift, from -18 to
12 in the logarithm of the middle wavenumber, from -24 to 0 in the
logarithm of the short/middle ratio, and from 0 to 1 in the gap/short
ratio. The dense boost is one in every case. The internal-model data
chi-squared is 25.2934888162 at this single NLA fiducial point. The
observed convergence is:

| Nodes in z, ln r, ln u, v | $`\Delta\chi^2_{\mathrm{data}}`$ | $`\delta^{\mathsf T}C^{-1}\delta`$ |
| --- | --- | --- |
| 9, 65, 33, 9 | -0.5713294 | 0.04115738 |
| 17, 97, 49, 17 | -0.3131430 | 0.01176530 |
| 33, 129, 65, 25 | -0.1573676 | 0.003453150 |
| 49, 193, 97, 33 | -0.08315490 | 0.0007998647 |

The columns measure different things. Let $`\delta`$ be the supplied mean
minus the internal mean, $`m_{\mathrm{ref}}`$ the internal mean, and
$`d`$ the fixed data vector. Then

```math
\Delta\chi^2_{\mathrm{data}}
 = 2(m_{\mathrm{ref}}-d)^{\mathsf T}C^{-1}\delta
   + \delta^{\mathsf T}C^{-1}\delta .
```

The first term depends on the existing residual relative to this
particular data realization, and can be negative. The squared vector
difference in the last column is nonnegative. Both decrease in magnitude
with grid refinement here. All 400 two-point entries remain
byte-identical; the changes enter the aperture part of the vector.

The retired optional configuration
(`configs/des_y3_supplied_bihalofit.yaml`, kept in Git history) used the
49/193/97/33 counts tested here; its absolute data chi-squared shift is
below 0.2 at this fiducial point. There has been no Fisher-derivative
convergence test for this baseline table, so parameter-space checks and
further refinement are required before interpreting forecasts with these
particular counts. The fixed NLA covariance and the declared source and
finite-triangle assumptions also remain part of that forecast.

## The background control <a name="background"></a>

The background change was measured independently. The supplied Hubble
rate and CAMB agree to a maximum relative difference of
$`2.22\times10^{-16}`$. Replacing CAMB's matter-density history by the
older radiation-free history on the same final grid changes the data
chi-squared by $`-2.95\times10^{-6}`$ relative to the CAMB-background
result; the squared vector difference for that replacement is
$`1.39\times10^{-10}`$.

This control shows that the density history accounts for only a small
part of the measured route difference at this point; it does not
establish general neutrino or dark-energy accuracy.

## Limits of the physical calibration <a name="limits"></a>

Implementation agreement does not extend the physical calibration of the
fit. Takahashi et al. calibrated dark-matter-only simulations, including
constant-$`w`$ cosmologies. This port does not establish an accurate
massive-neutrino or arbitrary-$`w_0w_a`$ bispectrum.

Its use of $`P_{\mathrm{L}}(k,0)D(z)^2`$ imposes scale-independent
growth; supplying a more complete background does not remove that
approximation. Baryonic feedback remains a separately supplied response.
Matching the measurement, finite triangle cuts, IA prescription and
covariance assumptions of the published three-point analyses remains
necessary for reproducing their inferences.

## Shared variance inputs <a name="shared"></a>

Both the direct project producer and the optional Cobaya theory block can
consume Gaussian and top-hat variances from the ordinary CosmoLike FFTLog
engine; the controls, defaults and acceptance statement are in
shared smoothing controls (`cosmolike/3pcf/README.md` in the CosmoLike core, section "Shared smoothing controls"),
and the acceptance measurements are in
[the shared-variance record](shared_variance_validation.md).
