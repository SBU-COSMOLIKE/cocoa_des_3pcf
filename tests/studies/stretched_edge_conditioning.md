# Stretched PUV coordinate: extreme-edge diagnostic

This diagnostic answers one question: near flattened triangles, how far
can the prepared (interpolated) residual drift from a direct
evaluation, when one ulp in a side ratio moves the transformed shape
coordinate by a few times $`10^{-9}`$? One ulp is one unit in the last
place of a double: the spacing between adjacent representable
floating-point numbers.

The single-core diagnostic used the controlled spectra from
`physical_inputs` and the alignment parameters from
`alignment_parameters`, both in `tests/cocoa_test_utils.py`, with:

    residual_scaling: 1
    shape_stretch: 10.106      # this diagnostic's value; the production
                               # configurations use 10.1062201
    coarse shape nodes: 17
    perimeter nodes: 7
    dense-table factor: 2
    Fourier bounds: [0.001, 300000]

The source triplet, the three tomographic source-bin indices of the
ordered legs, was `(0,1,0)`. No CAMB calculation or survey prediction
was run. BLAS and OpenMP each used one worker.

The saved record
[results/stretched_edge_conditioning.json](results/stretched_edge_conditioning.json)
is the source of every number on this page; the driver
[stretched_edge_conditioning.py](stretched_edge_conditioning.py)
reproduces that record byte for byte. The driver refuses to overwrite an
existing file, so a rerun names a new output:

```bash
python projects/des_3pcf/tests/studies/stretched_edge_conditioning.py \
    --output projects/des_3pcf/chains/stretched_edge_conditioning.json
```

The six diagnostic triangles use shape
indices `(0,-1)`, `(1,-2)`, `(-2,1)`, `(-1,0)`, `(2,-2)`, `(-2,2)` from the
original coarse axis. Negative indices count backward from the final node.
Their sides are `p*(u,v,1-u-v)` at the middle original perimeter node.
All triangles obey physical closure. Some are nearly flattened at the
precision of their represented side lengths. In the table, GGG is the
positive gravity-only projection at each actual triangle, used only as an
error scale; it is distinct from the equilateral perimeter scale used
internally when preparing the residual table.

| Ordered shape indices | Prepared residual / GGG | Direct residual / GGG |
|---|---:|---:|
| `(0,-1)` | 1285.9739760669856 | 1286.2870515972804 |
| `(1,-2)` | 49.18596143173448 | 49.186232529528795 |
| `(-2,1)` | 14.841491839520748 | 14.821239774897958 |
| `(-1,0)` | 387.59560949332945 | 387.5956094796842 |
| `(2,-2)` | 4.819009437408131 | 4.819009777887091 |
| `(-2,2)` | 1.4522560471633705 | 1.4521124978631375 |

For stretch `s`, width `w=0.5-u_min`, and
`x=2*(u-u_min)/w-1`, the inverse shape coordinate has derivative

```math
\frac{dt}{du}=
\frac{2\tanh s}{s\,w\,[1-\tanh^2(s)x^2]}.
```

Near the upper endpoint at this stretch, a one-ulp error in the ratio can
therefore become a few times $`10^{-9}`$ in the transformed coordinate. In
the first diagnostic triangle, reconstructing `ell2/(ell1+ell2+ell3)` gives
`0.5-5.551115123125783e-17`; its inverse coordinate differs from the intended
endpoint by `-4.39009195662976e-9`. For the third triangle, corresponding
coordinate differences are `1.8861046058304964e-10` and
`7.472911178751929e-11`. The interpolated residual is sensitive to these
small coordinate changes. Replacing only the inverse with a cancellation-
resistant exponential/logarithmic expression reduces some differences but
cannot remove uncertainty in the represented side ratios themselves.

As a separate check, changing the first side by one ulp changed the direct
residual by at most $`7.261\times10^{-7}`$ times GGG across these six
triangles (the largest change is at the third triangle), which is much
smaller than the largest prepared/direct discrepancies above. This check shows why a uniform tight knot tolerance
is inappropriate without examining coordinate conditioning and the
interpolated table's local variation; it does not bound every direction
of triangle perturbation.

The safety test keeps exact-endpoint and strict-axis-order checks, and
compares direct values only at physical interior knots with
`|dt/du|<5` and all three fractions between `0.01` and `0.49`. No query is
snapped, quantized, or clipped to make that test pass. The extreme values
above remain a numerical-study limitation: their effect on an actual mean
requires component-resolved triangle, multipole, and finite-estimator
refinement.
