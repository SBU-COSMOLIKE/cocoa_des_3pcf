"""Print the numbers of the stretched-edge diagnostic (stretched_edge_conditioning.md).

Prepared (interpolated) and direct TATT residuals, each divided by the
positive gravity-only GGG at the same triangle, at six extreme shape knots
of a stretched PUV table; the side-ratio and chart-coordinate roundoff of
the first and third triangles; and the largest direct-residual change when
the first side moves by one ulp. The prepared residual reads the
precomputed projection grid back at its own knots; the direct residual
evaluates the model at the same reconstructed triangles without the grid.
One OpenMP worker, serial BLAS, controlled spectra from the shared test
harness (no CAMB, no survey data). Runs in about a second and asserts
nothing beyond positive GGG: the printed record is the result.

Run from activated Cocoa:

    python projects/des_3pcf/tests/studies/stretched_edge_conditioning.py \
        --output projects/des_3pcf/tests/studies/results/stretched_edge_conditioning.json
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name. It imports only the
# standard library, so the thread variables below are set before NumPy.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "cocoa_test_utils.py",
    )
    harness_spec = importlib.util.spec_from_file_location(HARNESS_NAME, harness_path)
    sys.modules[HARNESS_NAME] = importlib.util.module_from_spec(harness_spec)
    try:
        harness_spec.loader.exec_module(sys.modules[HARNESS_NAME])
    except BaseException:
        del sys.modules[HARNESS_NAME]
        raise
u = sys.modules[HARNESS_NAME]

# Shape-axis stretch of the diagnostic (production uses 10.1062201).
STRETCH = 10.106
# Ordered (u, v) indices on the coarse shape axis; negative ones count
# backward from the last node.
SHAPE_INDICES = (
    (0, -1),
    (1, -2),
    (-2, 1),
    (-1, 0),
    (2, -2),
    (-2, 2),
)
# Unequal ordered source bins, as in tests/data_vector/test_piecewise_physics.py.
SOURCE_BINS = (
    0,
    1,
    0,
)
# Intrinsic-alignment coefficients of test_piecewise_physics.py.
ALIGNMENT = {
    "a1": 0.4,
    "eta1": 0.2,
    "a2": 0.7,
    "eta2": -0.3,
    "bta": 0.6,
    "ct": 0.2,
    "power_mode": 2,
}


def chart_coordinate(
    ratio,  # physical triangle side ratio to map onto the shape coordinate
    minimum,  # smallest ratio in the bounded triangle-shape domain
    stretch,  # stretch of the bounded triangle-shape interpolation coordinate
):
    """The core's bounded-tanh chart, physics_grid_3pcf.c shape_to_coordinate."""
    import numpy as np

    if ratio <= minimum:
        return -1.0
    if 0.5 <= ratio:
        return 1.0
    normalized = 2.0 * (ratio - minimum) / (0.5 - minimum) - 1.0
    return float(np.arctanh(np.tanh(stretch) * normalized) / stretch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new JSON record; an existing file is refused",
    )
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError(f"{options.output} exists; choose a new file.")
    u.serial_blas(os.environ)
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(u.CORE_DIR))
    sys.path.insert(0, str(u.INTERFACE_DIR))
    import numpy as np
    import cosmolike_des_3pcf_interface as compiled
    from theory.bihalofit.variance import reference_physics_model

    compiled.set_omp_threads(nthreads=1)
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(factory=factory, **u.physical_inputs())
    settings = u.compact_grid_settings(reference_mode=0)
    settings.update(
        residual_scaling=1,
        prepare_multipoles=0,
        lmax=3,
        ell_min=0.001,
        ell_max=3.0e5,
        np=7,
        nshape=17,
        shape_stretch=STRETCH,
    )
    bins = np.asarray(SOURCE_BINS, dtype=np.int32)
    grid = model.projection_grid(
        bins=bins,
        parameters=ALIGNMENT,
        settings=settings,
    )

    # Original (coarse) knots: the dense table keeps every table_boost-th node.
    axes = grid.axes()
    stride = settings["table_boost"]
    shape = axes["pu"][::stride]
    perimeter = np.exp(axes["log_p"][::stride])
    middle_perimeter = perimeter[perimeter.size // 2]
    sides = []
    for first, second in SHAPE_INDICES:
        fractions = [
            shape[first],
            shape[second],
            1.0 - shape[first] - shape[second],
        ]
        sides.append(middle_perimeter * np.asarray(fractions))
    sides = np.asarray(sides, dtype=np.float64)

    def direct(
        triangles,  # triangle side lengths supplied to the direct projection
        parameters,  # physical parameters supplied to the projected model
        component,  # bispectrum or projected component to query
    ):
        return model.projected(
            sides=triangles,
            bins=bins,
            parameters=parameters,
            component=component,
        )

    gravity = dict(
        ALIGNMENT,
        a1=0.0,
        a2=0.0,
        bta=0.0,
        ct=0.0,
    )
    ggg = direct(
        sides,
        gravity,
        component=1,
    )
    if not np.all(0.0 < ggg):
        raise ValueError(f"GGG must be positive at every triangle; got {ggg}.")
    prepared = grid.projected(sides=sides, component=2) / ggg
    direct_residual = direct(
        sides,
        ALIGNMENT,
        component=2,
    ) / ggg

    # Chart roundoff: the coordinate of each reconstructed ratio against the
    # uniform coordinate of the knot it was built from.
    uniform = np.linspace(
        -1.0,
        1.0,
        shape.size,
    )
    minimum = shape[0]
    first_ratio = sides[0, 1] / np.sum(sides[0])
    first_offset = chart_coordinate(
        first_ratio,
        minimum,
        STRETCH,
    ) - uniform[-1]
    third_offsets = []
    for position, index in ((0, SHAPE_INDICES[2][0]), (1, SHAPE_INDICES[2][1])):
        ratio = sides[2, position] / np.sum(sides[2])
        third_offsets.append(chart_coordinate(
            ratio,
            minimum,
            STRETCH,
        ) - uniform[index])

    # Move the first side of each triangle by one ulp.
    ulp_changes = []
    for row in range(len(sides)):
        moved = sides[row:row + 1].copy()
        moved[0, 0] = np.nextafter(moved[0, 0], np.inf)
        change = direct(
            moved,
            ALIGNMENT,
            component=2,
        )[0] / ggg[row]
        ulp_changes.append(abs(change - direct_residual[row]))

    record = {
        "study": "tests/studies/stretched_edge_conditioning.md",
        "settings": {key: settings[key] for key in sorted(settings)},
        "source_bins": list(SOURCE_BINS),
        "alignment": ALIGNMENT,
        "shape_indices": [list(pair) for pair in SHAPE_INDICES],
        "prepared_residual_over_ggg": prepared.tolist(),
        "direct_residual_over_ggg": direct_residual.tolist(),
        "first_ratio_minus_half": float(first_ratio - 0.5),
        "first_coordinate_offset": first_offset,
        "third_coordinate_offsets": third_offsets,
        "one_ulp_direct_change_over_ggg": ulp_changes,
        "extension_sha256": hashlib.sha256(
            Path(compiled.__file__).read_bytes()).hexdigest(),
    }
    options.output.write_text(json.dumps(
        record,
        indent=1,
        allow_nan=False,
    ) + "\n")
    print(json.dumps(record, indent=1))


if "__main__" == __name__:
    main()
