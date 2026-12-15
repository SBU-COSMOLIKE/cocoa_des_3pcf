"""Check independence of projection queries and the transform schedule.

A new output query or a higher retained Legendre order does not change
the integrand of any existing coefficient. SIMD (single instruction,
multiple data) lets the compiled loop process several float64 values
per instruction; a count that is not a multiple of that vector width
leaves a scalar tail evaluated one value at a time. The compiler must
use the same rounding for a scalar tail and a vector lane. These checks
isolate that requirement from physical resolution changes: all triangle
nodes, angular weights and interpolation cells remain fixed.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s \
        ./projects/des_3pcf/tests/data_vector/test_multipole_lane_invariance.py
"""

import importlib.util
import os
import sys
import numpy as np
import pytest
# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "cocoa_test_utils.py",
    )
    harness_spec = importlib.util.spec_from_file_location(HARNESS_NAME, harness_path)
    sys.modules[HARNESS_NAME] = importlib.util.module_from_spec(harness_spec)
    # If the harness fails while loading, drop the half-built module so
    # every later test file reports this error, not a missing name.
    try:
        harness_spec.loader.exec_module(sys.modules[HARNESS_NAME])
    except BaseException:
        del sys.modules[HARNESS_NAME]
        raise
u = sys.modules[HARNESS_NAME]
from theory.bihalofit.variance import reference_physics_model


def prepared_grid(
    model,  # prepared physical model supplying the requested predictions
    adapter,  # public interface to exercise (production or notebook)
    settings,  # numerical settings used to prepare this calculation
):
    """Prepare the same ordered TATT source triplet through either adapter."""
    arguments = {
        "bins": np.asarray([
            0,
            1,
            0,
        ], dtype=np.int32),
        "parameters": {
            "a1": 0.4,
            "a2": 0.7,
            "bta": 0.3,
        },
        "settings": settings,
    }
    if "notebook" == adapter:
        return model.projection_grid_notebook(**arguments)
    return model.projection_grid(**arguments)


def read_multipoles(
    grid,  # prepared bispectrum projection grid used for interpolation
    adapter,  # public interface to exercise (production or notebook)
    ell,  # angular multipole values used by the calculation
):
    """Read coefficients without changing the retained projection grid."""
    if "notebook" == adapter:
        return grid.multipoles_notebook(ell=ell)
    return grid.multipoles(ell=ell)


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_added_query_keeps_existing_multipoles(
    physical_model,  # owned model supplying power and the projected bispectrum
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """Appending one ell moves the third query from tail to vector lane."""
    settings = u.compact_grid_settings(reference_mode=reference_mode)
    grid = prepared_grid(
        model=physical_model,
        adapter=adapter,
        settings=settings,
    )
    ell = np.asarray([
        130.0,
        280.0,
        610.0,
        970.0,
    ])
    three = read_multipoles(
        grid=grid,
        adapter=adapter,
        ell=ell[:3].copy(),
    )
    four = read_multipoles(
        grid=grid,
        adapter=adapter,
        ell=ell,
    )
    u.assert_bits(
        actual=four[:, :3, :3],
        expected=three,
        context=f"{adapter}: added ell query",
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_added_order_keeps_existing_multipoles(
    physical_model,  # owned model supplying power and the projected bispectrum
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """Preparing L=3 must not change the L=2 angular integral."""
    settings = u.compact_grid_settings(reference_mode=reference_mode)
    settings["lmax"] = 2
    low = prepared_grid(
        model=physical_model,
        adapter=adapter,
        settings=settings,
    )
    settings["lmax"] = 3
    high = prepared_grid(
        model=physical_model,
        adapter=adapter,
        settings=settings,
    )
    # Four requested nodes keep the interpolation reader entirely in SIMD,
    # isolating the scalar tail in the earlier Legendre preparation.
    ell = np.asarray([
        130.0,
        280.0,
        610.0,
        970.0,
    ])
    low_values = read_multipoles(
        grid=low,
        adapter=adapter,
        ell=ell,
    )
    high_values = read_multipoles(
        grid=high,
        adapter=adapter,
        ell=ell,
    )
    u.assert_bits(
        actual=high_values[:3],
        expected=low_values,
        context=f"{adapter}: added Legendre order",
    )


# Unrequested outputs must not change a retained physical prediction.
#
# Adding an unused source triplet, ell query, Legendre order or aperture
# filter moves some outputs between scalar tails and SIMD lanes (SIMD =
# single instruction, multiple data: the compiled loop processes several
# float64 values per instruction, and a leftover count runs one value at
# a time as the scalar tail). The
# physical inputs and quadrature are unchanged, so the retained values must
# match bitwise. These checks isolate arithmetic grouping from refinement.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s         ./projects/des_3pcf/tests/data_vector/test_multipole_lane_invariance.py

@pytest.fixture(scope="module")
def lane_model(compiled):
    """Use the same controlled spectra, with short explicit LOS integration."""
    inputs = u.physical_inputs()
    inputs["los_z"] = np.array([
        0.15,
        0.5,
        1.0,
        1.8,
    ])
    inputs["source_readers"] = False
    return reference_physics_model(factory=compiled.PhysicsModel, **inputs)


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("component", [
    0,
    1,
    2,
])
def test_unused_source_triplet_preserves_projected_values(
    lane_model,  # model for testing the same query at different array indices
    adapter,  # public interface to exercise (production or notebook)
    component,  # bispectrum or projected component to query
):
    """The residual is checked alone so a large lensing baseline cannot hide it."""
    settings = u.compact_grid_settings(reference_mode=0)
    settings["prepare_multipoles"] = 0
    parameters = {
        "a1": 0.5,
        "a2": 0.8,
        "bta": 0.6,
        "ct": 0.2,
    }
    bins = np.array([[
        0,
        1,
        0,
    ], [
        1,
        0,
        0,
    ]], dtype=np.int32)
    prepare = lane_model.projection_grids
    if "notebook" == adapter:
        prepare = lane_model.projection_grids_notebook
    alone = prepare(
        bins=bins[:1].copy(),
        parameters=parameters,
        settings=settings,
    )
    paired = prepare(
        bins=bins.copy(),
        parameters=parameters,
        settings=settings,
    )
    scale = np.geomspace(
        start=25.0,
        stop=3000.0,
        num=50,
    )
    triangles = np.column_stack((
        scale,
        1.23 * scale,
        1.48 * scale,
    ))
    expected = alone[0].projected(sides=triangles, component=component)
    actual = paired[0].projected(sides=triangles, component=component)
    assert np.any(0.0 != expected)
    u.assert_bits(
        actual=actual,
        expected=expected,
        context=f"{adapter}: unused source triplet, component {component}",
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_extra_legendre_order_preserves_direct_multipoles(
    lane_model,  # model for testing the same query at different array indices
    adapter,  # public interface to exercise (production or notebook)
):
    """Lmax changes output count, while nmu fixes the same angular quadrature."""
    evaluate = lane_model.multipoles
    if "notebook" == adapter:
        evaluate = lane_model.multipoles_notebook
    arguments = {
        "ell": np.array([
            83.0,
            167.0,
            331.0,
            653.0,
        ]),
        "bins": np.array([
            0,
            1,
            0,
        ], dtype=np.int32),
        "parameters": {
            "a1": 0.5,
            "a2": 0.8,
            "bta": 0.6,
        },
        "nmu": 12,
    }
    three = evaluate(**arguments, lmax=2)
    four = evaluate(**arguments, lmax=3)
    assert np.any(0.0 != three)
    u.assert_bits(
        actual=four[:3],
        expected=three,
        context=f"{adapter}: extra Legendre order",
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("source_readers", [False, True])
@pytest.mark.parametrize("query", [
    "one_to_two",
    "three_to_four",
    "mixed_extrapolation",
])
def test_unused_ell_preserves_nla_power(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    source_readers,  # upstream spline readers used for the independent comparison
    query,  # choice of added or extrapolated multipole query in the paired comparison
):
    """A paired extrapolated query must not change its valid companion lane."""
    inputs = u.physical_inputs()
    inputs["source_readers"] = source_readers
    inputs["los_z"] = np.array([
        0.15,
        0.5,
        1.0,
        1.8,
    ])
    model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    evaluate = model.nla_power
    if "notebook" == adapter:
        evaluate = model.nla_power_notebook
    ell = np.array([83.0, 167.0])
    count = 1
    if "three_to_four" == query:
        ell = np.array([
            83.0,
            167.0,
            331.0,
            653.0,
        ])
        count = 3
    elif "mixed_extrapolation" == query:
        ell = np.array([83.0, 1.0e12])
    arguments = {
        "bins": np.array([0, 1], dtype=np.int32),
        "parameters": {"a1": 0.6, "eta1": -1.3},
    }
    alone = evaluate(ell=ell[:count].copy(), **arguments)
    extended = evaluate(ell=ell.copy(), **arguments)
    assert np.all(np.isfinite(extended))
    assert np.any(0.0 != alone)
    u.assert_bits(
        actual=extended[:count],
        expected=alone,
        context=f"{adapter}: unused ell, {query}",
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_unused_aperture_filter_preserves_full_integral(
    lane_model,  # model for testing the same query at different array indices
    adapter,  # public interface to exercise (production or notebook)
):
    """One extra radius triple changes lanes but no Fourier integration node."""
    evaluate = lane_model.aperture_full
    if "notebook" == adapter:
        evaluate = lane_model.aperture_full_notebook
    ell = np.array([
        83.0,
        167.0,
        331.0,
        653.0,
        1259.0,
    ])
    phi = (np.arange(6) + 0.5) * (2.0 * np.pi / 6.0)
    filters = np.array([[
        0.002,
        0.003,
        0.004,
    ], [
        0.004,
        0.003,
        0.002,
    ]])
    arguments = {
        "ell": ell,
        "dell": np.array([
            65.0,
            123.0,
            245.0,
            477.0,
            917.0,
        ]),
        "phi": phi,
        "dphi": np.full(6, 2.0 * np.pi / 6.0),
        "bins": np.array([
            0,
            1,
            0,
        ], dtype=np.int32),
        "parameters": {
            "a1": 0.5,
            "a2": 0.8,
            "bta": 0.6,
        },
    }
    alone = evaluate(filters=filters[:1].copy(), **arguments)
    extended = evaluate(filters=filters.copy(), **arguments)
    assert np.any(0.0 != alone)
    u.assert_bits(
        actual=extended[:1],
        expected=alone,
        context=f"{adapter}: unused aperture filter",
    )


# Check ownership of the smallest angular-mode schedules bit for bit.
#
# An angular mode M contributes to four natural shear components. The
# ordered-leg transform calculates negative and positive M separately;
# the historical transform reconstructs negative modes from transposes.
# Modes M=+/-1 share some inverse transforms, so their scheduling differs
# from the other modes. Cutoffs zero, one and two exercise the boundaries
# between an empty mode pair, the shared pair and additional ordinary jobs.
#
# These tests reuse the asymmetric multipole table and notebook adapter
# helper of tests/cocoa_test_utils.py. They compare execution order,
# scratch ownership and component conventions, not a new physical formula.
# The independent FFT and Gaussian-moment references remain in the original
# transform tests. Every comparison here includes the float64 sign bit.
# Ordinary checks request at most four OpenMP workers; BLAS remains serial
# under the project's test environment.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s         ./projects/des_3pcf/tests/data_vector/test_multipole_lane_invariance.py

def assert_component_bits(
    actual,  # result produced by the route under test
    expected,  # reference result to compare with the calculated values
    context,  # description identifying the worker or reuse state on failure
):
    """Compare all real and imaginary component entries, including signed zero.

    Arguments:
      actual, expected = (real, imag) tuples, each array float64[4,3,3,3] for the
                         shared small-transform inputs' components, two sides and
                         angles.
      context          = description identifying the worker or reuse state on
                         failure.
    Raises:
      AssertionError when any float64 bit pattern differs.
    """
    for part, name in enumerate(("real", "imag")):
        u.assert_bits(
            actual=actual[part],
            expected=expected[part],
            context=f"{context}: {name} natural components changed bits",
        )


@pytest.mark.parametrize("mmax", [
    0,
    1,
    2,
])
@pytest.mark.parametrize("ordered_legs", [False, True])
@pytest.mark.parametrize("convention", ["fastnc", "treecorr"])
@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_small_mode_schedule_and_reuse(
    compiled,  # compiled DES 3PCF transform interface
    mmax,  # angular cutoff zero, one or two; lmax remains three
    ordered_legs,  # explicit signed modes or historical transpose assembly
    convention,  # fastnc or TreeCorr component ordering and signs
    adapter,  # borrowed production input or copied notebook input
):
    """Independent worker capacities and reused plans retain identical outputs.

    A separate serial plan supplies frozen copies of both input results.
    The three candidate plans are constructed for one, two and four workers,
    then interleaved while their input multipoles change and return. The
    notebook route supplies read-only strided arrays through its existing
    helper, exercising copies around the same retained C plan.

    Arguments:
      compiled     = project extension supplied by the existing session fixture.
      mmax         = angular cutoff zero, one or two; lmax remains three.
      ordered_legs = explicit signed modes or historical transpose assembly.
      convention   = fastnc or TreeCorr component ordering and signs.
      adapter      = borrowed production input or copied notebook input.
    Raises:
      AssertionError for a changed output bit or an input change with no effect.
    Side effects:
      Changes OpenMP's requested worker count and restores it to one even
      after a failed comparison. No files, timings or survey data are used.
    """
    (
        ell,
        phi,
        indices,
        multipoles,
    ) = u.small_transform_inputs()
    arguments = {
        "ell": ell,
        "phi": phi,
        "indices": indices,
        "lmax": multipoles.shape[0] - 1,
        "mmax": mmax,
        "npsi": 0,
        "projection": "X",
        "convention": convention,
        "ordered_legs": ordered_legs,
    }
    # Reversing only ell1 changes triangle dependence, rather than merely
    # scaling a cached answer. A copy retains the production layout contract.
    changed = np.ascontiguousarray(multipoles[:, ::-1, :])
    try:
        compiled.set_omp_threads(nthreads=1)
        reference_plan = compiled.production.TransformPlan(**arguments)
        references = []
        for values in (multipoles, changed):
            result = reference_plan.natural_components(b_l=values)
            # Own both reference arrays: later scratch reuse must not alter
            # the comparison target, even if an output-ownership bug appears.
            references.append((result[0].copy(), result[1].copy()))
        changed_output = False
        for part in range(2):
            changed_output = changed_output or not np.array_equal(
                a1=references[0][part].view(dtype=np.uint64),
                a2=references[1][part].view(dtype=np.uint64),
            )
        assert changed_output, "The changed multipoles must reach the shear outputs."

        plans = []
        for workers in (
            1,
            2,
            4,
        ):
            compiled.set_omp_threads(nthreads=workers)
            plan = compiled.production.TransformPlan(**arguments)
            plans.append((workers, plan))
            actual = u.natural(
                compiled=compiled,
                adapter=adapter,
                plan=plan,
                multipoles=multipoles,
            )
            assert_component_bits(
                actual=actual,
                expected=references[0],
                context=f"{adapter}, {workers} workers, independent plan",
            )

        for workers, plan in plans:
            actual = u.natural(
                compiled=compiled,
                adapter=adapter,
                plan=plan,
                multipoles=changed,
            )
            assert_component_bits(
                actual=actual,
                expected=references[1],
                context=f"{adapter}, {workers} workers, changed multipoles",
            )
        # Each retained plan owns its worker capacity. Reducing the global
        # request must not reinterpret that plan's scratch layout or M slots.
        compiled.set_omp_threads(nthreads=1)
        for workers, plan in reversed(plans):
            actual = u.natural(
                compiled=compiled,
                adapter=adapter,
                plan=plan,
                multipoles=multipoles,
            )
            assert_component_bits(
                actual=actual,
                expected=references[0],
                context=f"{adapter}, {workers} workers, original multipoles restored",
            )
    finally:
        compiled.set_omp_threads(nthreads=1)
