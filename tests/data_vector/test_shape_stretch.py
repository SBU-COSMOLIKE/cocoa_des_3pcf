"""Check the optional PUV shape coordinate and retained-query ownership.

The PUV grid samples triangles by perimeter (the log_p axis) and by
the first two side-to-perimeter fractions (the pu axis); the three
fractions sum to one. shape_stretch is a hyperbolic-tangent stretch
of the fraction axis: the production candidate value 10.106
concentrates sampling near squeezed triangles, and omitting the
keyword selects the same path as an explicit 3.0.

These tests evaluate actual well-conditioned physical coarse knots.
Axis endpoints are checked as coordinate definitions, not as
extreme-triangle accuracy. Direct radial projection supplies the
reference, and positive GGG (the pure lensing bispectrum, with no
intrinsic-shape field) supplies the error scale. The tests do not set
an accuracy requirement for a survey mean between those knots.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_shape_stretch.py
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


CANDIDATE_STRETCH = 10.106


def shape_settings(
    stretch,  # stretch of the bounded triangle-shape interpolation coordinate
    multipoles=False,  # whether to prepare the projected bispectrum multipoles
):
    """Use a small table spanning the same Fourier bounds as the diagnosis."""
    settings = u.settings_for_test(
        reference_mode=0,
        scaling=1,
        multipoles=multipoles,
    )
    settings.update(
        ell_min=0.001,
        ell_max=3.0e5,
        np=7,
        nshape=17,
    )
    if stretch is not None:
        settings["shape_stretch"] = stretch
    return settings


def interior_knots(
    grid,  # prepared bispectrum projection grid used for interpolation
    settings,  # numerical settings used to prepare this calculation
):
    """Choose physical original knots with a bounded inverse-chart derivative.

    Each selected ratio has |dt/du|<5 in this chart. A represented ratio's
    one-ulp uncertainty therefore remains of order machine precision in t,
    unlike the extreme-edge diagnostic retained separately. The third side
    is also bounded away from zero and one half, keeping physical closure
    independent of a machine-scale nearly flattened triangle.
    """
    axes = grid.axes()
    stride = settings["table_boost"]
    shape = axes["pu"][::stride]
    perimeter = np.exp(axes["log_p"][::stride])
    middle = shape.size // 2
    indices = (
        (middle, middle + 1),
        (middle + 1, middle),
        (middle + 1, middle + 1),
    )
    minimum = shape[0]
    stretch = settings["shape_stretch"]
    tangent = np.tanh(stretch)
    triangles = []
    for first, second in indices:
        fractions = np.asarray(
            [
                shape[first],
                shape[second],
                1.0 - shape[first] - shape[second],
            ],
        )
        assert np.all(0.01 < fractions)
        assert np.all(0.49 > fractions)
        normalized = 2.0 * (fractions[:2] - minimum) / (0.5 - minimum) - 1.0
        sensitivity = 2.0 * tangent / (
            stretch * (0.5 - minimum) * (1.0 - (tangent * normalized) ** 2)
        )
        assert np.all(5.0 > sensitivity)
        triangles.append(perimeter[perimeter.size // 2] * fractions)
    return np.asarray(triangles, dtype=np.float64)


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_candidate_shape_axes_and_interior_physical_knots(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """The stretched axis is ordered and its interior knots retain physical values.

    The absolute error is scaled by positive GGG, which remains
    meaningful if a residual is close to zero. The selected coordinates
    have bounded inverse sensitivity. This is a knot-reconstruction
    check; it neither constrains extreme-edge triangles nor sets an
    accuracy tolerance for interpolated survey predictions.
    """
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    settings = shape_settings(stretch=CANDIDATE_STRETCH)
    parameters = u.alignment_parameters()
    grid = u.make_grid(
        model=model,
        adapter=adapter,
        parameters=parameters,
        settings=settings,
    )
    axes = grid.axes()
    minimum = min(1.0e-6, 0.25 * settings["ell_min"] / settings["ell_max"])
    assert axes["pu"][0] == minimum
    assert 0.5 == axes["pu"][-1]
    assert np.all(np.isfinite(axes["pu"]))
    assert np.all(0.0 < np.diff(axes["pu"]))
    sides = interior_knots(grid=grid, settings=settings)
    expected = u.direct_values(
        model=model,
        sides=sides,
        parameters=parameters,
        component=2,
    )
    actual = u.read_grid(
        grid=grid,
        adapter=adapter,
        sides=sides,
        component=2,
    )
    scale = u.gravity_scale(model=model, sides=sides)
    assert np.any(0.0 != expected), "The interior TATT residual was not reached"
    np.testing.assert_allclose(
        actual=actual / scale,
        desired=expected / scale,
        rtol=2.0e-8,
        atol=2.0e-8,
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_omitted_shape_stretch_matches_explicit_default(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Omitting the new keyword selects exactly the current stretch-three path.

    This compares two current constructor choices. It does not assert that
    the new exact-endpoint handling has every bit of an older executable's
    inverse hyperbolic-tangent round trip.
    """
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    parameters = u.alignment_parameters()
    grids = []
    for stretch in (None, 3.0):
        settings = shape_settings(stretch=stretch, multipoles=True)
        grids.append(
            u.make_grid(
                model=model,
                adapter=adapter,
                parameters=parameters,
                settings=settings,
            ),
        )
    first_axes = grids[0].axes()
    second_axes = grids[1].axes()
    for name in first_axes:
        u.assert_bits(
            actual=first_axes[name],
            expected=second_axes[name],
            context=f"Omitted stretch changed the {name} axis",
        )
    sides = np.asarray(
        [
            [
                190.0,
                280.0,
                360.0,
            ],
            [
                430.0,
                170.0,
                310.0,
            ],
        ]
    )
    for component in (
        0,
        1,
        2,
    ):
        u.assert_bits(
            actual=u.read_grid(
                grid=grids[0],
                adapter=adapter,
                sides=sides,
                component=component,
            ),
            expected=u.read_grid(
                grid=grids[1],
                adapter=adapter,
                sides=sides,
                component=component,
            ),
            context=f"Omitted stretch changed projected component {component}",
        )
    u.assert_bits(
        actual=u.old_route(compiled=compiled, grid=grids[0]),
        expected=u.old_route(compiled=compiled, grid=grids[1]),
        context="Omitted stretch changed prepared multipoles or aperture output",
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_shape_stretch_workers_and_retained_query(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """A reused multipole query must read each changed shape table's values.

    The multipole interpolation axes stay fixed when only shape_stretch
    changes. Reusing geometric indices is correct; retaining the former
    physical multipoles would give the wrong result. Independent fresh-plan
    references distinguish those two cases, including a return to default.
    """
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    parameters = u.alignment_parameters()
    grids = []
    references = []
    for stretch in (3.0, CANDIDATE_STRETCH):
        settings = shape_settings(stretch=stretch, multipoles=True)
        grid = u.make_grid(
            model=model,
            adapter=adapter,
            parameters=parameters,
            settings=settings,
        )
        grids.append(grid)
        references.append(u.old_route(compiled=compiled, grid=grid))
    assert not np.array_equal(references[0], references[1])
    try:
        for workers in (
            1,
            2,
            4,
        ):
            compiled.set_omp_threads(nthreads=workers)
            settings = shape_settings(stretch=CANDIDATE_STRETCH, multipoles=True)
            threaded = u.make_grid(
                model=model,
                adapter=adapter,
                parameters=parameters,
                settings=settings,
            )
            (
                plan,
                _,
                weights,
            ) = u.plan_and_weights(compiled=compiled, workers=workers)
            sequence = (
                grids[0],
                threaded,
                grids[0],
                grids[1],
                grids[0],
            )
            reference_indices = (
                0,
                1,
                0,
                1,
                0,
            )
            for grid, index in zip(sequence, reference_indices):
                actual = u.retained_route(
                    compiled=compiled,
                    adapter=adapter,
                    plan=plan,
                    grid=grid,
                    weights=weights,
                )
                u.assert_bits(
                    actual=actual,
                    expected=references[index],
                    context=f"Changed-stretch table restoration at {workers} workers",
                )
    finally:
        compiled.set_omp_threads(nthreads=1)
