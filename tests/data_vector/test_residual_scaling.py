"""Check a signed residual after removing its positive radial amplitude.

The projected TATT (tidal alignment and tidal torquing) correction can
change sign while spanning many orders of
magnitude across Fourier scale. The optional representation divides it by
positive GGG at equal sides with the same perimeter. This file checks values
at the original physical PUV knots, a true residual zero, and ownership when
one retained transform plan alternates between interpolation conventions.
The expected values come from direct C line-of-sight evaluation, not another
prepared table. The model uses the established smooth artificial spectra;
no survey data or Boltzmann calculation enters these tests.

The wide-range comparison uses direct physical values as its reference;
the tolerance is an interpolation check for these controlled spectra.
GGG below is the pure lensing bispectrum, with no intrinsic-shape
field; it stays positive and supplies the error scale.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_residual_scaling.py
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


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_residual_scaling_preserves_physical_coarse_knots(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """A change of representation reproduces the original sampled values."""
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    settings = u.settings_for_test(reference_mode=reference_mode, scaling=1)
    parameters = u.alignment_parameters()
    grid = u.make_grid(
        model=model,
        adapter=adapter,
        parameters=parameters,
        settings=settings,
    )
    sides = u.physical_puv_knots(grid=grid, settings=settings)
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
    assert np.any(expected != 0.0), "The TATT residual was not reached"
    np.testing.assert_allclose(
        actual=actual / scale,
        desired=expected / scale,
        rtol=5.0e-11,
        atol=5.0e-11,
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_residual_scaling_keeps_both_signs_and_a_zero(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """The scale stays positive while the physical residual passes through zero.

    At this perturbative order the residual is linear in A2 for fixed A1.
    Two direct evaluations determine an amplitude at which one physical
    knot has zero residual. Values on either side must have opposite signs;
    checking only a small numerical answer would not prove a crossing.
    """
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    settings = u.settings_for_test(reference_mode=0, scaling=1)
    parameters = u.alignment_parameters()
    initial = u.make_grid(
        model=model,
        adapter=adapter,
        parameters=parameters,
        settings=settings,
    )
    sides = u.physical_puv_knots(grid=initial, settings=settings)[1:2].copy()
    parameters["a2"] = 0.0
    at_zero = u.direct_values(
        model=model,
        sides=sides,
        parameters=parameters,
        component=2,
    )[0]
    parameters["a2"] = 1.0
    at_one = u.direct_values(
        model=model,
        sides=sides,
        parameters=parameters,
        component=2,
    )[0]
    assert at_one != at_zero, "A2 does not change the selected residual"
    crossing = -at_zero / (at_one - at_zero)
    displacement = 0.05 * max(1.0, abs(crossing))
    amplitudes = (
        crossing - displacement,
        crossing,
        crossing + displacement,
    )
    scale = u.gravity_scale(model=model, sides=sides)
    references = []
    for amplitude in amplitudes:
        parameters["a2"] = amplitude
        expected = u.direct_values(
            model=model,
            sides=sides,
            parameters=parameters,
            component=2,
        )
        references.append(expected[0])
        grid = u.make_grid(
            model=model,
            adapter=adapter,
            parameters=parameters,
            settings=settings,
        )
        actual = u.read_grid(
            grid=grid,
            adapter=adapter,
            sides=sides,
            component=2,
        )
        np.testing.assert_allclose(
            actual=actual / scale,
            desired=expected / scale,
            rtol=5.0e-11,
            atol=5.0e-11,
        )
    assert references[0] * references[2] < 0.0
    assert abs(references[1] / scale[0]) < 1.0e-11


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_residual_scaling_pure_nla_bits(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """Pure NLA allocates no residual scale and must keep every output bit."""
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    parameters = u.alignment_parameters(residual=False)
    grids = []
    for scaling in (0, 1):
        settings = u.settings_for_test(
            reference_mode=reference_mode,
            scaling=scaling,
            multipoles=True,
        )
        grids.append(
            u.make_grid(
                model=model,
                adapter=adapter,
                parameters=parameters,
                settings=settings,
            ),
        )
    sides = np.asarray(
        [[
            190.0,
            280.0,
            360.0,
        ], [
            430.0,
            170.0,
            310.0,
        ]],
        dtype=np.float64,
    )
    ell = np.asarray([
        130.0,
        280.0,
        610.0,
    ], dtype=np.float64)
    for component in (
        0,
        1,
        2,
    ):
        ordinary = u.read_grid(
            grid=grids[0],
            adapter=adapter,
            sides=sides,
            component=component,
        )
        scaled = u.read_grid(
            grid=grids[1],
            adapter=adapter,
            sides=sides,
            component=component,
        )
        u.assert_bits(
            actual=scaled,
            expected=ordinary,
            context=f"Pure NLA changed projected component {component}",
        )
        if adapter == "notebook":
            expected = grids[0].multipoles_notebook(
                ell=ell, component=component,
            )
            actual = grids[1].multipoles_notebook(
                ell=ell, component=component,
            )
        else:
            expected = grids[0].multipoles(ell=ell, component=component)
            actual = grids[1].multipoles(ell=ell, component=component)
        u.assert_bits(
            actual=actual,
            expected=expected,
            context=f"Pure NLA changed multipole component {component}",
        )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_residual_scaling_workers_and_retained_query(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """A retained geometric map reads fresh values and restores prior outputs.

    The raw and scaled tables share geometry, so a transform plan may keep
    its interpolation indices. Their physical arrays differ and must never
    be cached in that map. A/B/A calls at one, two and four workers check
    both this distinction and disjoint writes during grid preparation.
    """
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    parameters = u.alignment_parameters()
    grids = []
    references = []
    for scaling in (0, 1):
        settings = u.settings_for_test(
            reference_mode=0,
            scaling=scaling,
            multipoles=True,
        )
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
            settings = u.settings_for_test(
                reference_mode=0,
                scaling=1,
                multipoles=True,
            )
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
            ) = u.plan_and_weights(
                compiled=compiled,
                workers=workers,
            )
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
                    context=f"Residual table restoration at {workers} workers",
                )
    finally:
        compiled.set_omp_threads(nthreads=1)


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_residual_scaling_controls_wide_perimeter_tail(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Compare well-shaped high-p triangles with direct projected physics.

    All triangles stay away from squeezed and flattened boundaries. A huge
    signed error here is therefore not attributed to a poorly resolved
    corner. Only the perimeter count changes in the refinement pair. The
    positive GGG scale remains meaningful when the residual crosses zero.

    On the controlled spectra the measured maxima are about 7e-1 raw,
    1e-6 scaled and 3e-7 for the refined perimeter grid, so each bound
    below holds with orders of magnitude of margin; a failure message
    prints the three measured values.
    """
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    parameters = u.alignment_parameters()
    configurations = (
        (0, 25),
        (1, 25),
        (1, 49),
    )
    grids = []
    for scaling, perimeter_count in configurations:
        settings = u.settings_for_test(reference_mode=0, scaling=scaling)
        settings.update(
            ell_min=0.001,
            ell_max=3.0e5,
            np=perimeter_count,
            nshape=33,
            table_boost=2,
        )
        grid = u.make_grid(
            model=model,
            adapter=adapter,
            parameters=parameters,
            settings=settings,
        )
        grids.append(grid)
    # Select original physical shape knots, but query between radial knots.
    # This removes shape interpolation from a test of the radial correction.
    axes = grids[0].axes()
    shape = axes["pu"][::2]
    templates = []
    target_pairs = (
        (1.0 / 3.0, 1.0 / 3.0),
        (0.30, 0.36),
        (0.27, 0.39),
    )
    for first_target, second_target in target_pairs:
        first_index = np.argmin(np.abs(shape - first_target))
        second_index = np.argmin(np.abs(shape - second_target))
        first = shape[first_index]
        second = shape[second_index]
        templates.append([
            first,
            second,
            1.0 - first - second,
        ])
    templates = np.asarray(templates, dtype=np.float64)
    assert np.all(templates > 0.2)
    assert np.all(templates < 0.45)
    perimeters = np.asarray(
        [
            5100.0,
            21000.0,
            69000.0,
            240000.0,
        ], dtype=np.float64,
    )
    sides = (perimeters[:, None, None] * templates[None, :, :]).reshape(-1, 3)
    expected = u.direct_values(
        model=model,
        sides=sides,
        parameters=parameters,
        component=2,
    )
    gravity = u.gravity_scale(model=model, sides=sides)
    errors = []
    for grid in grids:
        np.testing.assert_array_equal(grid.axes()["pu"], axes["pu"])
        actual = u.read_grid(
            grid=grid,
            adapter=adapter,
            sides=sides,
            component=2,
        )
        assert np.all(np.isfinite(actual))
        errors.append(float(np.max(np.abs((actual - expected) / gravity))))
    message = f"Raw/scaled/refined maximum GGG-scaled errors: {errors}"
    assert errors[0] > 1.0e-3, message
    assert errors[1] < errors[0] / 4.0, message
    assert errors[2] < errors[1], message
    assert errors[2] < 0.1, message
