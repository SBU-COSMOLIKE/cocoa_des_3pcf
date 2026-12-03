"""Check piecewise power interpolation and signed bispectrum residuals.

The analytic nonlinear spectrum has a curved logarithm in redshift and a
power law in k. Its power-law shape removes wavenumber interpolation error
from this check. Refining the input redshifts then measures the error of
the prepared redshift interpolant, including both sides of a grid join.
A failure means the piecewise preparation read across the join or
mishandled a segment boundary.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_piecewise_physics.py
"""

import importlib.util
import os
import sys
import numpy as np
import pytest
from theory.bihalofit.model import BiHalofit, uniform_segments
from theory.bihalofit.variance import reference_physics_model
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
from scipy.optimize import brentq


def piecewise_inputs(refinement):
    """Sample one physical model more densely without moving the grid join.

    Redshifts below 0.4 have finer spacing, as in Cocoa's likelihoods.
    Shared endpoints occur once in the concatenated coordinate array.
    Background and source values are resampled from the same functions,
    so changing refinement changes no physical parameter.
    """
    inputs = u.physical_inputs()
    low = np.linspace(
        start=0.0,
        stop=0.4,
        num=20 * refinement + 1,
    )
    high = np.linspace(
        start=0.4,
        stop=2.0,
        num=24 * refinement + 1,
    )
    redshift = np.concatenate((low[:-1], high))
    wave = inputs["k"]
    evolution = np.exp(-1.1 * redshift - 0.3 * redshift**2)
    inputs["z"] = redshift
    inputs["p_nonlinear"] = 1.0e4 * evolution[:, None] * wave[None, :]**-1.5
    inputs["chi"] = 3000.0 * redshift / (1.0 + 0.35 * redshift)
    inputs["dz_dchi"] = (1.0 + 0.35 * redshift)**2 / 3000.0
    inputs["growth"] = 1.0 / (1.0 + redshift)
    inputs["sources"] = np.array(
        object=[
            redshift**2 * np.exp(-(redshift / 0.6)**1.5),
            redshift**2 * np.exp(-(redshift / 0.95)**1.5),
        ],
    )
    inputs["source_readers"] = False
    inputs["table_boost"] = 16
    return inputs


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_piecewise_power_refinement(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Refinement reduces error at the join and at the physical endpoints.

    Natural end conditions need not match the analytic curvature at a
    segment boundary. Halving each coarse spacing should reduce that
    boundary error quadratically. The analytic formula is independent of
    both the C spline coefficients and its direct-index readers.
    """
    redshift = np.linspace(
        start=0.0,
        stop=2.0,
        num=2001,
    )
    near_join = np.array(object=[
        np.nextafter(0.4, 0.0),
        0.4,
        np.nextafter(0.4, 1.0),
    ])
    redshift = np.concatenate((redshift, near_join))
    wave = np.full(shape=redshift.shape, fill_value=0.37)
    expected = 1.0e4 * wave**-1.5 * np.exp(-1.1 * redshift - 0.3 * redshift**2)
    errors = []
    factory = getattr(compiled, adapter).PhysicsModel
    for refinement in (
        1,
        2,
        4,
    ):
        model = reference_physics_model(
            factory=factory,
            **piecewise_inputs(refinement=refinement),
        )
        actual = model.power(
            k=wave,
            z=redshift,
            mode=2,
        )
        errors.append(np.max(np.abs(actual / expected - 1.0)))
        # Adjacent floating-point coordinates at the join must agree to
        # rounding accuracy; no cell may read across a missing interval.
        np.testing.assert_allclose(
            actual[-3:],
            expected[-3:],
            rtol=2.0e-13,
        )
    assert errors[1] < errors[0] / 3.0
    assert errors[2] < errors[1] / 3.0
    assert 1.0e-5 > errors[2]


def test_python_and_native_piecewise_fit(compiled):
    """Both languages consume the same piecewise growth preparation.

    Matter fractions are sampled at the fit anchors to isolate the spline
    convention from the physical background formula. The equation-level
    2e-11 tolerance is the same as the uniform-grid comparison.
    """
    inputs = piecewise_inputs(refinement=1)
    anchors = np.linspace(
        start=0.0,
        stop=2.0,
        num=33,
    )
    matter = inputs["omega_m"] * (1.0 + anchors)**3
    omega = matter / (matter + inputs["omega_de"])
    supplied = {}
    for name in (
        "k",
        "p_linear0",
        "z",
        "growth",
        "ns",
        "sigma8",
    ):
        supplied[name] = inputs[name]
    supplied["omega_m_redshift"] = anchors
    supplied["omega_m_z"] = omega
    python = BiHalofit(
        **supplied,
        fit_nz=33,
        table_boost=16,
    )
    sides, redshift = u.query_triangles()
    for component in range(4):
        expected = u.retired_matter(case="piecewise", component=component)
        actual = u.evaluate_triangles(
            model=python,
            sides=sides,
            redshift=redshift,
            component=component,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-11,
            atol=0.0,
        )


def test_uniform_segment_validation():
    """Accept declared pieces, but reject irregular k and excess z pieces."""
    inputs = piecewise_inputs(refinement=1)
    assert uniform_segments(coordinates=inputs["z"], name="z") == [(0, 20), (20, 44)]
    logk = np.linspace(
        start=-5.0,
        stop=3.0,
        num=96,
    )
    logk[32] += 0.01
    with pytest.raises(ValueError, match="more than 1 uniform pieces"):
        uniform_segments(
            coordinates=logk,
            name="log k",
            maximum=1,
        )
    redshift = np.cumsum(np.arange(12, dtype=float))
    with pytest.raises(ValueError, match="more than 10 uniform pieces"):
        uniform_segments(coordinates=redshift, name="z")


# Check a signed residual after removing its positive radial amplitude.
#
# The projected TATT (tidal alignment and tidal torquing) correction can
# change sign while spanning many orders of
# magnitude across Fourier scale. The optional representation divides it by
# positive GGG at equal sides with the same perimeter. This file checks values
# at the original physical PUV knots, a true residual zero, and ownership when
# one retained transform plan alternates between interpolation conventions.
# The expected values come from direct C line-of-sight evaluation, not another
# prepared table. The model uses the established smooth artificial spectra;
# no survey data or Boltzmann calculation enters these tests.
#
# The wide-range comparison uses direct physical values as its reference;
# the tolerance is an interpolation check for these controlled spectra.
# GGG below is the pure lensing bispectrum, with no intrinsic-shape
# field; it stays positive and supplies the error scale.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_piecewise_physics.py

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
    assert np.any(0.0 != expected), "The TATT residual was not reached"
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
    assert 0.0 > references[0] * references[2]
    assert 1.0e-11 > abs(references[1] / scale[0])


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
        if "notebook" == adapter:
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
    assert np.all(0.2 < templates)
    assert np.all(0.45 > templates)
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
    assert 1.0e-3 < errors[0], message
    assert errors[1] < errors[0] / 4.0, message
    assert errors[2] < errors[1], message
    assert 0.1 > errors[2], message


# Check signed NLA tables against direct radial projections.
#
# NLA (nonlinear linear alignment) is the a_1-only part of the
# intrinsic-alignment model; GGG below is the pure lensing bispectrum
# with no intrinsic-shape field.
#
# The controlled source model keeps only a short, high-redshift part of the
# line-of-sight integral. Positive A1 can then make the local effective shape
# kernel negative, so its cubic product gives a negative projected baseline.
# This deliberately tests a numerical representation outside the old positive
# logarithm's domain. It is not a calibrated survey source distribution.
#
# No expected physical value comes from a prepared interpolation table. Direct
# projection supplies the reference, and positive GGG supplies the error scale
# at a baseline zero. The separate TATT residual is checked without claiming
# that its coarse interpolation is scientifically accurate.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_piecewise_physics.py

BINS = np.asarray([
    0,
    0,
    0,
], dtype=np.int32)


def signed_inputs():
    """Restrict the radial test integral where a strong NLA kernel is negative."""
    inputs = u.physical_inputs()
    inputs["los_z"] = np.asarray([
        1.0,
        1.2,
        1.4,
        1.6,
    ])
    inputs["source_readers"] = False
    return inputs


def parameters(
    amplitude,  # amplitude of the linear alignment contribution
    residual=False,  # whether to include the additional shape-alignment terms
):
    """Keep the power convention fixed while changing the effective shape field."""
    return {
        "a1": amplitude,
        "eta1": 5.0,
        "a2": 0.3 if residual else 0.0,
        "eta2": 0.0,
        "bta": 0.4 if residual else 0.0,
        "ct": 0.1 if residual else 0.0,
        "power_mode": 1,
    }


def grid_settings(
    reference_mode,  # selector for the reference interpolation used in the comparison
    signed=1,  # whether to use a signed baseline representation
    multipoles=False,  # whether to prepare the projected bispectrum multipoles
):
    """Use small tables; select the representation independently of its axes."""
    settings = u.compact_grid_settings(reference_mode=reference_mode)
    settings["signed_baseline"] = signed
    settings["prepare_multipoles"] = int(multipoles)
    settings["lmax"] = 3
    return settings


def prepare_grid(
    model,  # prepared physical model supplying the requested predictions
    adapter,  # public interface to exercise (production or notebook)
    ia,  # intrinsic-alignment parameters for the projected grid
    settings,  # numerical settings used to prepare this calculation
):
    """Exercise both owning adapters without copying any prepared values."""
    if "notebook" == adapter:
        return model.projection_grid_notebook(
            bins=BINS,
            parameters=ia,
            settings=settings,
        )
    return model.projection_grid(
        bins=BINS,
        parameters=ia,
        settings=settings,
    )


def projected(
    grid,  # prepared bispectrum projection grid used for interpolation
    adapter,  # public interface to exercise (production or notebook)
    sides,  # side lengths of the triangles to evaluate
    component,  # bispectrum or projected component to query
):
    """The notebook adapter also receives a non-C-contiguous triangle array."""
    if "notebook" == adapter:
        return grid.projected_notebook(
            sides=np.asfortranarray(sides),
            component=component,
        )
    return grid.projected(sides=sides, component=component)


def original_nodes(
    grid,  # prepared bispectrum projection grid used for interpolation
    settings,  # numerical settings used to prepare this calculation
):
    """Recover original RUV knots from either the original or dense axes."""
    stride = 1 if settings["reference_mode"] else settings["table_boost"]
    axes = grid.axes()
    triangles = []
    for (
        ir,
        iu,
        iv,
    ) in (
        (
            2,
            4,
            2,
        ),
        (
            3,
            5,
            3,
        ),
        (
            4,
            6,
            4,
        ),
    ):
        radius = np.exp(axes["log_r"][stride * ir])
        ratio = np.exp(axes["log_u"][stride * iu])
        difference = axes["v"][stride * iv]
        triangles.append(
            [
                radius * (1.0 + ratio * difference),
                radius,
                radius * ratio,
            ]
        )
    return np.asarray(triangles, dtype=np.float64)


def direct(
    model,  # prepared physical model supplying the requested predictions
    sides,  # side lengths of the triangles to evaluate
    amplitude,  # amplitude of the linear alignment contribution
):
    """Use the actual line-of-sight integral, with no prepared RUV table."""
    return model.projected(
        sides=sides,
        bins=BINS,
        parameters=parameters(amplitude=amplitude),
        component=1,
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_signed_baseline_negative_and_zero_crossing(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """Signed values, including an actual zero crossing, survive coarse knots.

    The bounded root calculation only chooses a diagnostic IA amplitude; it
    does not replace any production quadrature. Both endpoint signs must be
    reached by the independently evaluated model before the test continues.
    """
    compiled.set_omp_threads(nthreads=1)
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(factory=factory, **signed_inputs())
    settings = grid_settings(reference_mode=reference_mode)
    negative = prepare_grid(
        model=model,
        adapter=adapter,
        ia=parameters(amplitude=5.0),
        settings=settings,
    )
    sides = original_nodes(grid=negative, settings=settings)
    gravity = direct(
        model=model,
        sides=sides,
        amplitude=0.0,
    )
    strong = direct(
        model=model,
        sides=sides,
        amplitude=5.0,
    )
    assert np.all(0.0 < gravity), "The positive GGG error scale was not reached"
    assert np.all(0.0 > strong), "The controlled source model did not reach B_NLA<0"
    def scaled_baseline(amplitude):
        """Express the direct signed projection in positive GGG units."""
        value = direct(
            model=model,
            sides=sides[:1],
            amplitude=amplitude,
        )
        return value[0] / gravity[0]

    zero = brentq(
        f=scaled_baseline,
        a=0.0,
        b=5.0,
        xtol=1.0e-13,
    )
    delta = min(
        0.02,
        zero / 4.0,
        (5.0 - zero) / 4.0,
    )
    assert 0.0 < direct(
        model=model,
        sides=sides[:1],
        amplitude=zero - delta,
    )[0]
    assert 0.0 > direct(
        model=model,
        sides=sides[:1],
        amplitude=zero + delta,
    )[0]
    for amplitude in (
        5.0,
        zero - delta,
        zero,
        zero + delta,
    ):
        table = prepare_grid(
            model=model,
            adapter=adapter,
            ia=parameters(amplitude=amplitude),
            settings=settings,
        )
        expected = direct(
            model=model,
            sides=sides,
            amplitude=amplitude,
        )
        actual = projected(
            grid=table,
            adapter=adapter,
            sides=sides,
            component=1,
        )
        np.testing.assert_allclose(
            actual / gravity,
            expected / gravity,
            rtol=5.0e-11,
            atol=5.0e-11,
        )
        residual = projected(
            grid=table,
            adapter=adapter,
            sides=sides,
            component=2,
        )
        u.assert_bits(
            actual=residual,
            expected=np.zeros_like(residual),
            context="Pure NLA must retain exactly zero prepared TATT residual",
        )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_signed_baseline_refinement_away_from_knots(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Refine all RUV coordinates together and use GGG to scale signed errors.

    A relative error divided by NLA would diverge near its zero. The positive
    gravity-only projection instead provides the same physical scale for
    both resolutions. The actual error is attached to an assertion failure;
    passing this small test is not a survey-accuracy determination.
    """
    compiled.set_omp_threads(nthreads=1)
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(factory=factory, **signed_inputs())
    sides = np.asarray(
        [
            [
                100.0,
                130.0,
                170.0,
            ],
            [
                350.0,
                210.0,
                230.0,
            ],
            [
                800.0,
                950.0,
                1200.0,
            ],
        ],
    )
    expected = direct(
        model=model,
        sides=sides,
        amplitude=5.0,
    )
    gravity = direct(
        model=model,
        sides=sides,
        amplitude=0.0,
    )
    assert np.all(0.0 > expected)
    errors = []
    for count in (7, 13):
        settings = grid_settings(reference_mode=0)
        settings.update(
            ell_min=40.0,
            ell_max=2000.0,
            nr=count,
            nu=count,
            nv=count,
        )
        table = prepare_grid(
            model=model,
            adapter=adapter,
            ia=parameters(amplitude=5.0),
            settings=settings,
        )
        actual = projected(
            grid=table,
            adapter=adapter,
            sides=sides,
            component=1,
        )
        assert np.all(np.isfinite(actual))
        errors.append(float(np.max(np.abs((actual - expected) / gravity))))
    assert errors[1] < errors[0], f"GGG-scaled coarse/fine maximum errors: {errors}"


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_signed_baseline_preserves_default_and_tatt_residual(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Omitting the new setting keeps old bits; signed mode does not alter IA2."""
    compiled.set_omp_threads(nthreads=1)
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(factory=factory, **u.physical_inputs())
    settings = grid_settings(reference_mode=0, signed=0)
    ia = parameters(amplitude=0.0, residual=True)
    ordinary = prepare_grid(
        model=model,
        adapter=adapter,
        ia=ia,
        settings=settings,
    )
    omitted = dict(settings)
    del omitted["signed_baseline"]
    implicit = prepare_grid(
        model=model,
        adapter=adapter,
        ia=ia,
        settings=omitted,
    )
    signed = dict(settings)
    signed["signed_baseline"] = 1
    alternative = prepare_grid(
        model=model,
        adapter=adapter,
        ia=ia,
        settings=signed,
    )
    sides = np.asarray([[
        190.0,
        280.0,
        360.0,
    ], [
        430.0,
        170.0,
        310.0,
    ]])
    for component in (
        0,
        1,
        2,
    ):
        u.assert_bits(
            actual=projected(
                grid=ordinary,
                adapter=adapter,
                sides=sides,
                component=component,
            ),
            expected=projected(
                grid=implicit,
                adapter=adapter,
                sides=sides,
                component=component,
            ),
            context=f"Omitted signed_baseline changed component {component}",
        )
    u.assert_bits(
        actual=projected(
            grid=alternative,
            adapter=adapter,
            sides=sides,
            component=2,
        ),
        expected=projected(
            grid=ordinary,
            adapter=adapter,
            sides=sides,
            component=2,
        ),
        context="Signed baseline changed the independently prepared TATT residual",
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_signed_baseline_workers_and_retained_query(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Reused geometric maps read fresh signed physics and restore old outputs."""
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(factory=factory, **signed_inputs())
    ordinary = grid_settings(
        reference_mode=0,
        signed=0,
        multipoles=True,
    )
    signed = grid_settings(
        reference_mode=0,
        signed=1,
        multipoles=True,
    )
    grids = []
    references = []
    for amplitude, settings in (
        (0.0, ordinary),
        (5.0, signed),
        (0.0, signed),
    ):
        compiled.set_omp_threads(nthreads=1)
        table = prepare_grid(
            model=model,
            adapter=adapter,
            ia=parameters(amplitude=amplitude),
            settings=settings,
        )
        grids.append(table)
        references.append(u.old_route(compiled=compiled, grid=table))
    assert not np.array_equal(references[0], references[1])
    try:
        for workers in (
            1,
            2,
            4,
        ):
            compiled.set_omp_threads(nthreads=workers)
            threaded = prepare_grid(
                model=model,
                adapter=adapter,
                ia=parameters(amplitude=5.0),
                settings=signed,
            )
            (
                plan,
                _,
                weights,
            ) = u.plan_and_weights(compiled=compiled, workers=workers)
            sequence = (
                grids[0],
                threaded,
                grids[2],
                grids[0],
                grids[1],
                grids[0],
            )
            expected_indices = (
                0,
                1,
                2,
                0,
                1,
                0,
            )
            for table, expected_index in zip(sequence, expected_indices):
                actual = u.retained_route(
                    compiled=compiled,
                    adapter=adapter,
                    plan=plan,
                    grid=table,
                    weights=weights,
                )
                u.assert_bits(
                    actual=actual,
                    expected=references[expected_index],
                    context=f"Signed table/query restoration with {workers} workers",
                )
    finally:
        compiled.set_omp_threads(nthreads=1)
