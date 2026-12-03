"""Check projection modes, their angular coordinates and stretched grids.

Different source triplets have different positive GGG normalization
tables (GGG = the pure lensing bispectrum, with no intrinsic-shape
field). Preparing them together must retain each table's association
with its source labels. The same physical triplet is also moved
between SIMD lanes and a scalar tail (SIMD = single instruction,
multiple data: several float64 values per instruction, with a
leftover count run one value at a time); adding an unrequested output
must not change its bits.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s \
        ./projects/des_3pcf/tests/data_vector/test_combined_projection_modes.py
"""

import importlib.util
import os
import sys
import numpy as np
import pytest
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
import math
from scipy.special import eval_legendre


def combined_settings():
    """Keep both optional representations active, including their shared GGG work."""
    settings = u.compact_grid_settings(reference_mode=0)
    settings.update(
        signed_baseline=1,
        residual_scaling=1,
        shape_stretch=10.106,
        np=7,
        nshape=17,
        lmax=3,
        prepare_multipoles=1,
    )
    return settings


def make_combined_model(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Use short explicit radial integration, with independent source shapes."""
    inputs = u.physical_inputs()
    inputs["los_z"] = np.asarray([
        0.15,
        0.5,
        1.0,
        1.8,
    ])
    inputs["source_readers"] = False
    if "notebook" == adapter:
        inputs["sources"] = np.asfortranarray(inputs["sources"])
        inputs["p_nonlinear"] = np.asfortranarray(inputs["p_nonlinear"])
        return reference_physics_model(factory=compiled.notebook.PhysicsModel, **inputs)
    return reference_physics_model(factory=compiled.production.PhysicsModel, **inputs)


def prepare_single(
    model,  # prepared physical model supplying the requested predictions
    adapter,  # public interface to exercise (production or notebook)
    bins,  # three source-bin labels for one projected bispectrum
    parameters,  # physical parameters supplied to the projected model
    settings,  # numerical settings used to prepare this calculation
):
    """Prepare a one-triplet reference without the multi-triplet entry point."""
    if "notebook" == adapter:
        return model.projection_grid_notebook(
            bins=bins,
            parameters=parameters,
            settings=settings,
        )
    return model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )


def prepare_batch(
    model,  # prepared physical model supplying the requested predictions
    adapter,  # public interface to exercise (production or notebook)
    bins,  # matrix of source-bin triplets to project in a batch
    parameters,  # physical parameters supplied to the projected model
    settings,  # numerical settings used to prepare this calculation
):
    """The notebook path receives a column-major source-label matrix."""
    if "notebook" == adapter:
        return model.projection_grids_notebook(
            bins=np.asfortranarray(bins),
            parameters=parameters,
            settings=settings,
        )
    return model.projection_grids(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_combined_modes_keep_source_scales_and_triplet_lanes(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Batched 000 and 011 match separate owners; a third leg tests the odd tail.

    The direct physical residual at original PUV knots checks more than
    agreement between two prepared routes. A fourth unused triplet moves the
    third output from a scalar tail into a SIMD pair without changing its
    source labels, physical parameters, or integration nodes.
    """
    compiled.set_omp_threads(nthreads=1)
    model = make_combined_model(compiled=compiled, adapter=adapter)
    settings = combined_settings()
    parameters = u.alignment_parameters()
    bins = np.asarray(
        [
            [
                0,
                0,
                0,
            ],
            [
                0,
                1,
                1,
            ],
            [
                1,
                0,
                1,
            ],
            [
                0,
                0,
                0,
            ],
        ],
        dtype=np.int32,
    )
    singles = []
    for row in bins[:3]:
        singles.append(
            prepare_single(
                model=model,
                adapter=adapter,
                bins=row.copy(),
                parameters=parameters,
                settings=settings,
            ),
        )
    sides = u.physical_puv_knots(grid=singles[0], settings=settings)
    gravity_parameters = dict(parameters)
    gravity_parameters.update(
        a1=0.0,
        a2=0.0,
        bta=0.0,
        ct=0.0,
    )
    gravity = []
    for row, grid in zip(bins[:3], singles):
        scale = model.projected(
            sides=sides,
            bins=row.copy(),
            parameters=gravity_parameters,
            component=1,
        )
        gravity.append(scale)
        assert np.all(0.0 < scale)
        direct = model.projected(
            sides=sides,
            bins=row.copy(),
            parameters=parameters,
            component=2,
        )
        prepared = grid.projected(sides=sides, component=2)
        assert np.any(0.0 != direct)
        np.testing.assert_allclose(
            actual=prepared / scale,
            desired=direct / scale,
            rtol=5.0e-10,
            atol=5.0e-10,
        )
    assert not np.array_equal(gravity[0], gravity[1])
    queries = np.asarray(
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
            [
                1600.0,
                1900.0,
                2700.0,
            ],
        ],
    )
    ell = np.asarray([
        130.0,
        280.0,
        610.0,
    ])
    for count in (
        2,
        3,
        4,
    ):
        batched = prepare_batch(
            model=model,
            adapter=adapter,
            bins=bins[:count].copy(),
            parameters=parameters,
            settings=settings,
        )
        for row_index in range(min(count, 3)):
            for component in (
                0,
                1,
                2,
            ):
                u.assert_bits(
                    actual=batched[row_index].projected(
                        sides=queries,
                        component=component,
                    ),
                    expected=singles[row_index].projected(
                        sides=queries,
                        component=component,
                    ),
                    context=f"{count} triplets changed row {row_index}, B{component}",
                )
                u.assert_bits(
                    actual=batched[row_index].multipoles(ell=ell, component=component),
                    expected=singles[row_index].multipoles(ell=ell, component=component),
                    context=f"{count} triplets changed row {row_index}, bL{component}",
                )


# Check a uniform interpolation chart with nonuniform physical angles.
#
# PSI is the polar angle of the multipole query plane,
# psi = arctan(ell_2 / ell_1); the stored log_psi axis runs from
# log(arctan(ell_min / ell_max)) to log(pi / 4).
#
# The optional coordinate x=log(PSI)+PSI/scale distributes table nodes across
# small and large angles. A public log_psi array must still describe physical
# angles, while interpolation cells use x. These checks distinguish those two
# arrays, compare actual coarse-node multipoles with an independent angular
# integral, and alternate coordinate definitions in a retained transform plan.
# The controlled spectra come from tests/cocoa_test_utils.py.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_combined_projection_modes.py

def mixed_settings(
    scale,  # stretch applied to the angular interpolation coordinate
    reference_mode=0,  # selector for the reference interpolation used in the comparison
):
    """Keep physical projection choices fixed and change only the PSI chart."""
    settings = u.settings_for_test(
        reference_mode=reference_mode,
        scaling=0,
        multipoles=True,
    )
    settings["psi_scale"] = scale
    settings["npsi"] = 17
    return settings


def angular_reference(
    mu,  # cosine of the opening angle at the projection samples
    values,  # bispectrum sampled at the supplied angular cosines
    lmax,  # largest spherical harmonic degree retained
):
    """Integrate each linear B segment against P_L without prepared b_L values.

    A linear polynomial times degree L has degree L+1. The chosen Gauss
    rule therefore integrates that product exactly on each supplied interval.
    Half the absolute integral supplies an error scale that remains finite
    when a signed residual multipole is zero.
    """
    nodes, weights = np.polynomial.legendre.leggauss(deg=(lmax + 3) // 2)
    result = np.zeros(shape=lmax + 1, dtype=np.float64)
    absolute_integral = 0.0
    for interval in range(mu.size - 1):
        width = mu[interval + 1] - mu[interval]
        fraction = 0.5 * (1.0 + nodes)
        coordinate = mu[interval] + width * fraction
        first = values[interval]
        second = values[interval + 1]
        interpolated = first + fraction * (second - first)
        for order in range(lmax + 1):
            polynomial = eval_legendre(order, coordinate)
            result[order] += (
                (order + 0.5) * 0.5 * width
                * np.sum(weights * interpolated * polynomial)
            )
        amplitude = abs(first) + abs(second)
        if 0.0 > first * second:
            absolute_integral += 0.5 * width * (
                abs(first) * (abs(first) / amplitude)
                + abs(second) * (abs(second) / amplitude)
            )
        else:
            absolute_integral += 0.5 * width * amplitude
    return result, 0.5 * absolute_integral


def multipoles(
    grid,  # prepared bispectrum projection grid used for interpolation
    adapter,  # public interface to exercise (production or notebook)
    ell,  # angular multipole values used by the calculation
    component,  # bispectrum or projected component to query
):
    """Exercise the array conversion of the selected public reader."""
    if "notebook" == adapter:
        backing = np.empty(shape=2 * ell.size, dtype=np.float64)
        backing[::2] = ell
        return grid.multipoles_notebook(
            ell=backing[::2],
            component=component,
        )
    return grid.multipoles(ell=ell, component=component)


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_mixed_psi_axis_and_coarse_angular_integral(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Check that physical exports and chart coordinates describe one grid."""
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    settings = mixed_settings(scale=0.02)
    grid = u.make_grid(
        model=model,
        adapter=adapter,
        parameters=u.alignment_parameters(),
        settings=settings,
    )
    axes = grid.axes()
    logarithms = axes["log_psi"]
    assert np.all(0.0 < np.diff(logarithms))
    expected_endpoints = np.asarray(
        [
            math.log(math.atan2(settings["ell_min"], settings["ell_max"])),
            math.log(math.pi / 4.0),
        ],
    )
    np.testing.assert_allclose(
        actual=logarithms[[0, -1]],
        desired=expected_endpoints,
        rtol=0.0,
        atol=4.0e-15,
    )
    physical_angles = np.exp(logarithms)
    coordinate = logarithms + physical_angles / settings["psi_scale"]
    spacing = np.diff(coordinate)
    np.testing.assert_allclose(
        actual=spacing,
        desired=spacing[0],
        rtol=3.0e-12,
        atol=3.0e-13,
    )
    assert not np.allclose(np.diff(logarithms), np.diff(logarithms)[0])
    stride = settings["multipole_boost"]
    mu = axes["mu"]
    for radial_index, angular_index in ((2, 5), (4, 13)):
        magnitude = np.exp(axes["log_ell"][stride * radial_index])
        angle = np.exp(logarithms[stride * angular_index])
        first = magnitude * np.cos(angle)
        second = magnitude * np.sin(angle)
        for ordered in ((first, second), (second, first)):
            ell = np.asarray(ordered, dtype=np.float64)
            closing = np.sqrt(
                (ell[0] - ell[1])**2
                + 2.0 * ell[0] * ell[1] * (1.0 - mu)
            )
            sides = np.column_stack(
                (
                    np.full(shape=mu.size, fill_value=ell[0]),
                    np.full(shape=mu.size, fill_value=ell[1]),
                    closing,
                ),
            )
            for component in (1, 2):
                sampled = u.read_grid(
                    grid=grid,
                    adapter=adapter,
                    sides=sides,
                    component=component,
                )
                expected, scale = angular_reference(
                    mu=mu,
                    values=sampled,
                    lmax=settings["lmax"],
                )
                assert 0.0 < scale
                actual = multipoles(
                    grid=grid,
                    adapter=adapter,
                    ell=ell,
                    component=component,
                )[:, 0, 1]
                np.testing.assert_allclose(
                    actual=actual / scale,
                    desired=expected / scale,
                    rtol=5.0e-10,
                    atol=5.0e-10,
                )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_mixed_psi_default_and_reference_bits(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """Keep default bits and leave reference grids independent of the scale."""
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    explicit_settings = mixed_settings(scale=0.0, reference_mode=reference_mode)
    omitted_settings = dict(explicit_settings)
    del omitted_settings["psi_scale"]
    alternate_settings = dict(explicit_settings)
    if reference_mode:
        alternate_settings["psi_scale"] = 0.02
    settings_bank = (
        explicit_settings,
        omitted_settings,
        alternate_settings,
    )
    grids = []
    for settings in settings_bank:
        grids.append(
            u.make_grid(
                model=model,
                adapter=adapter,
                parameters=u.alignment_parameters(),
                settings=settings,
            ),
        )
    ell = np.asarray([
        37.0,
        190.0,
        930.0,
    ], dtype=np.float64)
    first_axes = grids[0].axes()
    for grid in grids[1:]:
        current_axes = grid.axes()
        for name in first_axes:
            u.assert_bits(
                actual=current_axes[name],
                expected=first_axes[name],
                context=f"Default/reference physical axis changed: {name}",
            )
        for component in (
            0,
            1,
            2,
        ):
            expected = multipoles(
                grid=grids[0],
                adapter=adapter,
                ell=ell,
                component=component,
            )
            actual = multipoles(
                grid=grid,
                adapter=adapter,
                ell=ell,
                component=component,
            )
            u.assert_bits(
                actual=actual,
                expected=expected,
                context=f"Default/reference changed component {component}",
            )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_mixed_psi_retained_query_equal_physical_axes(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """A new coordinate needs new weights even with identical physical axes.

    With two coarse angular nodes and no dense upsampling, both charts expose
    exactly the same physical endpoints and sample the same b_L values. Their
    interpolation weights between those endpoints differ. Comparing physical
    axes alone would wrongly reuse the first chart's weights for the second.
    A/B/A calls test this actual collision at each requested worker count.
    """
    compiled.set_omp_threads(nthreads=1)
    model = u.make_model(compiled=compiled, adapter=adapter)
    grids = []
    references = []
    for scale in (0.0, 0.02):
        settings = mixed_settings(scale=scale)
        settings["npsi"] = 2
        settings["multipole_boost"] = 1
        grid = u.make_grid(
            model=model,
            adapter=adapter,
            parameters=u.alignment_parameters(),
            settings=settings,
        )
        grids.append(grid)
        references.append(u.old_route(compiled=compiled, grid=grid))
    u.assert_bits(
        actual=grids[1].axes()["log_psi"],
        expected=grids[0].axes()["log_psi"],
        context="Two-node physical endpoints must coincide in both charts",
    )
    assert not np.array_equal(references[0], references[1])
    try:
        for workers in (
            1,
            2,
            4,
        ):
            compiled.set_omp_threads(nthreads=workers)
            settings = mixed_settings(scale=0.02)
            settings["npsi"] = 2
            settings["multipole_boost"] = 1
            threaded = u.make_grid(
                model=model,
                adapter=adapter,
                parameters=u.alignment_parameters(),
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
            expected_indices = (
                0,
                1,
                0,
                1,
                0,
            )
            for grid, index in zip(sequence, expected_indices):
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
                    context=f"Mixed PSI restoration at {workers} workers",
                )
    finally:
        compiled.set_omp_threads(nthreads=1)


# Check the optional PUV shape coordinate and retained-query ownership.
#
# The PUV grid samples triangles by perimeter (the log_p axis) and by
# the first two side-to-perimeter fractions (the pu axis); the three
# fractions sum to one. shape_stretch is a hyperbolic-tangent stretch
# of the fraction axis: the production candidate value 10.106
# concentrates sampling near squeezed triangles, and omitting the
# keyword selects the same path as an explicit 3.0.
#
# These tests evaluate actual well-conditioned physical coarse knots.
# Axis endpoints are checked as coordinate definitions, not as
# extreme-triangle accuracy. Direct radial projection supplies the
# reference, and positive GGG (the pure lensing bispectrum, with no
# intrinsic-shape field) supplies the error scale. The tests do not set
# an accuracy requirement for a survey mean between those knots.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_combined_projection_modes.py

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
