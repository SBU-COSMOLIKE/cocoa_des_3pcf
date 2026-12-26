"""Check the physical bispectrum, its alignment contributions and squeezed limits.

The smooth spectra below are controlled test inputs, not a DES cosmology.
They exercise the actual C preparation, power interpolation, matter fit,
all 19 intrinsic-shape terms, and radial projection.

fastnc is the original public Python three-point code this project's C
is a port of. The project never imports or runs it: the comparisons
read reference_physics_fastnc.json, whose values were saved from
fastnc at the source commit recorded inside the file. Agreement checks
the implementation port; separate resolution studies are still
required for survey predictions.

A failure means the C preparation, an analytic limit or the pinned
fastnc agreement broke; each assertion names its comparison.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_physics_model.py
"""

from decimal import Decimal, localcontext
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre
from theory.bihalofit.variance import reference_physics_model, reference_bihalofit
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


REFERENCE = Path(__file__).with_name("reference_physics_fastnc.json")


def test_pinned_matter_and_all_alignment_components(physical_model):
    """Compare nonsymmetric triangles and nonzero velocity shear to fastnc.

    The 2e-4 matter tolerance includes the upstream nonlinear-radius
    bisection's relative 1e-5 stopping error. IA does not use that root
    and should agree near double precision, including signed B entries.

    fastnc's tensor path, at the commit of the saved values, gives the
    tidal-torquing, density-weighting and velocity-shear vertices half
    the weight of the TATT convention this code follows (ia_coefficients
    in physics_3pcf.c). The saved values are therefore reproduced with
    half of the saved a2, bta and ct; a1 and the redshift slopes are
    those of the record.
    """
    record = json.loads(REFERENCE.read_text())
    sides = np.asarray(record["sides"], dtype=np.float64)
    redshift = np.asarray(record["redshifts"], dtype=np.float64)
    theory = reference_bihalofit(inputs=u.physical_inputs())
    for component in range(4):
        actual = theory.evaluate(
            k1=sides[:, 0],
            k2=sides[:, 1],
            k3=sides[:, 2],
            z=redshift,
            component=component,
        )
        expected = np.asarray(record["matter"][component])
        tolerance = 2.0e-10 if 1 == component else 2.0e-4
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=tolerance,
            atol=0.0,
        )
    for mode in (0, 1):
        # c1rho is the dimensionless NLA normalization C_1 rho_crit.
        # The interface default is 0.01389 (CosmoLike's structs.c and,
        # for the 3PCF module, physics_3pcf.c); 0.0134 is the value
        # hard-coded in fastnc's ia_bispectra.py, passed here only so
        # the saved fastnc reference is reproduced in its own
        # convention.
        saved = dict(record["parameters"], c1rho=0.0134)
        parameters = dict(
            saved,
            a2=0.5 * saved["a2"],
            bta=0.5 * saved["bta"],
            ct=0.5 * saved["ct"],
        )
        parameters["power_mode"] = mode
        actual = physical_model.ia(
            sides=sides,
            redshifts=redshift,
            parameters=parameters,
            remove_alignment=False,
        )
        expected = np.asarray(record["alignment"][str(mode)])
        # The first triangle has the intended side ratio 3:4:5. Its ddB
        # shape factor is area*(b^2-a^2)*(c^2-a^2-b^2)/(a^2*b^2*c^2),
        # which vanishes for a right triangle. Binary rounding of the
        # input lengths gives a tiny residual, and either double-precision
        # implementation can change that residual's sign. Check this one
        # entry against its vertex's roundoff scale, not against a relative
        # tolerance on a value whose physical limit is zero. Every other
        # pinned entry retains the original comparison and tolerances.
        np.testing.assert_array_equal(sides[0], [
            0.03,
            0.04,
            0.05,
        ])
        selected = np.ones(shape=expected.shape, dtype=bool)
        selected[0, 7] = False
        np.testing.assert_allclose(
            actual[selected],
            expected[selected],
            rtol=5.0e-11,
            atol=1.0e-12,
        )
        power = physical_model.power(
            k=sides[0].copy(),
            z=np.zeros(shape=3),
            mode=mode,
        )
        ratio = 1.0 / (1.0 + parameters["zpivot"])
        # C_1 and C_2 at z = 0 in fastnc's convention, from the saved
        # amplitudes: c1rho = 0.0134, Omega_m = 0.3 of the toy inputs,
        # and the factor 5 is the TATT C_2 normalization. Its
        # helicity-1 vertex weight is C_2/3 + b_TA C_1.
        c1 = -saved["a1"] * ratio ** saved["eta1"] * 0.0134 * 0.3
        c2 = saved["a2"] * ratio ** saved["eta2"] * 5 * 0.0134 * 0.3
        vertex = power[0] * power[1] * (c2 / 3 + saved["bta"] * c1)
        vertex_scale = power[0] * power[1]
        vertex_scale *= abs(c2) / 3 + abs(saved["bta"] * c1)
        # These sides have order-one ratios, so 64 machine epsilons of
        # the unsubtracted vertex cover its short sequence of products,
        # divisions and angular subtractions. This is an absolute bound
        # for this known zero, not an accuracy allowance for other terms.
        roundoff = 64 * np.finfo(np.float64).eps * vertex_scale
        with localcontext() as context:
            context.prec = 80
            first = Decimal.from_float(float(sides[0, 0]))
            second = Decimal.from_float(float(sides[0, 1]))
            closing = Decimal.from_float(float(sides[0, 2]))
            semiperimeter = (first + second + closing) / 2
            area_squared = semiperimeter * (semiperimeter - first)
            area_squared *= (semiperimeter - second) * (semiperimeter - closing)
            angular = area_squared.sqrt() * (second**2 - first**2)
            angular *= closing**2 - first**2 - second**2
            angular /= first**2 * second**2 * closing**2
            zero_reference = float(Decimal.from_float(float(vertex)) * angular)
        assert abs(zero_reference) < roundoff
        np.testing.assert_allclose(
            [actual[0, 7], expected[0, 7]],
            zero_reference,
            rtol=0.0,
            atol=roundoff,
        )


def test_tree_limit_and_sigma8_normalization(physical_model):
    """For equilateral closure F2=2/7, hence B_tree=12 P_L^2/7."""
    wave = np.asarray([
        0.01,
        0.1,
        0.8,
        7.0,
    ], dtype=np.float64)
    redshift = np.asarray([
        0.0,
        0.3,
        0.8,
        1.7,
    ], dtype=np.float64)
    sides = np.column_stack((
        wave,
        wave,
        wave,
    ))
    power = physical_model.power(
        k=wave,
        z=redshift,
        mode=0,
    )
    tree = physical_model.matter(
        sides=sides,
        redshifts=redshift,
        component=1,
    )
    np.testing.assert_allclose(
        tree,
        12.0 * power**2 / 7.0,
        rtol=3.0e-14,
    )

    # This is the source's documented normalization interval and window.
    wave = np.geomspace(
        start=1.0e-3,
        stop=1.0e2,
        num=1000,
    )
    power = physical_model.power(
        k=wave,
        z=np.zeros_like(wave),
        mode=0,
    )
    argument = 8.0 * wave
    window = 3.0 * (np.sin(argument) - argument * np.cos(argument)) / argument**3
    variance = simpson(
        y=wave**3 * power * window**2 / (2.0 * np.pi**2), x=np.log(wave)
    )
    np.testing.assert_allclose(
        variance,
        0.8**2,
        rtol=3.0e-12,
    )


def test_power_evolution_and_model_ownership(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    physical_model,  # owned model supplying power and the projected bispectrum
):
    """Queries distinguish the two nonlinear prescriptions and own tables."""
    inputs = u.physical_inputs()
    wave = inputs["k"][[
        12,
        35,
        60,
        80,
    ]].copy()
    redshift = inputs["z"][[
        0,
        8,
        20,
        35,
    ]].copy()
    source = physical_model.power(
        k=wave,
        z=redshift,
        mode=1,
    )
    nonlinear0 = inputs["p_nonlinear"][0, [
        12,
        35,
        60,
        80,
    ]]
    expected_source = nonlinear0 / (1.0 + redshift) ** 2
    evolved = physical_model.power(
        k=wave,
        z=redshift,
        mode=2,
    )
    expected_evolved = nonlinear0 / (1.0 + redshift) ** 2.4
    np.testing.assert_allclose(
        source,
        expected_source,
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(
        evolved,
        expected_evolved,
        rtol=1.0e-12,
    )
    owned = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    inputs["p_nonlinear"][:] *= 2.0
    np.testing.assert_array_equal(owned.power(
        k=wave,
        z=redshift,
        mode=2,
    ), evolved)


def test_power_extrapolation_keeps_redshift_interpolation_in_log_space(
    physical_model,
):
    """A high-k underflow must leave the interpolated power finite.

    The mode-2 reader brackets an interior redshift with two nonlinear
    rows. Both endpoint power laws are far below float64's smallest
    positive value at this k, so exponentiating either row before the
    redshift interpolation would create log(0) and a NaN.

    Returns:
      nothing; checks the underflow limit through the public power reader.
    """
    value = physical_model.power(
        k=np.array([1.0e200]),
        z=np.array([0.55]),
        mode=2,
    )
    np.testing.assert_array_equal(value, [0.0])


def test_alignment_limits_and_independent_parameters(physical_model):
    """Pure NLA has zero residual; eta2 becomes absent when A2 is zero."""
    sides = np.asarray([[
        0.12,
        0.19,
        0.26,
    ], [
        0.7,
        0.9,
        1.4,
    ]])
    redshift = np.asarray([0.3, 0.9])
    nla = {
        "a1": 0.8,
        "eta1": 0.4,
        "power_mode": 0,
    }
    residual = physical_model.ia(
        sides=sides,
        redshifts=redshift,
        parameters=nla,
        remove_alignment=True,
    )
    np.testing.assert_array_equal(residual, np.zeros_like(residual))
    first = dict(nla)
    first["eta2"] = -0.7
    second = dict(nla)
    second["eta2"] = 2.1
    np.testing.assert_array_equal(
        physical_model.ia(
            sides=sides,
            redshifts=redshift,
            parameters=first,
        ),
        physical_model.ia(
            sides=sides,
            redshifts=redshift,
            parameters=second,
        ),
    )
    first["a2"] = 0.6
    second["a2"] = 0.6
    actual_first = physical_model.ia(
        sides=sides,
        redshifts=redshift,
        parameters=first,
    )
    actual_second = physical_model.ia(
        sides=sides,
        redshifts=redshift,
        parameters=second,
    )
    assert not np.allclose(
        actual_first,
        actual_second,
        rtol=1.0e-3,
    )


@pytest.mark.parametrize("nmu", [
    8,
    33,
    128,
])
@pytest.mark.parametrize("parameters", [{}, {
    "a1": 0.4,
    "a2": 0.7,
    "bta": 0.3,
}])
def test_radial_projection_and_multipole_definition(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    physical_model,  # owned model supplying power and the projected bispectrum
    nmu,  # number of angular quadrature samples for the multipole reference
    parameters,  # physical parameters supplied to the projected model
):
    """An explicit radial sum and external Legendre quadrature check C paths."""
    sides = np.asarray([[
        170.0,
        240.0,
        330.0,
    ], [
        600.0,
        800.0,
        1050.0,
    ]])
    bins = np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)
    radial = physical_model.radial()
    expected = []
    for triangle in sides:
        physical_sides = triangle[None, :] / radial["chi"][:, None]
        matter = physical_model.matter(
            sides=np.ascontiguousarray(physical_sides),
            redshifts=radial["z"],
        )
        weight = radial["dchi"] * (1.0 + radial["z"]) ** 3 / radial["chi"]
        for bin_index in bins:
            weight *= radial["lens"][bin_index]
        expected.append(np.sum(weight * matter))
    actual = physical_model.projected(
        sides=sides,
        bins=bins,
        parameters={},
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=2.0e-13,
        atol=0.0,
    )
    ell = np.asarray([140.0, 260.0], dtype=np.float64)
    lmax = 3
    nodes, weights = np.polynomial.legendre.leggauss(deg=nmu)
    legendre = np.polynomial.legendre.legvander(x=nodes, deg=lmax)
    expected = np.zeros(shape=(
        lmax + 1,
        ell.size,
        ell.size,
    ))
    for first in range(ell.size):
        for second in range(ell.size):
            third = np.sqrt(
                (ell[first] - ell[second]) ** 2
                + 2.0 * ell[first] * ell[second] * (1.0 - nodes),
            )
            triangles = np.column_stack(
                (
                    np.full(nmu, ell[first]),
                    np.full(nmu, ell[second]),
                    third,
                ),
            )
            signal = physical_model.projected(
                sides=triangles,
                bins=bins,
                parameters=parameters,
            )
            for order in range(lmax + 1):
                expected[order, first, second] = (
                    (order + 0.5) * np.sum(weights * legendre[:, order] * signal)
                )
    actual = physical_model.multipoles(
        ell=ell,
        bins=bins,
        parameters=parameters,
        lmax=lmax,
        nmu=nmu,
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=2.0e-12,
        atol=1.0e-30,
    )
    compiled.set_omp_threads(nthreads=2)
    parallel = physical_model.multipoles(
        ell=ell,
        bins=bins,
        parameters=parameters,
        lmax=lmax,
        nmu=nmu,
    )
    compiled.set_omp_threads(nthreads=1)
    np.testing.assert_array_equal(actual, parallel)


def test_notebook_layouts_and_baryon_factor(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    physical_model,  # owned model supplying power and the projected bispectrum
):
    """Notebook copies preserve columns, and TNG strength is affine in fb."""
    inputs = u.physical_inputs()
    inputs["p_nonlinear"] = np.asfortranarray(inputs["p_nonlinear"])
    inputs["sources"] = np.asfortranarray(inputs["sources"])
    notebook = reference_physics_model(factory=compiled.physics_model_notebook, **inputs)
    sides = np.asarray([[
        0.1,
        0.17,
        0.22,
    ], [
        1.0,
        1.4,
        2.2,
    ]])
    redshift = np.asarray([0.2, 0.9])
    direct = physical_model.matter(sides=sides, redshifts=redshift)
    copied = notebook.matter_notebook(
        sides=np.asfortranarray(sides), redshifts=redshift
    )
    np.testing.assert_array_equal(direct, copied)
    full = physical_model.matter(
        sides=sides,
        redshifts=redshift,
        fb=1.0,
    )
    half = physical_model.matter(
        sides=sides,
        redshifts=redshift,
        fb=0.5,
    )
    np.testing.assert_allclose(
        half,
        0.5 * (direct + full),
        rtol=3.0e-14,
    )


def test_analytic_source_kernel_and_nla_power(compiled):
    """A linear source density gives an exactly known lensing efficiency.

    With chi=L*z and n(z)=2z/zmax^2, the lensing integral is
    g(z)=3 Om/(2 c100^2) (1-z/zmax)^2. Every kernel-grid node lies on the
    source grid, where the trapezoidal integral of its linear integrand
    is exact. The Gauss-Legendre LOS nodes fall between kernel nodes; the
    source-reader mode of these inputs reads the kernel with a not-a-knot
    cubic spline, which reproduces this quadratic exactly. This checks the
    physical prefactor and the source integral, independently of the
    projected-bispectrum assembly test above.
    """
    inputs = u.physical_inputs()
    redshift = inputs["z"]
    maximum = redshift[-1]
    inputs["chi"] = 3000.0 * redshift
    inputs["dz_dchi"] = np.full_like(redshift, 1.0 / 3000.0)
    inputs["sources"] = np.asarray([2.0 * redshift / maximum**2])
    inputs["los_zmin"] = redshift[1]
    inputs["nlos"] = redshift.size - 1
    inputs["kernel_nz"] = redshift.size - 1
    model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    radial = model.radial()
    expected = (
        1.5 * inputs["omega_m"] * (100.0 / 299792.458) ** 2
        * (1.0 - radial["z"] / maximum) ** 2
    )
    np.testing.assert_allclose(
        radial["lens"][0],
        expected,
        rtol=2.0e-12,
        atol=1.0e-25,
    )
    ell = np.asarray([150.0, 510.0])
    parameters = {"a1": 0.6, "eta1": 0.0}
    # The NLA coefficient is C_1(z) = -a1 (C_1 rho_crit) Omega_m / D(z),
    # here with the toy growth D(z) = 1/(1+z) and eta1 = 0. No c1rho is
    # passed, so the interface default C_1 rho_crit = 0.01389 applies
    # (CosmoLike's structs.c; physics_3pcf.c for the 3PCF module).
    c1 = -0.6 * 0.01389 * inputs["omega_m"] * (1.0 + radial["z"])
    # The NLA kernel grid starts at the positive LOS lower end los_zmin.
    # Its sampled source normalization therefore omits [0, los_zmin].
    normalization = 1.0 - (inputs["los_zmin"] / maximum) ** 2
    source_per_distance = 2.0 * radial["z"] / maximum**2 / 3000.0
    kernel = (
        expected * radial["chi"] * (1.0 + radial["z"])
        + c1 * source_per_distance / normalization
    )
    reference = []
    for multipole in ell:
        power = model.power(
            k=multipole / radial["chi"],
            z=radial["z"],
            mode=2,
        )
        reference.append(np.sum(radial["dchi"] * kernel**2 * power
                                / radial["chi"]**2))
    actual = model.nla_power(
        ell=ell,
        bins=np.asarray([0, 0], dtype=np.int32),
        parameters=parameters,
    )
    np.testing.assert_allclose(
        actual,
        reference,
        rtol=2.0e-13,
        atol=0.0,
    )


def test_full_aperture_measure_ordering_and_layout(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    physical_model,  # owned model supplying power and the projected bispectrum
):
    """An external Fourier sum checks the three filters and (2pi)^-3.

    Unequal radii and different source bins prevent a permutation error
    from being hidden by symmetry. This checks the explicitly finite
    Fourier rule; it does not establish its support for a DES forecast.
    """
    ell = np.asarray([
        90.0,
        180.0,
        360.0,
        720.0,
    ])
    dell = np.asarray([
        70.0,
        130.0,
        260.0,
        480.0,
    ])
    phi = (np.arange(8) + 0.5) * (2.0 * np.pi / 8.0)
    dphi = np.full(8, 2.0 * np.pi / 8.0)
    filters = np.asarray(
        [
            [
                0.001,
                0.0016,
                0.0025,
            ],
            [
                0.002,
                0.001,
                0.0016,
            ],
            [
                0.0018,
                0.0018,
                0.0018,
            ],
        ],
    )
    bins = np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.5,
        "a2": -0.4,
        "bta": 0.7,
    }
    (
        first,
        second,
        angle,
    ) = np.meshgrid(
        ell,
        ell,
        phi,
        indexing="ij",
    )
    closure = np.hypot(first + second * np.cos(angle), second * np.sin(angle))
    sides = np.column_stack((
        first.ravel(),
        second.ravel(),
        closure.ravel(),
    ))
    projected = physical_model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
    ).reshape(first.shape)
    measure = (
        first * dell[:, None, None] * second * dell[None, :, None]
        * dphi[None, None, :] / (2.0 * np.pi) ** 3
    )
    expected = []
    for radii in filters:
        arguments = (
            first * radii[0],
            second * radii[1],
            closure * radii[2],
        )
        kernel = np.ones_like(first)
        for argument in arguments:
            kernel *= 0.5 * argument**2 * np.exp(-0.5 * argument**2)
        expected.append(np.sum(measure * projected * kernel))
    arguments = {
        "ell": ell,
        "dell": dell,
        "phi": phi,
        "dphi": dphi,
        "filters": filters,
        "bins": bins,
        "parameters": parameters,
    }
    actual = physical_model.aperture_full(**arguments)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=2.0e-13,
        atol=0.0,
    )
    arguments["filters"] = np.asfortranarray(filters)
    copied = physical_model.aperture_full_notebook(**arguments)
    np.testing.assert_array_equal(actual, copied)
    arguments["filters"] = filters
    compiled.set_omp_threads(nthreads=2)
    parallel = physical_model.aperture_full(**arguments)
    compiled.set_omp_threads(nthreads=1)
    np.testing.assert_array_equal(actual, parallel)


def test_uniform_production_reader_refinement(compiled):
    """Dense linear readers converge to independent natural-cubic values.

    Production uses the shared natural spline; the upstream comparison
    uses different endpoint conditions. Dense refinement removes lookup
    error within the chosen interpolant, not differences between boundary
    conditions. The separate fastnc checks retain their pinned tolerances.
    """
    inputs = u.physical_inputs()
    inputs["source_readers"] = False
    inputs["table_boost"] = 2
    coarse = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    inputs["table_boost"] = 8
    fine = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    wave = np.geomspace(
        start=0.0023,
        stop=18.7,
        num=31,
    )
    redshift = np.linspace(
        start=0.023,
        stop=1.91,
        num=wave.size,
    )
    log_power = CubicSpline(
        x=np.log(inputs["k"]),
        y=np.log(inputs["p_linear0"]),
        bc_type="natural",
    )
    growth = CubicSpline(
        x=inputs["z"],
        y=inputs["growth"],
        bc_type="natural",
    )
    # This query is exactly at the first input node, so it measures only
    # the model's common amplitude normalization, with no lookup error.
    amplitude = fine.power(
        k=inputs["k"][:1],
        z=np.zeros(1),
        mode=0,
    )[0] / inputs["p_linear0"][0]
    reference = amplitude * np.exp(log_power(np.log(wave))) * growth(redshift)**2
    coarse_value = coarse.power(
        k=wave,
        z=redshift,
        mode=0,
    )
    fine_value = fine.power(
        k=wave,
        z=redshift,
        mode=0,
    )
    coarse_error = np.max(np.abs(coarse_value / reference - 1.0))
    fine_error = np.max(np.abs(fine_value / reference - 1.0))
    assert fine_error < coarse_error / 5.0
    assert 3.0e-4 > fine_error


def test_reference_grid_nodes_and_source_angular_integral(physical_model):
    """Check original coordinates and piecewise-linear Legendre integration.

    Independent Gauss integration of each linear segment is exact for
    the low Legendre orders used here. Unequal source bins require two
    angular charts, which are tested separately rather than transposed.
    """
    bins = np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.5,
        "a2": 0.8,
        "bta": 0.7,
    }
    settings = u.compact_grid_settings(reference_mode=1)
    grid = physical_model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    axes = grid.axes()
    radius = np.exp(axes["log_r"][3])
    ratio = np.exp(axes["log_u"][5])
    difference = axes["v"][3]
    sides = np.asarray([[
        radius * (1.0 + ratio * difference),
        radius,
        radius * ratio,
    ]])
    expected = physical_model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
        component=1,
    )
    np.testing.assert_allclose(
        grid.projected(sides=sides, component=1),
        expected,
        rtol=2.0e-13,
    )
    magnitude = np.exp(axes["log_ell"][3])
    psi = np.exp(axes["log_psi"][-3])
    ell = np.asarray([magnitude * np.cos(psi), magnitude * np.sin(psi)])
    actual = grid.multipoles(ell=ell)
    gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(deg=5)
    mu = axes["mu"]
    for first, second in ((0, 1), (1, 0)):
        third = np.sqrt(
            (ell[first] - ell[second]) ** 2
                        + 2.0 * ell[first] * ell[second] * (1.0 - mu),
        )
        triangles = np.column_stack(
            (
                np.full(mu.size, ell[first]),
                np.full(mu.size, ell[second]),
                third,
            ),
        )
        sampled = grid.projected(sides=triangles)
        expected = np.zeros(settings["lmax"] + 1)
        for interval in range(mu.size - 1):
            lower = mu[interval]
            upper = mu[interval + 1]
            coordinate = 0.5 * (lower + upper + (upper - lower) * gauss_nodes)
            value = sampled[interval] + (coordinate - lower) / (upper - lower) * (
                sampled[interval + 1] - sampled[interval]
            )
            for order in range(settings["lmax"] + 1):
                expected[order] += (order + 0.5) * 0.5 * (upper - lower) * np.sum(
                    gauss_weights * value * eval_legendre(order, coordinate),
                )
        np.testing.assert_allclose(
            actual[:, first, second],
            expected,
            rtol=1.0e-10,
            atol=1.0e-28,
        )
    copied = grid.multipoles_notebook(ell=ell)
    np.testing.assert_array_equal(copied, actual)


def test_uniform_grid_owned_axes_and_thread_determinism(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    physical_model,  # owned model supplying power and the projected bispectrum
):
    """Production axes are uniform in their declared interpolation charts."""
    settings = u.compact_grid_settings(reference_mode=0)
    bins = np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)
    grid = physical_model.projection_grid(
        bins=bins,
        parameters={"a1": 0.4, "a2": 0.7},
        settings=settings,
    )
    axes = grid.axes()
    for name in (
        "log_r",
        "log_u",
        "v",
        "log_p",
        "log_ell",
        "log_psi",
    ):
        spacing = np.diff(axes[name])
        np.testing.assert_allclose(
            spacing,
            spacing[0],
            rtol=2.0e-12,
            atol=1.0e-14,
        )
    ell = np.asarray([
        130.0,
        280.0,
        610.0,
    ])
    expected = grid.multipoles(ell=ell)
    axes["log_r"][:] = 0.0
    compiled.set_omp_threads(nthreads=2)
    actual = grid.multipoles(ell=ell)
    compiled.set_omp_threads(nthreads=1)
    np.testing.assert_array_equal(actual, expected)


def batched_grid_inputs():
    """Return the three ordered source triplets and grid settings shared below."""
    bins = np.asarray([
        [
            0,
            1,
            0,
        ],
        [
            1,
            0,
            0,
        ],
        [
            0,
            0,
            1,
        ],
    ], dtype=np.int32)
    settings = u.compact_grid_settings(reference_mode=0)
    settings["prepare_multipoles"] = 0
    parameters = {
        "a1": 0.5,
        "a2": 0.8,
        "bta": 0.6,
        "ct": 0.2,
    }
    triangles = np.asarray([[
        190.0,
        280.0,
        360.0,
    ], [
        430.0,
        170.0,
        310.0,
    ]])
    return (
        bins,
        settings,
        parameters,
        triangles,
    )


def test_batched_grids_match_separate_triplets(physical_model):
    """Shared physical vertices retain every ordered source association.

    Independent single-triplet preparation must give exactly the same
    arrays, and the notebook adapter's copies must match the production
    grids.
    """
    (
        bins,
        settings,
        parameters,
        triangles,
    ) = batched_grid_inputs()
    grids = physical_model.projection_grids(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    for triplet, grid in zip(bins, grids):
        separate = physical_model.projection_grid(
            bins=triplet,
            parameters=parameters,
            settings=settings,
        )
        np.testing.assert_array_equal(
            grid.projected(sides=triangles),
            separate.projected(sides=triangles),
        )
    copied = physical_model.projection_grids_notebook(
        bins=np.asfortranarray(bins),
        parameters=parameters,
        settings=settings,
    )
    for original, notebook in zip(grids, copied):
        np.testing.assert_array_equal(
            original.projected(sides=triangles),
            notebook.projected(sides=triangles),
        )


def test_batched_grid_aperture_sum(physical_model):
    """The aperture integral of an interpolated B matches a NumPy expression.

    The check integrates the interpolated B with a separate NumPy
    expression; it checks Fourier weights and leg order, while
    test_projected_grid_refines_against_direct_ordered_physics measures
    interpolation error against direct B.
    """
    (
        bins,
        settings,
        parameters,
        unused,
    ) = batched_grid_inputs()
    grids = physical_model.projection_grids(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    ell = np.asarray([
        130.0,
        260.0,
        510.0,
    ])
    dell = np.asarray([
        90.0,
        180.0,
        280.0,
    ])
    phi = (np.arange(8) + 0.5) * (2.0 * np.pi / 8.0)
    dphi = np.full(shape=phi.size, fill_value=2.0 * np.pi / phi.size)
    filters = np.asarray([[
        0.003,
        0.005,
        0.004,
    ], [
        0.004,
        0.002,
        0.006,
    ]])
    (
        first,
        second,
        angle,
    ) = np.meshgrid(
        ell,
        ell,
        phi,
        indexing="ij",
    )
    closure = np.hypot(first + second * np.cos(angle), second * np.sin(angle))
    sides = np.column_stack((
        first.ravel(),
        second.ravel(),
        closure.ravel(),
    ))
    values = grids[0].projected(sides=sides).reshape(first.shape)
    measure = (first * dell[:, None, None] * second * dell[None, :, None]
               * dphi[None, None, :] / (2.0 * np.pi) ** 3)
    expected = []
    for radii in filters:
        integrand = values * measure
        for side, radius in zip((
            first,
            second,
            closure,
        ), radii):
            argument = side * radius
            integrand = integrand * (0.5 * argument**2
                                     * np.exp(-0.5 * argument**2))
        expected.append(np.sum(integrand))
    arguments = {
        "ell": ell,
        "dell": dell,
        "phi": phi,
        "dphi": dphi,
        "filters": filters,
    }
    actual = grids[0].aperture_full(**arguments)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=3.0e-13,
    )
    arguments["filters"] = np.asfortranarray(filters)
    np.testing.assert_array_equal(
        actual, grids[0].aperture_full_notebook(**arguments)
    )


def test_batched_grids_are_thread_independent(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    physical_model,  # owned model supplying power and the projected bispectrum
):
    """Two OpenMP workers must prepare the same batched grids as one."""
    (
        bins,
        settings,
        parameters,
        triangles,
    ) = batched_grid_inputs()
    grids = physical_model.projection_grids(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    compiled.set_omp_threads(nthreads=2)
    try:
        parallel = physical_model.projection_grids(
            bins=bins,
            parameters=parameters,
            settings=settings,
        )
    finally:
        compiled.set_omp_threads(nthreads=1)
    for serial, threaded in zip(grids, parallel):
        np.testing.assert_array_equal(
            serial.projected(sides=triangles),
            threaded.projected(sides=triangles),
        )


def test_nla_grid_has_no_residual_component(physical_model):
    """Pure NLA (only a1) leaves the TATT residual component exactly zero."""
    (
        bins,
        settings,
        unused,
        triangles,
    ) = batched_grid_inputs()
    nla = physical_model.projection_grid(
        bins=bins[0],
        parameters={"a1": 0.5},
        settings=settings,
    )
    np.testing.assert_array_equal(nla.projected(sides=triangles, component=2), 0.0)


def test_bihalofit_redshift_preparation_refines(compiled):
    """Refine the expensive uniform-z fit anchors separately from P readers.

    Identical dense input-power settings isolate the R_sigma, effective
    slope and fit-coefficient preparation. A denser fixed anchor grid is
    the resolution reference; the pinned-source tests remain independent.
    """
    inputs = u.physical_inputs()
    inputs.update(source_readers=False, table_boost=8)
    sides = np.asarray(
        [
            [
                0.18,
                0.27,
                0.33,
            ],
            [
                0.9,
                1.3,
                1.7,
            ],
            [
                2.1,
                3.2,
                4.1,
            ],
            [
                0.04,
                0.07,
                0.09,
            ],
        ],
    )
    redshift = np.asarray([
        0.073,
        0.417,
        0.923,
        1.713,
    ])
    predictions = []
    for anchors in (
        9,
        33,
        129,
    ):
        inputs["fit_nz"] = anchors
        model = reference_bihalofit(inputs=inputs)
        predictions.append(
            model.evaluate(
                k1=sides[:, 0],
                k2=sides[:, 1],
                k3=sides[:, 2],
                z=redshift,
            ),
        )
    coarse_error = np.max(np.abs(predictions[0] / predictions[2] - 1.0))
    fine_error = np.max(np.abs(predictions[1] / predictions[2] - 1.0))
    assert fine_error < coarse_error / 3.0
    assert 3.0e-4 > fine_error


def test_projected_grid_refines_against_direct_ordered_physics(physical_model):
    """Check off-node triangles, including squeezed and flattened cases.

    Signed residuals can pass through zero, where relative errors alone
    have no meaning. Their absolute discrepancy is scaled by the direct
    total/baseline amplitude at the same triangle. Refinement varies the
    physical coarse sampling, not merely the number of interpolated nodes.
    """
    triangles = np.asarray(
        [
            [
                237.0,
                410.0,
                530.0,
            ],
            [
                1000.0,
                1003.0,
                4.0,
            ],
            [
                160.0,
                303.0,
                462.9,
            ],
            [
                97.0,
                110.0,
                180.0,
            ],
            [
                800.0,
                130.0,
                700.0,
            ],
            [
                50.0,
                62.0,
                88.0,
            ],
        ],
    )
    triangles = np.concatenate((triangles, triangles[:, [
        1,
        0,
        2,
    ]]), axis=0)
    bins = np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.5,
        "a2": 0.8,
        "bta": 0.7,
        "ct": 0.3,
    }
    reference = np.asarray(
        [
            physical_model.projected(
                sides=triangles,
                bins=bins,
                parameters=parameters,
                component=component,
            )
            for component in (1, 2)
        ],
    )
    scale = np.maximum(np.abs(reference[0]), np.abs(reference.sum(axis=0)))
    errors = []
    for count, nshape in ((33, 65), (65, 129)):
        settings = u.compact_grid_settings(reference_mode=0)
        settings.update(
            ell_min=1.0,
            ell_max=3000.0,
            nr=count,
            nu=count,
            nv=count,
            np=count,
            nshape=nshape,
            table_boost=4,
            prepare_multipoles=0,
        )
        grid = physical_model.projection_grid(
            bins=bins,
            parameters=parameters,
            settings=settings,
        )
        actual = np.asarray(
            [
                grid.projected(sides=triangles, component=value)
                for value in (1, 2)
            ],
        )
        errors.append(np.abs(actual - reference) / scale)
    # The largest error over the twelve triangles is not a fair measure of
    # refinement: a signed residual that passes through zero near one
    # triangle makes that triangle's error jump between refinements (the
    # triangle holding the maximum changes from step to step). The median
    # over triangles of the fine-to-coarse error ratio measures how the
    # error falls as a whole: with the Gauss-Legendre line of sight it is
    # 0.35 for component 1 and 0.13 for component 2. The largest error must
    # still fall and stay below 1%.
    ratio = np.median(errors[1] / errors[0], axis=1)
    largest = [np.max(error, axis=1) for error in errors]
    assert np.all(ratio < 0.5), (ratio, largest)
    assert np.all(largest[1] < largest[0]), largest
    assert np.all(0.01 > largest[1]), largest


def test_nla_power_simd_tiles_and_extrapolation(compiled):
    """Compare the prepared ell readers to a separate radial sum.

    There are 259 outputs: one full 256-element preparation tile and an
    odd final tile. The broad ell range also reaches both extrapolation
    regions of the supplied P(k) table. Thus SIMD pairs, the scalar last
    output, and endpoint power laws all enter the comparison.
    """
    inputs = u.physical_inputs()
    inputs["source_readers"] = False
    model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    radial = model.radial()
    ell = np.geomspace(
        start=1.0e-5,
        stop=2.0e7,
        num=259,
    )
    bins = np.asarray([0, 1], dtype=np.int32)
    # With zero IA, W_i=chi*(1+z)*g_i. The supplied radial g arrays
    # therefore give an independent expression for each integration node.
    weight = (radial["dchi"] * (1.0 + radial["z"])**2
              * radial["lens"][0] * radial["lens"][1])
    reference = np.empty_like(ell)
    for index, multipole in enumerate(ell):
        power = model.power(
            k=multipole / radial["chi"],
            z=radial["z"],
            mode=2,
        )
        reference[index] = np.sum(weight * power)
    actual = model.nla_power(ell=ell, bins=bins)
    np.testing.assert_allclose(
        actual,
        reference,
        rtol=3.0e-13,
        atol=0.0,
    )
    sliced = np.empty(shape=2 * ell.size, dtype=np.float64)
    sliced[::2] = ell
    copied = model.nla_power_notebook(ell=sliced[::2], bins=bins)
    np.testing.assert_array_equal(actual, copied)
    compiled.set_omp_threads(nthreads=2)
    parallel = model.nla_power(ell=ell, bins=bins)
    compiled.set_omp_threads(nthreads=1)
    np.testing.assert_array_equal(actual, parallel)


def test_shared_triangle_geometry_all_ia_components(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    physical_model,  # owned model supplying power and the projected bispectrum
):
    """Common side scaling preserves orientation, but changes all powers.

    Direct point queries reconstruct the triangle independently, whereas
    ia_same_shape prepares its geometry once. Compare every E/B component
    with nonzero velocity shear over six decades in scale and varying z;
    repeat for all power prescriptions and the alignment subtraction.
    """
    scale = np.geomspace(
        start=1.0e-3,
        stop=1.0e3,
        num=13,
    )
    sides = scale[:, None] * np.asarray([
        0.17,
        0.31,
        0.39,
    ])[None, :]
    redshift = np.linspace(
        start=0.07,
        stop=1.93,
        num=scale.size,
    )
    parameters = {
        "a1": 0.7,
        "a2": 1.2,
        "eta1": 0.3,
        "eta2": -0.4,
        "bta": 0.8,
        "ct": 0.4,
    }
    for mode in (
        0,
        1,
        2,
    ):
        parameters["power_mode"] = mode
        for remove_alignment in (False, True):
            arguments = {
                "sides": sides,
                "redshifts": redshift,
                "parameters": parameters,
                "remove_alignment": remove_alignment,
            }
            reference = physical_model.ia(**arguments)
            actual = physical_model.ia_same_shape(**arguments)
            scale_by_point = np.max(
                np.abs(reference),
                axis=1,
                keepdims=True,
            )
            error = np.max(np.abs(actual - reference) / scale_by_point)
            assert 2.0e-13 > error
    arguments["sides"] = np.asfortranarray(sides)
    copied = physical_model.ia_same_shape_notebook(**arguments)
    np.testing.assert_array_equal(actual, copied)
    arguments["sides"] = sides
    compiled.set_omp_threads(nthreads=2)
    parallel = physical_model.ia_same_shape(**arguments)
    compiled.set_omp_threads(nthreads=1)
    np.testing.assert_array_equal(actual, parallel)


def test_signed_residual_zero_crossing_has_absolute_error_control(physical_model):
    """Check a cancellation without dividing by its vanishing residual.

    At tree level only one quadratic shape vertex enters each term, so
    fixing A1 makes the residual linear in A2. Two direct evaluations
    determine an A2 where the chosen triangle has zero residual. Nearby
    triangles then test both signs using the nonzero NLA baseline as scale.
    """
    center = np.asarray([[
        237.0,
        410.0,
        530.0,
    ]])
    bins = np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.5,
        "a2": 0.0,
        "bta": 0.7,
        "ct": 0.3,
    }
    at_zero = physical_model.projected(
        sides=center,
        bins=bins,
        parameters=parameters,
        component=2,
    )[0]
    parameters["a2"] = 1.0
    at_one = physical_model.projected(
        sides=center,
        bins=bins,
        parameters=parameters,
        component=2,
    )[0]
    assert at_one != at_zero
    parameters["a2"] = -at_zero / (at_one - at_zero)
    sides = np.repeat(
        center,
        repeats=3,
        axis=0,
    )
    sides[:, 0] *= np.asarray([
        0.99,
        1.0,
        1.01,
    ])
    baseline = physical_model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
        component=1,
    )
    reference = physical_model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
        component=2,
    )
    assert 0.0 > reference[0] * reference[2]
    assert 1.0e-12 > abs(reference[1] / baseline[1])
    settings = u.compact_grid_settings(reference_mode=0)
    settings.update(
        ell_min=1.0,
        ell_max=3000.0,
        nr=33,
        nu=33,
        nv=33,
        np=33,
        nshape=65,
        table_boost=4,
        prepare_multipoles=0,
    )
    grid = physical_model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    actual = grid.projected(sides=sides, component=2)
    assert 5.0e-5 > np.max(np.abs((actual - reference) / baseline))


def test_production_multipole_interpolation_refines_off_nodes(physical_model):
    """Refine only the b_L axes while holding physical projected B fixed.

    Five-point Gauss integration on each mu interval exactly integrates
    a linear B times every Legendre polynomial used here. This independent
    calculation isolates the dense b_L interpolation and component/chart
    packing, including both orders of unequal source-associated sides.
    """
    bins = np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.4,
        "a2": 0.7,
        "bta": 0.6,
        "ct": 0.2,
    }
    ell = np.asarray([
        137.0,
        291.0,
        619.0,
    ])
    pairs = (
        (0, 1),
        (1, 0),
        (1, 2),
        (2, 1),
    )
    gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(deg=5)
    discrepancies = []
    first_reference = None
    for scale_nodes, angle_nodes in ((17, 33), (129, 257)):
        settings = u.compact_grid_settings(reference_mode=0)
        settings.update(
            nr=17,
            nu=17,
            nv=17,
            np=17,
            nshape=33,
        )
        settings["nell"] = scale_nodes
        settings["npsi"] = angle_nodes
        grid = physical_model.projection_grid(
            bins=bins,
            parameters=parameters,
            settings=settings,
        )
        mu = grid.axes()["mu"]
        norder = settings["lmax"] + 1
        reference = np.zeros(shape=(
            2,
            norder,
            len(pairs),
        ))
        actual = np.zeros_like(reference)
        for component_index, component in enumerate((1, 2)):
            interpolated = grid.multipoles(ell=ell, component=component)
            for pair_index, (first, second) in enumerate(pairs):
                actual[component_index, :, pair_index] = (
                    interpolated[:, first, second]
                )
                closure = np.sqrt(
                    (ell[first] - ell[second])**2
                    + 2.0 * ell[first] * ell[second] * (1.0 - mu),
                )
                triangles = np.column_stack(
                    (
                        np.full(shape=mu.size, fill_value=ell[first]),
                        np.full(shape=mu.size, fill_value=ell[second]),
                        closure,
                    ),
                )
                sampled = grid.projected(sides=triangles, component=component)
                for interval in range(mu.size - 1):
                    width = mu[interval + 1] - mu[interval]
                    coordinate = (mu[interval] + 0.5 * width
                                  * (1.0 + gauss_nodes))
                    value = (sampled[interval] + 0.5 * (1.0 + gauss_nodes)
                             * (sampled[interval + 1] - sampled[interval]))
                    for order in range(norder):
                        reference[component_index, order, pair_index] += (
                            (order + 0.5) * 0.5 * width
                            * np.sum(
                                gauss_weights * value
                                     * eval_legendre(order, coordinate),
                            )
                        )
        if first_reference is None:
            first_reference = reference.copy()
        else:
            np.testing.assert_array_equal(reference, first_reference)
        # Each component uses its own largest multipole as amplitude scale;
        # a small signed residual cannot hide behind the larger baseline.
        amplitude = np.max(
            np.abs(reference),
            axis=1,
            keepdims=True,
        )
        error = np.max(np.abs(actual - reference) / amplitude, axis=(1, 2))
        discrepancies.append(error)
    assert np.all(discrepancies[1] < discrepancies[0] / 3.0), discrepancies
    assert np.all(0.005 > discrepancies[1]), discrepancies


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_boosted_model_factory_resolves_both_bindings(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """The notebook constructor receives the same resolved physical arrays.

    chi_boost = 2 doubles the Gauss-Legendre order of the line of sight:
    the toy order 4 becomes 8. Both bindings (the production adapter used
    by the likelihood and the notebook adapter) must place exactly the
    order-8 nodes, mapped from [-1, 1] to the scale factor range
    [1/(1+zmax), 1/(1+los_zmin)], so a failure means the two adapters
    resolve the accuracy controls differently.
    """
    from theory_inputs import prepared_physics_model
    from toy_inputs import toy_tables

    tables, _ = toy_tables()
    controls = dict(chi_boost=2.0, kernel_boost=2.0)
    model = prepared_physics_model(
        compiled=compiled,
        tables=tables,
        kernel_nz=9,
        table_boost=2,
        fit_nz=9,
        accuracy=controls,
        adapter=adapter,
    )
    order = 8
    (
        nodes,
        unused_weights,
    ) = np.polynomial.legendre.leggauss(order)
    a_min = 1.0 / (1.0 + tables["z"][-1])
    a_max = 1.0 / (1.0 + tables["los_zmin"])
    scale_factor = 0.5 * (a_max - a_min) * nodes + 0.5 * (a_max + a_min)
    # Increasing a is decreasing z; the model stores increasing z.
    expected = np.sort(1.0 / scale_factor - 1.0)
    assert order == model.radial()["z"].size
    np.testing.assert_allclose(
        model.radial()["z"],
        expected,
        rtol=1.0e-13,
    )


# Check physical IA operators independently and through the aperture integral.
#
# The equilateral identity tests the physical torque-to-tensor conversion.
# The closure tests compare with the pre-existing total calculation, including
# the finite source-kernel splines and signed interpolation. Small grids test
# algebra and state ownership; they are not survey accuracy settings.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_physics_model.py

@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_equilateral_operators(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """The equilateral limit of the TATT density-density-E bispectrum.

    For an equilateral triangle the B_ddE expression of the
    TATT/velocity-shear paper (Eq. 51 of arXiv:2601.09133) reduces to
    B_ddE / P^2 = -C_2/3 - C_1delta.
    Selecting one operator component at a time isolates each term:
    operator 2 must give the C_1delta part and operator 3 the C_2 part.
    """
    factory = getattr(compiled, adapter).PhysicsModel
    model = reference_physics_model(factory=factory, **u.physical_inputs())
    sides = np.array([[
        0.2,
        0.2,
        0.2,
    ]], dtype=np.float64)
    redshift = np.array([0.0])
    parameters = {
        "a1": 0.7,
        "a2": 0.8,
        "bta": 0.4,
        "zpivot": 0.0,
    }
    power = model.power(
        k=np.array([0.2]),
        z=redshift,
        mode=1,
    )[0]
    # C_1 = -a1 (C_1 rho_crit) Omega_m and C_2 = a2 * 5 (C_1 rho_crit)
    # Omega_m at z = 0 with zpivot = 0. No c1rho is passed, so the
    # interface default C_1 rho_crit = 0.01389 applies (CosmoLike's
    # structs.c; physics_3pcf.c for the 3PCF module); 0.3 is the toy
    # inputs' Omega_m, and 5 is the TATT C_2 normalization.
    c1 = -0.7 * 0.01389 * 0.3
    c2 = 0.8 * 5.0 * 0.01389 * 0.3
    expected = {2: -0.4 * c1, 3: -c2 / 3.0}
    evaluate = model.ia
    if "notebook" == adapter:
        evaluate = model.ia_notebook
    for operator in (2, 3):
        selected = dict(parameters, operator_component=operator)
        result = evaluate(
            sides=sides,
            redshifts=redshift,
            parameters=selected,
            remove_alignment=True,
        )
        np.testing.assert_allclose(
            result[0, 0],
            expected[operator] * power**2,
            rtol=2.0e-13,
        )
    torque = evaluate(
        sides=sides,
        redshifts=redshift,
        parameters=dict(
            parameters,
            a1=0.0,
            operator_component=3,
        ),
        remove_alignment=True,
    )
    assert 0.0 != torque[0, 0]
    np.testing.assert_array_equal(torque[0, 3:7], 0.0)


@pytest.mark.parametrize("scaled", [0, 1])
def test_components_close_after_interpolation_transform_and_aperture(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    scaled,  # whether to use the scaled residual representation
):
    """A reused transform must recover the total from signed pieces at 1/4 threads."""
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())
    case = u.base_case()
    parameters = dict(case["ia"])
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    settings = dict(
        case["grid"],
        signed_baseline=1,
        residual_scaling=scaled,
    )
    transform, unused = u.configuration(case="baseline")
    plan, arguments = u.make_plan(compiled=compiled, settings=transform)
    ell = arguments["ell"]
    geometry = u.aperture_arguments(plan=plan, settings=transform)
    real, imag = compiled.production.aperture_weights(**geometry)
    weights = {"weights_real": real, "weights_imag": imag}
    grid = model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    total = grid.multipoles(ell=ell)
    recovered = np.zeros_like(total)
    recovered_aperture = np.zeros(shape=transform["nfilter"])
    sides = np.array([[
        100.0,
        150.0,
        200.0,
    ], [
        40.0,
        60.0,
        50.0,
    ]])
    direct = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
    )
    recovered_direct = np.zeros_like(direct)
    masks = (
        0,
        4,
        2,
        1,
        6,
        3,
        5,
        7,
    )
    for operator in (
        1,
        2,
        3,
        4,
    ):
        for mask in masks:
            if 1 != operator and 0 == mask:
                continue
            selected = dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=mask,
            )
            part = model.projection_grid(
                bins=bins,
                parameters=selected,
                settings=settings,
            )
            multipoles = part.multipoles(ell=ell)
            recovered += multipoles
            recovered_aperture += plan.aperture_from_multipoles(
                b_l=multipoles,
                **weights,
            )
            recovered_direct += model.projected(
                sides=sides,
                bins=bins,
                parameters=selected,
            )
    scale = np.max(np.abs(total))
    np.testing.assert_allclose(
        recovered,
        total,
        rtol=3.0e-11,
        atol=scale * 3.0e-14,
    )
    np.testing.assert_allclose(
        recovered_direct,
        direct,
        rtol=3.0e-13,
    )
    # The transform is linear even when different signed components
    # overwrite its scratch buffers; the physical grid is never cached.
    total_aperture = plan.aperture_from_multipoles(b_l=total, **weights)
    np.testing.assert_allclose(
        recovered_aperture,
        total_aperture,
        rtol=5.0e-11,
    )
    compiled.set_omp_threads(nthreads=4)
    try:
        repeated = model.projection_grid(
            bins=bins,
            parameters=parameters,
            settings=settings,
        ).multipoles(ell=ell)
    finally:
        compiled.set_omp_threads(nthreads=1)
    np.testing.assert_array_equal(repeated, total)


def test_ordered_legs_and_nla_limits(compiled):
    """Move source labels and triangle legs together, then restore the initial state."""
    inputs = u.physical_inputs()
    sources = inputs["sources"]
    inputs["sources"] = np.vstack((sources, 0.3 * sources[0] + sources[1]))
    model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    sides = np.array([[
        120.0,
        210.0,
        260.0,
    ]])
    bins = np.array([
        0,
        1,
        2,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.8,
        "a2": 0.6,
        "bta": 0.4,
    }
    original = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
    )
    # Swapping physical legs 0 and 2 changes GGI (bit 2) to IGG (bit 0).
    for operator in (
        1,
        2,
        3,
    ):
        first = model.projected(
            sides=sides,
            bins=bins,
            parameters=dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=4,
            ),
        )
        exchanged = model.projected(
            sides=np.ascontiguousarray(sides[:, [
                2,
                1,
                0,
            ]]),
            bins=np.array([
                2,
                1,
                0,
            ], dtype=np.int32),
            parameters=dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=1,
            ),
        )
        np.testing.assert_allclose(
            exchanged,
            first,
            rtol=3.0e-13,
        )
    nla = dict(
        parameters,
        a2=0.0,
        bta=0.0,
    )
    for operator in (
        2,
        3,
        4,
    ):
        zero = model.projected(
            sides=sides,
            bins=bins,
            parameters=dict(nla, operator_component=operator),
        )
        np.testing.assert_array_equal(zero, 0.0)
    negative_a1 = dict(parameters, a1=-parameters["a1"])
    for operator, parity in ((2, -1), (3, 1)):
        positive = model.projected(
            sides=sides,
            bins=bins,
            component=2,
            parameters=dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=4,
            ),
        )
        negative = model.projected(
            sides=sides,
            bins=bins,
            component=2,
            parameters=dict(
                negative_a1,
                operator_component=operator,
                intrinsic_legs=4,
            ),
        )
        np.testing.assert_allclose(
            negative,
            parity * positive,
            rtol=3.0e-13,
        )
    repeated = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
    )
    np.testing.assert_array_equal(repeated, original)


@pytest.mark.parametrize("mode", ["direct", "prepared"])
def test_native_aperture_decomposition_closure_and_restoration(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    mode,  # projection mode passed to the native aperture plan
):
    """Native row grouping preserves signed terms, calibration and A/B/A state.

    Two radii share a source triplet. Summing the independently selected
    operators must recover each ordinary aperture prediction, including
    the repeated-bin shear calibration. Small grids test this algebra;
    they do not measure survey integration accuracy.
    """
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())
    bins = np.array([[
        0,
        1,
        0,
    ], [
        0,
        1,
        0,
    ]], dtype=np.int32)
    plan = compiled.production.TransformPlan.for_aperture(
        bins=bins,
        filters=np.array([[
            0.003,
            0.003,
            0.003,
        ], [
            0.003,
            0.004,
            0.005,
        ]]),
        theta_lower=0.001*np.exp(0.3*np.arange(3)),
        phi=(np.arange(4)+0.5)*np.pi/4,
        dlnt=0.3,
        dphi=np.pi/4,
        ell_min=20.0,
        ell_max=3000.0,
        minimum_size=64,
        lmax=2,
        mmax=2,
        nmu=8,
        transform_options={"npsi": 20, "aperture_method": "fft"},
        projection_mode=mode,
        projection_settings={
            "nr": 8,
            "nu": 8,
            "nv": 8,
            "np": 8,
            "nshape": 8,
            # Include the auxiliary squeezed-triangle preparation nodes.
            "ell_min": 0.001,
            "ell_max": 300000.0,
            "signed_baseline": 1,
        },
    )
    ia = {
        "a1": 0.4,
        "a2": 0.5,
        "bta": 0.6,
        "ct": 0.1,
    }
    calibration = np.array([0.02, -0.01])
    total = plan.aperture_vector(model=model, ia=ia)
    result = plan.aperture_components(
        model=model,
        ia=ia,
        calibration=calibration,
    )
    # Calibration multiplies each shear leg by (1 + m_i) for its source
    # bin: the triplet (0, 1, 0) with m = (+0.02, -0.01) gives
    # 1.02 * 0.99 * 1.02.
    expected = total*(1.02**2)*0.99
    np.testing.assert_allclose(
        result["total"],
        expected,
        rtol=3.0e-15,
    )
    np.testing.assert_allclose(
        np.sum(result["values"], axis=(0, 1)),
        expected,
        rtol=2.0e-11,
        atol=1.0e-28,
    )
    changed = plan.aperture_vector(model=model, ia=dict(ia, a2=0.8))
    assert not np.array_equal(changed, total)
    np.testing.assert_array_equal(plan.aperture_vector(model=model, ia=ia), total)
    with pytest.raises(ValueError, match="full IA"):
        plan.aperture_components(model=model, ia=dict(ia, operator_component=2))


def test_owned_bispectrum_content_match(compiled):
    """The boost-one owner compares its copied ln B, including in-place edits."""
    baseline = u.baseline_input(boost=1)
    model = compiled.production.PhysicsModelWithBispectrum(
        **u.supplied_inputs(), baseline=baseline,
    )
    values = baseline["log_bispectrum"]
    original = values.copy()
    assert model.matches_bispectrum(log_bispectrum=values)
    values[values.size//2] = np.nextafter(values[values.size//2], np.inf)
    assert not model.matches_bispectrum(log_bispectrum=values)
    assert model.matches_bispectrum(log_bispectrum=original)
    assert not model.matches_bispectrum(log_bispectrum=original[:-1].copy())
    boosted = compiled.production.PhysicsModelWithBispectrum(
        **u.supplied_inputs(), baseline=u.baseline_input(boost=2),
    )
    assert not boosted.matches_bispectrum(
        log_bispectrum=u.baseline_input(boost=2)["log_bispectrum"],
    )


def test_aperture_uncalibrated_cache_invalidation(compiled):
    """Calibration reuses raw rows; IA, owner, and plan changes recompute them."""
    inputs = u.supplied_inputs()
    model = compiled.production.PhysicsModelWithBispectrum(
        **inputs, baseline=u.baseline_input(boost=1, amplitude=7.0),
    )
    changed_model = compiled.production.PhysicsModelWithBispectrum(
        **u.supplied_inputs(), baseline=u.baseline_input(boost=1, amplitude=9.0),
    )
    bins = np.array([[0, 1, 0], [1, 1, 1]], dtype=np.int32)

    def make_plan(scale):
        return compiled.production.TransformPlan.for_aperture(
            bins=bins,
            filters=np.array([[0.003, 0.003, 0.003],
                              [0.003, 0.004, 0.005]])*scale,
            theta_lower=0.001*np.exp(0.3*np.arange(3)),
            phi=(np.arange(4)+0.5)*np.pi/4,
            dlnt=0.3,
            dphi=np.pi/4,
            ell_min=20.0,
            ell_max=3000.0,
            minimum_size=64,
            lmax=2,
            mmax=2,
            nmu=8,
            transform_options={"npsi": 20, "aperture_method": "fft"},
            projection_mode="prepared",
            projection_settings={
                "nr": 8, "nu": 8, "nv": 8, "np": 8, "nshape": 8,
                "ell_min": 0.001, "ell_max": 300000.0,
                "signed_baseline": 1,
            },
        )

    plan = make_plan(1.0)
    ia = {"a1": 0.4, "a2": 0.5, "bta": 0.6, "ct": 0.1}
    raw = plan.aperture_vector(model=model, ia=ia)
    first = np.array([0.02, -0.01])
    first_factor = np.array([(1.02*0.99)*1.02, (0.99*0.99)*0.99])
    np.testing.assert_array_equal(
        plan.aperture_vector(model=model, ia=ia, calibration=first),
        raw*first_factor,
    )
    # A zero 1+m factor is applied afresh; no previous calibration is
    # divided out. The second row has source bin 1 on all three legs.
    second = np.array([-1.0, 0.03])
    np.testing.assert_array_equal(
        plan.aperture_vector(model=model, ia=ia, calibration=second),
        raw*np.array([0.0, (1.03*1.03)*1.03]),
    )
    changed_ia = plan.aperture_vector(model=model, ia=dict(ia, a2=0.8))
    assert not np.array_equal(changed_ia, raw)
    np.testing.assert_array_equal(plan.aperture_vector(model=model, ia=ia), raw)

    fresh = make_plan(1.0)
    new_owner = plan.aperture_vector(model=changed_model, ia=ia)
    np.testing.assert_array_equal(
        new_owner, fresh.aperture_vector(model=changed_model, ia=ia),
    )
    assert not np.array_equal(new_owner, raw)
    np.testing.assert_array_equal(plan.aperture_vector(model=model, ia=ia), raw)

    different_plan = make_plan(1.2)
    different = different_plan.aperture_vector(model=model, ia=ia)
    assert not np.array_equal(different, raw)
    np.testing.assert_array_equal(plan.aperture_vector(model=model, ia=ia), raw)


# Check squeezed geometry against 80-digit, unrearranged equations.
#
# The reference deliberately uses the ordinary squared-side cosine and
# cyclic F2 sums with Decimal arithmetic. It does not reproduce the C
# factorizations. Extra precision retains the small differences that double
# arithmetic loses for a triangle with one side a billion times shorter.
# All inputs to the reference are the exact binary doubles supplied to C.
#
# A failure localizes to the unit-vector geometry, one of the 19 E/B
# outputs, or the linear-alignment subtraction named by the assertion.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_physics_model.py

def decimal_triangle(
    sides,  # side lengths of the triangles to evaluate
    power,  # power spectrum samples at the three triangle side lengths
):
    """Return direct F2 kernels and their weighted cyclic sum.

    The caller supplies a Decimal context with enough precision. Powers
    come from the model's reader so this comparison isolates the geometry
    and contraction, rather than the separate interpolation calculation.
    """
    lengths = []
    spectra = []
    for value in sides:
        lengths.append(Decimal.from_float(float(value)))
    for value in power:
        spectra.append(Decimal.from_float(float(value)))
    kernels = []
    terms = []
    for cyclic in range(3):
        first = lengths[cyclic]
        second = lengths[(cyclic + 1) % 3]
        closing = lengths[(cyclic + 2) % 3]
        cosine = (closing**2 - first**2 - second**2) / (2 * first * second)
        kernel = Decimal(5) / 7
        kernel += cosine * (first / second + second / first) / 2
        kernel += Decimal(2) * cosine**2 / 7
        kernels.append(kernel)
        terms.append(2 * kernel * spectra[cyclic] * spectra[(cyclic + 1) % 3])
    return (
        lengths,
        spectra,
        kernels,
        terms,
    )


def decimal_alignment(
    sides,  # side lengths of the triangles to evaluate
    power,  # power spectrum samples at the three triangle side lengths
    c1,  # linear alignment coefficient
    c2,  # quadratic alignment coefficient
    ct,  # coefficient of the tidal-evolution alignment term
    bta,  # coefficient modulating alignment by the density field
    remove_alignment,  # whether to subtract the linear-alignment contribution
):
    """Evaluate the original helicity contractions with 80-digit geometry.

    A cyclic ordering puts its closing wavevector on the positive x axis.
    The two incoming unit vectors follow from the cosine law and vector
    closure. These are the unrearranged source equations; using them at
    high precision provides a separate check of the stable C evaluation.

    The helpers tensor002, tensor022 and tensor222 name the spins of
    the three correlated fields: 0 is a density and 2 an intrinsic
    shape, so 002 holds one shape field, 022 two and 222 three. The
    index passed for a shape vertex selects one of the three quadratic
    unit-vector combinations prepared in `vertices` below.
    """
    with localcontext() as context:
        context.prec = 80
        (
            lengths,
            spectra,
            kernels,
            tree,
        ) = decimal_triangle(sides=sides, power=power)
        # The vertex weights of Gomes et al. (arXiv:2601.09133,
        # Eq. 49 and the text above Eq. 62): 2 C_1, 2 C_2,
        # 2 b_TA C_1 - 4 C_2/3 and -4 C_t/5.
        alignment = Decimal.from_float(float(c1))
        quadratic = 2 * Decimal.from_float(float(c2))
        velocity = -4 * Decimal.from_float(float(ct)) / 5
        density = 2 * Decimal.from_float(float(bta)) * alignment
        density -= 2 * quadratic / 3
        linear = 2 * alignment
        root_two_thirds = (Decimal(2) / 3).sqrt()
        root_three_halves = (Decimal(3) / 2).sqrt()
        vertices = []
        for cyclic in range(3):
            first = lengths[cyclic]
            second = lengths[(cyclic + 1) % 3]
            closing = lengths[(cyclic + 2) % 3]
            cosine = (first**2 + closing**2 - second**2)
            cosine /= 2 * first * closing
            first_x = -cosine
            first_y = -(1 - cosine**2).sqrt()
            second_x = (-closing - first * first_x) / second
            second_y = -first * first_y / second
            dot = first_x * second_x + first_y * second_y
            pair = spectra[cyclic] * spectra[(cyclic + 1) % 3]
            shape0 = linear * kernels[cyclic]
            shape0 += quadratic * (
                (first_x**2 - first_y**2 + second_x**2 - second_y**2) / 4
                + dot * first_x * second_x / 2
            )
            shape0 += density * (
                2 * first_x**2 - first_y**2 + 2 * second_x**2 - second_y**2
            ) / 4
            shape0 += velocity * Decimal(5) * (1 - dot**2) / 7
            shape0 *= 2 * root_two_thirds * pair
            shape1 = -pair * (quadratic + density)
            shape1 *= first_x * first_y + second_x * second_y
            shape2 = quadratic * dot * first_y * second_y / 2
            shape2 += density * (first_y**2 + second_y**2) / 4
            shape2 *= 2 * pair
            vertices.append((
                shape0,
                shape1,
                shape2,
            ))

        def tensor002(
            cyclic,  # triangle leg chosen first in the cyclic permutation
            helicity,  # helicity of the selected shape leg
        ):
            """One shape leg: add the linear response to the cyclic vertex."""
            value = vertices[cyclic][helicity]
            if 0 == helicity:
                value += root_two_thirds * linear * (
                    tree[(cyclic + 1) % 3] + tree[(cyclic + 2) % 3]
                )
            return value

        def tensor022(
            cyclic,  # triangle leg chosen first in the cyclic permutation
            second_helicity,  # helicity of the second shape leg
            third_helicity,  # helicity of the third shape leg
        ):
            """Two shape legs: retain linear and quadratic response terms."""
            second = Decimal(0)
            third = Decimal(0)
            if 0 == second_helicity:
                second = root_two_thirds
            if 0 == third_helicity:
                third = root_two_thirds
            value = second * linear * vertices[cyclic][third_helicity]
            value += second * third * linear**2 * tree[(cyclic + 1) % 3]
            value += third * linear * vertices[
                (cyclic + 2) % 3
            ][second_helicity]
            return value

        def tensor222(
            cyclic,  # triangle leg chosen first in the cyclic permutation
            first_helicity,  # helicity of the first shape leg
            second_helicity,  # helicity of the second shape leg
            third_helicity,  # helicity of the third shape leg
        ):
            """Three shape legs: sum the three cyclic vertex placements."""
            factors = []
            for helicity in (
                first_helicity,
                second_helicity,
                third_helicity,
            ):
                if 0 == helicity:
                    factors.append(root_two_thirds)
                else:
                    factors.append(Decimal(0))
            value = factors[0] * factors[1] * vertices[cyclic][third_helicity]
            value += factors[1] * factors[2] * vertices[
                (cyclic + 1) % 3
            ][first_helicity]
            value += factors[2] * factors[0] * vertices[
                (cyclic + 2) % 3
            ][second_helicity]
            return linear**2 * value

        # The 19 outputs are ordered: 0-2 one shape, E part (ddE), one
        # slot per cyclic vertex; 3-5 two shapes, EE (dEE); 6 EEE;
        # 7-9 one shape, B part (ddB); 10-15 the EB and BE orderings
        # of the two-shape terms; 16-18 the EEB placements of the
        # three-shape term. Each tuple maps the cyclic vertex (0, 1, 2)
        # to its output slot; the permutations differ because the
        # output convention fixes which leg carries each shape.
        result = [Decimal(0)] * 19
        single_e = (
            0,
            2,
            1,
        )
        double_e = (
            3,
            5,
            4,
        )
        single_b = (
            7,
            9,
            8,
        )
        mixed_eb = (
            10,
            14,
            12,
        )
        mixed_be = (
            11,
            15,
            13,
        )
        double_e_b = (
            16,
            18,
            17,
        )
        for cyclic in range(3):
            result[single_e[cyclic]] = (
                root_three_halves * tensor002(cyclic, 0) - tensor002(cyclic, 2)
            ) / 2
            result[double_e[cyclic]] = root_three_halves * (
                root_three_halves * tensor022(
                    cyclic,
                    0,
                    0,
                )
                - tensor022(
                    cyclic,
                    0,
                    2,
                )
                - tensor022(
                    cyclic,
                    2,
                    0,
                )
            ) / 4
            result[single_b[cyclic]] = -tensor002(cyclic, 1)
            result[mixed_eb[cyclic]] = -(Decimal(3) / 8).sqrt()
            result[mixed_eb[cyclic]] *= tensor022(
                cyclic,
                0,
                1,
            )
            result[mixed_be[cyclic]] = -(Decimal(3) / 8).sqrt()
            result[mixed_be[cyclic]] *= tensor022(
                cyclic,
                1,
                0,
            )
            result[double_e_b[cyclic]] = -Decimal(3)
            result[double_e_b[cyclic]] *= tensor222(
                cyclic,
                0,
                0,
                1,
            ) / 8
        # EEE contains each placement of helicity two exactly once.
        result[6] = Decimal(3) * (
            root_three_halves * tensor222(
                0,
                0,
                0,
                0,
            )
            - tensor222(
                0,
                0,
                0,
                2,
            )
            - tensor222(
                0,
                2,
                0,
                0,
            )
            - tensor222(
                0,
                0,
                2,
                0,
            )
        ) / 16
        if remove_alignment:
            total_tree = sum(tree)
            for index in range(3):
                result[index] -= alignment * total_tree
                result[index + 3] -= alignment**2 * total_tree
            result[6] -= alignment**3 * total_tree
        return np.asarray(result, dtype=np.float64)


@pytest.fixture(scope="module")
def squeezed_model(compiled):
    """Use the same smooth physical tables as the source comparison."""
    return reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())


def squeezed_triangles():
    """Include unequal long sides, cyclic label orders and common scales."""
    triangles = []
    for ratio in (
        1.0e-5,
        1.0e-9,
        1.0e-12,
    ):
        for opening in (
            0.0,
            0.25,
            0.875,
        ):
            base = np.asarray([
                ratio,
                1.0,
                1.0 + opening * ratio,
            ])
            for cyclic in range(3):
                for scale in (
                    1.0 / 32.0,
                    1.0,
                    16.0,
                ):
                    triangles.append(np.roll(base, shift=cyclic) * scale)
    return np.asarray(triangles, dtype=np.float64)


def test_squeezed_tree_against_decimal(squeezed_model):
    """Cancel cyclic terms in high precision after reading the same powers."""
    sides = squeezed_triangles()
    redshifts = np.zeros(shape=sides.shape[0], dtype=np.float64)
    powers = squeezed_model.power(
        k=sides.reshape(-1).copy(),
        z=np.zeros(shape=sides.size, dtype=np.float64),
        mode=0,
    ).reshape(sides.shape)
    expected = []
    with localcontext() as context:
        context.prec = 80
        for triangle, power in zip(sides, powers):
            (
                _,
                _,
                _,
                terms,
            ) = decimal_triangle(sides=triangle, power=power)
            expected.append(float(sum(terms)))
    actual = squeezed_model.matter(
        sides=sides,
        redshifts=redshifts,
        component=1,
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=3.0e-13,
        atol=0.0,
    )


def test_squeezed_bihalofit_effective_power_sum(squeezed_model):
    """Use source fitted powers with high-precision kernels and cyclic sum.

    The 2e-4 tolerance is the same independently established allowance for
    the source's nonlinear-radius root, used in the ordinary matter test.
    It is not widened for the squeezed geometry. The saved ordinary source
    output also confirms that these cases reach its cancellation error.
    """
    reference_file = Path(__file__).with_name(
        "reference_squeezed_bihalofit.json"
    )
    record = json.loads(reference_file.read_text())
    sides = np.asarray(record["sides"], dtype=np.float64)
    redshift = np.asarray(record["redshifts"], dtype=np.float64)
    expected = np.asarray(record["high_precision_bh3"], dtype=np.float64)
    ordinary = np.asarray(record["ordinary_source_bh3"], dtype=np.float64)
    assert 0.1 < np.max(np.abs(ordinary / expected - 1.0))
    theory = reference_bihalofit(inputs=u.physical_inputs())
    actual = theory.evaluate(
        k1=sides[:, 0],
        k2=sides[:, 1],
        k3=sides[:, 2],
        z=redshift,
        component=3,
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=2.0e-4,
        atol=0.0,
    )


@pytest.mark.parametrize("remove_alignment", [False, True])
def test_squeezed_all_shape_components(
    squeezed_model,  # physical model with inputs for the squeezed-triangle comparison
    remove_alignment,  # whether to subtract the linear-alignment contribution
):
    """Check unit-vector geometry, all E/B outputs and linear subtraction."""
    sides = squeezed_triangles()
    redshifts = np.zeros(shape=sides.shape[0], dtype=np.float64)
    parameters = {
        "c1rho": 0.0134,  # This independent formula uses the upstream convention.
        "a1": 0.8,
        "a2": -1.1,
        "bta": 0.9,
        "ct": 0.25,
        "ct_mode": 1,
        "power_mode": 1,
    }
    powers = squeezed_model.power(
        k=sides.reshape(-1).copy(),
        z=np.zeros(shape=sides.size, dtype=np.float64),
        mode=1,
    ).reshape(sides.shape)
    # C_1 and C_2 at z = 0: c1rho = 0.0134 reproduces fastnc's
    # hard-coded C_1 rho_crit (ia_bispectra.py; the interface default
    # is 0.01389), 0.3 is the toy inputs' Omega_m, and 5 is the TATT
    # C_2 normalization.
    c1 = -parameters["a1"] * 0.0134 * 0.3
    c2 = parameters["a2"] * 5.0 * 0.0134 * 0.3
    expected = []
    for triangle, power in zip(sides, powers):
        expected.append(
            decimal_alignment(
                sides=triangle,
                power=power,
                c1=c1,
                c2=c2,
                ct=parameters["ct"],
                bta=parameters["bta"],
                remove_alignment=remove_alignment,
            ),
        )
    expected = np.asarray(expected, dtype=np.float64)
    actual = squeezed_model.ia(
        sides=sides,
        redshifts=redshifts,
        parameters=parameters,
        remove_alignment=remove_alignment,
    )
    # A zero component can have roundoff from subtracting angular terms.
    # Scale that floor to the reference amplitude of its own triangle;
    # every nonzero resolved component also has a relative error bound.
    scales = np.max(np.abs(expected), axis=1)[:, None]
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(
        actual / scales,
        expected / scales,
        rtol=2.0e-12,
        atol=2.0e-15,
    )


def test_tatt_aperture_is_invariant_when_two_legs_move_with_radii(compiled):
    """Move the first two radii with their bins on a square angular grid."""
    inputs = u.physical_inputs()
    sources = inputs["sources"]
    inputs["sources"] = np.vstack((sources, 0.3 * sources[0] + sources[1]))
    model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    parameters = dict(a1=0.8, a2=-1.3, bta=0.9)
    bins = np.array([0, 1, 2], dtype=np.int32)
    swap = [1, 0, 2]
    filters = np.array([
        [0.003, 0.002, 0.001],
        [0.002, 0.002, 0.002],
    ])

    ell = np.geomspace(20., 3000., 24)
    dln = np.log(ell[1]/ell[0])
    dphi = np.pi/6.
    phi = (np.arange(6) + 0.5) * dphi
    plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=np.array([7, 9, 11, 13], dtype=np.int32),
        lmax=4,
        mmax=4,
        dlnt=dln,
        dphi=dphi,
        npsi=20,
        convention="treecorr",
        ordered_legs=True,
    )
    side = plan.theta * np.exp(0.5*dln)
    weights = [
        compiled.production.aperture_weights(
            d2=side,
            d3=side,
            phi=phi,
            dlnd=dln,
            dphi=dphi,
            filters=np.ascontiguousarray(radii),
        )
        for radii in (filters, filters[:, swap])
    ]
    # Check both the full signal and the nonzero TATT residual alone.
    for component in (0, 2):
        multipoles = [
            model.multipoles(
                ell=ell,
                bins=np.ascontiguousarray(source_bins),
                parameters=parameters,
                lmax=4,
                nmu=12,
                component=component,
            )
            for source_bins in (bins, bins[swap])
        ]
        assert np.any(multipoles[0] != 0.)
        np.testing.assert_allclose(
            multipoles[1],
            multipoles[0].transpose(0, 2, 1),
            rtol=1.0e-12,
            atol=1.0e-30,
        )
        apertures = [
            plan.aperture_from_multipoles(
                b_l=b_l,
                weights_real=wr,
                weights_imag=wi,
            )
            for b_l, (wr, wi) in zip(multipoles, weights)
        ]
        assert np.any(apertures[0] != 0.)
        # A small transform tests leg order, without asserting survey
        # convergence of the finite moment to the full Fourier integral.
        np.testing.assert_allclose(
            apertures[1],
            apertures[0],
            rtol=2.0e-3,
            atol=0.0,
        )
