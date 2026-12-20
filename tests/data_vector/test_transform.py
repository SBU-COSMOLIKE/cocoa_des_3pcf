"""Check angular transforms against independent numerical and analytic references.

The small grids here exercise finite numerical operators. The two-Bessel
reference uses NumPy FFTs and SciPy complex gamma functions, whereas C uses
FFTW and GSL. Angular coupling is also checked against direct integration
of its defining trigonometric integral. Agreement does not establish DES
grid convergence or a particular matter/IA bispectrum model.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_transform.py
"""

import importlib.util
import os
import sys
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre, loggamma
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
from scipy.special import eval_legendre


def numpy_two_bessel(
    ell,  # positive logarithmic Fourier grid, [n]
    integrand,  # real dln(ell1)dln(ell2) integrand, [n,n]
    order1,  # cylindrical Bessel order along the first Fourier axis
    order2,  # cylindrical Bessel order along the second Fourier axis
    nu1=1.01,  # FFTLog power-law bias on the first Fourier axis
    nu2=1.01,  # FFTLog power-law bias on the second Fourier axis
    xy=1.0,  # theta*reversed(ell), fixing the output-grid phase
    dlnt=0.0,  # radial-bin logarithmic width; zero means point values
    padding=0,  # zero cells added at each Fourier endpoint
    window=False,  # enable the corrected Fourier coefficient taper
    window_width=0.25,  # fraction of positive frequencies tapered
):
    """Evaluate the documented finite FFTLog operator with NumPy/SciPy.

    Arguments:
        ell            = positive logarithmic Fourier grid, [n].
        integrand      = real dln(ell1)dln(ell2) integrand, [n,n].

        order1, order2 = nonnegative cylindrical Bessel orders.
        nu1, nu2       = real Mellin biases.
        xy             = theta*reversed(ell), fixing the output-grid phase.
        dlnt           = radial-bin logarithmic width; zero means point values.
        padding        = zero cells added at each Fourier endpoint.
        window         = enable the corrected Fourier coefficient taper.
        window_width   = fraction of positive frequencies tapered.

    Returns:
        values = real transform [n,n] at theta=xy/ell[::-1].

    The historical fastnc branch constructs a taper and does not apply it.
    window=False deliberately retains that reference discretization.
    """
    size = ell.size + 2 * padding
    log_step = np.log(ell[1] / ell[0])
    extended_ell = ell[0] * np.exp(
        (np.arange(size) - padding) * log_step
    )
    extended = np.zeros((size, size))
    extended[padding:padding + ell.size, padding:padding + ell.size] = (
        integrand
    )
    biased = extended * extended_ell[:, None] ** (0.5 - nu1)
    biased = biased * extended_ell[None, :] ** (0.5 - nu2)
    coefficients = np.fft.rfft2(biased)
    row_modes = np.arange(size)
    row_modes[row_modes > size // 2] -= size
    column_modes = np.arange(size // 2 + 1)
    phase_origin = np.log(xy) - (size - 1) * log_step
    kernels = []
    for (
        order,
        bias,
        modes,
    ) in (
        (
            order1,
            nu1,
            row_modes,
        ),
        (
            order2,
            nu2,
            column_modes,
        ),
    ):
        frequency = 2 * np.pi * modes / (size * log_step)
        exponent = bias + 1j * frequency
        kernel = np.exp(
            exponent * np.log(2)
            + loggamma((order - 0.5 + exponent) / 2)
            - loggamma((order + 2.5 - exponent) / 2)
            - 1j * frequency * phase_origin,
        )
        if 0 < dlnt:
            slope = 2.5 - exponent
            kernel *= np.expm1(slope * dlnt) / slope
            kernel /= np.expm1(2 * dlnt) / 2
        if window:
            cutoff = int(window_width * size / 2)
            taper = np.ones(modes.size)
            if 0 < cutoff:
                selected = np.abs(modes) > size // 2 - cutoff
                if 1 == cutoff:
                    taper[selected] = 0
                else:
                    position = (size // 2 - np.abs(modes[selected]))
                    position = position / (cutoff - 1)
                    taper[selected] = position - np.sin(
                        2 * np.pi * position
                    ) / (2 * np.pi)
            kernel *= taper
        kernels.append(kernel)
    inverse = np.fft.irfft2(
        np.conj(coefficients * kernels[0][:, None] * kernels[1][None, :]),
        s=(size, size),
    )
    theta = xy / extended_ell[::-1]
    inverse *= theta[:, None] ** (0.5 - nu1)
    inverse *= theta[None, :] ** (0.5 - nu2)
    selected = slice(padding, padding + ell.size)
    return inverse[selected, selected] / 8


def angular_integrand(
    delta,  # opening angle in the coupling integral, in radians
    psi,  # angle fixing the ratio of the two Fourier sides
    degree,  # index of the Legendre polynomial in the integrand
    mode,  # azimuthal Fourier mode of the coupling
):
    """Return 4 pi P_L(cos delta) cos(2 beta + M delta)."""
    cosine = np.cos(delta) + np.sin(2 * psi)
    sine = np.cos(2 * psi) * np.sin(delta)
    norm = np.hypot(cosine, sine)
    phase = (cosine * np.cos(mode * delta)
             - sine * np.sin(mode * delta)) / norm
    return 4 * np.pi * eval_legendre(degree, np.cos(delta)) * phase


def test_coupling_defining_integral(compiled):
    """Test both angular branches and the exact equal-leg limit."""
    psi = np.array([
        0.0,
        0.21,
        np.pi / 4,
        1.2,
        np.pi / 2,
    ])
    actual = compiled.production.legendre_coupling(
        psi=psi,
        lmax=5,
        mmax=6,
        npsi=0,
    )
    reference = np.zeros_like(actual)
    for mode in range(7):
        for degree in range(6):
            for query, angle in enumerate(psi):
                reference[mode, degree, query] = quad(
                    func=angular_integrand,
                    a=0,
                    b=np.pi,
                    args=(
                        angle,
                        degree,
                        mode,
                    ),
                    epsabs=2.0e-11,
                    epsrel=2.0e-11,
                )[0]
    np.testing.assert_allclose(
        actual,
        reference,
        rtol=1.0e-11,
        atol=2.0e-11,
    )
    copied = compiled.notebook.legendre_coupling(
        psi=psi[::-1],
        lmax=5,
        mmax=6,
        npsi=0,
    )
    np.testing.assert_array_equal(copied, actual[:, :, ::-1])


@pytest.mark.parametrize("orders", [
    (0, 0),
    (1, 3),
    (5, 2),
])
@pytest.mark.parametrize(
    "padding,dlnt,window",
    [
        (
            0,
            0.0,
            False,
        ),
        (
            4,
            0.13,
            False,
        ),
        (
            2,
            0.05,
            True,
        ),
    ],
)
def test_two_bessel_numpy_reference(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    orders,  # pair of Bessel orders used in the transform
    padding,  # number of zero samples appended at each Fourier endpoint
    dlnt,  # logarithmic angular-bin width used for bin averaging
    window,  # whether to taper the Fourier coefficients
):
    """Compare unequal orders/biases, averaging, padding and tapering."""
    ell = np.geomspace(
        start=0.05,
        stop=30.0,
        num=24,
    )
    integrand = np.exp(-0.2 * ell[:, None] - 0.4 * ell[None, :])
    integrand *= ell[:, None] ** 1.2 * ell[None, :] ** 0.8
    arguments = {
        "ell": ell,
        "integrand": integrand,
        "order1": orders[0],
        "order2": orders[1],
        "nu1": 1.13,
        "nu2": 0.89,
        "xy": 1.7,
        "dlnt": dlnt,
        "padding": padding,
        "window": window,
    }
    reference = numpy_two_bessel(**arguments)
    actual = compiled.production.two_bessel(**arguments)
    scale = np.max(np.abs(reference))
    np.testing.assert_allclose(
        actual,
        reference,
        rtol=2.0e-11,
        atol=2.0e-13 * scale,
    )
    arguments["integrand"] = np.asfortranarray(integrand)
    notebook = compiled.notebook.two_bessel(**arguments)
    np.testing.assert_array_equal(actual, notebook)


@pytest.mark.parametrize("orders", [(63, 64), (97, 103)])
@pytest.mark.parametrize("biases", [(1.01, 1.01), (0.81, 1.73)])
def test_high_order_mellin_recurrence(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    orders,  # pair of Bessel orders used in the transform
    biases,  # power-law biases on the two FFTLog axes
):
    """Check repeated Gamma recurrences against direct complex log-Gamma.

    The C preparation advances each parity from orders zero and one. The
    reference evaluates SciPy loggamma at the requested high order, so it
    does not share that recurrence. Unequal axes also exercise the second
    kernel's independent preparation. The signed input excites nonzero
    Fourier frequencies. Compare its full finite transform using one
    absolute scale, avoiding misleading relative errors at output zeros.
    """
    ell = np.geomspace(
        start=0.005,
        stop=500.0,
        num=64,
    )
    logarithm = np.log(ell)
    first = np.exp(-0.3 * (logarithm - 1.0) ** 2)
    second = np.exp(-0.2 * (logarithm + 0.3) ** 2)
    first *= np.cos(3.0 * logarithm)
    second *= np.sin(2.0 * logarithm)
    arguments = {
        "ell": ell,
        "integrand": np.outer(first, second),
        "order1": orders[0],
        "order2": orders[1],
        "nu1": biases[0],
        "nu2": biases[1],
        "xy": 1.4,
        "dlnt": 0.04,
        "padding": 4,
        "window": True,
    }
    reference = numpy_two_bessel(**arguments)
    actual = compiled.production.two_bessel(**arguments)
    scale = np.max(np.abs(reference))
    assert 0 < scale
    assert 2.0e-11 > np.max(np.abs(actual - reference)) / scale


def finite_natural_reference(
    production,  # native production interface supplying the coupling coefficients
    ell,  # angular multipole values used by the calculation
    phi,  # configuration-space angles at which to recover the natural components
    indices,  # radial sample indices retained on both axes of the transformed arrays
    multipoles,  # ordered Fourier bispectrum multipoles being transformed
    mmax,  # largest absolute azimuthal Fourier mode in the signed sum
):
    """Reproduce stored signed-M assembly using independent NumPy FFTs.

    Coupling has its separate defining-integral test above. Here the input
    is deliberately asymmetric between ell1 and ell2, so a wrong transpose
    or component exchange cannot be hidden by equal-leg symmetry.
    """
    lmax = multipoles.shape[0] - 1
    psi = np.arctan2(ell[None, :], ell[:, None])
    coupling = production.legendre_coupling(
        psi=np.ascontiguousarray(psi.ravel()),
        lmax=lmax,
        mmax=mmax,
        npsi=0,
    ).reshape(
        mmax + 1,
        lmax + 1,
        ell.size,
        ell.size,
    )
    modes = np.zeros((
        4,
        indices.size,
        indices.size,
        2 * mmax + 1,
    ))
    for mode in range(mmax + 1):
        legendre_sign = (-1.0) ** np.arange(lmax + 1)
        harmonic = np.sum(
            coupling[mode] * multipoles * legendre_sign[:, None, None],
            axis=0,
        )
        integrand = harmonic * ell[:, None] ** 2 * ell[None, :] ** 2
        # Each natural component pairs one Bessel order per radial leg;
        # a negative order J_{-n} = (-1)^n J_n becomes a sign applied
        # after the transform. Negative M is not transformed again:
        # exchanging ell1 and ell2 transposes the output, and the
        # assignments below record which component receives that
        # transpose. Components 0 and 1 map to themselves under
        # M -> -M; components 2 and 3 exchange.
        orders = (
            (mode - 3, -mode - 3),
            (-mode - 1, mode - 1),
            (mode + 1, -mode - 3),
            (mode - 3, -mode + 1),
        )
        for component, (first_order, second_order) in enumerate(orders):
            values = numpy_two_bessel(
                ell=ell,
                integrand=integrand,
                order1=abs(first_order),
                order2=abs(second_order),
            )
            if 0 > first_order:
                values *= (-1.0) ** first_order
            if 0 > second_order:
                values *= (-1.0) ** second_order
            values = values[np.ix_(indices, indices)] / (2 * np.pi) ** 3
            if 0 == component:
                modes[0, :, :, mode + mmax] = values
                modes[0, :, :, -mode + mmax] = values.T
            elif 1 == component:
                modes[1, :, :, mode + mmax] = values.T
                modes[1, :, :, -mode + mmax] = values
            elif 2 == component:
                modes[2, :, :, mode + mmax] = values
                modes[3, :, :, -mode + mmax] = values.T
            else:
                modes[3, :, :, mode + mmax] = values
                modes[2, :, :, -mode + mmax] = values.T
    phase = np.exp(1j * np.arange(-mmax, mmax + 1)[:, None] * phi)
    return np.einsum(
        "cijm,mf->cijf",
        modes,
        phase,
    ) / (2 * np.pi)


def test_all_natural_components_and_reuse(compiled):
    """Test signs, M=0 overwrites, negative M and unequal-side transposes."""
    (
        ell,
        phi,
        indices,
        multipoles,
    ) = u.small_transform_inputs()
    reference = finite_natural_reference(
        production=compiled.production,
        ell=ell,
        phi=phi,
        indices=indices,
        multipoles=multipoles,
        mmax=5,
    )
    plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=3,
        mmax=5,
        npsi=0,
        projection="X",
        ordered_legs=False,
    )
    real, imag = plan.natural_components(b_l=multipoles)
    scale = np.max(np.abs(reference))
    np.testing.assert_allclose(
        real + 1j * imag,
        reference,
        rtol=3.0e-11,
        atol=3.0e-13 * scale,
    )
    np.testing.assert_array_equal(plan.theta, (1 / ell[::-1])[indices])
    original = real.copy()
    plan.natural_components(b_l=2 * multipoles)
    again = plan.natural_components(b_l=multipoles)
    np.testing.assert_array_equal(again[0], original)
    notebook = compiled.notebook.natural_components(
        plan=plan,
        b_l=np.asfortranarray(multipoles),
    )
    np.testing.assert_array_equal(notebook[0], real)
    np.testing.assert_array_equal(notebook[1], imag)


def test_projection_conversion_and_aperture(compiled):
    """Test both explicit centroid phases and the complete aperture route."""
    (
        ell,
        phi,
        indices,
        multipoles,
    ) = u.small_transform_inputs()
    results = {}
    for projection in (
        "X",
        "centroid_tatt",
        "centroid_main",
    ):
        plan = compiled.production.TransformPlan(
            ell=ell,
            phi=phi,
            indices=indices,
            lmax=3,
            mmax=5,
            npsi=0,
            projection=projection,
        )
        real, imag = plan.natural_components(b_l=multipoles)
        results[projection] = real + 1j * imag
    theta = 1 / ell[::-1][indices]
    first = theta[:, None, None]
    second = theta[None, :, None] * np.exp(-1j * phi)
    directions = [
        first + second,
        -2 * first + second,
        first - 2 * second,
    ]
    (
        phase1,
        phase2,
        phase3,
    ) = directions
    phase1 = phase1 / phase1.conj()
    phase2 = phase2 / phase2.conj()
    phase3 = phase3 / phase3.conj()
    phases = np.array(
        [
            phase1 * phase2 * phase3 * np.exp(3j * phi),
            phase1.conj() * phase2 * phase3 * np.exp(1j * phi),
            phase1 * phase2.conj() * phase3 * np.exp(3j * phi),
            phase1 * phase2 * phase3.conj() * np.exp(-1j * phi),
        ],
    )
    np.testing.assert_allclose(
        results["centroid_tatt"],
        results["X"] * phases,
        rtol=2.0e-12,
    )
    np.testing.assert_allclose(
        results["centroid_main"],
        results["X"] * phases.conj(),
        rtol=2.0e-12,
    )
    weights = compiled.production.aperture_weights(
        d2=theta,
        d3=theta,
        phi=phi,
        dlnd=0.1,
        dphi=0.3,
        filters=np.array([[
            0.6,
            0.7,
            1.1,
        ], [
            0.8,
            0.8,
            0.8,
        ]]),
    )
    # plan retains the last centroid_main geometry from the loop above.
    actual = plan.aperture_from_multipoles(
        b_l=multipoles,
        weights_real=weights[0],
        weights_imag=weights[1],
    )
    converted = -results["centroid_main"][[
        0,
        1,
        3,
        2,
    ]]
    expected = compiled.production.aperture_apply(
        wr=weights[0],
        wi=weights[1],
        gr=np.ascontiguousarray(converted.real.reshape(
            1,
            4,
            -1,
        )),
        gi=np.ascontiguousarray(converted.imag.reshape(
            1,
            4,
            -1,
        )),
    )
    np.testing.assert_array_equal(actual, expected[0])


def test_parallel_plan_matches_serial(compiled):
    """Independent M blocks retain each summation order across workers."""
    (
        ell,
        phi,
        indices,
        multipoles,
    ) = u.small_transform_inputs()
    results = []
    for workers in (1, 2):
        compiled.set_omp_threads(nthreads=workers)
        plan = compiled.production.TransformPlan(
            ell=ell,
            phi=phi,
            indices=indices,
            lmax=3,
            mmax=5,
            npsi=0,
            projection="X",
        )
        results.append(plan.natural_components(b_l=multipoles))
    compiled.set_omp_threads(nthreads=1)
    for part in range(2):
        np.testing.assert_array_equal(results[0][part], results[1][part])


def test_opening_angle_average_is_sinc(compiled):
    """Average the finite X-mode series by independent angular quadrature."""
    (
        ell,
        phi,
        indices,
        multipoles,
    ) = u.small_transform_inputs()
    width = 0.24
    nodes, weights = np.polynomial.legendre.leggauss(deg=16)
    angles = (phi[:, None] + width * nodes[None, :] / 2).ravel()
    point_plan = compiled.production.TransformPlan(
        ell=ell,
        phi=angles,
        indices=indices,
        lmax=3,
        mmax=5,
        npsi=0,
        projection="X",
    )
    point_real, point_imag = point_plan.natural_components(b_l=multipoles)
    samples = (point_real + 1j * point_imag).reshape(
        4,
        3,
        3,
        3,
        16,
    )
    expected = np.sum(samples * weights, axis=-1) / 2
    average_plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=3,
        mmax=5,
        npsi=0,
        projection="X",
        dphi=width,
    )
    real, imag = average_plan.natural_components(b_l=multipoles)
    np.testing.assert_allclose(
        real + 1j * imag,
        expected,
        rtol=3.0e-13,
        atol=1.0e-15,
    )


def test_geometry_is_owned_and_symmetric_shortcut_agrees(compiled):
    """Copies isolate plans; the transpose identity needs symmetric B.

    The corrected taper removes both Nyquist boundaries. An untapered
    real FFT stores those complex boundary coefficients differently on
    its two axes; its finite operator is not exactly transpose invariant.
    Do not mistake that discretization difference for a physics identity.
    """
    (
        ell,
        phi,
        indices,
        multipoles,
    ) = u.small_transform_inputs()
    symmetric = np.ascontiguousarray(
        0.5 * (multipoles + multipoles.transpose(
            0,
            2,
            1,
        ))
    )
    common = {
        "ell": ell,
        "phi": phi,
        "indices": indices,
        "lmax": 3,
        "mmax": 5,
        "npsi": 0,
        "projection": "centroid",
        "window": True,
    }
    general = compiled.production.TransformPlan(**common)
    historical = compiled.production.TransformPlan(
        **common, ordered_legs=False
    )
    expected = historical.natural_components(b_l=symmetric)
    actual = general.natural_components(b_l=symmetric)
    for part in range(2):
        np.testing.assert_allclose(
            actual[part],
            expected[part],
            rtol=1.0e-11,
            atol=1.0e-14,
        )
    # Mutating all caller geometry and returned metadata cannot reach the
    # C-owned tables or the immutable radial-index selection.
    ell *= 1.5
    phi += 0.1
    indices += 1
    returned_theta = general.theta
    returned_theta[:] = -1
    repeated = general.natural_components(b_l=symmetric)
    for part in range(2):
        np.testing.assert_array_equal(actual[part], repeated[part])
    assert np.all(0 < general.theta)


@pytest.mark.parametrize(
    "window,width", [(False, 0.25), (True, 1.e-9), (True, 0.25)]
)
def test_ordered_reflection_matches_independent_signed_modes(compiled, window, width):
    """A symmetric input may use reflection only when the signed FFT agrees."""
    ell, phi, indices, multipoles = u.small_transform_inputs()
    symmetric = np.ascontiguousarray(
        0.5*(multipoles + multipoles.transpose(0, 2, 1))
    )
    common = {
        "ell": ell,
        "phi": phi,
        "indices": indices,
        "lmax": symmetric.shape[0]-1,
        "mmax": 5,
        "npsi": 0,
        "projection": "centroid",
        "ordered_legs": True,
        "window": window,
        "window_width": width,
        "nu1": 1.01,
    }
    reflected = compiled.production.TransformPlan(**common, nu2=1.01)
    # A neighboring, unequal FFTLog bias forces independently computed
    # signed modes while changing the numerical kernel by one ulp only.
    independent = compiled.production.TransformPlan(
        **common, nu2=np.nextafter(1.01, 2.0)
    )
    for actual, expected in zip(
        reflected.natural_components(b_l=symmetric),
        independent.natural_components(b_l=symmetric),
        strict=True,
    ):
        scale = np.max(np.abs(expected))
        np.testing.assert_allclose(actual, expected, rtol=3e-11,
                                   atol=3e-13*scale)


def test_smooth_lengths_and_explicit_coupling_interpolation(compiled):
    """Grid choices are explicit; interpolation uses the requested table."""
    for minimum, expected in (
        (2, 2),
        (7, 8),
        (17, 18),
        (28, 30),
        (101, 108),
        (10201, 10240),
    ):
        assert compiled.production.next_fft_size(minimum=minimum) == expected
    queries = np.array([
        0.013,
        0.62,
        np.pi / 4,
        1.32,
        1.55,
    ])
    knots = np.linspace(
        start=0,
        stop=np.pi / 2,
        num=200,
    )
    exact = compiled.production.legendre_coupling(
        psi=knots,
        lmax=5,
        mmax=7,
        npsi=0,
    )
    actual = compiled.production.legendre_coupling(
        psi=queries,
        lmax=5,
        mmax=7,
        npsi=200,
    )
    expected = np.empty_like(actual)
    for mode in range(8):
        for degree in range(6):
            expected[mode, degree] = np.interp(
                x=queries,
                xp=knots,
                fp=exact[mode, degree],
            )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1.0e-12,
        atol=1.0e-14,
    )


def test_production_rejects_hidden_conversion(compiled):
    """Borrowing inputs must not hide dtype or memory-order copies."""
    (
        ell,
        phi,
        indices,
        multipoles,
    ) = u.small_transform_inputs()
    with pytest.raises(TypeError):
        compiled.production.TransformPlan(
            ell=ell.astype(np.float32),
            phi=phi,
            indices=indices,
            lmax=3,
            mmax=5,
        )
    plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=3,
        mmax=5,
    )
    with pytest.raises(TypeError):
        plan.natural_components(b_l=np.asfortranarray(multipoles))
    # No aperture setup has filled the projection settings yet.
    with pytest.raises(ValueError, match="Aperture rows"):
        plan.aperture_components(model=None, ia={})


# Use an analytic scalar bispectrum to check spin phases and normalization.
#
# Take B=(ell1*ell2*ell3)^2 exp[-a(ell1^2+ell2^2+ell3^2)]. Multiplication
# by the three spin-2 shear phases cancels its three ell^2 denominators.
# The Cartesian three-shear integral is therefore a polynomial Gaussian
# integral. Its exact moments below do not use FFTLog, Legendre coupling or
# the fastnc projection formula. This distinguishes the historical TATT
# (tidal alignment and tidal torquing) centroid phase from the conjugate
# phase introduced on upstream main.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_transform.py

def gaussian_multipoles(
    ell,  # positive Fourier radii, [n]
    lmax,  # highest Legendre degree
    scale,  # a in exp[-a sum(ell_i^2)], positive squared-angle units
    extra_first_leg_power=False,  # multiply B by ell1^2 to break leg symmetry
):
    """Project the analytic B onto the documented minus-cosine Legendre basis.

    Arguments:
        ell   = positive Fourier radii, [n].
        lmax  = highest Legendre degree.
        scale = a in exp[-a sum(ell_i^2)], positive squared-angle units.
        extra_first_leg_power = multiply B by ell1^2 to break leg symmetry.

    Returns:
        multipoles = real b_L[L,ell1,ell2], C contiguous.

    The small reference uses 96-point Gauss-Legendre integration. It has
    no matter power spectrum, growth factor, source bins or fitted model.
    """
    cosine, weights = np.polynomial.legendre.leggauss(deg=96)
    first_squared = ell[:, None, None] ** 2
    second_squared = ell[None, :, None] ** 2
    third_squared = first_squared + second_squared
    third_squared = third_squared - (
        2 * ell[:, None, None] * ell[None, :, None] * cosine
    )
    bispectrum = first_squared * second_squared * third_squared
    bispectrum *= np.exp(
        -scale * (first_squared + second_squared + third_squared)
    )
    if extra_first_leg_power:
        bispectrum *= first_squared
    multipoles = np.empty((
        lmax + 1,
        ell.size,
        ell.size,
    ))
    for degree in range(lmax + 1):
        polynomial = eval_legendre(degree, cosine)
        multipoles[degree] = (2 * degree + 1) / 2 * np.sum(
            bispectrum * weights * polynomial,
            axis=2,
        )
    return multipoles


def gaussian_moment(
    variables,  # vertex indices and spin signs of the Gaussian factors
    means,  # Gaussian means at the triangle vertices
    scale,  # Gaussian width parameter setting the centroid covariance
):
    """Apply Wick's recursion to a polynomial in complex Gaussian variables.

    Each variable is (vertex, spin_sign), with sign +1 for kx+i ky and
    -1 for kx-i ky. Equal signs have zero covariance. Opposite signs
    have covariance 2/(3a) at the same vertex and -1/(3a) otherwise.
    The recursion chooses either a mean or one partner for its first
    variable, then evaluates the smaller remaining polynomial.
    """
    if 0 == len(variables):
        return np.ones_like(means[0])
    vertex, sign = variables[0]
    first_mean = means[vertex]
    if -1 == sign:
        first_mean = -first_mean.conj()
    result = first_mean * gaussian_moment(
        variables=variables[1:],
        means=means,
        scale=scale,
    )
    for partner in range(1, len(variables)):
        other_vertex, other_sign = variables[partner]
        if sign == other_sign:
            continue
        covariance = -1 / (3 * scale)
        if vertex == other_vertex:
            covariance = 2 / (3 * scale)
        remaining = variables[1:partner] + variables[partner + 1:]
        result += covariance * gaussian_moment(
            variables=remaining,
            means=means,
            scale=scale,
        )
    return result


def gaussian_centroid_components(
    theta,  # two side lengths, [n], in a common angular unit
    phi,  # counterclockwise opening angles, [nphi], radians
    scale,  # Gaussian width parameter setting the centroid covariance
    extra_first_leg_power=False,  # apply ell2^2 at physical vertex r2
):
    """Evaluate exact Gaussian moments in the counterclockwise triangle.

    Arguments:
        theta = two side lengths, [n], in a common angular unit.
        phi   = counterclockwise opening angles, [nphi], radians.
        scale = the Gaussian squared-angle scale a.
        extra_first_leg_power = apply ell2^2 at physical vertex r2.

    Returns:
        gamma = complex centroid components [4,n,n,nphi].

    Set vertices r1=0, r2=theta1, r3=theta2 exp(i phi). Integrating over
    ell2 and ell3 leaves a Gaussian with covariance A^-1/2, where
    A=a[[2,1],[1,2]] for each Cartesian direction. The complex means
    below are i A^-1 r/2. Two plus-spin factors have zero covariance;
    a minus-spin and a plus-spin factor at different vertices have
    covariance -1/(3a). Wick's rule gives the six displayed monomials.
    Finally gamma_t=-gamma exp(-2i alpha) rotates each shear toward the
    centroid. Three minus signs account for the overall minus sign.
    """
    vertex2 = theta[:, None, None]
    vertex3 = theta[None, :, None] * np.exp(1j * phi)
    centroid_directions = [
        vertex2 + vertex3,
        -2 * vertex2 + vertex3,
        vertex2 - 2 * vertex3,
    ]
    rotations = []
    for direction in centroid_directions:
        rotations.append(direction / direction.conj())
    means = [
        -1j * (vertex2 + vertex3) / (6 * scale),
        1j * (2 * vertex2 - vertex3) / (6 * scale),
        1j * (-vertex2 + 2 * vertex3) / (6 * scale),
    ]
    quadratic = abs(vertex2) ** 2 + abs(vertex3) ** 2
    quadratic = quadratic - (vertex2 * vertex3.conj()).real
    normalization = np.exp(-quadratic / (6 * scale))
    normalization /= 48 * np.pi ** 2 * scale ** 2
    result = np.empty((
        4,
        theta.size,
        theta.size,
        phi.size,
    ), dtype=complex)
    result[0] = -normalization * means[0] ** 2
    result[0] *= means[1] ** 2 * means[2] ** 2
    result[0] /= rotations[0] * rotations[1] * rotations[2]
    covariance = -1 / (3 * scale)
    for vertex in range(3):
        minus_mean = -means[vertex].conj()
        first_plus = means[(vertex + 1) % 3]
        second_plus = means[(vertex + 2) % 3]
        moment = minus_mean ** 2 * first_plus ** 2 * second_plus ** 2
        moment += 4 * minus_mean * first_plus * second_plus ** 2 * covariance
        moment += 4 * minus_mean * second_plus * first_plus ** 2 * covariance
        moment += 2 * second_plus ** 2 * covariance ** 2
        moment += 8 * first_plus * second_plus * covariance ** 2
        moment += 2 * first_plus ** 2 * covariance ** 2
        result[vertex + 1] = -normalization * moment * rotations[vertex]
        result[vertex + 1] /= (
            rotations[(vertex + 1) % 3] * rotations[(vertex + 2) % 3]
        )
    if extra_first_leg_power:
        # The first radial transform variable is the wave vector attached
        # to r2. Multiplying B by its squared magnitude inserts one plus
        # and one minus complex momentum at vertex index 1. This leaves
        # a valid scalar bispectrum that is not invariant under leg swap.
        for component in range(4):
            variables = []
            phase = np.ones_like(normalization, dtype=complex)
            for vertex in range(3):
                sign = 1
                if component == vertex + 1:
                    sign = -1
                variables.extend([(vertex, sign), (vertex, sign)])
                phase *= rotations[vertex] ** (-sign)
            variables.extend([(1, 1), (1, -1)])
            moment = gaussian_moment(
                variables=variables,
                means=means,
                scale=scale,
            )
            result[component] = -normalization * moment * phase
    return result


def test_analytic_spin_phases_and_domain_refinement(compiled):
    """All four components approach the independent Gaussian calculation.

    FFTLog is periodic in logarithmic coordinates. Increasing only its
    node count does not remove copies from a too-short Fourier interval.
    This check extends that interval; it measures numerical convergence,
    not execution speed. The allowed 0.2% error belongs only to this toy.
    """
    phi = np.array([
        0.6,
        1.2,
        2.2,
    ])
    errors = []
    for lower, upper in ((0.005, 15.0), (0.0001, 50.0)):
        ell = np.geomspace(
            start=lower,
            stop=upper,
            num=192,
        )
        full_theta = 1 / ell[::-1]
        indices = np.array(
            [
                np.argmin(abs(full_theta - 1.0)),
                np.argmin(abs(full_theta - 1.6)),
            ],
            dtype=np.int32,
        )
        multipoles = gaussian_multipoles(
            ell=ell,
            lmax=32,
            scale=0.5,
        )
        plan = compiled.production.TransformPlan(
            ell=ell,
            phi=phi,
            indices=indices,
            lmax=32,
            mmax=32,
            npsi=0,
            projection="centroid_tatt",
        )
        real, imag = plan.natural_components(b_l=multipoles)
        actual = real + 1j * imag
        expected = gaussian_centroid_components(
            theta=plan.theta,
            phi=phi,
            scale=0.5,
        )
        component_errors = []
        for component in range(4):
            error = np.max(abs(actual[component] - expected[component]))
            error /= np.max(abs(expected[component]))
            component_errors.append(error)
        errors.append(np.asarray(component_errors))
    assert 0.002 > np.max(errors[1])
    assert np.all(errors[1] < errors[0] / 5)

    # A conjugate projection does not merely rename components: for this
    # test it introduces a large imaginary part into the real Gamma0.
    # ell, indices and multipoles still hold the refinement loop's last
    # values (the extended Fourier interval), so this check runs on the
    # finer domain.
    main_plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=32,
        mmax=32,
        npsi=0,
        projection="centroid_main",
    )
    main_real, main_imag = main_plan.natural_components(b_l=multipoles)
    main_error = np.max(abs(main_real + 1j * main_imag - expected))
    assert main_error > 0.5 * np.max(abs(expected))


def test_ordered_legs_against_asymmetric_gaussian_moments(compiled):
    """Unequal physical legs require independent positive and negative M.

    Multiplying the scalar toy by one Fourier leg's ell^2 changes the
    physical three-field correlation. Its exact eight-variable Gaussian
    moment supplies a separate check of the general signed-M path. The
    old transpose shortcut must fail here; no source-bin averaging can
    be presumed by the numerical transform.
    """
    ell = np.geomspace(
        start=0.0001,
        stop=50.0,
        num=192,
    )
    full_theta = 1 / ell[::-1]
    indices = np.array(
        [
            np.argmin(abs(full_theta - 1.0)),
            np.argmin(abs(full_theta - 1.6)),
        ],
        dtype=np.int32,
    )
    phi = np.array([
        0.6,
        1.2,
        2.2,
    ])
    multipoles = gaussian_multipoles(
        ell=ell,
        lmax=32,
        scale=0.5,
        extra_first_leg_power=True,
    )
    plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=32,
        mmax=32,
        npsi=0,
        projection="centroid_tatt",
        ordered_legs=True,
    )
    real, imag = plan.natural_components(b_l=multipoles)
    actual = real + 1j * imag
    expected = gaussian_centroid_components(
        theta=plan.theta,
        phi=phi,
        scale=0.5,
        extra_first_leg_power=True,
    )
    for component in range(4):
        scale = np.max(abs(expected[component]))
        np.testing.assert_allclose(
            actual[component],
            expected[component],
            rtol=0,
            atol=0.003 * scale,
        )
    historical_plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=32,
        mmax=32,
        npsi=0,
        projection="centroid_tatt",
        ordered_legs=False,
    )
    old_real, old_imag = historical_plan.natural_components(b_l=multipoles)
    historical_error = np.max(abs(old_real + 1j * old_imag - expected))
    assert historical_error > 0.05 * np.max(abs(expected))
