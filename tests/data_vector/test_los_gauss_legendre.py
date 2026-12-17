"""Check the Gauss-Legendre rule of the Map3 line-of-sight integral.

The projected bispectrum behind Map3 is one integral along the line of
sight (LOS) over the comoving distance chi,

    b(ell1, ell2, ell3) = int dchi W1 W2 W3 / chi^4 B(ell/chi; z),

from los_zmin to zmax, the last redshift of the background tables. W_i
is the radial kernel of leg i and B the matter bispectrum. The model
evaluates the integral as the Limber integrals of CosmoLike do
(cosmo2D.c): with a fixed Gauss-Legendre rule of order nlos in the
scale factor a = 1/(1 + z). A node with scale factor a and weight w_a
carries the redshift z = 1/a - 1 and the distance weight

    dchi = w_a |dchi/da| = w_a / (a^2 dz/dchi(z)),

because dz/da = -1/a^2. The model's radial() returns these nodes in
increasing z, with their distances chi and weights dchi.

The checks:

  1. the nodes and weights equal an independent NumPy construction of
     the same rule (numpy.polynomial.legendre.leggauss), for an even
     and an odd order;
  2. the weights integrate int dchi exactly, and every polynomial in a
     up to degree 2 nlos - 1;
  3. accuracy_los_count resolves the order as ceil(count * factor),
     with factor = accuracy_boost * integration_accuracy_boost *
     chi_boost, and refuses invalid counts and boosts;
  4. the projected bispectrum of an analytic kernel converges with the
     order much faster than a trapezoid rule on uniform redshift nodes;
  5. the model refuses los_zmin outside (0, zmax) and an order below
     two. These refusals end the process (log_fatal, then exit(1)), so
     each one runs in a child process: the parent re-runs this file
     with --case <name>.

Every background is linear, chi = 3000 z in Mpc/h, with a Jacobian
dz/dchi linear in z. The model's natural cubic splines reproduce a
linear function exactly, so every comparison is limited by rounding.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/data_vector/test_los_gauss_legendre.py
"""

import argparse
import importlib.util
import os
from pathlib import Path
import re
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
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


# Slope of the linear toy distance chi = DISTANCE_SCALE z, in Mpc/h: the
# Hubble distance c/H0 rounded to 3000.
DISTANCE_SCALE = 3000.0

# Lower end of the line of sight. It is a node of the 0.05 spacing of the
# background redshift grid of u.supplied_inputs (41 nodes on [0, 2]), so
# the lensing-kernel grid of check 4 falls on source nodes.
LOS_ZMIN = 0.2

# H0/c in h/Mpc, with c = 299792.458 km/s and H0 = 100 h km/s/Mpc: the
# unit of the lensing prefactor (3/2) Omega_m (H0/c)^2.
HUBBLE_OVER_C = 100.0 / 299792.458


def linear_background_inputs(
    order,  # Gauss-Legendre order nlos of the line of sight
    jacobian_slope=0.0,  # s in dz/dchi = (1 + s z)/DISTANCE_SCALE
):
    """Return supplied-bispectrum model inputs with chi = 3000 z.

    The background tables come from u.supplied_inputs (z on [0, 2], two
    source bins); this function replaces the distance and its Jacobian
    and sets the line of sight.

    Arguments:
      order          = Gauss-Legendre order nlos of the line of sight.
      jacobian_slope = s in dz/dchi = (1 + s z)/3000. Zero gives the
                       Jacobian of the linear distance. A nonzero s keeps
                       dz/dchi linear in z, so its spline stays exact, but
                       lets it vary: each node must then read dz/dchi at
                       its own redshift. The node weights never read chi,
                       so check 1 does not need a consistent pair.

    Returns:
      a dictionary of PhysicsModelWithBispectrum arguments, without the
      bispectrum table.
    """
    inputs = u.supplied_inputs()
    redshift = inputs["z"]
    inputs["chi"] = DISTANCE_SCALE * redshift
    inputs["dz_dchi"] = (1.0 + jacobian_slope * redshift) / DISTANCE_SCALE
    inputs["los_zmin"] = LOS_ZMIN
    inputs["nlos"] = order
    inputs["source_readers"] = False
    return inputs


def build_model(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    inputs,  # model arguments from linear_background_inputs
):
    """Build the production model with a constant bispectrum B = 7 (Mpc/h)^6.

    Arguments:
      compiled = imported DES 3PCF extension exposing the native
                 calculations.
      inputs   = model arguments from linear_background_inputs.

    Returns:
      the immutable production model.
    """
    return reference_physics_model(
        factory=compiled.production.PhysicsModelWithBispectrum,
        **inputs,
        baseline=u.baseline_input(varying=False),
    )


def numpy_rule(
    order,  # number of Gauss-Legendre nodes
    zmin,  # lower redshift end of the line of sight
    zmax,  # upper redshift end of the line of sight
):
    """Map the NumPy Gauss-Legendre rule from [-1, 1] to the scale factor.

    The rule on [-1, 1] has nodes x and weights w. On [a_min, a_max] the
    nodes are a = middle + half x and the weights half w, with
    middle = (a_max + a_min)/2 and half = (a_max - a_min)/2.

    Arguments:
      order      = number of Gauss-Legendre nodes.
      zmin, zmax = redshift range of the line of sight; a_max = 1/(1 + zmin)
                   and a_min = 1/(1 + zmax).

    Returns:
      (z, a, weight_a), three arrays [order] ordered by increasing z.
    """
    (
        nodes,
        weights,
    ) = np.polynomial.legendre.leggauss(order)
    a_min = 1.0 / (1.0 + zmax)
    a_max = 1.0 / (1.0 + zmin)
    middle = 0.5 * (a_max + a_min)
    half = 0.5 * (a_max - a_min)
    scale_factor = middle + half * nodes
    weight_a = half * weights
    redshift = 1.0 / scale_factor - 1.0
    # Increasing a is decreasing z; argsort puts z in increasing order.
    order_by_z = np.argsort(redshift)
    return (
        redshift[order_by_z],
        scale_factor[order_by_z],
        weight_a[order_by_z],
    )


@pytest.mark.parametrize("order", [16, 17])
def test_nodes_and_weights_follow_gauss_legendre_in_a(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    order,  # Gauss-Legendre order; GSL unpacks even and odd orders apart
):
    """The model's LOS nodes and weights equal an independent NumPy rule.

    GSL stores half of a symmetric rule and unpacks even and odd orders
    in separate branches, so both parities are checked. The Jacobian
    dz/dchi = (1 + 0.4 z)/3000 varies with z, so a weight that read the
    Jacobian at another node's redshift would fail.

    Arguments:
      compiled = imported DES 3PCF extension exposing the native
                 calculations.
      order    = Gauss-Legendre order; GSL unpacks even and odd orders
                 apart.
    """
    jacobian_slope = 0.4
    inputs = linear_background_inputs(
        order=order,
        jacobian_slope=jacobian_slope,
    )
    model = build_model(
        compiled=compiled,
        inputs=inputs,
    )
    radial = model.radial()
    (
        redshift,
        scale_factor,
        weight_a,
    ) = numpy_rule(
        order=order,
        zmin=LOS_ZMIN,
        zmax=inputs["z"][-1],
    )
    jacobian = (1.0 + jacobian_slope * redshift) / DISTANCE_SCALE
    assert order == radial["z"].size
    assert np.all(0.0 < np.diff(radial["z"])), radial["z"]
    np.testing.assert_allclose(
        actual=radial["z"],
        desired=redshift,
        rtol=1.0e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        actual=radial["chi"],
        desired=DISTANCE_SCALE * redshift,
        rtol=1.0e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        actual=radial["dchi"],
        desired=weight_a / (scale_factor**2 * jacobian),
        rtol=1.0e-12,
        atol=0.0,
    )


def test_weights_integrate_distance_and_polynomials_in_a(compiled):
    """The weights integrate dchi and polynomials in a of degree < 2 nlos.

    With chi = 3000 z, sum(dchi) must equal chi(zmax) - chi(los_zmin).
    A polynomial in a enters as the chi integrand f = a^(k + 2)/3000:
    then f dchi = f |dchi/da| da = a^k da, so the sum over the nodes of
    f dchi must equal (a_max^(k+1) - a_min^(k+1))/(k + 1) for every
    degree k up to 2 nlos - 1, the exactness range of Gauss-Legendre. A
    trapezoid rule in chi integrates only straight lines in chi exactly
    and fails this check from k = 0 on.
    """
    order = 17
    inputs = linear_background_inputs(order=order)
    model = build_model(
        compiled=compiled,
        inputs=inputs,
    )
    radial = model.radial()
    zmax = inputs["z"][-1]
    np.testing.assert_allclose(
        actual=np.sum(radial["dchi"]),
        desired=DISTANCE_SCALE * (zmax - LOS_ZMIN),
        rtol=1.0e-13,
        atol=0.0,
    )
    scale_factor = 1.0 / (1.0 + radial["z"])
    a_min = 1.0 / (1.0 + zmax)
    a_max = 1.0 / (1.0 + LOS_ZMIN)
    for degree in range(2 * order):
        integrand = scale_factor**(degree + 2) / DISTANCE_SCALE
        integral = np.sum(radial["dchi"] * integrand)
        exact = (a_max**(degree + 1) - a_min**(degree + 1)) / (degree + 1)
        np.testing.assert_allclose(
            actual=integral,
            desired=exact,
            rtol=1.0e-12,
            atol=0.0,
            err_msg=f"polynomial a^{degree}",
        )


def test_los_order_is_ceil_of_count_times_boosts(compiled):
    """accuracy_los_count returns ceil(count * factor) as a C int.

    factor = accuracy_boost * integration_accuracy_boost * chi_boost;
    the other stage boosts never change the line of sight. Each case
    lists the controls, the baseline count and the expected order:

      - no boost keeps 129;
      - chi_boost = 1.5 gives ceil(193.5) = 194;
      - 1.1 * 1.3 * 1.7 = 2.431 gives ceil(313.599) = 314;
      - kernel and triangle boosts leave 129;
      - chi_boost = 2 doubles the smallest order 2 to 4.
    """
    cases = (
        (
            {},
            129,
            129,
        ),
        (
            {"chi_boost": 1.5},
            129,
            194,
        ),
        (
            {
                "accuracy_boost": 1.1,
                "integration_accuracy_boost": 1.3,
                "chi_boost": 1.7,
            },
            129,
            314,
        ),
        (
            {
                "kernel_boost": 3.0,
                "triangle_boost": 2.0,
            },
            129,
            129,
        ),
        (
            {"chi_boost": 2.0},
            2,
            4,
        ),
    )
    for (
        controls,
        count,
        expected,
    ) in cases:
        order = compiled.accuracy_los_count(
            accuracy=controls,
            count=count,
        )
        assert isinstance(order, int), type(order)
        assert expected == order, (controls, count, order)


@pytest.mark.parametrize(
    "controls, count, message",
    [
        ({}, 1, "LOS order must be an integer of at least two"),
        ({}, 2.5, "LOS order must be an integer of at least two"),
        ({}, float("nan"), "LOS order must be an integer of at least two"),
        ({}, float("inf"), "LOS order must be an integer of at least two"),
        ({"chi_boost": 0.5}, 129, "chi_boost must be finite and >=1"),
        ({"chi_boost": float("inf")}, 129, "chi_boost must be finite and >=1"),
        ({"chi_boost": 1.0e8}, 129, "LOS order exceeds the C int range"),
        ({"los_boost": 2.0}, 129, "Unknown accuracy control: los_boost"),
    ],
)
def test_los_order_refusals(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    controls,  # accuracy dictionary handed to the resolver
    count,  # baseline order handed to the resolver
    message,  # beginning of the required ValueError text
):
    """Invalid counts, invalid boosts and an overflowing order are refused.

    129 * 1e8 = 1.29e10 exceeds the C int range (INT_MAX = 2147483647).

    Arguments:
      compiled = imported DES 3PCF extension exposing the native
                 calculations.
      controls = accuracy dictionary handed to the resolver.
      count    = baseline order handed to the resolver.
      message  = beginning of the required ValueError text.
    """
    with pytest.raises(ValueError, match=re.escape(message)):
        compiled.accuracy_los_count(
            accuracy=controls,
            count=count,
        )


def test_projected_bispectrum_converges_spectrally_with_order(compiled):
    """An analytic Map3 radial projection converges fast with the order.

    Inputs: chi = 3000 z, one source bin with n(z) = 2 z/zmax^2 on
    [0, zmax], a constant bispectrum B0 = 7 (Mpc/h)^6 and no intrinsic
    alignment (a1 = 0, NLA baseline component). The lensing efficiency
    is then g(z) = P (1 - z/zmax)^2, with P = (3/2) Omega_m (H0/c)^2,
    and the kernel of each leg is W = chi (1 + z) g. With dchi = 3000 dz
    the projected bispectrum is

      b = B0 P^3 int_{los_zmin}^{zmax} dz p(z)/z,
      p(z) = (1 + z)^3 (1 - z/zmax)^6,

    for every triangle. Since p(0) = 1, the integral is
    ln(zmax/los_zmin) + int (p(z) - 1)/z dz, where (p - 1)/z is a
    polynomial, so the answer is exact.

    The model reproduces this integrand exactly at its nodes: the
    kernel grid (37 nodes on [0.2, 2], spacing 0.05) falls on source
    nodes, where the trapezoid of the linear source integrand is exact,
    and the source-reader mode reads g at the LOS nodes with a
    not-a-knot cubic spline, exact for a quadratic. Only the LOS rule
    remains. Its integrand is smooth on [los_zmin, zmax], so the
    Gauss-Legendre error falls geometrically with the order (measured:
    3.2e-7 at order 8, 3.4e-13 at 16), while the trapezoid rule on
    uniform z nodes, computed here with NumPy, falls as 1/order^2
    (0.13 and 0.031).
    """
    zmax = 2.0
    sides = np.asarray([[
        120.0,
        180.0,
        250.0,
    ]])
    bins = np.asarray([
        0,
        0,
        0,
    ], dtype=np.int32)
    amplitude = 7.0
    prefactor = 1.5 * 0.3 * HUBBLE_OVER_C**2
    one_plus_z = np.polynomial.Polynomial([1.0, 1.0])
    efficiency = np.polynomial.Polynomial([1.0, -1.0 / zmax])
    shape = one_plus_z**3 * efficiency**6
    # (p(z) - p(0))/z: floor division by the monomial z, exact because the
    # numerator vanishes at z = 0.
    remainder = (shape - shape(0.0)) // np.polynomial.Polynomial([0.0, 1.0])
    primitive = remainder.integ()
    integral = (
        shape(0.0) * np.log(zmax / LOS_ZMIN)
        + primitive(zmax)
        - primitive(LOS_ZMIN)
    )
    exact = amplitude * prefactor**3 * integral

    gauss_errors = []
    trapezoid_errors = []
    for order in (
        8,
        16,
    ):
        inputs = linear_background_inputs(order=order)
        assert zmax == inputs["z"][-1]
        assert 0.3 == inputs["omega_m"]
        inputs["sources"] = np.asarray([2.0 * inputs["z"] / zmax**2])
        inputs["source_readers"] = True
        inputs["kernel_nz"] = 37
        model = build_model(
            compiled=compiled,
            inputs=inputs,
        )
        projected = model.projected(
            sides=sides,
            bins=bins,
            parameters={"a1": 0.0},
            component=1,
        )
        gauss_errors.append(abs(projected[0] / exact - 1.0))
        # The trapezoid rule on order uniform z nodes, the reference
        # this test contrasts with: each interval contributes its width
        # times the mean of its two endpoint values.
        redshift = np.linspace(
            start=LOS_ZMIN,
            stop=zmax,
            num=order,
        )
        integrand = amplitude * prefactor**3 * shape(redshift) / redshift
        trapezoid = 0.5 * np.sum(np.diff(redshift) * (integrand[1:] + integrand[:-1]))
        trapezoid_errors.append(abs(trapezoid / exact - 1.0))
    assert 1.0e-11 > gauss_errors[1], gauss_errors
    assert gauss_errors[1] < 1.0e-3 * gauss_errors[0], gauss_errors
    assert gauss_errors[1] < 1.0e-6 * trapezoid_errors[1], (
        gauss_errors,
        trapezoid_errors,
    )


def invalid_los_input(case):
    """Build one model with an invalid line of sight, in a child process.

    Arguments:
      case = zmin_zero (los_zmin = 0), zmin_at_zmax (los_zmin = zmax) or
             order_one (nlos = 1).
    """
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "interface"))
    import cosmolike_des_3pcf_interface as compiled

    compiled.set_omp_threads(nthreads=1)
    inputs = linear_background_inputs(order=8)
    if "zmin_zero" == case:
        inputs["los_zmin"] = 0.0
    elif "zmin_at_zmax" == case:
        inputs["los_zmin"] = float(inputs["z"][-1])
    elif "order_one" == case:
        inputs["nlos"] = 1
    else:
        raise ValueError(f"Unknown line-of-sight refusal case: {case}")
    build_model(
        compiled=compiled,
        inputs=inputs,
    )
    print("Invalid line of sight returned")


@pytest.mark.parametrize(
    "case, expected",
    [
        ("zmin_zero", "los_zmin = 0 must lie inside (0, 2)"),
        ("zmin_at_zmax", "los_zmin = 2 must lie inside (0, 2)"),
        ("order_one", "insufficient model grid dimensions"),
    ],
)
def test_invalid_line_of_sight_is_refused(
    case,  # named invalid line of sight, built by invalid_los_input
    expected,  # diagnostic the C model must print before exit(1)
):
    """Require the C model's diagnostic, exit status 1 and no traceback.

    Arguments:
      case     = named invalid line of sight, built by invalid_los_input.
      expected = diagnostic the C model must print before exit(1).
    """
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            str(Path(__file__)),
            "--case",
            case,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    message = result.stdout + result.stderr
    assert 1 == result.returncode, message
    assert expected in message
    assert "Traceback" not in message
    assert "Invalid line of sight returned" not in message


if "__main__" == __name__:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    arguments = parser.parse_args()
    invalid_los_input(case=arguments.case)
