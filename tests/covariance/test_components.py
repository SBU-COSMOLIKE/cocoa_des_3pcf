"""Check covariance contractions, their component choices and numerical reuse.

The two-point function of filtered Gaussian maps determines their six-field
moment through Wick's theorem: every field is paired with one other field,
giving fifteen products of three pair correlations. This test enumerates
those pairings independently. The connected response calculation has a
different interpretation: positive halo weights form a Gram matrix, which
is positive semidefinite even when individual responses have either sign.
Neither calculation supplies a complete survey covariance by itself.
"""

import numpy as np
import importlib.util
import os
import sys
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


def pairings(labels):
    """Enumerate each perfect matching of distinct field positions once.

    Arguments:
        labels = tuple of an even number of distinct position indices.

    Returns:
        list of pair lists. With six positions the list has fifteen entries.

    Choose the partner of the first remaining position, then pair the
    unchosen positions recursively. Repeated source labels stay distinct
    positions; otherwise their combinatorial factors would be lost.
    """
    if not labels:
        return [[]]
    results = []
    first = labels[0]
    for index in range(1, len(labels)):
        second = labels[index]
        remaining = labels[1:index] + labels[index + 1:]
        for tail in pairings(labels=remaining):
            results.append([(first, second)] + tail)
    return results


def test_filtered_white_noise(compiled):
    """Compare a Hankel integral with its analytic Gaussian-filter result.

    A white spectrum N has no ell dependence. For aperture radii R and S,
    a=(R^2+S^2)/2 and x=r^2/(4a), the filtered correlation is
    N R^2 S^2 exp(-x)(1-2x+x^2/2)/(8 pi a^3). The quadrature integrates
    d ell; the C routine supplies ell/(2 pi) exactly once.
    """
    nodes, weights = np.polynomial.legendre.leggauss(deg=192)
    ell_max = 12000.0  # The smallest filter suppresses the omitted tail.
    ell = np.ascontiguousarray(0.5 * ell_max * (nodes + 1.0))
    ell_weights = np.ascontiguousarray(0.5 * ell_max * weights)
    radii = np.array([
        0.002,
        0.003,
        0.005,
    ])
    separation = np.array([
        0.0,
        0.0007,
        0.002,
        0.004,
        0.008,
    ])
    argument = radii[:, None] * ell[None, :]
    filters = 0.5 * argument**2 * np.exp(-0.5 * argument**2)
    noise = np.eye(3) + 0.2 * np.ones((3, 3))
    power = np.repeat(
        noise[:, :, None],
        ell.size,
        axis=2,
    )
    expected = np.empty((
        3,
        3,
        separation.size,
    ))
    for first in range(3):
        for second in range(3):
            radius_a = radii[first]
            radius_b = radii[second]
            width = (radius_a**2 + radius_b**2) / 2.0
            scaled_separation = separation**2 / (4.0 * width)
            polynomial = 1.0 - 2.0 * scaled_separation
            polynomial += 0.5 * scaled_separation**2
            normalization = noise[first, second] * radius_a**2 * radius_b**2
            normalization /= 8.0 * np.pi * width**3
            expected[first, second] = (
                normalization * np.exp(-scaled_separation) * polynomial
            )

    for adapter in (compiled.production, compiled.notebook):
        actual = adapter.filtered_pair(
            ell=ell,
            ell_weights=ell_weights,
            r=separation,
            filters=filters,
            power=power,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=3.0e-10,
            atol=1.0e-8,
        )


def test_all_wick_pairings(compiled):
    """Check unequal field labels and repeated labels against all matchings."""
    rng = np.random.default_rng(seed=4710)
    basis = rng.normal(size=(5, 5))
    pair_zero = basis @ basis.T
    radial_shape = np.array([
        0.9,
        0.7,
        0.4,
        0.2,
        0.05,
    ])
    pair = pair_zero[:, :, None] * radial_shape[None, None, :]
    radial_weights = np.array([
        0.1,
        0.25,
        0.3,
        0.2,
        0.15,
    ])
    triplets = np.array([
        [
            0,
            1,
            2,
        ],
        [
            1,
            3,
            4,
        ],
        [
            0,
            0,
            0,
        ],
    ], dtype=np.int32)
    matchings = pairings(labels=tuple(range(6)))
    assert 15 == len(matchings)
    expected = np.zeros((3, 3))

    # Positions 0..2 belong to the left aperture, 3..5 to the right.
    # A pair at one centre uses K(0); a pair spanning centres uses K(r).
    for first_row in range(3):
        for second_row in range(3):
            labels = np.concatenate((triplets[first_row], triplets[second_row]))
            for radial in range(5):
                moment = 0.0
                for matching in matchings:
                    product = 1.0
                    for first, second in matching:
                        same_centre = (3 > first) == (3 > second)
                        if same_centre:
                            product *= pair_zero[labels[first], labels[second]]
                        else:
                            product *= pair[labels[first], labels[second], radial]
                    moment += product
                expected[first_row, second_row] += radial_weights[radial] * moment

    for adapter in (compiled.production, compiled.notebook):
        actual = adapter.gaussian_aperture_covariance(
            triplets=triplets,
            pair=pair,
            pair_zero=pair_zero,
            radial_weights=radial_weights,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-13,
            atol=1.0e-12,
        )
        np.testing.assert_array_equal(actual, actual.T)


def test_identical_field_gaussian_moment(compiled):
    """For one field the integrand is 6 K(r)^3 + 9 K(0)^2 K(r)."""
    correlation = np.array([
        0.7,
        0.2,
        -0.1,
        0.05,
        0.01,
    ])
    variance = 1.3
    weights = np.array([
        0.4,
        0.3,
        0.2,
        0.08,
        0.02,
    ])
    expected = np.dot(weights, 6.0 * correlation**3 + 9.0 * variance**2 * correlation)
    actual = compiled.production.gaussian_aperture_covariance(
        triplets=np.array([[
            0,
            0,
            0,
        ]], dtype=np.int32),
        pair=correlation.reshape(
            1,
            1,
            -1,
        ),
        pair_zero=np.array([[variance]]),
        radial_weights=weights,
    )
    np.testing.assert_allclose(
        actual[0, 0],
        expected,
        rtol=2.0e-14,
    )


def test_connected_gram_rank_and_sign(compiled):
    """Check rank two, signed cross entries and nonnegative variances."""
    responses = np.array(
        [
            [
                1.0,
                -2.0,
                0.5,
                1.0,
                -0.7,
            ],
            [
                -1.0,
                2.0,
                -0.5,
                -1.0,
                0.7,
            ],
            [
                0.2,
                0.3,
                -0.7,
                1.1,
                0.4,
            ],
        ],
    )
    weights = np.array([
        0.2,
        0.4,
        0.3,
        0.0,
        0.1,
    ])
    expected = (responses * weights[None, :]) @ responses.T
    for adapter in (compiled.production, compiled.notebook):
        actual = adapter.connected_gram(responses=responses, weights=weights)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-14,
            atol=1.0e-15,
        )
        np.testing.assert_array_equal(actual, actual.T)
        assert 0.0 > actual[0, 1]
        assert 2 == np.linalg.matrix_rank(actual, tol=1.0e-12)
        assert -1.0e-12 <= np.linalg.eigvalsh(actual)[0]


def test_covariance_threads_and_reuse(compiled):
    """Changing workers preserves ordered pair, Wick and response sums."""
    rng = np.random.default_rng(seed=4711)
    responses = rng.normal(size=(7, 13))
    weights = rng.uniform(size=13)
    expected = compiled.production.connected_gram(responses=responses, weights=weights)
    pair_inputs = {
        "ell": np.linspace(
            1.0,
            7.0,
            num=7,
        ),
        "ell_weights": np.ones(7),
        "r": np.linspace(
            0.0,
            0.4,
            num=5,
        ),
        "filters": rng.uniform(size=(3, 7)),
        "power": np.ones((
            3,
            3,
            7,
        )),
    }
    expected_pair = compiled.production.filtered_pair(**pair_inputs)
    gaussian_inputs = {
        "triplets": np.array([[
            0,
            1,
            2,
        ], [
            1,
            1,
            0,
        ]], dtype=np.int32),
        "pair": expected_pair,
        "pair_zero": np.ascontiguousarray(expected_pair[:, :, 0]),
        "radial_weights": np.ones(5) / 5.0,
    }
    expected_gaussian = compiled.production.gaussian_aperture_covariance(
        **gaussian_inputs,
    )
    for nthreads in (
        2,
        3,
        4,
        1,
    ):
        compiled.set_omp_threads(nthreads=nthreads)
        actual = compiled.production.connected_gram(responses=responses, weights=weights)
        np.testing.assert_array_equal(actual, expected)
        compiled.production.connected_gram(
            responses=responses[:3].copy(),
            weights=weights * 2.0,
        )
        restored = compiled.production.connected_gram(
            responses=responses,
            weights=weights,
        )
        np.testing.assert_array_equal(restored, expected)
        actual_pair = compiled.production.filtered_pair(**pair_inputs)
        actual_gaussian = compiled.production.gaussian_aperture_covariance(
            **gaussian_inputs,
        )
        np.testing.assert_array_equal(actual_pair, expected_pair)
        np.testing.assert_array_equal(actual_gaussian, expected_gaussian)


# Check the field choices shared by one-halo P*T covariance terms.
#
# P denotes a two-field correlation, including the supplied shape noise.
# T denotes the connected four-field contribution of one halo. Each pair
# of cubic estimators has nine choices of the two fields assigned to P.
# Repeated choices can share their radial contraction, while the remaining
# source weights and positional sum must retain their original order.
#
# These tests compare public requests with different lists of observables.
# They do not inspect or reproduce the contraction-cache implementation.
# The independent labeled-field P*T integral remains in
# test_physical_covariance.py. All grids here are small fixed rules used
# to test reuse and ownership, not survey accuracy or execution time.

@pytest.fixture(scope="module")
def model(compiled):
    """Construct the two-source physical model used by the state checks."""
    return reference_physics_model(
        factory=compiled.PhysicsModel,
        **u.model_inputs(version="a"),
    )


def mixed_inputs(large_area):
    """Return mixed estimators with repeated and differently ordered fields.

    Arguments:
        large_area = 0 retains the finite circular center window; 1 uses the
                     declared large-area limit for short-mode terms.

    Returns:
        dict = eight estimator rows, six fields and the small fixed grids
            of the covariance state tests. Aperture radii are in radians.

    Rows 1 and 6 are identical. Row 3 exchanges the first two fields of
    row 1. Rows 5 and 7 introduce other complementary radius pairs and a
    repeated field, so one single-field label cannot identify a P*T term.
    """
    inputs = u.base_inputs(size="base")
    xi_theta = inputs["theta"][1].copy()
    xi_weights = inputs["theta_weight"][1].copy()
    xi_edges = inputs["theta_edges"][1].copy()
    inputs["large_area"] = large_area
    inputs["field_source"] = np.asarray([
        0,
        1,
        0,
        1,
        0,
        1,
    ], dtype=np.int32)
    inputs["field_radius"] = np.asarray([
        0.002,
        0.003,
        0.0,
        0.0,
        0.003,
        0.002,
    ])
    # Row kinds: 0 = Map2, 1 = Map3, 2 = xi+, 3 = xi-. Fields 2 and 3
    # (radius zero) are unfiltered shear; the other fields are apertures.
    inputs["row_kind"] = np.asarray([
        2,
        1,
        0,
        1,
        3,
        1,
        1,
        1,
    ], dtype=np.int32)
    inputs["row_fields"] = np.asarray(
        [
            [
                2,
                3,
                0,
            ],  # row 0: xi+ of the shear fields (third entry unused)
            [
                0,
                1,
                4,
            ],  # row 1: Map3 of apertures 0, 1, 4
            [
                0,
                5,
                0,
            ],  # row 2: Map2 of apertures 0 and 5
            [
                1,
                0,
                4,
            ],  # row 3: row 1 with its first two fields exchanged
            [
                3,
                2,
                0,
            ],  # row 4: xi- of the shear fields, exchanged order
            [
                5,
                4,
                1,
            ],  # row 5: Map3 with row 1's radii via other fields
            [
                0,
                1,
                4,
            ],  # row 6: exact copy of row 1
            [
                0,
                0,
                1,
            ],  # row 7: Map3 with aperture 0 repeated
        ],
        dtype=np.int32,
    )
    inputs["theta"] = np.zeros(shape=(8, xi_theta.size))
    inputs["theta_weight"] = np.zeros_like(inputs["theta"])
    inputs["theta_edges"] = np.zeros(shape=(8, 2))
    for row in (0, 4):
        inputs["theta"][row] = xi_theta
        inputs["theta_weight"][row] = xi_weights
        inputs["theta_edges"][row] = xi_edges
    return inputs


def select_rows(
    inputs,  # covariance calculation arguments for the selected survey geometry
    selected,  # indices of the survey rows to retain
):
    """Retain the same fields and quadrature while selecting estimator rows.

    The selected indices increase, so every retained covariance cell keeps
    its left/right estimator order. Reversing that order would permit a
    different rounding sequence in finite-window correlations.
    """
    chosen = np.asarray(selected, dtype=np.intp)
    assert np.all(chosen[1:] > chosen[:-1])
    subset = dict(inputs)
    for key in (
        "row_kind",
        "row_fields",
        "theta",
        "theta_weight",
        "theta_edges",
    ):
        subset[key] = np.ascontiguousarray(inputs[key][chosen])
    return subset


def require_bits(
    actual,  # result produced by the route under test
    expected,  # reference result to compare with the calculated values
):
    """Compare float64 arrays including signed zero, after checking finiteness.

    view(np.uint64) reinterprets the eight bytes of each float64 as an
    unsigned integer without copying, so the equality below means
    bit-for-bit identity. The usual float comparison would not do that:
    == treats -0.0 and 0.0 as equal, and they differ in the sign bit.
    """
    assert np.all(np.isfinite(actual))
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
@pytest.mark.parametrize("large_area", [0, 1])
def test_selected_rows_keep_their_covariance(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    model,  # prepared physical model supplying the requested predictions
    adapter_name,  # name of the production or notebook interface to exercise
    large_area,  # whether to use the large-area covariance expression
):
    """Removing other estimators cannot change the retained physical result.

    The cubic-only, quadratic-only and mixed selections require different
    contraction lists. A quadratic-only request requires no P*T entries.
    Duplicate rows are exact copies; exchanged fields describe the same
    continuous observable but may reorder floating-point additions.
    """
    adapter = getattr(compiled, adapter_name)
    inputs = mixed_inputs(large_area=large_area)
    mean, terms = adapter.physical_covariance(model=model, inputs=inputs)
    selections = (
        [
            1,
            5,
            7,
        ],
        [
            0,
            2,
            4,
        ],
        [
            0,
            1,
            4,
            7,
        ],
    )
    assert 0.0 != terms[2, 1, 1]
    assert terms[2, 5, 5] != terms[2, 1, 1]
    for selected in selections:
        subset = select_rows(inputs=inputs, selected=selected)
        actual_mean, actual_terms = adapter.physical_covariance(
            model=model,
            inputs=subset,
        )
        expected_terms = terms[:, selected, :][:, :, selected]
        require_bits(actual=actual_mean, expected=mean[selected])
        require_bits(actual=actual_terms, expected=expected_terms)

    # Identical row definitions retain the same summation order, including
    # the two copies' mutual covariance. The exchanged-field comparison
    # instead uses the tolerance of the independent labeled-field integral.
    require_bits(actual=mean[[6]], expected=mean[[1]])
    require_bits(actual=terms[:, 6, 6], expected=terms[:, 1, 1])
    require_bits(actual=terms[:, 1, 6], expected=terms[:, 1, 1])
    np.testing.assert_allclose(
        mean[3],
        mean[1],
        rtol=3.0e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        terms[2, 3, 3],
        terms[2, 1, 1],
        rtol=3.0e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
@pytest.mark.parametrize("large_area", [0, 1])
def test_contractions_keep_bits_across_worker_counts(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    model,  # prepared physical model supplying the requested predictions
    adapter_name,  # name of the production or notebook interface to exercise
    large_area,  # whether to use the large-area covariance expression
):
    """One, two and four workers must preserve every fixed quadrature sum."""
    adapter = getattr(compiled, adapter_name)
    inputs = mixed_inputs(large_area=large_area)
    compiled.set_omp_threads(nthreads=1)
    expected = adapter.physical_covariance(model=model, inputs=inputs)
    try:
        for workers in (
            2,
            4,
            1,
        ):
            compiled.set_omp_threads(nthreads=workers)
            actual = adapter.physical_covariance(model=model, inputs=inputs)
            for value, reference in zip(actual, expected):
                require_bits(actual=value, expected=reference)
    finally:
        compiled.set_omp_threads(nthreads=1)
