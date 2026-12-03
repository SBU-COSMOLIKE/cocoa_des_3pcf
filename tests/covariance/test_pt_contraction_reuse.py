"""Check the field choices shared by one-halo P*T covariance terms.

P denotes a two-field correlation, including the supplied shape noise.
T denotes the connected four-field contribution of one halo. Each pair
of cubic estimators has nine choices of the two fields assigned to P.
Repeated choices can share their radial contraction, while the remaining
source weights and positional sum must retain their original order.

These tests compare public requests with different lists of observables.
They do not inspect or reproduce the contraction-cache implementation.
The independent labeled-field P*T integral remains in
test_physical_covariance.py. All grids here are small fixed rules used
to test reuse and ownership, not survey accuracy or execution time.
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
        large_area = 0 retains the finite circular center window; 1 uses
            the declared large-area limit for short-mode terms.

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
    assert terms[2, 1, 1] != 0.0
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
