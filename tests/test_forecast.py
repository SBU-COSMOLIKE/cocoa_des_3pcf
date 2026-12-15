"""Check Fisher derivatives, forecast accuracy and information accounting.

These tests use polynomial means and two-dimensional Gaussian examples,
so their answers are known without running a cosmology. They test the
statistical operations that later consume the physical C predictions.
No speed measurement or survey-size computation is performed.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_forecast.py
"""

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
import shared_test_units.worker_process  # noqa: E402

import numpy as np
import pytest
from scipy.special import roots_genlaguerre, gamma
from cosmolike_notebook_utils.fisher import (
    ExactMeanCache, differentiate, fisher_matrix, parameter_covariance,
    figure_of_merit,
)
from cosmolike_notebook_utils.covariance.precision import (
    precision_expansion, split_precision_expansion,
)
from cobaya.likelihoods.des_3pcf.survey import shifted_sources
from cosmolike_notebook_utils import fisher as shared_fisher
from cosmolike_notebook_utils.fisher import (
    get_fom_noise_weights,
    get_stencil_noise,
    make_offset_predictor,
    predict_fom_noise,
    retained_stencil_noise,
)
from cosmolike_notebook_utils.fisher import ExactMeanCache, differentiate, fisher_matrix
from cosmolike_notebook_utils.fisher import (
    compare_information,
    fisher_matrix,
    hartlap_factor,
    marginalized_errors,
)
from cosmolike_notebook_utils import fisher as cnu
from cosmolike_notebook_utils.caches import cache_record


def test_exact_keys_and_polynomial_derivatives():
    """Resolve a small step and recover the derivative of a cubic exactly.

    A cache based on an approximate comparison would reuse the first
    prediction at the nearby point and incorrectly return zero slope.
    Returns:
      nothing; assertions compare with analytic polynomial derivatives.
    """
    calls = []

    def mean(parameters):
        """Return a cubic/linear pair and record each physical evaluation.

        Arguments:
          parameters = dictionary containing finite x and y.
        Returns:
          two dimensionless polynomial measurements.
        Side effects:
          Appends one parameter copy to calls for the cache check.
        """
        calls.append(dict(parameters))
        x = parameters["x"]
        y = parameters["y"]
        return np.array([x**3 + 2.0 * y, 3.0 * x - y])

    cached = ExactMeanCache(predict=mean)
    point = {"x": 0.7, "y": -0.2}
    cached(point)
    cached(dict(point))
    assert 1 == len(calls)
    cached({"x": 0.7 + 1.0e-9, "y": -0.2})
    assert 2 == len(calls)
    (
        names,
        reference,
        coarse,
        fine,
    ) = differentiate(
        predict=cached,
        parameters=point,
        steps={"x": 0.01, "y": 0.02},
    )
    expected = np.array([[3.0 * 0.7**2, 2.0], [3.0, -1.0]])
    assert names == ["x", "y"]
    np.testing.assert_allclose(
        reference,
        [0.7**3 - 0.4, 2.3],
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        coarse,
        expected,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        fine,
        expected,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


@pytest.mark.parametrize("step_multiple", [1.0, 1.4])
def test_refined_stencil_must_remain_distinct(step_multiple):
    """Reject a rounded fine stencil before evaluating any physical mean.

    At x=1, h=one float spacing has a distinct positive h point but its
    positive h/2 point rounds to x. For h=1.4 spacings the positive h/2
    and h points instead round to the same value. Both defeat a formal
    h-versus-h/2 derivative comparison, despite passing an h-only check.
    """
    calls = []

    def mean(parameters):
        """Record whether invalid geometry reached the model callable."""
        calls.append(dict(parameters))
        return np.array([parameters["x"]])

    step = step_multiple * np.spacing(1.0)
    with pytest.raises(ValueError, match="float resolution"):
        differentiate(
            predict=mean,
            parameters={"x": 1.0},
            steps={"x": step},
        )
    assert calls == []


def test_joint_information_and_marginalized_fom():
    """Retain the covariance cross-block in a known Gaussian problem.

    A model with unit derivatives measures its two parameters directly.
    Its marginalized parameter covariance must equal the data covariance.
    Returns:
      nothing; assertions also compare covariance and precision input paths.
    """
    covariance = np.array([[4.0, 1.0], [1.0, 9.0]])
    jacobian = np.eye(2)
    names = ["w0", "wa"]
    information = fisher_matrix(
        derivatives=jacobian,
        names=names,
        covariance=covariance,
    )
    other = fisher_matrix(
        derivatives=jacobian,
        names=names,
        precision=np.linalg.inv(covariance),
    )
    np.testing.assert_allclose(
        information,
        other,
        rtol=1.0e-14,
    )
    recovered = parameter_covariance(fisher=information, names=names)
    np.testing.assert_allclose(
        recovered,
        covariance,
        rtol=1.0e-14,
    )
    fom = figure_of_merit(
        fisher=information,
        names=names,
        pair=names,
    )
    np.testing.assert_allclose(
        fom,
        1.0 / np.sqrt(35.0),
        rtol=1.0e-14,
    )
    singular = np.ones((2, 2))
    with pytest.raises(ValueError, match="cannot resolve"):
        parameter_covariance(fisher=singular, names=names)


def test_wishart_quadratic_expectation_without_random_sampling():
    """Integrate the exact one-dimensional sample-variance distribution.

    For nu=4, nu*s/C follows chi-squared_4. Generalized Laguerre quadrature
    integrates its gamma density and the quadratic PME polynomial exactly.
    This tests the noise-bias correction against a distributional identity,
    rather than comparing it with a second copy of its implementation.
    Returns:
      nothing; the ensemble expectation matches the deterministic expansion.
    """
    nu = 4  # Five independent Gaussian realizations give four degrees of freedom.
    model = np.array([[2.0]])
    truth = 2.4
    nodes, weights = roots_genlaguerre(n=8, alpha=nu / 2.0 - 1.0)
    average = 0.0
    for node, weight in zip(nodes, weights):
        sample = np.array([[truth * 2.0 * node / nu]])
        estimate, diagnostics = precision_expansion(
            analytic=model,
            sample=sample,
            independent_count=nu + 1,
            order=2,
        )
        average += weight * estimate[0, 0] / gamma(nu / 2.0)
        assert 5 == diagnostics["independent_count"]
    residual = truth / model[0, 0] - 1.0
    expected = (1.0 - residual + residual**2) / model[0, 0]
    np.testing.assert_allclose(
        average,
        expected,
        rtol=2.0e-14,
    )


def test_independent_split_expectation_with_noncommuting_matrices():
    """Average independent matrix fluctuations with an exact finite ensemble.

    Each group's two equally likely covariances average to the same truth.
    All four independent pairings must recover the deterministic quadratic
    expansion even though individual matrices do not commute.
    Returns:
      nothing; the result checks both whitening and precision restoration.
    """
    model = np.array([[2.0, 0.3], [0.3, 1.4]])
    truth = np.array([[2.2, 0.2], [0.2, 1.3]])
    fluctuation_a = np.array([[0.1, 0.04], [0.04, -0.07]])
    fluctuation_b = np.array([[-0.05, 0.09], [0.09, 0.02]])
    average = np.zeros((2, 2))
    for sign_a in (-1.0, 1.0):
        for sign_b in (-1.0, 1.0):
            estimate = split_precision_expansion(
                analytic=model,
                sample_first=truth + sign_a * fluctuation_a,
                sample_second=truth + sign_b * fluctuation_b,
            )
            average += estimate / 4.0
    inverse = np.linalg.inv(model)
    difference = truth - model
    expected = inverse - inverse @ difference @ inverse
    expected += inverse @ difference @ inverse @ difference @ inverse
    np.testing.assert_allclose(
        average,
        expected,
        rtol=2.0e-14,
        atol=1.0e-16,
    )


@pytest.mark.parametrize("negative_group", [0, 1])
def test_split_precision_requires_valid_sample_covariances(negative_group):
    """Distinguish a singular covariance from one with a negative variance.

    A finite sample set may leave a direction unresolved. Zero variance
    there is acceptable because the split expansion does not invert either
    sample matrix. A negative direction cannot describe any sample set.
    Check each group independently so neither can conceal the other's error.
    """
    model = np.eye(2)
    first = np.diag([1.0, 0.0])
    second = np.diag([0.0, 1.0])
    allowed = split_precision_expansion(
        analytic=model,
        sample_first=first,
        sample_second=second,
    )
    np.testing.assert_array_equal(allowed, 1.5 * np.eye(2))
    samples = [first.copy(), second.copy()]
    samples[negative_group][negative_group, negative_group] = -0.2
    with pytest.raises(ValueError, match="negative mode"):
        split_precision_expansion(
            analytic=model,
            sample_first=samples[0],
            sample_second=samples[1],
        )


def test_photoz_sign_and_normalization():
    """Move a narrow source distribution to larger redshift with positive bias.

    The mean shift is known because the Gaussian tails are negligible at
    both ends of the grid. This catches the common n(z+delta) sign error.
    Returns:
      nothing; input ownership and normalization are also checked.
    """
    z = np.linspace(
        0.0,
        2.0,
        401,
    )
    source = np.exp(-0.5 * ((z - 0.7) / 0.08)**2)[None, :]
    before = source.copy()
    shifted = shifted_sources(
        z=z,
        sources=source,
        shifts=np.array([0.1]),
    )
    np.testing.assert_allclose(
        np.trapz(
            shifted,
            x=z,
            axis=1,
        ),
        1.0,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        np.trapz(shifted[0] * z, x=z),
        0.8,
        atol=1.0e-12,
    )
    np.testing.assert_array_equal(source, before)
    # A negative shift can bring probability close to the observer. Its
    # endpoint remains zero and the surviving positive-z density is normalized.
    low_redshift = z**2 * np.exp(-z / 0.08)
    negative = shifted_sources(
        z=z,
        sources=low_redshift[None, :],
        shifts=np.array([-0.05]),
    )
    assert 0.0 == negative[0, 0]
    np.testing.assert_allclose(
        np.trapz(
            negative,
            x=z,
            axis=1,
        ),
        1.0,
        atol=1.0e-14,
    )
    old_mean = np.trapz(z * low_redshift, x=z) / np.trapz(low_redshift, x=z)
    assert np.trapz(z * negative[0], x=z) < old_mean


# Check the thin adapters and the stated limits of the shared diagnostic.
#
# These small polynomial and matrix examples require no physical C extension,
# CAMB run or forecast. The tests import the actual shared core functions;
# they never replace them. Known polynomial cancellations and an independent
# Schur complement supply answers beyond a comparison of two adapter calls.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_forecast.py

def saved_values(
    predict,  # callable returning the full prediction at a parameter point
    reference,  # fiducial parameter dictionary for the finite-difference evaluations
    names,  # ordered parameter names for the covariance or response calculation
    steps,  # finite-difference step for each varied parameter
):
    """Collect controlled means in the project's retained archive ordering."""
    columns = []
    for column, name in enumerate(names):
        vectors = []
        for multiple in (
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
        ):
            point = dict(reference)
            if 0.0 != multiple:
                point[name] = float(reference[name]) + multiple * steps[column]
            vectors.append(np.array(
                predict(point),
                dtype=np.float64,
                copy=True,
            ))
        columns.append(vectors)
    return np.asarray(columns, dtype=np.float64)


def test_estimators_are_the_shared_core_functions():
    """Keep one implementation of the fourth difference and FoM mathematics."""
    assert get_stencil_noise is shared_fisher.get_stencil_noise
    assert get_fom_noise_weights is shared_fisher.get_fom_noise_weights
    assert predict_fom_noise is shared_fisher.predict_fom_noise


def test_cubic_saved_stencils_need_no_new_predictions():
    """A fourth difference annihilates a cubic, including coupled data rows."""
    calls = []

    def mean(parameters):
        """Record controlled evaluations before the archive-only score."""
        calls.append(dict(parameters))
        x = parameters["x"]
        y = parameters["y"]
        return np.array(
            [
                3.0*x + 2.0*y + x**3 + y**2,
                -x + 4.0*y + 2.0*x**2 - y**3,
                5.0*x - 2.0*y,
            ],
        )

    steps = np.array([0.125, 0.25])
    values = saved_values(
        predict=mean,
        reference={"x": 0.0, "y": 0.0},
        names=["x", "y"],
        steps=steps,
    )
    retained = values.copy()
    evaluations = len(calls)
    values.setflags(write=False)
    score = retained_stencil_noise(
        stencil_values=values,
        steps=steps,
        invcov=np.eye(3),
    )
    assert len(calls) == evaluations
    np.testing.assert_array_equal(x=values, y=retained)
    np.testing.assert_array_equal(x=score["sigma"], y=np.zeros(2))
    np.testing.assert_array_equal(x=score["a"], y=np.zeros(2))
    np.testing.assert_array_equal(x=score["eps"], y=steps)
    np.testing.assert_allclose(
        score["ddv"],
        [
            [3.0, 2.0],
            [-1.0, 4.0],
            [5.0, -2.0],
        ],
        rtol=2.0e-15,
        atol=2.0e-15,
    )


def test_smooth_quartic_response_is_not_independent_noise():
    """A known smooth fourth derivative leaves 24*7*h^4 in the first row.

    Halving h lowers this residual by sixteen, although no random error
    exists. Its derivative at the zero fiducial remains exactly zero.
    This demonstrates why the jitter interpretation needs smooth-curvature
    control; the returned score alone cannot identify the residual's cause.
    """
    def mean(parameters):
        """Return a smooth quartic and an independent linear observable."""
        x = parameters["x"]
        return np.array([7.0*x**4, 3.0*x])

    precision = np.array([[2.0, 0.25], [0.25, 1.0]])
    scores = []
    for step in (0.125, 0.0625):
        values = saved_values(
            predict=mean,
            reference={"x": 0.0},
            names=["x"],
            steps=[step],
        )
        score = retained_stencil_noise(
            stencil_values=values,
            steps=[step],
            invcov=precision,
        )
        expected_sigma = 24.0 * 7.0 * step**4 * np.sqrt(2.0 / 70.0)
        np.testing.assert_allclose(
            score["sigma"],
            [expected_sigma],
            rtol=3.0e-15,
        )
        np.testing.assert_allclose(
            score["ddv"][:, 0],
            [0.0, 3.0],
            atol=2.0e-15,
        )
        scores.append(score)
    np.testing.assert_allclose(scores[1]["sigma"] / scores[0]["sigma"], [1.0 / 16.0])
    np.testing.assert_allclose(scores[1]["a"] / scores[0]["a"], [1.0 / 64.0])


def test_odd_correlated_error_can_bias_fom_with_zero_jitter_score():
    """A shared linear numerical slope biases both columns but cancels in Delta4.

    The true two-row model is (x,y). Its computed version adds the same
    vector times (x+y), producing coherent column errors and a nonzero
    off-diagonal Fisher change. The exact computed FoM is 1.375 times the
    true one; the independent-jitter estimator correctly has no evidence
    for this separate error family and returns a zero diagonal addition.
    """
    def calculated(parameters):
        """Add an odd coherent error to a unit-response physical toy."""
        x = parameters["x"]
        y = parameters["y"]
        return np.array([x, y]) + (x + y) * np.array([0.25, 0.125])

    values = saved_values(
        predict=calculated,
        reference={"x": 0.0, "y": 0.0},
        names=["x", "y"],
        steps=[0.125, 0.125],
    )
    score = retained_stencil_noise(
        stencil_values=values,
        steps=[0.125, 0.125],
        invcov=np.eye(2),
    )
    np.testing.assert_array_equal(x=score["a"], y=np.zeros(2))
    predicted = predict_fom_noise(
        F=np.eye(2),
        i=0,
        j=1,
        a=score["a"],
    )
    assert 1.0 == predicted["ratio"]
    actual_fisher = score["ddv"].T @ score["ddv"]
    np.testing.assert_allclose(
        np.sqrt(np.linalg.det(actual_fisher)),
        1.375,
        rtol=3.0e-15,
    )
    assert 0.1 < abs(actual_fisher[0, 1])


def test_absolute_offsets_reuse_existing_h_and_half_h_model_keys():
    """Negative and zero fiducials reach the exact saved physical coordinates.

    The expensive baseline's calls populate ExactMeanCache first. Both
    shared stencils must then read those keys, including the signed-zero
    center, without another model evaluation. Mutating the caller's
    reference and names after adapter construction cannot move the center.
    """
    calls = []

    def mean(parameters):
        """Record dictionary values and produce a small smooth model."""
        calls.append(dict(parameters))
        return np.array(
            [
                parameters["w0"]**2 + parameters["wa"],
                parameters["w0"] - 2.0*parameters["wa"],
            ],
        )

    reference = {
        "w0": -0.7,
        "wa": -0.0,
        "fixed": 0.83,
    }
    steps = {"w0": 0.013, "wa": 0.021}
    cached = ExactMeanCache(predict=mean)
    (
        names,
        _,
        _,
        _,
    ) = differentiate(
        predict=cached,
        parameters=reference,
        steps=steps,
    )
    assert 13 == len(calls)
    adapter = make_offset_predictor(
        predict=cached,
        reference=reference,
        names=names,
    )
    reference["w0"] = -9.0
    names.append("unrelated")
    for divisor in (1.0, 2.0):
        for index, name in enumerate(steps):
            step = steps[name] / divisor
            score = get_stencil_noise(
                dv=adapter,
                index=index,
                h=step,
                CV=np.zeros(2),
                invcov=np.eye(2),
            )
            assert score["eps"] == step
    assert 13 == len(calls)
    assert float(calls[0]["wa"]).hex() == (-0.0).hex()
    assert all(0.83 == point["fixed"] for point in calls)
    with pytest.raises(ValueError, match="Configure candidate accuracy"):
        adapter(param=np.zeros(2), AccuracyBoost=2.0)
    assert 13 == len(calls)


def test_exact_diagonal_fom_rescoring_keeps_priors_and_marginalization():
    """Compare the shared exact ratio with an independent Schur complement.

    A nuisance prior changes how much its numerical noise can affect the
    selected pair. Eliminating the nuisance block independently checks
    that the forecast is marginalized, and finite diagonal additions test
    the exact ratio beyond the small-addition expansion.
    """
    data_fisher = np.array([
        [
            5.0,
            4.0,
            1.0,
        ],
        [
            4.0,
            5.0,
            2.0,
        ],
        [
            1.0,
            2.0,
            3.0,
        ],
    ])
    derivatives = np.linalg.cholesky(data_fisher).T
    fisher = fisher_matrix(
        derivatives=derivatives,
        names=[
            "w0",
            "wa",
            "n",
        ],
        precision=np.eye(3),
        priors={"n": 0.5},
    )
    additions = np.array([
        0.4,
        0.2,
        1.3,
    ])
    changed = fisher + np.diag(additions)
    original_pair = fisher[:2, :2] - np.outer(fisher[:2, 2], fisher[2, :2]) / fisher[2, 2]
    changed_pair = changed[:2, :2] - (
        np.outer(changed[:2, 2], changed[2, :2]) / changed[2, 2]
    )
    expected = np.sqrt(np.linalg.det(changed_pair) / np.linalg.det(original_pair))
    result = predict_fom_noise(
        F=fisher,
        i=0,
        j=1,
        a=additions,
    )
    np.testing.assert_allclose(
        result["ratio"],
        expected,
        rtol=3.0e-15,
    )
    assert not np.isclose(
        result["ratio"],
        np.exp(result["dlnFoM"]),
        rtol=1.0e-4,
    )
    weights = get_fom_noise_weights(
        F=fisher,
        i=0,
        j=1,
        eps=[
            0.1,
            0.2,
            0.3,
        ],
    )
    np.testing.assert_allclose(
        weights["R2"][:2],
        [1.0, 1.0],
        rtol=3.0e-15,
    )
    without_prior = get_fom_noise_weights(
        F=data_fisher,
        i=0,
        j=1,
    )
    assert weights["R2"][2] * weights["sigma2"][2] < (
        without_prior["R2"][2] * without_prior["sigma2"][2]
    )


@pytest.mark.parametrize("invalid", [
    "centers",
    "steps",
    "precision",
    "nonfinite",
])
def test_retained_archive_refuses_inconsistent_inputs(invalid):
    """A mixed-center archive cannot represent one Fisher reference point."""
    values = np.zeros(shape=(
        2,
        5,
        3,
    ))
    steps = np.array([0.1, 0.2])
    precision = np.eye(3)
    if "centers" == invalid:
        values[1, 2, 0] = 1.0
    elif "steps" == invalid:
        steps[1] = 0.0
    elif "precision" == invalid:
        precision = np.eye(2)
    else:
        values[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        retained_stencil_noise(
            stencil_values=values,
            steps=steps,
            invcov=precision,
        )


# Check information accounting independently of any survey prediction.
#
# Correlated two/three-point fluctuations are deliberately large in these
# small matrices. A mistaken zero cross block or a selected precision block
# therefore cannot masquerade as the correct two-point-only experiment.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_forecast.py

def interleaved_example():
    """Return a 4-row covariance, derivatives, names and row kinds.

    The xi rows (0 and 2) and the Map3 rows (1 and 3) are interleaved, and
    the Cholesky factor below gives every pair of rows a large correlation.
    """
    factor = np.array(
        [
            [
                2.0,
                0.0,
                0.0,
                0.0,
            ],
            [
                1.1,
                1.3,
                0.0,
                0.0,
            ],
            [
                -0.4,
                0.6,
                1.7,
                0.0,
            ],
            [
                0.9,
                -0.3,
                0.7,
                1.2,
            ],
        ],
    )
    covariance = factor @ factor.T
    derivative = np.array([
        [1.0, 2.0],
        [-0.3, 1.0],
        [2.0, -0.7],
        [0.2, 1.4],
    ])
    names = ["amplitude", "alignment"]
    kind = np.array([
        "xip",
        "map3",
        "xim",
        "map3",
    ])
    return (
        covariance,
        derivative,
        names,
        kind,
    )


# Rows 0 and 2 of interleaved_example are the xi rows.
XI_ROWS = np.array([0, 2])


def test_schur_information_and_prior_count_with_interleaved_rows():
    """The new information plus xi equals the joint likelihood, before priors."""
    (
        covariance,
        derivative,
        names,
        kind,
    ) = interleaved_example()
    comparison = compare_information(
        derivatives=derivative,
        names=names,
        kind=kind,
        covariance=covariance,
        priors={"alignment": 0.5},
    )
    expected_joint = derivative.T @ np.linalg.solve(covariance, derivative)
    selected = covariance[np.ix_(XI_ROWS, XI_ROWS)]
    xi_derivative = derivative[XI_ROWS]
    expected_two = xi_derivative.T @ np.linalg.solve(selected, xi_derivative)
    np.testing.assert_allclose(comparison["fisher_joint_likelihood"], expected_joint)
    np.testing.assert_allclose(comparison["fisher_two_point_likelihood"], expected_two)
    np.testing.assert_allclose(
        comparison["fisher_two_point_likelihood"]
        + comparison["fisher_conditional_three_point"],
        expected_joint,
    )
    np.testing.assert_array_equal(comparison["fisher_prior"], [[0.0, 0.0], [0.0, 4.0]])
    np.testing.assert_allclose(
        comparison["fisher_joint"],
        expected_joint + [[0, 0], [0, 4]],
    )
    np.testing.assert_allclose(
        comparison["fisher_two_point"],
        expected_two + [[0, 0], [0, 4]],
    )


def test_selected_inverse_block_is_not_the_xi_precision():
    """A block of the joint inverse is not the inverse of the xi block."""
    covariance = interleaved_example()[0]
    # Selecting an inverse block conditions on the discarded data; it does
    # not describe observing xi alone. This counterexample separates them.
    wrong = np.linalg.inv(covariance)[np.ix_(XI_ROWS, XI_ROWS)]
    selected = covariance[np.ix_(XI_ROWS, XI_ROWS)]
    assert not np.allclose(wrong, np.linalg.inv(selected)), (
        "The example no longer separates the two matrices.")


def test_xi_alone_never_constrains_better_than_the_joint_vector():
    """Both experiments resolve, and xi alone has the larger errors."""
    (
        covariance,
        derivative,
        names,
        kind,
    ) = interleaved_example()
    comparison = compare_information(
        derivatives=derivative,
        names=names,
        kind=kind,
        covariance=covariance,
        priors={"alignment": 0.5},
    )
    errors, statuses = marginalized_errors(comparison=comparison, names=names)
    assert statuses == {"two_point": "resolved", "joint": "resolved"}, statuses
    ratios = errors["sigma_ratio_two_point_over_joint"]
    assert np.all(1.0 <= ratios), f"sigma ratios {ratios}"


def test_precision_input_gives_the_covariance_input_information():
    """Passing the inverse covariance gives the same three Fisher matrices."""
    (
        covariance,
        derivative,
        names,
        kind,
    ) = interleaved_example()
    comparison = compare_information(
        derivatives=derivative,
        names=names,
        kind=kind,
        covariance=covariance,
        priors={"alignment": 0.5},
    )
    from_precision = compare_information(
        derivatives=derivative,
        names=names,
        kind=kind,
        precision=np.linalg.inv(covariance),
        priors={"alignment": 0.5},
    )
    for name in (
        "fisher_joint",
        "fisher_two_point",
        "fisher_conditional_three_point",
    ):
        np.testing.assert_allclose(from_precision[name], comparison[name])


def test_perfectly_predicted_three_point_response_adds_no_information():
    """A nonzero D3 can carry zero new information after correlated xi is known."""
    covariance = np.array([[4.0, 2.0], [2.0, 3.0]])
    derivative = np.array([[2.0], [1.0]])
    comparison = compare_information(
        derivatives=derivative,
        names=["amplitude"],
        kind=["xip", "map3"],
        covariance=covariance,
    )
    np.testing.assert_array_equal(comparison["conditional_derivatives"], 0.0)
    np.testing.assert_array_equal(comparison["fisher_conditional_three_point"], 0.0)
    np.testing.assert_allclose(comparison["fisher_joint"], comparison["fisher_two_point"])


def test_rank_failure_is_reported_separately_for_each_experiment():
    """A parameter constrained only by Map3 stays unresolved in xi alone."""
    comparison = compare_information(
        derivatives=np.eye(2),
        names=["first", "second"],
        kind=["xip", "map3"],
        covariance=np.eye(2),
    )
    arrays, statuses = marginalized_errors(
        comparison=comparison,
        names=["first", "second"],
    )
    assert "resolved" == statuses["joint"]
    assert "Unconstrained" in statuses["two_point"]
    assert "sigma_two_point" not in arrays
    assert "sigma_ratio_two_point_over_joint" not in arrays
    with pytest.raises(ValueError, match="both xi and Map3"):
        compare_information(
            derivatives=np.eye(2),
            names=["a", "b"],
            kind=["xip", "xim"],
            covariance=np.eye(2),
        )


def test_hartlap_factor_values():
    """alpha = (N_s - n_d - 2)/(N_s - 1) for the DES Y3 sizes 400 and 480."""
    np.testing.assert_allclose(hartlap_factor(simulations=796, size=400), 394.0 / 795.0)
    np.testing.assert_allclose(hartlap_factor(simulations=796, size=480), 314.0 / 795.0)


def test_hartlap_factor_refuses_too_few_simulations():
    """N_s <= n_d + 2 leaves no positive factor."""
    with pytest.raises(ValueError, match="N_s > n_d"):
        hartlap_factor(simulations=6, size=4)


def test_hartlap_factor_scales_each_vector_by_its_own_size():
    """Each vector's likelihood information carries alpha(n_d); priors do not.

    With N_s = 10 simulations the factor (N_s - n_d - 2)/(N_s - 1) is 4/9
    for the four joint rows and 6/9 for the two xi rows. The new Map3
    information is the difference of the two debiased matrices, so the
    accounting identity still holds exactly.
    """
    (
        covariance,
        derivative,
        names,
        kind,
    ) = interleaved_example()
    priors = {"alignment": 0.5}

    # Step 1: the two vectors scale by their own factors, priors stay fixed.
    raw = compare_information(
        derivatives=derivative,
        names=names,
        kind=kind,
        covariance=covariance,
        priors=priors,
    )
    debiased = compare_information(
        derivatives=derivative,
        names=names,
        kind=kind,
        covariance=covariance,
        priors=priors,
        simulations=10,
    )
    assert debiased["hartlap_joint"] == 4.0 / 9.0, debiased["hartlap_joint"]
    assert debiased["hartlap_two_point"] == 6.0 / 9.0, debiased["hartlap_two_point"]
    assert raw["hartlap_joint"] == raw["hartlap_two_point"] == 1.0
    np.testing.assert_allclose(
        debiased["fisher_joint_likelihood"],
        4.0 / 9.0 * raw["fisher_joint_likelihood"],
    )
    np.testing.assert_allclose(
        debiased["fisher_two_point_likelihood"],
        6.0 / 9.0 * raw["fisher_two_point_likelihood"],
    )
    np.testing.assert_array_equal(debiased["fisher_prior"], raw["fisher_prior"])
    np.testing.assert_allclose(
        debiased["fisher_two_point_likelihood"]
        + debiased["fisher_conditional_three_point"],
        debiased["fisher_joint_likelihood"],
        rtol=1.0e-14,
        atol=0.0,
    )

    # Step 2: fisher_matrix applies the same factor before its priors.
    single = fisher_matrix(
        derivatives=derivative,
        names=names,
        covariance=covariance,
        priors=priors,
        simulations=10,
    )
    np.testing.assert_allclose(single, debiased["fisher_joint"])


@pytest.mark.parametrize("function", ["fisher_matrix", "compare_information"])
def test_supplied_precision_refuses_a_simulation_count(function):
    """A Hartlap factor needs the covariance, not a supplied precision."""
    (
        covariance,
        derivative,
        names,
        kind,
    ) = interleaved_example()
    precision = np.linalg.inv(covariance)
    with pytest.raises(ValueError, match="supplied precision"):
        if "fisher_matrix" == function:
            fisher_matrix(
                derivatives=derivative,
                names=names,
                precision=precision,
                simulations=10,
            )
        else:
            compare_information(
                derivatives=derivative,
                names=names,
                kind=kind,
                precision=precision,
                simulations=10,
            )


def test_official_emulator_fisher_compresses_after_scoring(tmp_path):
    """The survey scores full rows, but derivatives use the compressed metric.

    A two-row prediction is compressed into its weighted sum. The analytic
    derivative of that sum is seven, so its unit-covariance information is
    49. Passing selected rows back to the full-vector likelihood would fail.

    compute_matter_emulator_fisher (shared_test_units/) is the routine behind
    the FoM convergence check. Here the survey is a linear toy model with
    prediction (1, 3) * As_1e9, and the compression is row0 + 2 row1, so
    the compressed derivative is 1 + 2 * 3 = 7 and the Fisher entry with a
    unit precision is 7^2 = 49. compute_logp asserts that it always
    receives the full two-row vector.
    """
    from types import SimpleNamespace
    from shared_test_units import compute_matter_emulator_fisher

    class LinearSurvey:
        def __init__(self):
            self.prior = SimpleNamespace(external={})
            self.parameterization = SimpleNamespace(
                sampled_params=lambda: {"As_1e9": None},
            )

        def logposterior(
            self,
            params_values,  # parameter values at which the posterior is queried
            cached=False,  # whether Cobaya may reuse a result for the same input
        ):
            self.last_datavector = np.array([1.0, 3.0]) * params_values["As_1e9"]
            return SimpleNamespace(
                loglike=self.compute_logp(datavector=self.last_datavector),
            )

        def compute_logp(self, datavector):
            assert datavector.shape == (2,)
            return -0.5 * (datavector[0] + 2.0 * datavector[1])**2

    def select_vector(vector):
        return np.array([vector[0] + 2.0 * vector[1]])

    model = LinearSurvey()
    compute_matter_emulator_fisher(
        model=model,
        likelihood=model,
        center={"As_1e9": 0.0},
        precision=np.eye(1),
        params={"As_1e9": {"prior": {"min": -1.0, "max": 1.0}}},
        output=tmp_path,
        select_vector=select_vector,
        sample_power=12,
        min_effective=100,
    )
    record = np.load(tmp_path / "fisher.npz")
    np.testing.assert_allclose(record["derivatives_fine"], [[7.0]])
    np.testing.assert_allclose(record["fisher_fine"], [[49.0]])


# Check the matrix inverse, FoM and cache records of cosmolike_notebook_utils.
#
# stable_inverse must keep the constrained directions when a parameter has
# no information at all (a zero row and column), and cache_record must keep
# the checksum of every input file even when two inputs share a file name.
# get_FoM must refuse a Fisher matrix with a negative eigenvalue. The
# references are 2x2 and 3x3 matrices whose inverses and determinants are
# known by hand, so the tolerances (1e-13 to 1e-15) allow only rounding.
#
# A cache record is the small record saved next to a computed result
# (the settings and the checksum of every input file); a notebook reads the
# result only when the current record matches.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_forecast.py

def test_stable_inverse_keeps_the_constrained_direction():
    """diag(4, 0): the first parameter keeps variance 1/4, the second is null.

    stable_inverse returns the inverse on the informed directions and a
    basis of the null space (the directions with no information), here
    the second coordinate axis.
    """
    inverse, null = cnu.stable_inverse(np.diag([4.0, 0.0]), 1.0e-12)
    np.testing.assert_allclose(
        inverse,
        [[0.25, 0.0], [0.0, 0.0]],
        atol=1.0e-15,
    )
    assert null.shape == (2, 1)
    np.testing.assert_allclose(
        np.abs(null[:, 0]),
        [0.0, 1.0],
        atol=1.0e-15,
    )

    # A positive definite matrix is inverted as usual.
    fisher = np.array([[2.0, 0.5], [0.5, 1.0]])
    inverse, null = cnu.stable_inverse(fisher, 1.0e-12)
    np.testing.assert_allclose(
        inverse,
        np.linalg.inv(fisher),
        rtol=1.0e-13,
    )
    assert null.shape == (2, 0)

    # A negative diagonal is not a Fisher matrix.
    with pytest.raises(ValueError, match="nonnegative"):
        cnu.stable_inverse(np.diag([1.0, -1.0]), 1.0e-12)

    # Neither is a positive diagonal with a negative eigenvalue (-1 and 3).
    with pytest.raises(ValueError, match="negative eigenvalue"):
        cnu.stable_inverse(np.array([[1.0, 2.0], [2.0, 1.0]]), 1.0e-12)


def test_cache_record_keeps_every_checksum():
    """Two inputs named mask.txt keep both checksums; a unique name stays short."""
    # Step 1: a unique file name keeps the short key (the bare file name).
    record = cache_record(name="t", settings={"a": {"data_files": {"x.txt": "h1"}}})
    assert record["data_files"] == {"x.txt": "h1"}

    # Step 2: two datasets with the same file name keep both checksums.
    settings = {
        "lsst": {"data_files": {"mask.txt": "first"}},
        "desi": {"data_files": {"mask.txt": "second"}},
    }
    record = cache_record(name="t", settings=settings)
    assert sorted(record["data_files"].values()) == ["first", "second"]

    # Step 3: changing the first checksum changes the record, so a read
    # against the old cache refuses instead of passing.
    settings["lsst"]["data_files"]["mask.txt"] = "changed"
    assert cache_record(name="t", settings=settings)["data_files"] != record["data_files"]


def test_get_fom_refuses_a_fisher_that_is_not_positive_definite():
    """A negative eigenvalue outside the pair must stop the FoM.

    The pair block of the inverse can look positive definite while the
    full matrix has a negative eigenvalue; such a matrix is no Gaussian
    likelihood, so no FoM exists.
    """
    # For diag(4, 9, 1) the pair covariance is diag(1/4, 1/9), so
    # FoM = 1/sqrt(det) = sqrt(4 * 9) = 6.
    good = np.diag([
        4.0,
        9.0,
        1.0,
    ])
    np.testing.assert_allclose(
        cnu.get_FoM(
            i=0,
            j=1,
            F=good,
        ),
        6.0,
        rtol=1.0e-14,
    )
    bad = np.diag([
        4.0,
        9.0,
        -1.0,
    ])
    with pytest.raises(ValueError, match="not positive definite"):
        cnu.get_FoM(
            i=0,
            j=1,
            F=bad,
        )


def test_old_record_with_a_now_shared_name_is_refused():
    """An old bare-name record cannot vouch for several same-named inputs.

    A record in the bare-name format stores one checksum per file name.
    If two current inputs share that name, the second checksum at write
    time is unknown, so the record must count as different even when both
    current checksums equal the stored one.
    """
    from cosmolike_notebook_utils.caches import _file_differences

    old = {"mask.txt": "h"}
    current = {"lsst/data_files/mask.txt": "h", "desi/data_files/mask.txt": "h"}
    assert _file_differences(old, current)
    # A name that belongs to one input compares by its checksum alone.
    assert not _file_differences({"x.txt": "h"}, {"x.txt": "h"})
    assert _file_differences({"x.txt": "h"}, {"x.txt": "g"})
