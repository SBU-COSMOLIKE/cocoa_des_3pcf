"""Check information accounting independently of any survey prediction.

Correlated two/three-point fluctuations are deliberately large in these
small matrices. A mistaken zero cross block or a selected precision block
therefore cannot masquerade as the correct two-point-only experiment.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_fisher_comparison.py
"""

import numpy as np
import pytest

from cosmolike_notebook_utils.fisher import (
    compare_information,
    fisher_matrix,
    hartlap_factor,
    marginalized_errors,
)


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
    assert np.all(ratios >= 1.0), f"sigma ratios {ratios}"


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
    assert statuses["joint"] == "resolved"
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
        if function == "fisher_matrix":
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

    compute_matter_emulator_fisher (cocoa_testing.py) is the routine behind
    the FoM convergence check. Here the survey is a linear toy model with
    prediction (1, 3) * As_1e9, and the compression is row0 + 2 row1, so
    the compressed derivative is 1 + 2 * 3 = 7 and the Fisher entry with a
    unit precision is 7^2 = 49. compute_logp asserts that it always
    receives the full two-row vector.
    """
    from types import SimpleNamespace
    from cocoa_testing import compute_matter_emulator_fisher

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
