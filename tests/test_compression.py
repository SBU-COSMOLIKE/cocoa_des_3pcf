"""Test local Fisher preservation and the finite-mock sampling prescription.

The small matrices contain nonzero xi/Map3 cross-correlations. Removing
those correlations or compressing only the standalone xi response gives
detectably different information. No cosmological integration is needed.

Terms used in this file:
  MOPED = a fixed linear compression of the data rows to a few modes,
      one per parameter, built from the derivatives and the covariance
      so that the compressed Fisher information equals the full one
      (mode "xi_moped" compresses only the xi rows).
  Percival likelihood = the finite-simulation form used when the
      covariance is estimated from mock_count simulations; its exponent
      replaces the Gaussian normalization and widens the tails
      (Percival et al. 2021, arXiv:2108.10402).

Passing means the compressed Fisher information, normalization, tails
and refusals agree with hand-computed matrices and SciPy's multivariate
t density at rounding level.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_compression.py
"""

import numpy as np
import pytest
from scipy.stats import multivariate_t

from cobaya.likelihoods.des_3pcf.compression import (
    LinearCompression, fit_compression, load_compression,
)
from likelihood_example import make_likelihood
from cobaya.likelihoods.des_3pcf.survey import SurveyRows


def example():
    """Supply a response hidden in xi-only MOPED but measured jointly."""
    covariance = np.array([
        [
            1.0,
            0.0,
            0.0,
        ],
        [
            0.0,
            1.0,
            0.6,
        ],
        [
            0.0,
            0.6,
            1.0,
        ],
    ])
    derivatives = np.array([
        [1.0],
        [0.0],
        [1.0],
    ])
    rows = SurveyRows(
        kind=np.array([
            "xip",
            "xim",
            "map3",
        ]),
        bins=np.array([
            [
                0,
                0,
                -1,
            ],
            [
                0,
                0,
                -1,
            ],
            [
                0,
                0,
                0,
            ],
        ]),
        angles=np.ones((3, 3)),
        values=np.zeros(3),
        labels=np.array([
            "xip:0",
            "xim:0",
            "map3:0",
        ]),
    )
    return (
        covariance,
        derivatives,
        rows,
    )


def linear_mean(parameters):
    """Expose one amplitude shared by xi and Map3."""
    return parameters["amplitude"] * np.array([
        1.0,
        0.0,
        1.0,
    ])


def assumptions():
    """Declare independent sample covariance and an independent fixed basis."""
    return {
        "covariance_kind": "sample",
        "independent_mocks": True,
        "independent_data": True,
        "gaussian_mocks": True,
        "compression_independent": True,
    }


@pytest.mark.parametrize("mode", [
    "joint",
    "xi_moped",
    "conditional_xi",
])
def test_joint_information_and_retained_map3(mode):
    """Joint and conditional bases close Fisher; xi-only loses the cross signal."""
    (
        covariance,
        derivatives,
        rows,
    ) = example()
    transform = fit_compression(
        covariance=covariance,
        derivatives=derivatives,
        labels=rows.labels,
        kind=rows.kind,
        mode=mode,
        metadata={"source": "analytic example"},
    )
    reduced = transform.covariance(values=covariance)
    response = transform.apply(values=derivatives)
    fisher = response.T @ np.linalg.solve(reduced, response)
    full = derivatives.T @ np.linalg.solve(covariance, derivatives)
    if "xi_moped" == mode:
        np.testing.assert_allclose(
            actual=fisher,
            desired=[[2.0]],
            atol=1.0e-14,
        )
        assert 0.5 < full[0, 0] - fisher[0, 0], (full[0, 0], fisher[0, 0])
    else:
        np.testing.assert_allclose(
            actual=fisher,
            desired=full,
            rtol=2.0e-14,
        )
    if "joint" != mode:
        np.testing.assert_array_equal(x=transform.matrix[-1], y=[
            0.0,
            0.0,
            1.0,
        ])
        assert transform.output_labels[-1] == rows.labels[-1], transform.output_labels


@pytest.mark.parametrize("mode", ["joint", "conditional_xi"])
def test_units_order_and_dependent_parameter_columns(mode):
    """Unequal units, reordered rows and a redundant parameter preserve the span."""
    (
        covariance,
        derivatives,
        rows,
    ) = example()
    order = np.array([
        2,
        0,
        1,
    ])
    scale = np.array([
        1.0e-8,
        1.0e-4,
        1.0e-4,
    ])
    covariance = covariance[np.ix_(order, order)] * scale[:, None] * scale[None, :]
    derivatives = np.column_stack((derivatives[order], 1.0e9 * derivatives[order]))
    derivatives *= scale[:, None]
    transform = fit_compression(
        covariance=covariance,
        derivatives=derivatives,
        labels=rows.labels[order],
        kind=rows.kind[order],
        mode=mode,
        metadata={"source": "unit check"},
    )
    assert 1 == transform.metadata["rank"], transform.metadata["rank"]
    response = transform.apply(values=derivatives)
    reduced = transform.covariance(values=covariance)
    np.testing.assert_allclose(
        actual=response.T @ np.linalg.solve(reduced, response),
        desired=derivatives.T @ np.linalg.solve(covariance, derivatives),
        rtol=3.0e-14,
    )


def test_owned_matrix_serialization_and_row_identity(tmp_path):
    """Saved nested provenance and numerical arrays survive immutable ownership."""
    matrix = np.array([[
        1.0,
        2.0,
        0.0,
    ], [
        0.0,
        0.0,
        1.0,
    ]])
    metadata = {"training": {"parameters": ["amplitude"], "fiducial": 0.1}}
    labels = np.array([
        "a",
        "b",
        "c",
    ])
    transform = LinearCompression(
        matrix=matrix,
        input_labels=labels,
        output_labels=["mode", "c"],
        metadata=metadata,
    )
    matrix[:] = 0.0
    labels[:] = "wrong"
    metadata["training"]["fiducial"] = 2.0
    training = transform.metadata["training"]
    assert 0.1 == training["fiducial"], training
    path = tmp_path / "basis.npz"
    transform.save(path=path)
    restored = load_compression(path=path)
    assert restored.metadata_json == transform.metadata_json
    np.testing.assert_array_equal(x=restored.matrix, y=transform.matrix)
    with pytest.raises(FileExistsError):
        transform.save(path=path)
    with pytest.raises(ValueError, match="labels differ"):
        transform.check_labels(labels=[
            "b",
            "a",
            "c",
        ])


@pytest.mark.parametrize("scale", [1.0e-200, 1.0e200])
def test_extreme_parameter_units_do_not_erase_response(scale):
    """Normalization must not square raw values before removing their units."""
    (
        covariance,
        derivatives,
        rows,
    ) = example()
    transform = fit_compression(
        covariance=covariance,
        derivatives=derivatives * scale,
        labels=rows.labels,
        kind=rows.kind,
        mode="conditional_xi",
        metadata={"source": "unit test"},
    )
    assert 1 == transform.metadata["rank"], transform.metadata["rank"]
    response = transform.apply(values=derivatives)
    reduced = transform.covariance(values=covariance)
    np.testing.assert_allclose(
        actual=response.T @ np.linalg.solve(reduced, response),
        desired=derivatives.T @ np.linalg.solve(covariance, derivatives),
        rtol=3.0e-14,
    )


def test_compressed_likelihood_transforms_data_model_and_covariance():
    """The likelihood applies one fixed T to every statistical quantity."""
    (
        covariance,
        derivatives,
        rows,
    ) = example()
    selection = np.array([
        2,
        1,
        0,
    ])
    selected_rows = rows.select(indices=selection)
    transform = fit_compression(
        covariance=covariance[np.ix_(selection, selection)],
        derivatives=derivatives[selection],
        labels=selected_rows.labels,
        kind=selected_rows.kind,
        mode="conditional_xi",
        metadata={"source": "test"},
    )
    likelihood = make_likelihood(
        predict=linear_mean,
        rows=rows,
        covariance=covariance,
        parameters={"amplitude": 0.0},
        data=np.array([
            0.2,
            -0.1,
            0.4,
        ]),
        indices=selection,
        compression=transform,
    )
    expected_mean = transform.apply(values=linear_mean({"amplitude": 0.3})[selection])
    np.testing.assert_array_equal(
        x=likelihood.mean(parameters={"amplitude": 0.3}),
        y=expected_mean,
    )
    _, measured = likelihood.score_mean(mean=expected_mean)
    expected_data = transform.apply(values=np.array([
        0.2,
        -0.1,
        0.4,
    ])[selection])
    np.testing.assert_array_equal(x=likelihood.data, y=expected_data)
    residual = expected_mean - expected_data
    np.testing.assert_allclose(
        actual=measured,
        desired=residual @ np.linalg.solve(
            likelihood.covariance,
            residual,
        ),
    )
    assert not hasattr(likelihood.rows, "angles"), "rows kept their angles"


@pytest.mark.parametrize("compressed", [False, True])
def test_percival_matches_independent_multivariate_t(compressed):
    """The full normalization and tail agree with SciPy's t density."""
    (
        covariance,
        derivatives,
        rows,
    ) = example()
    transform = None
    if compressed:
        transform = fit_compression(
            covariance=covariance,
            derivatives=derivatives,
            labels=rows.labels,
            kind=rows.kind,
            mode="conditional_xi",
            metadata={"source": "analytic"},
        )
    likelihood = make_likelihood(
        predict=linear_mean,
        rows=rows,
        covariance=covariance,
        parameters={"amplitude": 0.0},
        data=rows.values,
        compression=transform,
        mock_count=50,
        parameter_count=1,
        assumptions=assumptions(),
    )
    degrees = likelihood.exponent - likelihood.dimension
    if not compressed:
        # The Percival exponent for N_s = 50 mocks, n_d = 3 rows and
        # n_p = 1 parameter: m = n_p + 2 + (N_s - 1 + B d)/(1 + B d) with
        # d = n_d - n_p and B = (N_s - n_d - 2)/((N_s - n_d - 1)(N_s - n_d - 4)),
        # so B = 45/1978 and m = 3 + 97012/2068 = 25804/517. The closed
        # form lets this expected value be re-derived by hand.
        np.testing.assert_allclose(
            actual=likelihood.exponent,
            desired=25804.0 / 517.0,
            rtol=1.0e-15,
        )
    reference = multivariate_t(
        loc=likelihood.data,
        shape=(likelihood.mock_count - 1.0) / degrees * likelihood.covariance,
        df=degrees,
    )
    for value in (
        0.0,
        0.3,
        8.0,
    ):
        point = {"amplitude": value}
        expected = reference.logpdf(likelihood.mean(parameters=point))
        np.testing.assert_allclose(
            actual=likelihood(parameters=point),
            desired=expected,
            atol=2.0e-14,
            rtol=2.0e-14,
        )


def test_percival_rejects_incompatible_covariance_and_invalid_normalization():
    """Refuse expanded-precision covariances and nonintegrable densities.

    covariance_kind "pme" declares a covariance built with the precision
    matrix expansion (a truncated series for the inverse, not a raw
    sample), for which the finite-simulation exponent is not derived;
    the likelihood must refuse it, as it refuses dependent mocks and a
    data density whose exponent is too small to normalize.
    """
    (
        covariance,
        _,
        rows,
    ) = example()
    for field, value in (("covariance_kind", "pme"), ("independent_mocks", False)):
        declared = assumptions()
        declared[field] = value
        with pytest.raises(ValueError):
            make_likelihood(
                predict=linear_mean,
                rows=rows,
                covariance=covariance,
                parameters={"amplitude": 0.0},
                mock_count=50,
                parameter_count=1,
                assumptions=declared,
                data=rows.values,
            )
    # Ns>Nd+4 alone does not guarantee a normalized data density. With
    # many data rows and few parameters, the matching exponent can be Nd or less.
    large = SurveyRows(
        kind=np.full(30, "map3"),
        bins=np.zeros((30, 3), dtype=int),
        angles=np.ones((30, 3)),
        values=np.zeros(30),
        labels=np.array([f"m{index}" for index in range(30)]),
    )
    with pytest.raises(ValueError, match="normalized density"):
        make_likelihood(
            predict=linear_mean,
            rows=large,
            covariance=np.eye(30),
            parameters={"amplitude": 0.0},
            mock_count=40,
            parameter_count=1,
            assumptions=assumptions(),
            data=large.values,
        )


def test_percival_tends_to_gaussian_for_many_independent_mocks():
    """The finite-sample density has the fixed-Gaussian large-Ns limit."""
    (
        covariance,
        _,
        rows,
    ) = example()
    arguments = dict(
        predict=linear_mean,
        rows=rows,
        covariance=covariance,
        parameters={"amplitude": 0.0},
        data=rows.values,
    )
    finite = make_likelihood(
        **arguments,
        mock_count=1000000,
        parameter_count=1,
        assumptions=assumptions(),
    )
    finite_score = finite(parameters={"amplitude": 1.0})
    gaussian = make_likelihood(**arguments)
    gaussian_score = gaussian(parameters={"amplitude": 1.0})
    np.testing.assert_allclose(
        actual=finite_score,
        desired=gaussian_score,
        atol=2.0e-5,
    )
