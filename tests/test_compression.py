"""Check Fisher-preserving compression and covariance precision from simulations.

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
    LinearCompression, fit_compression, labels_match, load_compression,
)
from likelihood_example import make_likelihood
from cobaya.likelihoods.des_3pcf.survey import SurveyRows
from scipy.integrate import dblquad, quad
from cobaya.likelihoods.des_3pcf.compression import finite_simulation_factors
from cosmolike_notebook_utils.covariance.precision import component_precision_expansion
from cosmolike_notebook_utils.covariance.precision import precision_expansion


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


def test_labels_match_across_machines():
    """A compression trained on another machine must load on this one.

    np.geomspace gives the xi bin edges, and its last bits depend on the
    machine: the Linux edges differ from those stored in
    data/des_y3_moped_compression.npz by up to 6e-16 of their value. The
    hexadecimal strings below are one such pair. A different source bin,
    a different kind, a different angle or a different order is another
    row and must be refused.
    """
    stored = np.array([
        "xip:0:0:0x1.7d45e2dc37c4cp-11:0x1.dffe87cb2668bp-11",
        "xip:0:0:0x1.dffe87cb2668bp-11:0x1.2e2373c7f1ed3p-10",
        "map3:3:3:3:0x1.0ae41ecd5a3cfp-9",
    ])
    rebuilt = np.array([
        "xip:0:0:0x1.7d45e2dc37c4cp-11:0x1.dffe87cb2668ep-11",
        "xip:0:0:0x1.dffe87cb2668ep-11:0x1.2e2373c7f1ed5p-10",
        "map3:3:3:3:0x1.0ae41ecd5a3cfp-9",
    ])
    assert labels_match(
        first=stored,
        second=rebuilt,
    )
    for index, label in (
        (0, "xip:0:1:0x1.7d45e2dc37c4cp-11:0x1.dffe87cb2668ep-11"),
        (0, "xim:0:0:0x1.7d45e2dc37c4cp-11:0x1.dffe87cb2668ep-11"),
        (1, "xip:0:0:0x1.dffe87cb2668ep-11:0x1.2e2373c8f1ed5p-10"),
        (2, "map3:3:3:3"),
    ):
        changed = rebuilt.copy()
        changed[index] = label
        assert not labels_match(
            first=stored,
            second=changed,
        )
    assert not labels_match(
        first=stored,
        second=rebuilt[::-1],
    )
    assert not labels_match(
        first=stored,
        second=rebuilt[:2],
    )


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


# Print and check the covariance factors of the project README's table.
#
# The covariance-factor table of the project README (README.md) gives, for
# N_s = 796 simulations and n_p = 15 sampled parameters, the variance
# factors of four data vectors, all in units of F_Sigma^-1, the inverse
# Fisher matrix of the exact covariance. finite_simulation_factors
# (likelihood/compression.py) computes them; this test prints the table and
# checks every value at three decimals. It checks each formula against a
# seeded Monte Carlo of the linear Gaussian model with a Wishart sample
# covariance, the Percival exponent against the compiled likelihood, and
# the Percival posterior variance at given data and S by direct numerical
# integration on a small linear toy.

SIMULATIONS = 796
PARAMETERS = 15

# The covariance-factor table, row by row, at three decimals: data
# vector, n_d, Hartlap alpha, mean inverse Fisher, best-fit scatter,
# Dodelson-Schneider, then the Percival posterior variance noise-free and
# noisy. The noisy column takes chi2_min = chi2_min_mean.
README_TABLE = (
    (
        "xi, MOPED (published)",
        16,
        0.979,
        0.999,
        1.001,
        1.001,
        1.000,
        1.001,
    ),
    (
        "joint, MOPED (published fiducial)",
        96,
        0.878,
        0.898,
        1.114,
        1.116,
        1.002,
        1.116,
    ),
    (
        "xi, all rows (these forecasts)",
        400,
        0.496,
        0.516,
        1.941,
        1.980,
        1.020,
        1.980,
    ),
    (
        "joint, all rows (these forecasts)",
        480,
        0.395,
        0.415,
        2.413,
        2.486,
        1.030,
        2.485,
    ),
)

# The README's Percival section for case 1 (n_d = 96) and without the
# MOPED compression (n_d = 307): the exponent m, the curvature scaling
# (N_s - 1) / m of the log-likelihood at a noise-free best fit, and the
# noise-free posterior variance (N_s - 1) / (m - n_p - 2) in units of
# F_S^-1 at given S, the last two at three decimals.
README_EXPONENTS = ((
    96,
    729,
    1.090,
    1.116,
), (
    307,
    514,
    1.547,
    1.600,
))


def test_readme_covariance_factor_table():
    """Every value of the README table equals the formula at its precision."""
    print()
    print(f"N_s = {SIMULATIONS}, n_p = {PARAMETERS}, units of F_Sigma^-1")
    print(
        f"{'data vector':36s} {'n_d':>4s} {'alpha':>6s} {'<F_S^-1>':>8s} "
        f"{'scatter':>7s} {'D-S':>6s} {'P free':>7s} {'P noisy':>8s} "
        f"{'<chi2>':>8s}",
    )
    for (
        name,
        size,
        *expected,
    ) in README_TABLE:
        mean = finite_simulation_factors(
            simulations=SIMULATIONS,
            size=size,
            parameters=PARAMETERS,
            chi2_min=0.0,
        )["chi2_min_mean"]
        factors = finite_simulation_factors(
            simulations=SIMULATIONS,
            size=size,
            parameters=PARAMETERS,
            chi2_min=mean,
        )
        values = [
            factors[key]
            for key in (
                "hartlap",
                "inverse_fisher",
                "best_fit_scatter",
                "dodelson_schneider",
                "percival_noise_free",
                "percival",
            )
        ]
        print(
            f"{name:36s} {size:4d} {values[0]:6.3f} {values[1]:8.3f} "
            f"{values[2]:7.3f} {values[3]:6.3f} {values[4]:7.3f} "
            f"{values[5]:8.3f} {mean:8.1f}",
        )
        assert [round(value, 3) for value in values] == list(expected)


def test_readme_percival_exponents():
    """The README's m, curvature scaling and posterior variance, n_d = 96 and 307."""
    for (
        size,
        exponent,
        curvature,
        variance,
    ) in README_EXPONENTS:
        factors = finite_simulation_factors(
            simulations=SIMULATIONS,
            size=size,
            parameters=PARAMETERS,
            chi2_min=0.0,
        )
        m = factors["percival_exponent"]
        scaling = (SIMULATIONS - 1) / m
        given_s = factors["percival_noise_free"] / factors["inverse_fisher"]
        print(
            f"n_d = {size}: m = {m:.2f}, (N_s - 1)/m = {scaling:.3f}, "
            f"(N_s - 1)/(m - n_p - 2) = {given_s:.3f}",
        )
        assert round(m) == exponent
        assert round(scaling, 3) == curvature
        assert round(given_s, 3) == variance
        assert given_s == pytest.approx(
            (SIMULATIONS - 1) / (m - PARAMETERS - 2),
            rel=1e-14,
        )


def toy_posterior_covariance(parameters):
    """Integrate the Percival posterior of a small linear toy numerically.

    The toy has n_d = 5 data points, N_s = 12 simulations and a flat prior.
    The posterior density is [1 + chi2(theta) / (N_s - 1)]^(-m/2), with
    chi2(theta) = (x - D theta)^T S^-1 (x - D theta) evaluated directly, so
    the integration does not use the closed form under test.

    Arguments:
      parameters = n_p, 1 or 2.
    Returns:
      the numerically integrated posterior covariance [n_p, n_p], the
      inverse Fisher matrix F_S^-1 = (D^T S^-1 D)^-1, the best-fit chi2
      and the toy's N_s and n_d.
    """
    simulations = 12
    size = 5
    rng = np.random.default_rng(seed=3)
    factor = rng.standard_normal((size, size))
    covariance = factor @ factor.T + size * np.eye(size)
    precision = np.linalg.inv(covariance)
    design = rng.standard_normal((size, parameters))
    data = rng.standard_normal(size)

    fisher = design.T @ precision @ design
    inverse_fisher = np.linalg.inv(fisher)
    best = inverse_fisher @ (design.T @ precision @ data)
    residual = data - design @ best
    chi2_min = float(residual @ precision @ residual)
    exponent = finite_simulation_factors(
        simulations=simulations,
        size=size,
        parameters=parameters,
        chi2_min=chi2_min,
    )["percival_exponent"]

    def density(offset):
        """Unnormalized posterior at theta = best + offset."""
        difference = data - design @ (best + offset)
        chi2 = difference @ precision @ difference
        return (1.0 + chi2 / (simulations - 1.0)) ** (-0.5 * exponent)

    def line_moment(power):
        """Integral of u^power times the density over the line (n_p = 1)."""
        def integrand(u):
            return u ** power * density(np.array([u]))
        return quad(
            integrand,
            -np.inf,
            np.inf,
            epsabs=0.0,
            epsrel=1.0e-11,
        )[0]

    def plane_moment(
        power_u,  # exponent of the first coordinate in the posterior moment
        power_v,  # exponent of the second coordinate in the posterior moment
    ):
        """Integral of u^power_u v^power_v times the density (n_p = 2)."""
        def integrand(
            v,  # second coordinate of the posterior integration point
            u,  # first coordinate of the posterior integration point
        ):
            return u ** power_u * v ** power_v * density(np.array([u, v]))
        return dblquad(
            integrand,
            -np.inf,
            np.inf,
            -np.inf,
            np.inf,
            epsabs=0.0,
            epsrel=1.0e-9,
        )[0]

    # The posterior is symmetric about the best fit, so its covariance is
    # the normalized second moment of the offset from the best fit.
    integrated = np.empty((parameters, parameters))
    if 1 == parameters:
        integrated[0, 0] = line_moment(power=2) / line_moment(power=0)
    else:
        norm = plane_moment(power_u=0, power_v=0)
        integrated[0, 0] = plane_moment(power_u=2, power_v=0) / norm
        integrated[1, 1] = plane_moment(power_u=0, power_v=2) / norm
        integrated[0, 1] = plane_moment(power_u=1, power_v=1) / norm
        integrated[1, 0] = integrated[0, 1]
    return (
        integrated,
        inverse_fisher,
        chi2_min,
        simulations,
        size,
    )


@pytest.mark.parametrize("parameters", [1, 2])
def test_percival_factor_is_the_posterior_variance(parameters):
    """The integrated posterior covariance at given S is the Percival F_S^-1 multiple.

    percival is averaged over S in units of F_Sigma^-1; dividing it by
    inverse_fisher gives the multiple of F_S^-1 at given data and S.
    """
    (
        integrated,
        inverse_fisher,
        chi2_min,
        simulations,
        size,
    ) = (
        toy_posterior_covariance(parameters=parameters))
    factors = finite_simulation_factors(
        simulations=simulations,
        size=size,
        parameters=parameters,
        chi2_min=chi2_min,
    )
    given_s = factors["percival"] / factors["inverse_fisher"]
    predicted = given_s * inverse_fisher
    print(
        f"n_p = {parameters}: m = {factors['percival_exponent']:.4f}, "
        f"chi2_min = {chi2_min:.4f}, integrated / F_S^-1 = "
        f"{integrated[0, 0] / inverse_fisher[0, 0]:.6f}, "
        f"formula = {given_s:.6f}",
    )
    np.testing.assert_allclose(
        integrated,
        predicted,
        rtol=1.0e-6,
        atol=0.0,
    )


@pytest.mark.parametrize("size", [
    16,
    96,
    400,
])
def test_exponent_equals_the_compiled_likelihood(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    size,  # number of retained data rows in the joint likelihood
):
    """The function's m equals ci.get_joint_exponent for the same counts."""
    compiled.init_joint_data(
        data=np.zeros(size),
        covariance=np.eye(size),
        indices=np.arange(size, dtype=np.int32),
        compression=np.empty((0, 0)),
        mock_count=SIMULATIONS,
        parameter_count=PARAMETERS,
    )
    factors = finite_simulation_factors(
        simulations=SIMULATIONS,
        size=size,
        parameters=PARAMETERS,
        chi2_min=0.0,
    )
    assert factors["percival_exponent"] == compiled.get_joint_exponent()


def test_all_joint_rows_have_no_normalized_percival_density(compiled):
    """For the 480 joint rows m < n_d, and the compiled likelihood refuses.

    The README table still quotes the Percival factors of this row; they
    use the same formula for m, but no normalized t-distribution exists.
    """
    size = 480
    factors = finite_simulation_factors(
        simulations=SIMULATIONS,
        size=size,
        parameters=PARAMETERS,
        chi2_min=0.0,
    )
    assert factors["percival_exponent"] < size
    with pytest.raises(ValueError, match="m>Nd"):
        compiled.init_joint_data(
            data=np.zeros(size),
            covariance=np.eye(size),
            indices=np.arange(size, dtype=np.int32),
            compression=np.empty((0, 0)),
            mock_count=SIMULATIONS,
            parameter_count=PARAMETERS,
        )


@pytest.mark.parametrize(
    "arguments, message",
    [
        (dict(
            simulations=796,
            size=16,
            parameters=0,
            chi2_min=0.0,
        ), "positive integers"),
        (dict(
            simulations=796.5,
            size=16,
            parameters=15,
            chi2_min=0.0,
        ), "positive integers"),
        (dict(
            simulations=796,
            size=16,
            parameters=17,
            chi2_min=0.0,
        ), "n_p <= n_d"),
        (dict(
            simulations=500,
            size=496,
            parameters=15,
            chi2_min=0.0,
        ), "N_s > n_d \\+ 4"),
        (dict(
            simulations=796,
            size=16,
            parameters=15,
            chi2_min=-1.0,
        ), "nonnegative"),
        (dict(
            simulations=796,
            size=16,
            parameters=15,
            chi2_min=np.nan,
        ), "finite"),
    ],
)
def test_invalid_counts_are_refused(
    arguments,  # options passed to the calculation
    message,  # expected diagnostic fragment for the rejected input
):
    """Each invalid argument raises a message naming it."""
    with pytest.raises(ValueError, match=message):
        finite_simulation_factors(**arguments)


def test_factors_match_a_wishart_monte_carlo():
    """Each variance factor equals its Monte Carlo average within 1%.

    Gaussian data with covariance Sigma, S the sample covariance of N_s
    Gaussian simulations, a fixed design matrix D and the best fit
    theta_hat = F_S^-1 D^T S^-1 x. For each draw of S the average over the
    data is exact algebra: Cov(theta_hat) = G Sigma G^T with
    G = F_S^-1 D^T S^-1, and E[chi2_min] = tr(P Sigma) with P the
    residual projector S^-1 - S^-1 D F_S^-1 D^T S^-1. A matrix M is
    compared with F_Sigma^-1 through tr(F_Sigma M) / n_p. The Monte Carlo
    error is about 0.2%, and each formula's nearest alternative (the
    Dodelson-Schneider approximation, alpha, (n_d - n_p) / alpha, and the
    Percival factor in units of F_S^-1) lies more than 3% away.
    """
    rng = np.random.default_rng(seed=5)
    (
        simulations,
        size,
        parameters,
        draws,
    ) = (
        30,
        12,
        2,
        20000,
    )
    design = rng.normal(size=(size, parameters))
    root = rng.normal(size=(size, size))
    sigma = root @ root.T + size * np.eye(size)
    fisher = design.T @ np.linalg.solve(sigma, design)

    # One sample covariance per draw, from N_s simulations each.
    sims = rng.normal(size=(
        draws,
        simulations,
        size,
    )) @ np.linalg.cholesky(sigma).T
    deviation = sims - sims.mean(axis=1, keepdims=True)
    sample = np.einsum(
        "kia,kib->kab",
        deviation,
        deviation,
    ) / (simulations - 1)
    precision = np.linalg.inv(sample)
    weighted = precision @ design
    inverse_fisher = np.linalg.inv(np.einsum(
        "ap,kaq->kpq",
        design,
        weighted,
    ))
    gain = inverse_fisher @ np.swapaxes(
        weighted,
        1,
        2,
    )
    projector = precision - weighted @ gain

    scatter = np.einsum(
        "pq,kqa,ab,kpb->k",
        fisher,
        gain,
        sigma,
        gain,
    ) / parameters
    mean_inverse = np.einsum(
        "pq,kqp->k",
        fisher,
        inverse_fisher,
    ) / parameters
    chi2 = np.einsum(
        "kab,ba->k",
        projector,
        sigma,
    )

    factors = finite_simulation_factors(
        simulations=simulations,
        size=size,
        parameters=parameters,
        chi2_min=0.0,
    )
    m = factors["percival_exponent"]
    noise_free = (simulations - 1.0) / (m - parameters - 2.0) * mean_inverse
    noisy = (simulations - 1.0 + chi2) / (m - parameters - 2.0) * mean_inverse
    noisy_factor = finite_simulation_factors(
        simulations=simulations,
        size=size,
        parameters=parameters,
        chi2_min=factors["chi2_min_mean"],
    )["percival"]
    excess = size - parameters
    checks = (
        (
            "best_fit_scatter",
            scatter.mean(),
            factors["best_fit_scatter"],
            factors["dodelson_schneider"],
        ),
        (
            "inverse_fisher",
            mean_inverse.mean(),
            factors["inverse_fisher"],
            factors["hartlap"],
        ),
        (
            "chi2_min_mean",
            chi2.mean(),
            factors["chi2_min_mean"],
            excess / factors["hartlap"],
        ),
        (
            "percival_noise_free",
            noise_free.mean(),
            factors["percival_noise_free"],
            factors["percival_noise_free"] / factors["inverse_fisher"],
        ),
        (
            "percival at chi2_min_mean",
            noisy.mean(),
            noisy_factor,
            finite_simulation_factors(
                simulations=simulations,
                size=size,
                parameters=parameters,
                chi2_min=excess / factors["hartlap"],
            )["percival"],
        ),
    )
    for (
        name,
        measured,
        formula,
        alternative,
    ) in checks:
        print(
            f"{name:26s} Monte Carlo {measured:8.4f}  formula {formula:8.4f}  "
            f"alternative {alternative:8.4f}",
        )
        assert measured == pytest.approx(formula, rel=0.01), name
        assert 0.03 < abs(measured / alternative - 1.0), (
            f"{name}: the Monte Carlo cannot tell the formula from {alternative}")


# Check the known-component precision expansion on small explicit matrices.
#
# PME (precision matrix expansion) approximates the inverse of a covariance
# C = A + B, with A known analytically and B estimated from simulations, by
# a truncated series in the small residual instead of inverting the noisy
# sum. The known-component form expands around the analytic A plus a model
# of B, and subtracts the Wishart sampling bias of the estimated part (the
# estimated B of independent Gaussian simulations follows a Wishart
# distribution, whose mean inverse is biased).
#
# The test matrices are 3x3 with hand-chosen entries whose products do not
# commute, so the two ordered cross products of the second-order correction
# are distinguished; a symmetric mistake could not pass. The stochastic
# check compares an ensemble mean with the analytic truncated series; it
# never mistakes a finite Taylor polynomial for the exact inverse.
#
# Passing means the component expansion reduces to the whole-covariance
# estimator when the model carries everything, reproduces the hand-expanded
# second order, matches the Gaussian ensemble in expectation, and refuses
# an indefinite component.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_compression.py

def component_example():
    """Return positive 3D known/model/true components with different modes."""
    known = np.diag([
        1.8,
        1.4,
        1.1,
    ])
    factor = np.array([
        [
            0.6,
            0.0,
            0.0,
        ],
        [
            0.2,
            0.7,
            0.0,
        ],
        [
            -0.1,
            0.3,
            0.5,
        ],
    ])
    component = factor @ factor.T
    baseline = np.array([
        [
            0.5,
            0.06,
            -0.02,
        ],
        [
            0.06,
            0.6,
            0.04,
        ],
        [
            -0.02,
            0.04,
            0.4,
        ],
    ])
    return (
        known,
        baseline,
        component,
    )


def test_component_pme_reduces_to_whole_covariance_estimator():
    """Reduce to the whole-covariance estimator when the model carries all of C.

    With no known part (the component model equals the full model), the
    known-component expansion must give exactly the existing
    whole-covariance polynomial of precision_expansion.
    """
    (
        known,
        baseline,
        component,
    ) = component_example()
    model = known + baseline
    for order in (1, 2):
        actual, _ = component_precision_expansion(
            analytic=model,
            component_model=model,
            component_sample=component,
            independent_count=7,
            order=order,
        )
        expected, _ = precision_expansion(
            analytic=model,
            sample=component,
            independent_count=7,
            order=order,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-14,
            atol=1.0e-15,
        )


def test_component_pme_noncommuting_cross_products_and_infinite_sample_limit():
    """Hand-expand the second-order correction in original units.

    The expected value writes out the ordered cross products of the
    second-order known-component correction directly, without reusing the
    library's whitened formula, so an order swap in the implementation
    would be caught. The huge-count case must approach the
    infinite-sample limit, where the Wishart bias term vanishes.
    """
    (
        known,
        baseline,
        component,
    ) = component_example()
    model = known + baseline
    inverse = np.linalg.inv(model)
    assert not np.allclose(component @ inverse @ baseline,
                           baseline @ inverse @ component)
    for count in (5, 1000000000000):
        nu = count - 1.0
        correction = nu**2 * component @ inverse @ component
        correction -= nu * component * np.trace(inverse @ component)
        correction /= nu**2 + nu - 2.0
        expected = inverse - inverse @ (component - baseline) @ inverse
        expected += inverse @ baseline @ inverse @ baseline @ inverse
        expected -= inverse @ component @ inverse @ baseline @ inverse
        expected -= inverse @ baseline @ inverse @ component @ inverse
        expected += inverse @ correction @ inverse
        actual, _ = component_precision_expansion(
            analytic=model,
            component_model=baseline,
            component_sample=component,
            independent_count=count,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-14,
            atol=1.0e-15,
        )
    residual = component - baseline
    limit = inverse - inverse @ residual @ inverse
    limit += inverse @ residual @ inverse @ residual @ inverse
    np.testing.assert_allclose(
        actual,
        limit,
        rtol=2.0e-12,
        atol=1.0e-13,
    )
    assert not np.allclose(limit, np.linalg.inv(known + component))


def test_gaussian_component_ensemble_targets_truncation_not_exact_inverse():
    """Small groups test the Wishart bias subtraction in expectation."""
    (
        known,
        baseline,
        component,
    ) = component_example()
    model = known + baseline
    inverse = np.linalg.inv(model)
    residual = component - baseline
    target = inverse - inverse @ residual @ inverse
    target += inverse @ residual @ inverse @ residual @ inverse
    rng = np.random.default_rng(seed=4231)
    estimates = []
    # N=3 equals the vector dimension: individual centered covariances are
    # singular. The mean-of-estimates test never inverts those covariances.
    for repeat in range(2400):
        draws = rng.multivariate_normal(
            mean=np.zeros(3),
            cov=component,
            size=3,
        )
        measured = np.cov(
            draws,
            rowvar=False,
            ddof=1,
        )
        precision, _ = component_precision_expansion(
            analytic=model,
            component_model=baseline,
            component_sample=measured,
            independent_count=3,
        )
        estimates.append(precision)
    estimates = np.asarray(estimates)
    error = np.std(
        estimates,
        axis=0,
        ddof=1,
    ) / np.sqrt(len(estimates))
    difference = np.abs(np.mean(estimates, axis=0) - target)
    assert np.all(difference < 6.0 * error)


@pytest.mark.parametrize("component", [
    "known",
    "modeled",
    "sample",
])
def test_component_pme_refuses_indefinite_components(component):
    """A cross block with zero variance cannot serve as a covariance B."""
    model = np.eye(2)
    baseline = 0.3 * model
    sample = baseline.copy()
    if "known" == component:
        baseline = 1.3 * model
    elif "modeled" == component:
        baseline = np.array([[0.0, 0.2], [0.2, 0.0]])
    else:
        sample = np.array([[0.0, 0.2], [0.2, 0.0]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        component_precision_expansion(
            analytic=model,
            component_model=baseline,
            component_sample=sample,
            independent_count=5,
        )
