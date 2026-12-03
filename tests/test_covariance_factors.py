"""Print and check the covariance factors of the project README's table.

The covariance-factor table of the project README (README.md) gives, for
N_s = 796 simulations and n_p = 15 sampled parameters, the variance
factors of four data vectors, all in units of F_Sigma^-1, the inverse
Fisher matrix of the exact covariance. finite_simulation_factors
(likelihood/compression.py) computes them; this test prints the table and
checks every value at three decimals. It checks each formula against a
seeded Monte Carlo of the linear Gaussian model with a Wishart sample
covariance, the Percival exponent against the compiled likelihood, and
the Percival posterior variance at given data and S by direct numerical
integration on a small linear toy.
"""

import numpy as np
import pytest
from scipy.integrate import dblquad, quad

from cobaya.likelihoods.des_3pcf.compression import finite_simulation_factors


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
    if parameters == 1:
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
        assert abs(measured / alternative - 1.0) > 0.03, (
            f"{name}: the Monte Carlo cannot tell the formula from {alternative}")
