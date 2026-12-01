"""Print and check the covariance factors of the project README's table.

The covariance-factor table of the project README (README.md) gives, for
N_s = 796 simulations and n_p = 15 sampled parameters, the variance
factors of four data vectors.
finite_simulation_factors (likelihood/compression.py) computes them; this
test prints the table and checks every value at three decimals. It also
checks that the function's Percival exponent equals the one the compiled
likelihood builds, and that its Percival factor is the variance of the
Percival posterior, by direct numerical integration on a small linear toy.
"""

import numpy as np
import pytest
from scipy.integrate import dblquad, quad

from cobaya.likelihoods.des_3pcf.compression import finite_simulation_factors


SIMULATIONS = 796
PARAMETERS = 15

# The covariance-factor table, row by row, at three decimals: data
# vector, n_d, Hartlap alpha, Dodelson-Schneider, then the Percival
# posterior variance (in units of F_S^-1) noise-free and noisy. The noisy
# column takes chi2_min = (n_d - n_p) / alpha.
README_TABLE = (
    ("xi, MOPED (published)", 16, 0.979, 1.001, 1.001, 1.003),
    ("joint, MOPED (published fiducial)", 96, 0.878, 1.116, 1.116, 1.246),
    ("xi, all rows (these forecasts)", 400, 0.496, 1.980, 1.977, 3.909),
    ("joint, all rows (these forecasts)", 480, 0.395, 2.486, 2.481, 6.155),
)

# The README's Percival section for case 1 (n_d = 96) and without the
# MOPED compression (n_d = 307): the exponent m, the curvature scaling
# (N_s - 1) / m of the log-likelihood at a noise-free best fit, and the
# noise-free posterior variance (N_s - 1) / (m - n_p - 2), the last two
# at three decimals.
README_EXPONENTS = ((96, 729, 1.090, 1.116), (307, 514, 1.547, 1.600))


def noisy_chi2(size):
    """Return the expected best-fit chi2 (n_d - n_p) / alpha of the README."""
    noise_free = finite_simulation_factors(
        simulations=SIMULATIONS, size=size, parameters=PARAMETERS, chi2_min=0.0)
    return (size - PARAMETERS) / noise_free["hartlap"]


def test_readme_covariance_factor_table():
    """Every value of the README table equals the formula at its precision."""
    print()
    print(f"N_s = {SIMULATIONS}, n_p = {PARAMETERS}")
    print(f"{'data vector':36s} {'n_d':>4s} {'Hartlap':>8s} {'D-S':>6s} "
          f"{'P free':>7s} {'P noisy':>8s}")
    for name, size, hartlap, dodelson, free, noisy in README_TABLE:
        factors = finite_simulation_factors(
            simulations=SIMULATIONS, size=size, parameters=PARAMETERS,
            chi2_min=noisy_chi2(size))
        print(f"{name:36s} {size:4d} {factors['hartlap']:8.3f} "
              f"{factors['dodelson_schneider']:6.3f} "
              f"{factors['percival_noise_free']:7.3f} {factors['percival']:8.3f}")
        assert round(factors["hartlap"], 3) == hartlap
        assert round(factors["dodelson_schneider"], 3) == dodelson
        assert round(factors["percival_noise_free"], 3) == free
        assert round(factors["percival"], 3) == noisy


def test_readme_percival_exponents():
    """The README's m, curvature scaling and posterior variance, n_d = 96 and 307."""
    for size, exponent, curvature, variance in README_EXPONENTS:
        factors = finite_simulation_factors(
            simulations=SIMULATIONS, size=size, parameters=PARAMETERS, chi2_min=0.0)
        m = factors["percival_exponent"]
        scaling = (SIMULATIONS - 1) / m
        print(f"n_d = {size}: m = {m:.2f}, (N_s - 1)/m = {scaling:.3f}, "
              f"(N_s - 1)/(m - n_p - 2) = {factors['percival_noise_free']:.3f}")
        assert round(m) == exponent
        assert round(scaling, 3) == curvature
        assert round(factors["percival_noise_free"], 3) == variance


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
        simulations=simulations, size=size, parameters=parameters,
        chi2_min=chi2_min)["percival_exponent"]

    def density(offset):
        """Unnormalized posterior at theta = best + offset."""
        difference = data - design @ (best + offset)
        chi2 = difference @ precision @ difference
        return (1.0 + chi2 / (simulations - 1.0)) ** (-0.5 * exponent)

    def line_moment(power):
        """Integral of u^power times the density over the line (n_p = 1)."""
        def integrand(u):
            return u ** power * density(np.array([u]))
        return quad(integrand, -np.inf, np.inf, epsabs=0.0, epsrel=1.0e-11)[0]

    def plane_moment(power_u, power_v):
        """Integral of u^power_u v^power_v times the density (n_p = 2)."""
        def integrand(v, u):
            return u ** power_u * v ** power_v * density(np.array([u, v]))
        return dblquad(integrand, -np.inf, np.inf, -np.inf, np.inf,
                       epsabs=0.0, epsrel=1.0e-9)[0]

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
    return integrated, inverse_fisher, chi2_min, simulations, size


@pytest.mark.parametrize("parameters", [1, 2])
def test_percival_factor_is_the_posterior_variance(parameters):
    """The numerically integrated posterior covariance is percival * F_S^-1."""
    integrated, inverse_fisher, chi2_min, simulations, size = (
        toy_posterior_covariance(parameters=parameters))
    factors = finite_simulation_factors(
        simulations=simulations, size=size, parameters=parameters,
        chi2_min=chi2_min)
    predicted = factors["percival"] * inverse_fisher
    print(f"n_p = {parameters}: m = {factors['percival_exponent']:.4f}, "
          f"chi2_min = {chi2_min:.4f}, integrated / F_S^-1 = "
          f"{integrated[0, 0] / inverse_fisher[0, 0]:.6f}, "
          f"percival = {factors['percival']:.6f}")
    np.testing.assert_allclose(integrated, predicted, rtol=1.0e-6, atol=0.0)


@pytest.mark.parametrize("size", [16, 96, 400])
def test_exponent_equals_the_compiled_likelihood(compiled, size):
    """The function's m equals ci.get_joint_exponent for the same counts."""
    compiled.init_joint_data(
        data=np.zeros(size), covariance=np.eye(size),
        indices=np.arange(size, dtype=np.int32), compression=np.empty((0, 0)),
        mock_count=SIMULATIONS, parameter_count=PARAMETERS)
    factors = finite_simulation_factors(
        simulations=SIMULATIONS, size=size, parameters=PARAMETERS, chi2_min=0.0)
    assert factors["percival_exponent"] == compiled.get_joint_exponent()


def test_all_joint_rows_have_no_normalized_percival_density(compiled):
    """For the 480 joint rows m < n_d, and the compiled likelihood refuses.

    The README table still quotes the Percival factors of this row; they
    use the same formula for m, but no normalized t-distribution exists.
    """
    size = 480
    factors = finite_simulation_factors(
        simulations=SIMULATIONS, size=size, parameters=PARAMETERS, chi2_min=0.0)
    assert factors["percival_exponent"] < size
    with pytest.raises(ValueError, match="m>Nd"):
        compiled.init_joint_data(
            data=np.zeros(size), covariance=np.eye(size),
            indices=np.arange(size, dtype=np.int32), compression=np.empty((0, 0)),
            mock_count=SIMULATIONS, parameter_count=PARAMETERS)


@pytest.mark.parametrize("arguments, message", [
    (dict(simulations=796, size=16, parameters=0, chi2_min=0.0), "positive integers"),
    (dict(simulations=796.5, size=16, parameters=15, chi2_min=0.0), "positive integers"),
    (dict(simulations=796, size=16, parameters=17, chi2_min=0.0), "n_p <= n_d"),
    (dict(simulations=500, size=496, parameters=15, chi2_min=0.0), "N_s > n_d \\+ 4"),
    (dict(simulations=796, size=16, parameters=15, chi2_min=-1.0), "nonnegative"),
    (dict(simulations=796, size=16, parameters=15, chi2_min=np.nan), "finite"),
])
def test_invalid_counts_are_refused(arguments, message):
    """Each invalid argument raises a message naming it."""
    with pytest.raises(ValueError, match=message):
        finite_simulation_factors(**arguments)


@pytest.mark.parametrize("size", (16, 96, 400, 480))
def test_print_mean_inverse_fisher_factor(size):
    """Print the Wishart mean of F_S^-1 next to Hartlap's alpha.

    Hartlap's alpha removes the bias of the precision matrix; the
    variance read from the inverse of the plain Fisher matrix F_S is
    biased by (N_s - n_d + n_p - 1) / (N_s - 1) instead.
    """
    factors = finite_simulation_factors(
        simulations=SIMULATIONS, size=size, parameters=PARAMETERS, chi2_min=0.0)
    expected = (SIMULATIONS - size + PARAMETERS - 1.0) / (SIMULATIONS - 1.0)
    print(f"n_d = {size}: alpha = {factors['hartlap']:.3f}, "
          f"<F_S^-1> / F_Sigma^-1 = {factors['inverse_fisher']:.3f}")
    assert factors["inverse_fisher"] == pytest.approx(expected, rel=1e-15), (
        f"inverse_fisher = {factors['inverse_fisher']}, formula gives {expected}")


def test_mean_inverse_fisher_factor_matches_wishart_draws():
    """Average F_S^-1 over Wishart draws of S for a small linear model.

    S is the sample covariance of N_s Gaussian vectors with covariance
    Sigma; F_S = D^T S^-1 D for a fixed design matrix D. The mean of F_S^-1
    over many draws must equal inverse_fisher times F_Sigma^-1, and must
    differ from alpha times it.
    """
    rng = np.random.default_rng(seed=5)
    simulations, size, parameters, draws = 40, 12, 2, 20000
    design = rng.normal(size=(size, parameters))
    root = rng.normal(size=(size, size))
    sigma = root @ root.T + size * np.eye(size)
    chol = np.linalg.cholesky(sigma)
    fisher_true_inverse = np.linalg.inv(design.T @ np.linalg.solve(sigma, design))
    total = np.zeros((parameters, parameters))
    for _ in range(draws):
        samples = rng.normal(size=(simulations, size)) @ chol.T
        estimate = np.cov(samples, rowvar=False)
        total += np.linalg.inv(design.T @ np.linalg.solve(estimate, design))
    ratio = np.trace(total / draws) / np.trace(fisher_true_inverse)
    factors = finite_simulation_factors(
        simulations=simulations, size=size, parameters=parameters, chi2_min=0.0)
    assert ratio == pytest.approx(factors["inverse_fisher"], rel=0.01), (
        f"Wishart mean ratio {ratio:.4f}, formula {factors['inverse_fisher']:.4f}")
    assert abs(ratio - factors["hartlap"]) > 0.03, (
        f"Wishart mean ratio {ratio:.4f} is close to alpha "
        f"{factors['hartlap']:.4f}; the test cannot tell the two apart")
