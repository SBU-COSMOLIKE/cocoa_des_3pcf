"""Check the velocity-shear increment of the E-mode shear spectra.

The intrinsic-alignment model of the xi rows is TATT plus one optional
operator, the velocity shear, with amplitude C_t = DES_CT_1 * C_1. Its
terms are computed by two native functions of interface/interface.cpp:
ci.velocity_shear_spectra (four one-loop spectra) and
ci.velocity_shear_power_rows (their Limber projection, added to the
E-mode rows of ci.shear_power_rows).

The component checks install small analytic tables (a smooth linear
power, D = 1/(1 + z), chi = L z/(1 + q z) and two Gaussian-tailed source
curves) in the two-point core, so no CAMB run is needed:

1. the four loop spectra against values FAST-PT returned for the same
   analytic power (reference_velocity_shear_fastpt.json);
2. the projection against a Limber integral written in this file from the
   physical amplitudes, with its own kernels and trapezoid rule;
3. the exact polynomial dependence of each term on its amplitudes;
4. state: a linear power changed through the core's setter alone must
   rebuild the cached spectra and a restored one must restore the bits;
   the thread count must not change a bit;
5. refusals with their diagnostics.

The last test runs EXAMPLE_EVALUATE4 (CAMB, the bispectrum block and the
joint xi + Map3 likelihood) with DES_CT_1 sampled.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_velocity_shear.py
"""

import json
from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
COCOA = PROJECT.parents[1]
REFERENCE = Path(__file__).with_name("reference_velocity_shear_fastpt.json")

# c/H0 [Mpc/h]: converts the h-unit tables to the lensing prefactor.
C_OVER_H0 = 2997.92458
# The fixed CosmoLike IA normalization and redshift pivot (init_IA).
C1_RHO_CRIT = 0.01389
PIVOT_REDSHIFT = 0.62
# Analytic geometry: chi(z) = DISTANCE_SCALE z/(1 + DISTANCE_CURVE z) [Mpc/h].
DISTANCE_SCALE = 3000.0
DISTANCE_CURVE = 0.35
# Width of each source curve n(z) = z^2 exp(-(z/width)^2).
SOURCE_WIDTHS = (
    0.5,
    0.8,
)
# Node counts of the loop spectra in these tests (the joint_shear.yaml
# defaults).
NODES = {
    "nk": 128,
    "nq": 384,
    "nmu": 48,
}
# A TATT point with every amplitude nonzero, and a second one whose
# tidal-torquing and density-weighting amplitudes are large, so their
# products with the velocity shear are a large part of the increment.
IA = {
    "a1": 0.7,
    "eta1": -0.6,
    "a2": -0.4,
    "eta2": 0.9,
    "bta": 0.8,
}
IA_QUADRATIC = {
    "a1": 0.3,
    "eta1": 0.5,
    "a2": 2.0,
    "eta2": -1.0,
    "bta": 2.0,
}
PAIRS = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 1],
    ],
    dtype=np.int32,
)
ELL = np.geomspace(
    start=20.0,
    stop=4000.0,
    num=24,
)


def linear_power(
    k,  # wavenumbers [h/Mpc]
    amplitude=1.0,  # overall factor of the spectrum
):
    """Return the analytic linear power [(Mpc/h)^3] of these tests at z = 0.

    A smooth turnover spectrum: slope 1 at small k and -2.6 at large k.
    """
    return amplitude * 2.0e4 * k / (1.0 + (k / 0.15) ** 2) ** 1.8


def physical_inputs(amplitude=1.0):
    """Build the analytic tables of the two-point core, in h units.

    Arguments:
      amplitude = factor on the linear and nonlinear power (the state test
                  changes it to obtain a different cosmology).
    Returns:
      (parameters, tables): the scalar parameters and the table dictionary
      that native_inputs.two_point_spectra installs.
    """
    wave = np.geomspace(
        start=1.0e-5,
        stop=1.0e3,
        num=1024,
    )
    redshift = np.linspace(
        start=0.0,
        stop=3.0,
        num=301,
    )
    linear = linear_power(k=wave, amplitude=amplitude)
    growth = 1.0 / (1.0 + redshift)
    nonlinear = linear * (1.0 + (wave / 0.4) ** 2) ** 0.2
    sources = np.empty((len(SOURCE_WIDTHS), redshift.size))
    for index, width in enumerate(SOURCE_WIDTHS):
        sources[index] = redshift**2 * np.exp(-((redshift / width) ** 2))
    tables = {
        "k": wave,
        "p_linear": growth[:, None] ** 2 * linear[None, :],
        "p_nonlinear": growth[:, None] ** 2 * nonlinear[None, :],
        "z": redshift,
        "chi": DISTANCE_SCALE * redshift / (1.0 + DISTANCE_CURVE * redshift),
        "growth": growth,
        "sources": sources,
        "omega_m": 0.3,
    }
    parameters = {
        "h": 0.7,
        "omega_b": 0.05,
        "mnu": 0.0,
    }
    return parameters, tables


def install(
    compiled,  # this project's extension module
    ia,  # TATT amplitudes a1, eta1, a2, eta2, bta
    amplitude=1.0,  # factor on the linear power
    integration_accuracy=0,  # level of the core's line-of-sight rule
    threads=1,  # OpenMP workers
):
    """Install the analytic state and the velocity-shear node counts.

    Returns:
      the tables dictionary that was installed.
    """
    from native_inputs import two_point_spectra

    parameters, tables = physical_inputs(amplitude=amplitude)
    two_point_spectra(
        parameters=parameters,
        tables=tables,
        metadata={},
        ia=ia,
        ell=ELL,
        bins=PAIRS,
        core=compiled,
        nbin=len(SOURCE_WIDTHS),
        threads=threads,
        integration_accuracy=integration_accuracy,
    )
    compiled.init_velocity_shear(
        nk=NODES["nk"],
        nq=NODES["nq"],
        nmu=NODES["nmu"],
    )
    return tables


def set_power(
    compiled,  # this project's extension module
    amplitude,  # factor on the linear and nonlinear power
):
    """Send new power tables through the core's cosmology setter alone.

    Nothing else is touched: no init function runs, so the velocity-shear
    spectra can only follow the change through their cache key.
    """
    parameters, tables = physical_inputs(amplitude=amplitude)
    # The core stores [k, z]; Fortran flattening of [z, k] gives that order.
    compiled.set_cosmology(
        omegam=tables["omega_m"],
        H0=100.0 * parameters["h"],
        log10k_2D=np.log10(tables["k"]),
        z_2D=tables["z"],
        lnP_linear=np.log(tables["p_linear"]).flatten(order="F"),
        lnP_nonlinear=np.log(tables["p_nonlinear"]).flatten(order="F"),
        G=tables["growth"] * (1.0 + tables["z"]),
        z_1D=tables["z"],
        chi=tables["chi"],
        omegab=parameters["omega_b"],
        z_G=tables["z"],
        omegan2=0.0,
        lnP_linear_cb=[],
    )


def reversed_integral(
    values,  # samples on a uniform grid
    step,  # grid spacing
):
    """Return the trapezoid integral from each node to the last one."""
    pieces = 0.5 * step * (values[1:] + values[:-1])
    return np.concatenate((np.cumsum(pieces[::-1])[::-1], [0.0]))


def limber_reference(
    spectra,  # dictionary of ci.velocity_shear_spectra
    ia,  # TATT amplitudes a1, eta1, a2, eta2, bta
    ct,  # velocity-shear amplitude in units of C_1
    omega_m,  # matter density today
):
    """Project the velocity-shear terms with kernels written in this file.

    The physical amplitudes (Blazek et al. 2019 conventions, as in the Map3
    model) with r = (1 + z)/(1 + z_pivot) and D = 1/(1 + z):

      C_1 = -a1 r^eta1 C1rho Omega_m / D
      C_2 = 5 a2 r^eta2 C1rho Omega_m / D^2
      C_t = ct C_1

    and, per unit comoving distance, the lensing weight W and the source
    weight S = n(z) dz/dchi of each bin,

      Delta C_ell(i, j) = F_ell int dchi/chi^2 D^4 [
            (W_i S_j + W_j S_i) C_t X
          + S_i S_j ( 2 C_1 C_t X + 2 b_TA C_1 C_t P_0EtE
                      + 2 C_2 C_t P_E2tE + C_t^2 P_tEtE ) ],

    each spectrum read at k = (ell + 1/2)/chi and F_ell the curved-sky
    factor ell (ell-1) (ell+1) (ell+2)/(ell + 1/2)^4. The integral is a
    trapezoid sum over 6001 redshifts; the lensing weight is a cumulative
    trapezoid sum on the same grid.

    Returns:
      Delta C_ell [3, nell] for the pairs (0, 0), (0, 1), (1, 1).
    """
    redshift = np.linspace(
        start=1.0e-4,
        stop=3.0,
        num=6001,
    )
    step = redshift[1] - redshift[0]
    trapezoid = np.full(redshift.size, step)
    trapezoid[[0, -1]] = 0.5 * step
    chi = DISTANCE_SCALE * redshift / (1.0 + DISTANCE_CURVE * redshift)
    dchi_dz = DISTANCE_SCALE / (1.0 + DISTANCE_CURVE * redshift) ** 2
    growth = 1.0 / (1.0 + redshift)

    source_weight = []
    lensing_weight = []
    for width in SOURCE_WIDTHS:
        density = redshift**2 * np.exp(-((redshift / width) ** 2))
        density /= np.sum(trapezoid * density)
        # g(z) = int_z dz' n(z') (1 - chi(z)/chi(z')), from two reversed
        # cumulative sums.
        efficiency = (
            reversed_integral(values=density, step=step)
            - chi * reversed_integral(values=density / chi, step=step))
        lensing_weight.append(
            1.5 * omega_m * (1.0 + redshift) * chi * efficiency / C_OVER_H0**2)
        source_weight.append(density / dchi_dz)

    ratio = (1.0 + redshift) / (1.0 + PIVOT_REDSHIFT)
    c1 = -ia["a1"] * ratio ** ia["eta1"] * C1_RHO_CRIT * omega_m / growth
    c2 = 5.0 * ia["a2"] * ratio ** ia["eta2"] * C1_RHO_CRIT * omega_m / growth**2
    c_t = ct * c1
    measure = trapezoid * dchi_dz / chi**2 * growth**4

    log_k = np.log(spectra["k"])
    result = np.empty((3, ELL.size))
    for row, (first, second) in enumerate(PAIRS):
        lensing = (lensing_weight[first] * source_weight[second]
                   + lensing_weight[second] * source_weight[first])
        shapes = source_weight[first] * source_weight[second]
        weights = {
            "X": lensing * c_t + shapes * 2.0 * c1 * c_t,
            "P_0EtE": shapes * 2.0 * ia["bta"] * c1 * c_t,
            "P_E2tE": shapes * 2.0 * c2 * c_t,
            "P_tEtE": shapes * c_t**2,
        }
        for index, ell in enumerate(ELL):
            wave = (ell + 0.5) / chi
            total = 0.0
            for name, weight in weights.items():
                values = np.interp(
                    np.log(wave),
                    log_k,
                    spectra[name],
                    left=0.0,
                    right=0.0,
                )
                total += np.sum(measure * weight * values)
            factor = (ell * (ell - 1.0) * (ell + 1.0) * (ell + 2.0)
                      / (ell + 0.5) ** 4)
            result[row, index] = factor * total
    return result


def increment(
    compiled,  # this project's extension module
    ct,  # velocity-shear amplitude in units of C_1
):
    """Return a copy of the native increment [3, nell] at the installed state."""
    return np.array(
        compiled.velocity_shear_power_rows(
            ell=ELL,
            bins=PAIRS,
            ct=ct,
        ),
        copy=True,
    )


def test_loop_spectra_match_fastpt(compiled):
    """The four spectra equal FAST-PT's for the same analytic linear power.

    The reference file holds FAST-PT's IA_ct outputs P_0EtE, P_E2tE and
    P_tEtE, and X assembled from FAST-PT pieces: P_0tE = -(8/7) D22 + 4 X13
    and J_2 = 4 mix_B - (4/3) ta_dE2 = (15/2) X13 give
    X = (P_0tE - (8/15) J_2)/2 + (2/15) J_2. The comparison is relative
    at each of the 13 wavenumbers from 0.01 to 3 h/Mpc (no reference value
    lies at a sign change), so the low-k tails count as much as the peaks.
    """
    reference = json.loads(REFERENCE.read_text())
    install(compiled=compiled, ia=IA)
    spectra = compiled.velocity_shear_spectra()
    assert set(spectra) == {
        "k",
        "X",
        "P_0EtE",
        "P_E2tE",
        "P_tEtE",
    }
    wave = np.array(reference["k"])
    assert spectra["k"][0] < wave[0] and wave[-1] < spectra["k"][-1]
    for name in (
        "X",
        "P_0EtE",
        "P_E2tE",
        "P_tEtE",
    ):
        expected = np.array(reference[name])
        actual = np.interp(
            np.log(wave),
            np.log(spectra["k"]),
            spectra[name],
        )
        assert np.all(np.isfinite(actual))
        difference = np.max(np.abs(actual / expected - 1.0))
        assert difference < 1.0e-3, (name, difference)


@pytest.mark.parametrize("ia", [
    IA,
    IA_QUADRATIC,
])
@pytest.mark.parametrize("ct", [
    2.5,
    -1.0,
])
def test_projection_matches_independent_limber(compiled, ia, ct):
    """The native projection equals the Limber integral of this file.

    The native side uses the core's line-of-sight rule at its default
    level (96 Gauss-Legendre nodes); the reference uses 6001 trapezoid
    nodes and its own kernels and amplitudes, written with the physical
    signs (C_1 negative for a1 > 0), not the core's. It reads the same
    four spectra, so this test checks the projection (kernels, amplitudes,
    signs, factors and the line-of-sight rule), not the spectra.
    """
    tables = install(compiled=compiled, ia=ia)
    expected = limber_reference(
        spectra=compiled.velocity_shear_spectra(),
        ia=ia,
        ct=ct,
        omega_m=tables["omega_m"],
    )
    actual = increment(compiled=compiled, ct=ct)
    assert np.all(np.isfinite(actual)) and np.any(0.0 != actual)
    scale = np.max(np.abs(expected), axis=1, keepdims=True)
    assert np.max(np.abs(actual - expected) / scale) < 3.0e-4


def test_each_term_has_its_amplitude_dependence(compiled):
    """ct, b_TA and a2 enter as the operator products say.

    Each partner operator (density, tidal field, density-weighted tidal
    field, tidal torquing) multiplies the velocity shear once, and the
    velocity shear multiplies itself once:

      Delta(ct) = ct L + ct^2 Q                 (exactly quadratic in ct)
      L(a2, bta) = L0 + bta Lb + a2 La          (linear in bta and in a2)
      Q does not depend on a2 or bta.

    ct = 1 and ct = -1 fix L and Q; ct = 3 must fall on the same parabola.
    """
    def terms(ia):
        install(compiled=compiled, ia=ia)
        plus = increment(compiled=compiled, ct=1.0)
        minus = increment(compiled=compiled, ct=-1.0)
        linear = 0.5 * (plus - minus)
        quadratic = 0.5 * (plus + minus)
        third = increment(compiled=compiled, ct=3.0)
        scale = np.max(np.abs(third))
        np.testing.assert_allclose(
            third,
            3.0 * linear + 9.0 * quadratic,
            rtol=0.0,
            atol=1.0e-12 * scale,
        )
        return linear, quadratic

    base = dict(IA, a2=0.0, bta=0.0)
    linear0, quadratic0 = terms(ia=base)
    linear_b1, quadratic_b1 = terms(ia=dict(base, bta=1.0))
    linear_b2, quadratic_b2 = terms(ia=dict(base, bta=2.0))
    linear_a1, quadratic_a1 = terms(ia=dict(base, a2=1.0))
    linear_a2, quadratic_a2 = terms(ia=dict(base, a2=2.0))
    linear_ab, _ = terms(ia=dict(base, a2=1.0, bta=1.0))

    scale = np.max(np.abs(linear0))
    atol = 1.0e-12 * scale
    # Each partner term is present ...
    assert np.max(np.abs(linear_b1 - linear0)) > 1.0e-3 * scale
    assert np.max(np.abs(linear_a1 - linear0)) > 1.0e-3 * scale
    assert np.max(np.abs(quadratic0)) > 1.0e-4 * scale
    # ... linear in its amplitude, and additive.
    np.testing.assert_allclose(
        linear_b2 - linear0,
        2.0 * (linear_b1 - linear0),
        rtol=0.0,
        atol=atol,
    )
    np.testing.assert_allclose(
        linear_a2 - linear0,
        2.0 * (linear_a1 - linear0),
        rtol=0.0,
        atol=atol,
    )
    np.testing.assert_allclose(
        linear_ab,
        linear_b1 + linear_a1 - linear0,
        rtol=0.0,
        atol=atol,
    )
    for quadratic in (
        quadratic_b1,
        quadratic_b2,
        quadratic_a1,
        quadratic_a2,
    ):
        np.testing.assert_allclose(
            quadratic,
            quadratic0,
            rtol=0.0,
            atol=atol,
        )

    # NLA plus velocity shear: every term carries C_1, so the increment
    # vanishes with a1 and no other amplitude can restore it.
    install(compiled=compiled, ia=dict(IA, a1=0.0))
    assert not np.any(increment(compiled=compiled, ct=2.5))


def test_zero_amplitude_and_repeated_pairs(compiled):
    """ct = 0 returns exact zeros; (i, j) and (j, i) rows are the same row."""
    install(compiled=compiled, ia=IA)
    assert not np.any(increment(compiled=compiled, ct=0.0))
    rows = np.array(
        compiled.velocity_shear_power_rows(
            ell=ELL,
            bins=np.array(
                [
                    [1, 0],
                    [0, 1],
                    [1, 1],
                    [0, 1],
                ],
                dtype=np.int32,
            ),
            ct=2.5,
        ),
    )
    expected = increment(compiled=compiled, ct=2.5)
    np.testing.assert_array_equal(rows[0], expected[1])
    np.testing.assert_array_equal(rows[1], expected[1])
    np.testing.assert_array_equal(rows[2], expected[2])
    np.testing.assert_array_equal(rows[3], expected[1])
    assert not np.array_equal(expected[0], expected[1])


def test_changed_power_rebuilds_and_restored_power_restores(compiled):
    """The cached loop spectra follow the linear power: A, B, A.

    The spectra are cached on the core's cosmology key. After the first
    evaluation only the core's cosmology setter runs (set_power), so a
    cache that ignored the key would keep A's spectra. B doubles the
    linear power: every loop spectrum must grow fourfold. Returning to A
    the same way must restore every bit of the increment.
    """
    install(compiled=compiled, ia=IA)
    first = increment(compiled=compiled, ct=2.5)
    first_spectrum = np.array(compiled.velocity_shear_spectra()["P_tEtE"])

    set_power(compiled=compiled, amplitude=2.0)
    second = increment(compiled=compiled, ct=2.5)
    second_spectrum = np.array(compiled.velocity_shear_spectra()["P_tEtE"])
    np.testing.assert_allclose(
        second_spectrum,
        4.0 * first_spectrum,
        rtol=1.0e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        second,
        4.0 * first,
        rtol=0.0,
        atol=1.0e-12 * np.max(np.abs(first)),
    )

    set_power(compiled=compiled, amplitude=1.0)
    restored = increment(compiled=compiled, ct=2.5)
    np.testing.assert_array_equal(
        restored.view(np.uint64),
        first.view(np.uint64),
    )


def test_replace_only_nonlinear_power(compiled):
    """Baryonic feedback replaces the nonlinear spectrum after setup.

    The same redshift and log-k columns used by set_cosmology must also
    be accepted on this route. Restoring the unmodified table should
    restore every shear spectrum, including its cached values.
    """
    tables = install(compiled=compiled, ia=IA)
    logk = np.log10(tables["k"])
    z = tables["z"]
    log_power = np.log(tables["p_nonlinear"]).flatten(order="F")

    first, _ = compiled.shear_power_rows(ell=ELL, bins=PAIRS)
    compiled.set_non_linear_power_spectrum(
        log10k=logk, z=z, lnP=log_power + np.log(1.05),
    )
    changed, _ = compiled.shear_power_rows(ell=ELL, bins=PAIRS)
    assert np.isfinite(changed).all()
    assert not np.array_equal(changed, first)

    # A matrix cannot stand in for the flattened column.
    with pytest.raises(ValueError, match="lnP must be one-dimensional"):
        compiled.set_non_linear_power_spectrum(
            log10k=logk, z=z, lnP=log_power.reshape(-1, 1),
        )
    with pytest.raises(TypeError):
        compiled.set_non_linear_power_spectrum(
            log10k=None, z=z, lnP=log_power,
        )
    compiled.set_non_linear_power_spectrum(log10k=logk, z=z, lnP=log_power)
    restored, _ = compiled.shear_power_rows(ell=ELL, bins=PAIRS)
    assert first.tobytes() == restored.tobytes()


def test_thread_count_does_not_change_a_bit(compiled):
    """One, two, three and four workers return the same float64 bits."""
    results = []
    for threads in (
        1,
        2,
        3,
        4,
    ):
        install(
            compiled=compiled,
            ia=IA,
            threads=threads,
        )
        results.append(increment(compiled=compiled, ct=2.5))
    compiled.set_omp_threads(n=1)
    for result in results[1:]:
        np.testing.assert_array_equal(
            result.view(np.uint64),
            results[0].view(np.uint64),
        )


def test_invalid_calls_are_refused(compiled):
    """Bad node counts, shapes, bins, multipoles, amplitudes and models raise."""
    install(compiled=compiled, ia=IA)
    for name, count in (
        ("nk", 15),
        ("nq", 31),
        ("nmu", 7),
        ("nk", 65537),
        ("nq", 65537),
        ("nmu", 65537),
    ):
        nodes = dict(NODES)
        nodes[name] = count
        with pytest.raises(ValueError, match="init_velocity_shear"):
            compiled.init_velocity_shear(
                nk=nodes["nk"],
                nq=nodes["nq"],
                nmu=nodes["nmu"],
            )
    # A refused setting leaves the accepted one in place.
    assert np.any(increment(compiled=compiled, ct=2.5))

    valid = {
        "ell": ELL,
        "bins": PAIRS,
        "ct": 2.5,
    }
    outside = "outside the current sample"
    cases = (
        (dict(valid, ct=np.nan), "ct must be finite"),
        (dict(valid, ct=np.inf), "ct must be finite"),
        (dict(valid, bins=np.array([[0, 2]], dtype=np.int32)), outside),
        (dict(valid, bins=np.array([[-1, 0]], dtype=np.int32)), outside),
        (dict(valid, bins=np.array([0, 1], dtype=np.int32)), r"\[row,2\]"),
        (dict(valid, bins=np.empty((0, 2), dtype=np.int32)), r"\[row,2\]"),
        (dict(valid, ell=np.empty(0)), "nonempty one-dimensional"),
        (dict(valid, ell=ELL.reshape(2, -1)), "nonempty one-dimensional"),
        (dict(valid, ell=np.array([10.0, np.nan])), "larger than -1/2"),
        (dict(valid, ell=np.array([-0.5, 10.0])), "larger than -1/2"),
    )
    for arguments, message in cases:
        with pytest.raises(ValueError, match=message):
            compiled.velocity_shear_power_rows(
                ell=arguments["ell"],
                bins=arguments["bins"],
                ct=arguments["ct"],
            )

    # The term extends the TATT integrand only: the NLA selector (which
    # this project never sets; NLA here is TATT with a2 = bta = 0) and the
    # halo-model branch are refused. Each selector is restored afterwards.
    compiled.init_IA(
        ia_model=0,
        ia_redshift_evolution=3,
        ia_code=0,
    )
    with pytest.raises(ValueError, match="extends TATT"):
        increment(compiled=compiled, ct=2.5)
    compiled.init_IA(
        ia_model=1,
        ia_redshift_evolution=3,
        ia_code=0,
    )
    compiled.init_include_halo_IA(include_halo_IA=1)
    with pytest.raises(ValueError, match="halo-model IA"):
        increment(compiled=compiled, ct=2.5)
    compiled.init_include_halo_IA(include_halo_IA=0)
    assert np.any(increment(compiled=compiled, ct=2.5))


def test_call_before_initialization_is_refused():
    """A fresh process refuses calls before the settings and the power exist.

    Both functions refuse before init_velocity_shear; after it, the
    spectra are refused while no linear power is installed.
    """
    code = (
        "import shared_test_units.worker_process\n"
        "import numpy as np\n"
        "import cosmolike_des_3pcf_interface as ci\n"
        "for call in (\n"
        "    lambda: ci.velocity_shear_spectra(),\n"
        "    lambda: ci.velocity_shear_power_rows(\n"
        "        ell=np.array([10.0]),\n"
        "        bins=np.array([[0, 0]], dtype=np.int32),\n"
        "        ct=1.0,\n"
        "    ),\n"
        "):\n"
        "    try:\n"
        "        call()\n"
        "    except ValueError as error:\n"
        "        assert 'call init_velocity_shear first' in str(error), error\n"
        "    else:\n"
        "        raise SystemExit('no refusal')\n"
        "ci.init_velocity_shear(\n"
        "    nk=16,\n"
        "    nq=32,\n"
        "    nmu=8,\n"
        ")\n"
        "try:\n"
        "    ci.velocity_shear_spectra()\n"
        "except ValueError as error:\n"
        "    assert 'linear power is not installed' in str(error), error\n"
        "else:\n"
        "    raise SystemExit('no refusal without a linear power')\n"
        "print('refused three times')\n"
    )
    completed = run_worker(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stderr
    assert "refused three times" in completed.stdout


def test_one_parameter_moves_both_statistics():
    """DES_CT_1 through Cobaya: xi is quadratic in it, Map3 linear.

    EXAMPLE_EVALUATE4 (TATT) with DES_CT_1 sampled, at ct = 3, 2, 1, 0.
    The xi rows receive the one-loop terms (linear and quadratic in ct),
    so their third difference vanishes; the Map3 rows receive one
    tree-level vertex, so their second difference vanishes. Both must
    move. At ct = 0 the xi rows must equal, bit for bit, the transform of
    the core's own spectra: the increment adds nothing there.
    """
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    import cosmolike_des_3pcf_interface as ci

    info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE4.yaml"))
    point = dict(info["sampler"]["evaluate"]["override"])
    info.pop("sampler")
    info.pop("output")
    info["theory"]["camb"]["path"] = str(COCOA / "external_modules/code/CAMB")
    info["params"]["DES_CT_1"] = {
        "prior": {
            "min": -10.0,
            "max": 10.0,
        },
    }

    vectors = {}
    with get_model(info_or_yaml_or_file=info) as model:
        likelihood = model.likelihood["des_3pcf.joint_shear"]
        assert "DES_CT_1" in model.parameterization.sampled_params()
        for ct in (
            3.0,
            2.0,
            1.0,
            0.0,
        ):
            model.logposterior(
                params_values=dict(point, DES_CT_1=ct),
                cached=False,
            )
            vectors[ct] = np.array(likelihood.last_datavector, copy=True)
        xi = np.array(likelihood.xi_indices, copy=True)
        map3 = np.array(likelihood.map_indices, copy=True)

        # The native state still holds the ct = 0 point.
        bins = np.ascontiguousarray(
            likelihood.xi_rows.bins[:, :2],
            dtype=np.int32,
        )
        even, odd = ci.shear_power_rows(
            ell=likelihood.xi_ell,
            bins=bins,
        )
        plain = ci.production.xi_from_power(
            ell=likelihood.xi_ell,
            dell=likelihood.xi_dell,
            theta=likelihood.xi_theta,
            theta_weight=likelihood.xi_weight,
            sign=likelihood.xi_sign,
            bins=bins,
            spectra_e=even,
            spectra_b=odd,
            calibration=likelihood.calibration,
        )

    assert 0 < xi.size and 0 < map3.size
    np.testing.assert_array_equal(
        vectors[0.0][xi].view(np.uint64),
        np.asarray(plain).view(np.uint64),
    )

    first = vectors[1.0] - vectors[0.0]
    second = vectors[2.0] - 2.0 * vectors[1.0] + vectors[0.0]
    third = vectors[3.0] - 3.0 * vectors[2.0] + 3.0 * vectors[1.0] - vectors[0.0]
    xi_scale = np.max(np.abs(first[xi]))
    map3_scale = np.max(np.abs(first[map3]))
    # Both statistics respond ...
    assert xi_scale > 1.0e-3 * np.max(np.abs(vectors[0.0][xi]))
    assert map3_scale > 1.0e-4 * np.max(np.abs(vectors[0.0][map3]))
    # ... xi with a quadratic term and no cubic one, Map3 linearly.
    assert np.max(np.abs(second[xi])) > 1.0e-3 * xi_scale
    assert np.max(np.abs(third[xi])) < 1.0e-9 * xi_scale
    assert np.max(np.abs(second[map3])) < 1.0e-8 * map3_scale
