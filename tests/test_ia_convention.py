"""One amplitude convention for the xi rows and the Map3 rows.

The sampled TATT amplitudes follow Blazek et al. (arXiv:1708.09247) and
Gomes et al. (arXiv:2601.09133): the intrinsic shape is

  gamma^I_ij = C_1 s_ij + C_1delta (delta s_ij)
             + C_2 (s_ik s_kj - delta_ij s^2/3) + C_t t_ij

with C_1 = -A_1 ((1+z)/1.62)^eta_1 0.01389 Omega_m / D(z),
C_2 = 5 A_2 ((1+z)/1.62)^eta_2 0.01389 Omega_m / D(z)^2,
C_1delta = b_TA C_1 and C_t = DES_CT_1 C_1. The two-point code uses
exactly these. This file checks that the Map3 model, fed the likelihood's
own IA record, returns the tree-level IA bispectra that Gomes et al.
derive from the same expansion (their Eqs. 51, 52, 56 and 62 to 64), and
that the xi rows receive the same DES_CT_1.

Their Eq. 62 reads
B^VS_ddE = -(4/7) C_t (1 - (k1hat.k2hat)^2) P_L(k1) P_L(k2).

The formulas below are typed from the paper; nothing in them comes from
the code under test except the power spectrum P(k, z) they multiply.
"""

from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
COCOA = PROJECT.parents[1]

C1_RHO_CRIT = 0.01389  # C_1-bar rho_crit of the production convention
Z_PIVOT = 0.62


def paper_bispectra(
    sides,  # (k1, k2, k3) in h/Mpc
    power,  # (P(k1), P(k2), P(k3)) at the triangle's redshift
    c1,  # C_1 at that redshift
    c2,  # C_2
    c1d,  # C_1delta = b_TA C_1
    ct,  # C_t
):
    """Second-order IA bispectra of one triangle, from the paper.

    Arguments:
      sides           = (k1, k2, k3) in h/Mpc with k1 + k2 + k3 = 0; the
                        shear is measured in the frame whose x axis is
                        along k3.
      power           = (P(k1), P(k2), P(k3)), the IA power at that
                        redshift.
      c1, c2, c1d, ct = C_1, C_2, C_1delta and C_t at that redshift.
    Returns:
      dictionary: "ddE" (Eq. 51 without its C_1 B_tree term, plus
      Eq. 62), "dEE" (Eq. 52 without its matter term, plus Eq. 63) and
      "EEE" (Eq. 56 without its matter term, plus Eq. 64).
    """
    k1, k2, k3 = sides
    p1, p2, p3 = power
    # Unit vectors of k1 and k2 with k3 along +x; mu_ab = cosine between
    # sides a and b.
    x1 = (k2**2 - k1**2 - k3**2) / (2.0 * k1 * k3)
    x2 = (k1**2 - k2**2 - k3**2) / (2.0 * k2 * k3)
    y1 = np.sqrt(1.0 - x1**2)
    y2 = -np.sqrt(1.0 - x2**2)
    mu12 = x1 * x2 + y1 * y2
    mu13 = x1
    mu23 = x2
    sigma = x1**2 - y1**2 + x2**2 - y2**2

    # Eq. 51 (second-order part) and Eq. 62.
    dde = (
        c2 * p1 * p2 * (mu12 * (x1 * x2 - y1 * y2) - sigma / 6.0)
        + c1d * p1 * p2 * sigma
        - (4.0 / 7.0) * ct * p1 * p2 * (1.0 - mu12**2)
    )

    # Eqs. 53 to 55 and 57: U, V, W(k1, k2, k3), W(k2, k1, k3),
    # T(k1, k2, k3) and T(k2, k1, k3).
    u = (k3**2 - (k1**2 + k2**2) * (1.0 - mu12**2)) / (2.0 * k3**2)
    v = -mu13 / (2.0 * k3) * (k2 * mu12 + 2.0 * k1 * mu12**2 - k1)
    w12 = -(mu12**2 * (k1**2 + k3**2) - k1**2) / (2.0 * k3**2)
    w21 = -(mu12**2 * (k2**2 + k3**2) - k2**2) / (2.0 * k3**2)
    t12 = -2.0 * k3 * mu13 * (k2 * mu12 + k1 * (2.0 * mu12**2 - 1.0)) / (8.0 * k3**2)
    t21 = -2.0 * k3 * mu23 * (k1 * mu12 + k2 * (2.0 * mu12**2 - 1.0)) / (8.0 * k3**2)

    # Eq. 52 (second-order part) and Eq. 63.
    dee = (
        (4.0 / 3.0) * c1 * c2 * u * p1 * p2
        + 4.0 * c1 * c2 * (v + (2.0 / 3.0) * w12) * p1 * p3
        + 4.0 * c1 * c1d * u * p1 * p2
        - 4.0 * c1 * c1d * w12 * p1 * p3
        - (4.0 / 7.0) * c1 * ct * (
            p1 * p2 * (1.0 - mu12**2)
            + p1 * p3 * (1.0 - mu13**2)
        )
    )

    # Eq. 56 (second-order part) and Eq. 64.
    eee = (
        (4.0 / 3.0) * c1**2 * c2 * u * p1 * p2
        + 4.0 * c1**2 * c1d * u * p1 * p2
        + 8.0 * c1**2 * c2 * (t12 + w12 / 3.0) * p1 * p3
        - 4.0 * c1**2 * c1d * w12 * p1 * p3
        + 8.0 * c1**2 * c2 * (t21 + w21 / 3.0) * p2 * p3
        - 4.0 * c1**2 * c1d * w21 * p2 * p3
        - (4.0 / 7.0) * c1**2 * ct * (
            p1 * p2 * (1.0 - mu12**2)
            + p1 * p3 * (1.0 - mu13**2)
            + p2 * p3 * (1.0 - mu23**2)
        )
    )
    return {
        "ddE": dde,
        "dEE": dee,
        "EEE": eee,
    }


def test_map3_and_xi_share_the_paper_convention():
    """Case 4 through Cobaya with DES_CT_1 = 2.5 sampled.

    Map3: the model's second-order IA bispectra, evaluated with the
    likelihood's IA record on twelve triangles at z = 0.5, must equal the
    paper's expressions at the sampled amplitudes. The record holds the
    sampled amplitudes themselves, so this pins the vertex weights of the
    Map3 model (ia_coefficients in the core's physics_3pcf.c): a model
    that weights a second-order vertex differently, or a record that
    rescales an amplitude, changes that amplitude's terms.

    xi: the likelihood's xi rows must equal, bit for bit, the transform
    of the core's spectra plus the velocity-shear spectra at the sampled
    DES_CT_1.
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
    point["DES_CT_1"] = 2.5

    # Twelve triangles with sides in [0.02, 0.6] h/Mpc, none close to
    # collinear, in a fixed random order of the three sides.
    rng = np.random.default_rng(seed=3)
    sides = []
    while len(sides) < 12:
        k = np.sort(rng.uniform(low=0.02, high=0.6, size=3))
        if k[2] < 0.95 * (k[0] + k[1]):
            sides.append(rng.permutation(k))
    sides = np.ascontiguousarray(sides)
    redshift = np.full(shape=len(sides), fill_value=0.5)

    with get_model(info_or_yaml_or_file=info) as model:
        likelihood = model.likelihood["des_3pcf.joint_shear"]
        model.logposterior(
            params_values=point,
            cached=False,
        )
        record = dict(likelihood.ia)
        physics = likelihood.model

        # Second-order terms only (remove_alignment drops the C_1 B_tree
        # baseline). Columns 0, 3 and 6 are delta-delta-E, delta-E-E and
        # E-E-E with the intrinsic leg(s) placed as in the paper.
        full = np.array(
            physics.ia(
                sides=sides,
                redshifts=redshift,
                parameters=record,
                remove_alignment=True,
            ),
        )

        # The power the model's IA terms multiply (the record's
        # power_mode selects it; the paper's P_L stands for the same
        # choice), and the growth factor as the ratio of the linear
        # power at z = 0.5 and z = 0 (mode 0 is the linear power times
        # D^2).
        power = np.array([
            physics.power(
                k=np.ascontiguousarray(sides[:, side]),
                z=redshift,
                mode=record["power_mode"],
            )
            for side in range(3)
        ]).T
        linear_then = physics.power(
            k=np.array([0.05]),
            z=np.array([0.5]),
            mode=0,
        )
        linear_today = physics.power(
            k=np.array([0.05]),
            z=np.array([0.0]),
            mode=0,
        )
        growth = float(np.sqrt(linear_then[0] / linear_today[0]))

        # The xi rows again, from the native state of the same point.
        scored = np.array(likelihood.last_datavector[likelihood.xi_indices], copy=True)
        bins = np.ascontiguousarray(
            likelihood.xi_rows.bins[:, :2],
            dtype=np.int32,
        )
        even, odd = ci.shear_power_rows(
            ell=likelihood.xi_ell,
            bins=bins,
        )
        even = even + ci.velocity_shear_power_rows(
            ell=likelihood.xi_ell,
            bins=bins,
            ct=point["DES_CT_1"],
        )
        expected_xi = np.asarray(
            ci.production.xi_from_power(
                ell=likelihood.xi_ell,
                dell=likelihood.xi_dell,
                theta=likelihood.xi_theta,
                theta_weight=likelihood.xi_weight,
                sign=likelihood.xi_sign,
                bins=bins,
                spectra_e=even,
                spectra_b=odd,
                calibration=likelihood.calibration,
            ),
        )

    np.testing.assert_array_equal(
        scored.view(np.uint64),
        expected_xi.view(np.uint64),
    )

    # The paper's coefficients at the sampled amplitudes.
    ratio = (1.0 + redshift[0]) / (1.0 + Z_PIVOT)
    c1 = (
        -point["DES_A1_1"] * ratio ** point["DES_A1_2"]
        * C1_RHO_CRIT * point["omegam"] / growth
    )
    c2 = (
        5.0 * point["DES_A2_1"] * ratio ** point["DES_A2_2"]
        * C1_RHO_CRIT * point["omegam"] / growth**2
    )
    c1d = point["DES_BTA_1"] * c1
    ct = point["DES_CT_1"] * c1

    expected = {
        "ddE": [],
        "dEE": [],
        "EEE": [],
    }
    for triangle in range(len(sides)):
        values = paper_bispectra(
            sides=sides[triangle],
            power=power[triangle],
            c1=c1,
            c2=c2,
            c1d=c1d,
            ct=ct,
        )
        for name in expected:
            expected[name].append(values[name])

    # The record must hold the sampled amplitudes unchanged.
    assert point["DES_A2_1"] == record["a2"]
    assert point["DES_BTA_1"] == record["bta"]
    assert point["DES_CT_1"] == record["ct"]

    # The tolerance: the growth factor is read back from the model's
    # interpolated power, which limits the agreement to about 1e-6
    # (tests/VALIDATION.md records the measured values). A vertex at
    # half or twice its weight changes that amplitude's term by that
    # factor.
    np.testing.assert_allclose(
        actual=full[:, 0],
        desired=expected["ddE"],
        rtol=1.0e-5,
    )
    np.testing.assert_allclose(
        actual=full[:, 3],
        desired=expected["dEE"],
        rtol=1.0e-5,
    )
    np.testing.assert_allclose(
        actual=full[:, 6],
        desired=expected["EEE"],
        rtol=1.0e-5,
    )
