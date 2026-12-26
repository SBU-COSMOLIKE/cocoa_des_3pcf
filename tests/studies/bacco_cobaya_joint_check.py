"""Validate the BACCO example through the actual DES joint likelihood.

The YAML's production sampling is retained. This is an integration/state
check, not a forecast, sampler run or numerical convergence measurement.
The plain-text record is written under chains/; notebooks remain untouched.
Run from activated Cocoa:

    python projects/des_3pcf/tests/studies/bacco_cobaya_joint_check.py
"""

from pathlib import Path
import sys

import numpy as np
import yaml
from cobaya.model import get_model

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "interface"))
import cosmolike_des_3pcf_interface as ci

# The five BACCO feedback coordinates commented out in EXAMPLE_EVALUATE4.yaml.
BACCO_PARAMETERS = (
    "M_c_baccoemu",
    "eta_baccoemu",
    "beta_baccoemu",
    "M1_z0_cen_baccoemu",
    "theta_inn_baccoemu",
)


def bacco_example(example):
    """Return the example yaml with its commented BACCO options enabled.

    Raises:
      RuntimeError naming every BACCO option that was not enabled.
    """
    lines = example.read_text(encoding="utf-8").splitlines()
    enabled = []
    theory_block = False
    for line in lines:
        if line.startswith("  # bacco_bispectrum:"):
            theory_block = True
        if theory_block and not line.startswith("  #"):
            theory_block = False
        parameter = False
        for name in BACCO_PARAMETERS:
            if line.startswith("  # " + name + ":"):
                parameter = True
        if theory_block or parameter:
            line = line.replace(
                "# ",
                "",
                1,
            )
        elif line.strip() == "external_baryon_response: false":
            line = line.replace("false", "true")
        enabled.append(line)
    info = yaml.safe_load("\n".join(enabled))
    # The un-commenting above matches the yaml's comment layout. If that
    # layout changes, the loop can enable nothing and the model would load
    # without BACCO; stop here instead.
    missing = []
    if "response_settings" not in (info["theory"].get("bacco_bispectrum") or {}):
        missing.append("theory block bacco_bispectrum")
    settings = info["likelihood"]["des_3pcf.joint_shear"]
    if settings.get("external_baryon_response") is not True:
        missing.append("likelihood option external_baryon_response: true")
    for name in BACCO_PARAMETERS:
        if name not in info["params"]:
            missing.append("parameter " + name)
    if missing:
        raise RuntimeError(
            f"{example.name}: these commented BACCO options were not enabled: "
            f"{', '.join(missing)}. The yaml's commented block changed; update "
            "the un-commenting rules of this study to match it.",
        )
    return info


def main():
    """Check both probes, parameter restoration and the native power input."""
    # Enable the same commented options a user enables in numbered case 4
    # (EXAMPLE_EVALUATE4.yaml, the TATT case).
    info = bacco_example(PROJECT / "EXAMPLE_EVALUATE4.yaml")
    # The evaluate override is the example's fiducial point.
    point = dict(info["sampler"]["evaluate"]["override"])
    info.pop("sampler")
    info.pop("output")
    info["likelihood"]["des_3pcf.joint_shear"]["omp_threads"] = 4
    # Sample one feedback coordinate only to exercise invalidation. Its
    # small interior range is a test choice, not a recommended survey prior.
    # The amplitude is already sampled (As_1e9; sigma8 is derived).
    info["params"]["eta_baccoemu"] = {"prior": {"min": -0.5, "max": 0.0}}
    point["eta_baccoemu"] = -0.3
    records = []
    with get_model(info_or_yaml_or_file=info) as model:
        likelihood = model.likelihood["des_3pcf.joint_shear"]
        for mode in ("NLA", "TATT"):
            point["DES_A2_1"] = 0.0 if "NLA" == mode else 0.65
            point["DES_BTA_1"] = 0.0 if "NLA" == mode else 0.91
            score = model.logposterior(params_values=point)
            assert np.isfinite(score.logpost), f"{mode}: log posterior {score.logpost}"
            first = likelihood.get_datavector(**point)
            np.testing.assert_array_equal(first, likelihood.get_datavector(**point))
            records.append(f"{mode} loglike = {score.loglikes[0]:.17g}")
            baseline = model.provider.get_result("matter_bispectrum")
            # Both a dense table and a direct fit must survive a feedback change.
            saved_baseline = {
                name: value.copy() if isinstance(value, np.ndarray) else value
                for name, value in baseline["native"].items()
            }
            for parameter, step in (
                ("eta_baccoemu", 0.05),
                ("As_1e9", 0.01),
                ("DES_DZ_S1", 0.001),
            ):
                displaced = dict(point)
                displaced[parameter] += step
                changed_score = model.logposterior(params_values=displaced)
                assert np.isfinite(changed_score.logpost), (
                    f"{mode} {parameter}: log posterior {changed_score.logpost}"
                )
                changed = likelihood.get_datavector(**displaced)
                assert not np.array_equal(
                    first[likelihood.xi_indices],
                    changed[likelihood.xi_indices],
                ), f"{mode} {parameter}: xi did not change"
                assert not np.array_equal(
                    first[likelihood.map_indices],
                    changed[likelihood.map_indices],
                ), f"{mode} {parameter}: Map3 did not change"
                if "eta_baccoemu" == parameter:
                    reused = model.provider.get_result("matter_bispectrum")
                    assert reused is baseline, (
                        f"{mode}: eta_baccoemu rebuilt the gravity-only bispectrum"
                    )
                    assert baseline["native"].keys() == saved_baseline.keys()
                    for name, saved in saved_baseline.items():
                        np.testing.assert_array_equal(
                            baseline["native"][name], saved,
                        )
                model.logposterior(params_values=point)
                restored = likelihood.get_datavector(**point)
                np.testing.assert_array_equal(restored, first)
                records.append(f"{mode} {parameter}: both probes change; restore bitwise")

            # Reinstall the independently constructed single-response P.
            # Its xi must equal the likelihood's xi. A deliberately squared
            # response must differ, proving this check can detect the error.
            wave, redshift = np.meshgrid(
                10.0**likelihood.log10k_interp_2D,
                likelihood.z_interp_2D,
            )
            ratio = likelihood.model.power_response(
                k=wave.ravel(),
                z=redshift.ravel(),
                amplitude=1.0,
            ).reshape(likelihood.p_nonlinear.shape)
            correct, odd = ci.shear_power_rows(
                ell=likelihood.xi_ell,
                bins=likelihood.xi_rows.bins[:, :2],
            )
            for exponent in (1, 2):
                power = likelihood.p_nonlinear * ratio**exponent
                ci.set_non_linear_power_spectrum(
                    log10k=likelihood.log10k_interp_2D,
                    z=likelihood.z_interp_2D,
                    lnP=np.log(power).flatten(order="F"),
                )
                even, _ = ci.shear_power_rows(
                    ell=likelihood.xi_ell,
                    bins=likelihood.xi_rows.bins[:, :2],
                )
                if 1 == exponent:
                    np.testing.assert_array_equal(even, correct)
                else:
                    assert not np.array_equal(even, correct), (
                        f"{mode}: the squared power response left xi unchanged"
                    )
            np.testing.assert_array_equal(first, likelihood.get_datavector(**point))
            records.append(
                f"{mode} power response: applied once; squared response differs",
            )
            print("\n".join(records[-5:]), flush=True)
    output = PROJECT / "chains/bacco_cobaya_joint_check.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(records) + "\n", encoding="utf-8")


if "__main__" == __name__:
    main()
