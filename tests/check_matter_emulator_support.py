"""Check total and approximate cold linear power from the Cobaya emulator.

The likelihood needs two linear power spectra: total matter P_mm (Cobaya
field delta_tot) and cold matter P_cb, baryons plus cold dark matter
without neutrinos (field delta_nonu). The emulator predicts P_mm; its
Eisenstein-Hu option derives P_cb = P_mm (T_cb/T_cbnu)^2, where T_cb and
T_cbnu are the Eisenstein-Hu transfer functions of the cold and of the
total matter for the same massive-neutrino cosmology.

This small flat-LCDM, mnu = 0.06 eV check asks the Cobaya provider (the
theory component that answers the likelihood's requests) for both fields
and requires finite values. It does not measure the approximation error;
compare_cold_total_power.py measures that separately with CAMB and the
project's likelihood.

EMULATOR_CODE_DIR and EMULATOR_DATA_DIR may select candidate checkouts;
the data folder supplies both the linear and the nonlinear network, so
the override tests the candidate's own pair. The result goes to
chains/matter_emulator_prior/support.txt, one line per field. Exit
status 1 means at least one field is missing or nonfinite; the line
marked UNSUPPORTED names it and the provider's error.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python projects/des_3pcf/tests/check_matter_emulator_support.py
"""

import importlib.util
import os
from pathlib import Path
import sys

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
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

# Keep this support check small, including when other project tests run.
os.environ["OMP_NUM_THREADS"] = "1"
u.serial_blas(os.environ)
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

project = u.PROJECT_DIR
root = u.ROOT_DIR
code = Path(
    os.environ.get(
        "EMULATOR_CODE_DIR",
        root / "external_modules/code/emulators/emultrf",
    ),
)
data = Path(os.environ.get(
    "EMULATOR_DATA_DIR",
    root / "external_modules/data/emultrf",
))
sys.path.insert(0, str(root / "cobaya"))
sys.path.insert(0, str(code))

import numpy as np  # noqa: E402
from cobaya.log import LoggedError  # noqa: E402
from cobaya.model import get_model  # noqa: E402
from emulmps.emulmps import emulmps  # noqa: E402


if "__main__" == __name__:
    # Both emulators come from the data folder, so EMULATOR_DATA_DIR selects
    # the linear and the nonlinear network of a candidate checkout.
    linear = data / "emulmps/npce_emul"
    nonlinear = data / "emulmps/w0wa_mead2020"
    # A minimal Cobaya model: the emulator theory block and the dummy
    # likelihood "one" (a constant), so nothing but the power spectra is
    # computed. The parameter values are a Planck-like flat LCDM point.
    model = get_model(
        info_or_yaml_or_file={
            "params": {
                "As_1e9": 2.1,
                "ns": 0.96,
                "H0": 67.0,
                "omegab": 0.049,
                "omegam": 0.319,
                "w": -1.0,
                "wa": 0.0,
            },
            "likelihood": {"one": None},
            "theory": {
            "emulmps": {
                "external": emulmps,
                "stop_at_error": True,
                "extra_args": {
                    "model_file": str(linear / "emulator_npce.keras"),
                    "metadata_file": str(linear / "metadata.joblib"),
                    "nl_model_file": str(nonlinear / "emulator_mead2020.keras"),
                    "nl_metadata_file": str(nonlinear / "metadata.joblib"),
                    "param_order": [
                        "As_1e9",
                        "ns",
                        "H0",
                        "omegab",
                        "omegam",
                        "w",
                        "wa",
                    ],
                    "fixed_params": {"mnu": 0.06},
                    "cold_power": "eisenstein_hu",
                    "cold_neutrino_species": 1,
                },
            },
        },
        },
    )
    # These are the two field pairs requested by the production 3PCF
    # likelihood. No halo or bispectrum calculation is needed to test
    # whether the power provider implements this prerequisite.
    model.add_requirements(
        requirements={
        "Pk_interpolator": {
            "z": [
                0.0,
                0.5,
                1.0,
                2.0,
            ],
            "k_max": 5.0,
            "nonlinear": False,
            "vars_pairs": [
                ("delta_tot", "delta_tot"),
                ("delta_nonu", "delta_nonu"),
            ],
        },
    },
    )
    posterior = model.logposterior(params_values={}, cached=False)
    if not np.isfinite(posterior.loglike):
        raise RuntimeError("Candidate failed at the support-check cosmology.")
    lines = []
    failed = 0
    for field in ("delta_tot", "delta_nonu"):
        try:
            power = model.provider.get_Pk_interpolator(
                var_pair=(field, field),
                nonlinear=False,
            )
            # P(z, k) on two redshifts and two wavenumbers (1/Mpc): enough
            # to see whether the field exists and returns finite numbers.
            values = power.P([0.0, 0.5], [0.01, 0.1])
            if not np.all(np.isfinite(values)):
                raise ValueError("Provider returned nonfinite power.")
            lines.append(f"{field}: supplied finite linear power")
        except (LoggedError, ValueError) as error:
            lines.append(f"{field}: UNSUPPORTED: {error}")
            failed += 1
    output = project / "chains/matter_emulator_prior"
    output.mkdir(parents=True, exist_ok=True)
    (output / "support.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    model.close()
    sys.exit(1 if failed else 0)
