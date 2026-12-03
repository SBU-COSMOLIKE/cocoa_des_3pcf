"""Measure the error from using total-matter power for the cold field.

Run this file first with --mode exact and then --mode total, using the
same output directory. Each command starts a fresh Cobaya/native state.
Only requests for linear delta_nonu power are replaced; background,
neutrino density, total power, nuisance parameters and covariance stay
fixed. The reported distance is delta_model.T @ precision @ delta_model,
not a difference between two fits to the observed data.

Here delta_model is the difference between the "total" and the "exact"
predictions after the dataset mask and compression, and precision is the
inverse of the joint covariance in the same rows. The "total" run requires
the precision saved by the "exact" run to be identical, and its Cobaya
configuration to be byte-identical, so the two runs differ only in the
substituted spectrum. The three points are the example's fiducial and
Omega_m = 0.25 and 0.40.

Outputs under --output: the configuration, points, masked and full
vectors, P_mm/P_cb - 1 tables, distances.txt (total run) and a
provenance file with the native-library hash and the git revisions.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced), first the exact run, then the substitution run:

    python projects/des_3pcf/tests/compare_cold_total_power.py \\
        --mode exact --output projects/des_3pcf/chains/cold_total_mnu006
    python projects/des_3pcf/tests/compare_cold_total_power.py \\
        --mode total --output projects/des_3pcf/chains/cold_total_mnu006
"""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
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

# Thread settings come before NumPy, Cobaya or the native library loads.
os.environ.setdefault("OMP_NUM_THREADS", "1")
u.serial_blas(os.environ)
os.environ["COBAYA_NOMPI"] = "1"
sys.path.insert(0, str(u.ROOT_DIR / "cobaya"))
sys.path.insert(0, str(u.CORE_DIR))
sys.path.insert(0, str(u.INTERFACE_DIR))

import numpy as np  # noqa: E402
from cobaya.likelihoods.des_3pcf.joint_shear import joint_shear  # noqa: E402
from cobaya.model import get_model  # noqa: E402
from cobaya.yaml import yaml_load_file, yaml_dump  # noqa: E402
import cosmolike_des_3pcf_interface as ci  # noqa: E402

# One entry per cold-field request of the likelihood, named by the mode.
# A run that never reads the cold field cannot measure its substitution.
COLD_REQUESTS = []


class ExactColdPower(joint_shear):
    """Read the cold field unchanged, counting each request."""

    def cold_power_interpolator(
        self,
        extrap_kmin,  # lower extrapolation limit for the provider power in inverse Mpc
        extrap_kmax,  # upper extrapolation limit for the provider power in inverse Mpc
    ):
        """Return the provider's cold-field interpolator."""
        COLD_REQUESTS.append("exact")
        return super().cold_power_interpolator(
            extrap_kmin=extrap_kmin,
            extrap_kmax=extrap_kmax,
        )


class TotalColdPower(joint_shear):
    """Read the total-matter power in place of the cold field."""

    def cold_power_interpolator(
        self,
        extrap_kmin,  # lower extrapolation limit for the provider power in inverse Mpc
        extrap_kmax,  # upper extrapolation limit for the provider power in inverse Mpc
    ):
        """Return the provider's delta_tot interpolator."""
        COLD_REQUESTS.append("total")
        return self.provider.get_Pk_interpolator(
            var_pair=("delta_tot", "delta_tot"),
            nonlinear=False,
            extrap_kmin=extrap_kmin,
            extrap_kmax=extrap_kmax,
        )


def parse(argv):
    """Read --mode, --configuration and --output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["exact", "total"],
        required=True,
    )
    parser.add_argument("--configuration", default="EXAMPLE_EVALUATE1.yaml")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    return parser.parse_args(argv)


def load_configuration(filename):
    """Read the example yaml with mnu fixed and no sampler or output.

    Returns:
      (info, fiducial, camb_settings, likelihood_name).
    """
    info = yaml_load_file(str(u.PROJECT_DIR / filename))
    fiducial = dict(info.pop("sampler")["evaluate"]["override"])
    info.pop("output", None)
    info["params"]["mnu"] = {"value": 0.06}
    fiducial.pop("mnu", None)
    # The exact same physical calculation feeds both routes: both runs use
    # the example's own CAMB settings, printed below for the record.
    camb_settings = info["theory"]["camb"]["extra_args"]
    likelihood_name = next(iter(info["likelihood"]))
    return (
        info,
        fiducial,
        camb_settings,
        likelihood_name,
    )


def check_same_configuration(
    configuration,  # model configuration to compare with the saved one
    output,  # destination for the calculation results
):
    """Refuse a total run whose configuration differs from the exact run's."""
    saved = (output / "exact_configuration.yaml").read_text()
    if configuration != saved:
        raise ValueError(
            "The total run must use the byte-identical Cobaya configuration "
            "saved by the exact run; rerun --mode exact into this --output "
            "or choose a new directory.",
        )


def record_power_ratio(
    provider,  # Cobaya provider supplying total and cold matter power
    camb_settings,  # CAMB settings recorded with the spectra and predictions
    output,  # destination for the calculation results
    mode,  # name of the cold-power convention selected for this run
    index,  # index of the cosmological point whose spectra are saved
):
    """Save P_mm/P_cb - 1 of the two true CAMB spectra at one point."""
    # These k values are physical 1/Mpc, with no h rescaling.
    k = np.geomspace(
        1.0e-4,
        float(camb_settings["kmax"]),
        301,
    )
    z = np.array([
        0.0,
        0.5,
        1.0,
        2.0,
    ])
    cold = provider.get_Pk_interpolator(
        var_pair=("delta_nonu", "delta_nonu"),
        nonlinear=False,
    )
    total = provider.get_Pk_interpolator(
        var_pair=("delta_tot", "delta_tot"),
        nonlinear=False,
    )
    ratio = total.P(z, k) / cold.P(z, k) - 1.0
    np.savetxt(
        output / (mode + f"_power_{index}.txt"),
        np.column_stack((k, ratio.T)),
        header="k_per_Mpc Pmm_over_Pcb_minus1_z0 z0p5 z1 z2",
    )
    return ratio


def evaluate_points(
    model,  # prepared physical model supplying the requested predictions
    likelihood,  # initialized joint likelihood whose predictions are compared
    points,  # cosmological parameter dictionaries evaluated in order
    output,  # destination for the calculation results
    mode,  # name of the cold-power convention selected for this run
    camb_settings,  # CAMB settings recorded with the spectra and predictions
):
    """Evaluate every point and return the masked and full prediction vectors.

    Raises:
      ValueError when a point returns a nonfinite likelihood or a nonfinite
      masked vector.
    """
    vectors = []
    full_vectors = []
    for index, point in enumerate(points):
        posterior = model.logposterior(params_values=point, cached=False)
        if not np.isfinite(posterior.loglike):
            raise ValueError("Likelihood failed; no previous vector may be reused.")
        full = np.array(likelihood.last_datavector, copy=True)
        vector = np.asarray(ci.select_joint_data_vector(prediction=full))
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"Point {index}: the masked vector has nonfinite rows.")
        full_vectors.append(full.copy())
        vectors.append(vector.copy())
        # Inspect the two true CAMB spectra even in the substitution run.
        ratio = record_power_ratio(
            provider=model.provider,
            camb_settings=camb_settings,
            output=output,
            mode=mode,
            index=index,
        )
        neutrinos = model.provider.get_Omega_nu_massive(z=np.array([0.0]))[0]
        fraction = float(neutrinos) / point["omegam"]
        print(
            mode,
            index,
            "f_nu",
            fraction,
            "power_fraction_range",
            ratio.min(),
            ratio.max(),
            flush=True,
        )
    return vectors, full_vectors


def write_provenance(
    output,  # destination for the calculation results
    mode,  # name of the cold-power convention selected for this run
):
    """Write the mode, the cold-request count, the native hash and git revisions."""
    native = Path(ci.__file__)
    record = [
        "mode " + mode,
        "cold_requests " + str(len(COLD_REQUESTS)),
        "native_sha256 " + hashlib.sha256(native.read_bytes()).hexdigest(),
    ]
    repositories = [
        u.PROJECT_DIR,
        u.CORE_DIR,
        u.ROOT_DIR / "external_modules/code/CAMB",
    ]
    for repository in repositories:
        revision = subprocess.check_output(
            [
                "git",
                "-C",
                str(repository),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()
        record.append(str(repository) + " " + revision)
    (output / (mode + "_provenance.txt")).write_text("\n".join(record) + "\n")


def main(argv=None):
    """Run one mode: evaluate the points, save the vectors, report distances."""
    args = parse(sys.argv[1:] if argv is None else argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(u.ROOT_DIR)
    (
        info,
        fiducial,
        camb_settings,
        name,
    ) = load_configuration(args.configuration)
    configuration = yaml_dump(info)
    if args.mode == "total":
        check_same_configuration(configuration=configuration, output=output)
    (output / (args.mode + "_configuration.yaml")).write_text(configuration)
    print(f"Effective CAMB settings: {camb_settings}", flush=True)
    points = [
        fiducial,
        dict(fiducial, omegam=0.25),
        dict(fiducial, omegam=0.40),
    ]
    rows = []
    for point in points:
        rows.append([point[key] for key in fiducial])
    np.savetxt(
        output / "points.txt",
        rows,
        header=" ".join(fiducial),
    )

    # The configuration saved above is the example's; only the likelihood
    # class given to Cobaya differs between the two modes.
    substitute = ExactColdPower if args.mode == "exact" else TotalColdPower
    info["likelihood"][name] = dict(info["likelihood"][name] or {}, external=substitute)
    model = get_model(info)
    likelihood = model.likelihood[name]
    vectors, full_vectors = evaluate_points(
        model=model,
        likelihood=likelihood,
        points=points,
        output=output,
        mode=args.mode,
        camb_settings=camb_settings,
    )
    if not COLD_REQUESTS:
        raise ValueError("The run never read the cold field; nothing was substituted.")
    precision = u.joint_precision(covariance=ci.get_joint_covariance())
    if precision.shape != (vectors[0].size, vectors[0].size):
        raise ValueError(
            f"Masked covariance is {precision.shape} for vectors of length "
            f"{vectors[0].size}; the dataset mask changed.",
        )
    np.save(output / (args.mode + "_vectors.npy"), vectors)
    np.save(output / (args.mode + "_full_vectors.npy"), full_vectors)
    if args.mode == "exact":
        np.save(output / "precision.npy", precision)
    else:
        np.testing.assert_array_equal(precision, np.load(output / "precision.npy"))
        reference = np.load(output / "exact_vectors.npy")
        difference = np.asarray(vectors) - reference
        # einsum "ni,ij,nj->n": for each point n, the quadratic form
        # difference[n] @ precision @ difference[n].
        distances = np.einsum(
            "ni,ij,nj->n",
            difference,
            precision,
            difference,
        )
        np.savetxt(
            output / "distances.txt",
            distances,
            header="direct_vector_delta_chi2",
        )
        print(
            "Direct-vector distances:",
            distances,
            flush=True,
        )
    write_provenance(output=output, mode=args.mode)
    model.close()


if __name__ == "__main__":
    main()
