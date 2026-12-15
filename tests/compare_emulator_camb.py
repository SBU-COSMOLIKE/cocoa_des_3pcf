"""Compare the candidate matter emulator with CAMB on the fixed CPL benchmark.

Run from activated Cocoa (one project at a time):
    python projects/des_3pcf/tests/compare_emulator_camb.py
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      mpirun -n 2 --bind-to none python -m mpi4py \
      projects/des_3pcf/tests/compare_emulator_camb.py --mpi

MPI assigns independent parameter points or Fisher columns to each rank;
OpenMP accelerates each rank's model evaluations. Keep BLAS at one thread.

The shared Cocoa routine run_matter_emulator_prior_check (shared_test_units/
in cosmolike_core) replays the saved broad and focused parameter tables
with one massive neutrino at 0.06 eV. Each point is evaluated twice: with
CAMB's matter power and with the emulator's. Both routes use the same
nuisance values, plain mead2020 nonlinear power and CAMB background
distances. BiHalofit, the matter-bispectrum fit, uses the selected
provider power. The native mask and MOPED compression (a linear map of
the shear rows to a few modes) apply before covariance weighting, and each
difference is scored as E = delta^T C^-1 delta. The Fisher overlay is the
Gaussian fixed-covariance approximation.

Use EMULATOR_CODE_DIR and EMULATOR_DATA_DIR to select candidate checkouts.
COCOA_TEST_INTERFACE_DIR optionally selects an independently built native
interface. Results, including failed points, go under chains/.

The normal command compares fixed broad and focused cosmologies and uses a
saved Fisher reference for the contour when available. The vector test is
independent of the Fisher diagnostic. Run check_fom_convergence.py
separately to assess CAMB Fisher numerical settings.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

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

# Set thread ownership before NumPy, TensorFlow or the native library loads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
u.serial_blas(os.environ)
os.environ["TF_NUM_INTRAOP_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

project = Path(__file__).resolve().parents[1]
root = project.parents[1]
core = root / "external_modules/code/cosmolike_core"
interface = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
sys.path.insert(0, str(core))
import shared_test_units.worker_process  # noqa: E402
sys.path.insert(0, str(interface))
sys.path.insert(0, str(root / "cobaya"))

import cosmolike_des_3pcf_interface as ci  # noqa: E402
from cobaya.yaml import yaml_dump, yaml_load_file  # noqa: E402
from shared_test_units import (  # noqa: E402
    run_matter_emulator_prior_check,
    plot_matter_emulator_fisher,
)


def get_precision(covariance=None):
    """Invert the native covariance after the dataset mask and compression.

    The shared test applies ci.select_joint_data_vector to every full
    prediction, so this metric scores exactly the same measured modes.
    This is a fixed-covariance Gaussian Fisher diagnostic; the numbered
    example's Percival likelihood (the likelihood form that accounts for a
    covariance estimated from a finite number of simulations) is still
    used to verify each saved mean.

    Arguments:
      covariance = a joint covariance to invert instead of the native one; None reads
                   ci.get_joint_covariance() (default: None).
    Returns:
      precision = inverse of the masked, compressed joint covariance,
        exactly symmetric, square with one row per retained data row.
    Raises:
      ValueError if the covariance is asymmetric or has a non-positive
      diagonal entry.
    """
    if covariance is None:
        covariance = ci.get_joint_covariance()
    return u.joint_precision(covariance=covariance)


# E5 compares only points whose CAMB sigma8 lies in this window, the
# fiducial region the samplers reach: random and focused points outside
# it are drawn again; rows of a --points table outside it are not scored.
SIGMA8_WINDOW = (0.6, 1.0)


def main(
    *,
    fisher=False,  # True runs the CAMB Fisher convergence check
    ladders=None,  # named accuracy ladders available to the Fisher check
):
    """Parse the command line and run the emulator comparison or the FoM check.

    Without fisher, the run compares emulator and CAMB predictions at the
    saved broad (prior_50.txt) and focused (focused_25.txt) tables of
    tests/fisher_reference/w0wa/. With fisher (check_fom_convergence.py),
    it builds the CAMB Fisher matrix of the same benchmark (and, with
    --save-fisher-contours, saves its reference with a new broad table,
    seed 137 inside the support caps, and a focused table drawn from the
    new Fisher matrix)
    and estimates the FoM change at Map3
    triangle_boost 1.25 and 1.5, then at Highest+1 (triangle_boost 1.75
    with the shared CosmoLike and CAMB floors), or along a ladder of
    check_fom_convergence.py with --ladder. The standard configuration with 50 models
    and seed 137 is the "official" benchmark: the vector comparison then
    reads the saved tables instead of new random draws.

    Arguments:
      fisher  = True for the FoM convergence check, False for the vector comparison.
      ladders = {name: ladder} offered as --ladder in the FoM check.
    Side effects:
      changes the working directory to Cocoa/, writes results under the
      project's chains/ folder, and ends the process with exit status 1
      when a comparison failed or was nonfinite, 0 otherwise.
    """
    description = __doc__
    if fisher:
        description = "Screen the CAMB Fisher FoM with one fixed stencil spacing."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--configuration", default=None)
    parser.add_argument(
        "--models",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=137,
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--points",
        type=Path,
        help="Named-column parameter table instead of random draws",
    )
    parser.set_defaults(
        no_fisher=False,
        fisher_reference=None,
        plot_only=None,
        validate_fisher_steps=False,
        save_fisher_contours=False,
        matter_power_only=False,
    )
    if fisher:
        parser.add_argument(
            "--validate-fisher-steps",
            action="store_true",
            help="Explicitly audit full h/h2 and higher-accuracy grids",
        )
        parser.add_argument(
            "--save-fisher-contours",
            action="store_true",
            help="Also integrate bounded contours for future plots",
        )
    else:
        parser.add_argument(
            "--no-fisher",
            action="store_true",
            help="Omit the saved Fisher contour",
        )
        parser.add_argument(
            "--fisher-reference",
            type=Path,
            help="Use a different saved Fisher reference directory",
        )
    parser.add_argument(
        "--output",
        type=Path,
        help="New result directory below project chains/",
    )
    if not fisher:
        parser.add_argument(
            "--plot-only",
            type=Path,
            help="Redraw a completed comparison directory",
        )
    parser.add_argument(
        "--fisher-sample-power",
        type=int,
        default=18,
        help="log2 bounded-Fisher proposals per repetition",
    )
    parser.add_argument(
        "--advisory",
        action="store_true",
        help="Report error sizes; fail only incomplete calculations",
    )
    if not fisher:
        parser.add_argument(
            "--matter-power-only",
            action="store_true",
            help="Diagnostic, never a pass/fail: emulate the matter "
                 "power alone, with CAMB background and sigma8",
        )
    parser.add_argument(
        "--local-points",
        type=Path,
        default=None,
        help="Replace the default bounded-Fisher local points",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Distribute points and Fisher columns across MPI ranks",
    )
    parser.set_defaults(ladder=None)
    if fisher and ladders:
        parser.add_argument(
            "--ladder",
            choices=ladders,
            help="Run this accuracy ladder of check_fom_convergence.py",
        )
    args = parser.parse_args()
    if args.ladder and args.validate_fisher_steps:
        parser.error("--ladder belongs to the cheap screen, not --validate-fisher-steps.")
    # Both modes use the CPL benchmark (CAMB supplies the cold field for
    # evolving dark energy directly). A Fisher run that saves a reference
    # draws both of its point tables anew (the shared routine).
    benchmark = project / "tests/fisher_reference/w0wa"
    benchmark_yaml = benchmark / "benchmark.yaml"
    if args.configuration is None:
        args.configuration = str(benchmark_yaml)
    standard_configuration = (project / args.configuration).resolve() == benchmark_yaml
    # Each rank owns its Cobaya model and native state. The shared test
    # distributes different jobs and lets rank zero write combined results.
    # Cobaya's own MPI remains disabled; this driver owns the work split.
    mpi_comm = None
    if args.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    elif 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("Use --mpi with mpirun to distribute work without duplicate writes.")
    if 1 > args.models or 0 >= args.limit:
        parser.error("models and limit must be positive")
    points_file = args.points.resolve() if args.points is not None else None
    if args.plot_only is not None:
        if mpi_comm is not None and 0 != mpi_comm.Get_rank():
            sys.exit(0)
        output = args.plot_only.resolve()
        local = output / "local"
        plot_matter_emulator_fisher(
            output=output / "fisher",
            points_file=output / "points.txt",
            distances_file=output / "distances.txt",
            project_name=project.name,
            local_points_file=local / "points.txt" if local.is_dir() else None,
            local_distances_file=local / "distances.txt" if local.is_dir() else None,
        )
        sys.exit(0)
    output_dir = args.output.resolve() if args.output is not None else None
    local_points = args.local_points.resolve() if args.local_points is not None else None
    official = (standard_configuration and 50 == args.models
                and 137 == args.seed and points_file is None)
    fisher_reference = args.fisher_reference
    if fisher_reference is not None:
        fisher_reference = fisher_reference.resolve()
    # The comparison reads the saved tables; a saved reference
    # (--save-fisher-contours) draws its own.
    if official and not fisher:
        points_file = benchmark / "prior_50.txt"
        if local_points is None:
            local_points = benchmark / "focused_25.txt"
        for required_table in (points_file, local_points):
            if not required_table.is_file():
                parser.error(f"Required benchmark table is missing: {required_table}")
    if standard_configuration and fisher_reference is None:
        fisher_reference = benchmark
    try:
        threads = int(os.environ["OMP_NUM_THREADS"].split(",", 1)[0])
        if 1 > threads:
            raise ValueError
    except ValueError:
        parser.error("OMP_NUM_THREADS must start with a positive integer")
    source = (project / args.configuration).resolve()
    settings = yaml_load_file(str(source))
    # The likelihood sets the native team size at each evaluation.
    native = settings["likelihood"]["des_3pcf.joint_shear"]
    native["omp_threads"] = threads
    fisher_accuracy = {}
    if fisher and args.ladder:
        # Each rung's Map3 controls update the configuration's own ones.
        controls = dict(native.get("threepcf_accuracy") or {})
        fisher_accuracy["fisher_accuracy_ladder"] = [
            ({**rung, "threepcf_accuracy": controls | rung["threepcf_accuracy"]}, camb)
            for rung, camb in ladders[args.ladder]
        ]
    elif fisher and not args.validate_fisher_steps:
        # The joint-vector Fisher study identified triangle interpolation as
        # a sensitive axis. Refine that grid while holding the other settings.
        controls = dict(native.get("threepcf_accuracy") or {})
        triangle = float(controls.get("triangle_boost", 1.0))
        camb = settings["theory"]["camb"].get("extra_args", {})
        fisher_accuracy = {
            "fisher_accuracy_likelihood": {
                "accuracyboost": native.get("accuracyboost", 1.0),
                "integration_accuracy": native.get("integration_accuracy", 0),
                "threepcf_accuracy": controls | {"triangle_boost": 1.25 * triangle},
            },
            "fisher_accuracy_camb": {
                "AccuracyBoost": camb.get("AccuracyBoost", 1.0),
                "k_per_logint": camb.get("k_per_logint", 0),
            },
            "fisher_confirmation_settings": (
                {"threepcf_accuracy": controls | {"triangle_boost": 1.5 * triangle}}, {},
            ),
            # Highest+1: the next triangle step with the shared CosmoLike
            # and CAMB floors of the fourth setting
            "fisher_top_settings": (
                {
                    "accuracyboost": 4.0,
                    "integration_accuracy": 3,
                    "threepcf_accuracy": controls | {"triangle_boost": 1.75 * triangle},
                },
                {"AccuracyBoost": 4.0, "k_per_logint": 100},
            ),
        }
    os.chdir(root)
    with TemporaryDirectory(prefix="des_3pcf_emulator_") as scratch:
        configuration = Path(scratch) / source.name
        configuration.write_text(yaml_dump(settings))
        failed = run_matter_emulator_prior_check(
            sigma8_window=SIGMA8_WINDOW,
            project=project,
            mpi_comm=mpi_comm,
            configuration=configuration,
            get_precision=get_precision,
            select_vector=ci.select_joint_data_vector,
            use_emulator_switch=not args.matter_power_only,
            candidate_extra_args={
                "cold_power": "eisenstein_hu",
                "cold_neutrino_species": 1,
            },
            n_models=args.models,
            seed=args.seed,
            limit=args.limit,
            fisher=fisher,
            validate_fisher_steps=args.validate_fisher_steps,
            save_fisher_contours=args.save_fisher_contours,
            fisher_reference=None if args.no_fisher else fisher_reference,
            focused_models=25 if official or local_points is not None else 0,
            output_dir=output_dir,
            fisher_sample_power=args.fisher_sample_power,
            points_file=points_file,
            advisory=args.advisory,
            local_points_file=local_points,
            **fisher_accuracy,
        )
    sys.exit(1 if failed else 0)

if "__main__" == __name__:
    main()
