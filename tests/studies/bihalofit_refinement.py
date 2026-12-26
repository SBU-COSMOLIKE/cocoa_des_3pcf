"""Measure supplied-table errors in a small joint two/three-point example.

This driver uses controlled positive power and source curves from the existing
physical tests. Its four rows are Map3, xi+, xi- and Map2. The complete sum of
the six covariance terms defines one fixed metric for every comparison;
discarding the two/three-point cross block would change that metric.

The quadratures are deliberately small. This is an integration regression,
not a DES accuracy or likelihood result. No survey data or mask is loaded:
the archived internal-model mean is the synthetic data and every row is retained.
All inputs are written before the first calculation and then reloaded.

The xi+, xi- and Map2 rows never read the bispectrum table, so within one
run every refinement level must reproduce them exactly, and the script
asserts that. Against the archived reference mean those rows may differ at
the rounding level when the core has changed since the archive was
written; the script prints that difference and saves it under
two_point_rows_vs_archive as information, never as a check. The archived
mean and covariance define the synthetic data and the fixed metric of
every delta chi2.

The archive (tests/data_vector/reference_bihalofit/, read by
test_bihalofit_joint.py) is written by this script with --freeze: the
same inputs, evaluated with a reference table refined twice more in every
axis than the "fine" level (FREEZE_COUNTS, nested on the levels below).
Its mean is the synthetic data and its six covariance terms define the
metric. --freeze overwrites the archive deliberately.

Example (one command):
  python tests/studies/bihalofit_refinement.py --extension /path/to/interface \
      --output /path/to/new/results --threads 4 [--freeze]
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name. It imports only the
# standard library, so run() can still set the thread variables before
# NumPy loads.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "cocoa_test_utils.py",
    )
    harness_spec = importlib.util.spec_from_file_location(HARNESS_NAME, harness_path)
    sys.modules[HARNESS_NAME] = importlib.util.module_from_spec(harness_spec)
    try:
        harness_spec.loader.exec_module(sys.modules[HARNESS_NAME])
    except BaseException:
        del sys.modules[HARNESS_NAME]
        raise
u = sys.modules[HARNESS_NAME]


def arguments():
    """Require an explicit extension, output location and worker limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extension",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        choices=range(1, 5),
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="rewrite tests/data_vector/reference_bihalofit/ before comparing",
    )
    return parser.parse_args()


# Table counts (z, ln k, ln u, v) of the reference that --freeze archives:
# twice the "fine" level's intervals in every axis, so its nodes contain
# every node of the levels it judges.
FREEZE_COUNTS = (33, 129, 65, 33)


def write_json(
    path,  # destination for the JSON measurement record
    record,  # serializable measurements and provenance to save
):
    """Save finite JSON values with visible indentation and a final newline."""
    path.write_text(json.dumps(
        record,
        indent=2,
        allow_nan=False,
    ) + "\n")


def archive_difference(
    mean,  # predicted data vector for this parameter point
    reference_mean,  # archived prediction in the identical row order
    cholesky,  # lower Cholesky factor of the survey covariance
    numpy,  # imported NumPy module used for array operations
):
    """Measure the two-point rows against the archived mean (information only).

    The archive was written by an earlier core revision, so rounding-level
    differences are expected; they are reported, never asserted. The Map3
    entry of the change vector is set to zero, so delta_chi2 weights the
    two-point change alone with the fixed joint covariance.

    Returns a dictionary holding the largest absolute difference, the
    largest relative difference and that delta_chi2.
    """
    change = numpy.zeros(shape=mean.size)
    change[1:] = mean[1:] - reference_mean[1:]
    whitened = numpy.linalg.solve(a=cholesky, b=change)
    relative = numpy.abs(change[1:]) / numpy.abs(reference_mean[1:])
    return {
        "maximum_absolute_difference": float(numpy.max(numpy.abs(change[1:]))),
        "maximum_relative_difference": float(numpy.max(relative)),
        "delta_chi2": float(whitened @ whitened),
    }


def run(options):
    """Separate table interpolation from fit quadrature/root convergence."""
    # Select numerical libraries' worker counts before importing NumPy or C.
    # BLAS is serial; the requested workers belong to native OpenMP loops.
    u.serial_blas(os.environ)
    os.environ["OMP_NUM_THREADS"] = str(options.threads)
    # The test environment allows at most four OpenMP workers
    # (tests/README.md); OMP_THREAD_LIMIT caps every team in this process.
    os.environ["OMP_THREAD_LIMIT"] = "4"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    sys.path.insert(0, str(u.CORE_DIR))
    sys.path.insert(0, str(options.extension.resolve()))
    import numpy as np
    import cosmolike_des_3pcf_interface as compiled
    from theory.bihalofit import model as bihalofit
    from theory.bihalofit.model import BiHalofit, BiHalofitProducer, input_hashes
    from theory.bihalofit.variance import reference_physics_model

    compiled.set_omp_threads(nthreads=options.threads)
    options.output.mkdir(parents=True, exist_ok=False)
    # Align the old fit anchors with the background nodes. Supplying the
    # exact same Omega samples then isolates B interpolation from any
    # different background sampling in the halo covariance.
    native, supplied = u.comparison_inputs(source_readers=False, fit_nz=41)
    native["los_zmin"] = 0.15
    native["nlos"] = 4
    covariance_input = u.covariance_arguments()
    query_sides, query_z = u.query_triangles()
    all_inputs = {
        "native": native,
        "supplied": supplied,
        "covariance": covariance_input,
        "query": {"sides": query_sides, "z": query_z},
    }
    input_path = options.output / "frozen_inputs.npz"
    restored = u.pin_inputs(
        path=input_path,
        dictionaries=all_inputs,
        numpy=np,
    )
    native = restored["native"]
    supplied = restored["supplied"]
    covariance_input = restored["covariance"]
    query_sides = restored["query"]["sides"]
    query_z = restored["query"]["z"]
    def evaluate(counts):
        """Return the mean, covariance terms and table metadata of one level.

        counts = (z, ln k, ln u, v) node counts of the supplied B table,
        on the fixed domain of this study, with dense boost 2.
        """
        producer = BiHalofitProducer(
            z=np.linspace(start=0.0, stop=2.0, num=counts[0]),
            logk=np.linspace(start=-8.0, stop=5.0, num=counts[1]),
            logu=np.linspace(start=-9.0, stop=0.0, num=counts[2]),
            v=np.linspace(start=0.0, stop=1.0, num=counts[3]),
            boost=2,
            domain="error",
            baseline_mode="table",
        )
        baseline = producer.prepare(
            tables=supplied,
            fit_nz=41,
            table_boost=8,
        )
        inputs = dict(native)
        for unused in ("omega_de", "w0", "wa", "ns"):
            del inputs[unused]
        inputs["omega_m_z"] = baseline["background_omega_m_z"]
        inputs["baseline"] = dict(baseline["native"])
        factory = compiled.production.PhysicsModelWithBispectrum
        model = reference_physics_model(factory=factory, **inputs)
        mean, terms = compiled.production.physical_covariance(
            model=model,
            inputs=covariance_input,
        )
        return mean, terms, baseline

    archive = Path(__file__).resolve().parents[1] / "data_vector/reference_bihalofit"
    if options.freeze:
        # The synthetic data and the metric of the archive: the reference
        # table's mean and its six covariance terms, with the pinned inputs.
        frozen_mean, frozen_terms, frozen_baseline = evaluate(FREEZE_COUNTS)
        archive.mkdir(exist_ok=True)
        (archive / "frozen_inputs.npz").write_bytes(input_path.read_bytes())
        np.savez_compressed(
            file=archive / "frozen_measurement.npz",
            data=frozen_mean,
            covariance=np.sum(frozen_terms, axis=0),
            terms=frozen_terms,
            mask=np.ones(shape=frozen_mean.size, dtype=np.int32),
        )
        manifest = {
            "description": "Controlled four-row inputs, the reference-table mean "
                           "as synthetic data and its six-term joint covariance",
            "row_order": ["Map3", "xi+", "xi-", "Map2"],
            "metric": "Full covariance, all four rows retained, no regularization",
            "producer": "tests/studies/bihalofit_refinement.py --freeze",
            "reference_table_counts": list(FREEZE_COUNTS),
            "dense_boost": 2,
            "line_of_sight": {"los_zmin": float(native["los_zmin"]),
                              "nlos": int(native["nlos"])},
            "source_report": "../../studies/results/bihalofit_refinement.json",
            "extension_sha256": hashlib.sha256(
                Path(compiled.__file__).read_bytes()).hexdigest(),
            "files": {},
        }
        for name in ("frozen_inputs.npz", "frozen_measurement.npz"):
            data = (archive / name).read_bytes()
            manifest["files"][name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
        write_json(path=archive / "manifest.json", record=manifest)
        print("archive written", archive, flush=True)
    # Check every input against the archive before reusing its synthetic
    # measurement and metric.
    with np.load(archive / "frozen_inputs.npz", allow_pickle=False) as saved:
        with np.load(input_path, allow_pickle=False) as current:
            if set(saved.files) != set(current.files):
                raise ValueError("The archived reference has a different input schema.")
            for key in saved.files:
                np.testing.assert_array_equal(current[key], saved[key])
    with np.load(archive / "frozen_measurement.npz", allow_pickle=False) as saved:
        reference_mean = saved["data"].copy()
        covariance_terms = saved["terms"].copy()
    fixed_covariance = np.sum(covariance_terms, axis=0)
    measurement_path = options.output / "frozen_measurement.npz"
    mask = np.ones(shape=reference_mean.size, dtype=np.int32)
    np.savez(
        file=measurement_path,
        data=reference_mean,
        covariance=fixed_covariance,
        terms=covariance_terms,
        mask=mask,
    )
    with np.load(file=measurement_path, allow_pickle=False) as saved:
        reference_mean = saved["data"].copy()
        fixed_covariance = saved["covariance"].copy()
        mask = saved["mask"].copy()
    # This factorization is also a check that the actual joint metric is
    # positive definite. No ridge, discarded eigenmode or diagonal fallback
    # may hide a failed covariance in this study.
    cholesky = np.linalg.cholesky(a=fixed_covariance)
    report = {
        "scope": "controlled four-row integration regression, not DES",
        "row_order": [
            "Map3",
            "xi+",
            "xi-",
            "Map2",
        ],
        "survey_data": "none; frozen internal mean is synthetic data",
        "input_npz_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "measurement_npz_sha256": hashlib.sha256(
            measurement_path.read_bytes()).hexdigest(),
        "measurement_array_sha256": input_hashes(
            arrays={
                "data": reference_mean,
                "covariance": fixed_covariance,
                "mask": mask,
            },
            settings={},
        ),
        "extension_sha256": hashlib.sha256(
            Path(compiled.__file__).read_bytes()).hexdigest(),
        "producer_source_sha256": hashlib.sha256(
            Path(bihalofit.__file__).read_bytes()).hexdigest(),
        "equation_source_sha256": bihalofit.C_SOURCE_SHA256,
        "threads": options.threads,
        "reference_mean": reference_mean.tolist(),
        "joint_covariance": fixed_covariance.tolist(),
        "table_cases": [],
        "equation_refinements": [],
    }
    previous_mean = None
    # The domain covers all triangles reached by this fixed small quadrature.
    # Refining these axes changes only the supplied-table approximation.
    for name, counts in (
        ("coarse", (
            5,
            17,
            9,
            5,
        )),
        ("medium", (
            9,
            33,
            17,
            9,
        )),
        ("fine", (
            17,
            65,
            33,
            17,
        )),
    ):
        mean, terms, baseline = evaluate(counts)
        # The xi+, xi- and Map2 rows do not use the bispectrum table, so
        # every refinement level of this run must give them bit for bit.
        # The first level instead records the difference from the archived
        # mean of an earlier core revision: information, not a check.
        if previous_mean is None:
            report["two_point_rows_vs_archive"] = archive_difference(
                mean=mean,
                reference_mean=reference_mean,
                cholesky=cholesky,
                numpy=np,
            )
            print(
                "two-point rows vs archive",
                report["two_point_rows_vs_archive"],
                flush=True,
            )
        else:
            np.testing.assert_array_equal(
                np.ascontiguousarray(mean[1:]).view(np.uint64),
                np.ascontiguousarray(previous_mean[1:]).view(np.uint64),
            )
        residual = mean - reference_mean
        whitened = np.linalg.solve(a=cholesky, b=residual)
        weighted_error = float(whitened @ whitened)
        case = {
            "name": name,
            "coarse_counts": list(counts),
            "dense_boost": 2,
            "delta_chi2_internal": weighted_error,
            "mean": mean.tolist(),
            "baseline": baseline["metadata"],
            "maximum_covariance_scaled_change": float(
                np.max(
                    np.abs(np.sum(terms, axis=0) - fixed_covariance)
                / np.sqrt(np.outer(np.diag(fixed_covariance),
                                   np.diag(fixed_covariance))),
                ),
            ),
        }
        if previous_mean is not None:
            step = np.linalg.solve(a=cholesky, b=mean - previous_mean)
            case["delta_chi2_previous"] = float(step @ step)
        previous_mean = mean.copy()
        report["table_cases"].append(case)
        np.savez(
            file=options.output / (name + "_outputs.npz"),
            mean=mean,
            covariance_terms=terms,
        )
        write_json(path=options.output / "report.json", record=report)
        print(
            name,
            "delta_chi2_internal",
            weighted_error,
            flush=True,
        )

    for (
        name,
        nodes,
        slope_nodes,
        tolerance,
    ) in (
        (
            "legacy",
            1000,
            2000,
            1.0e-5,
        ),
        (
            "refined",
            2001,
            4001,
            1.0e-8,
        ),
        (
            "tight",
            4001,
            8001,
            1.0e-10,
        ),
    ):
        equation = BiHalofit(
            **supplied,
            fit_nz=41,
            variance_nodes=nodes,
            slope_nodes=slope_nodes,
            radius_rtol=tolerance,
        )
        values = equation.evaluate(
            k1=query_sides[:, 0],
            k2=query_sides[:, 1],
            k3=query_sides[:, 2],
            z=query_z,
        )
        case = {
            "name": name,
            "variance_nodes": nodes,
            "slope_nodes": slope_nodes,
            "radius_rtol": tolerance,
            "full_B": values.tolist(),
            "radius_anchors": equation.radius_anchors.tolist(),
            "neff_anchors": equation.neff_anchors.tolist(),
        }
        report["equation_refinements"].append(case)
    write_json(path=options.output / "report.json", record=report)


if "__main__" == __name__:
    run(options=arguments())
