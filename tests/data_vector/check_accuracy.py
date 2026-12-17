"""Measure errors in the joint DES Y3 shear and third-moment predictions.

From an activated Cocoa/ run check, draw, scan and nmodels in that order.
The shell driver supplies the same --case and --output to all four steps.
Only rank zero writes records. Each model owns the native state for one
setting at a time. No timing or comparison changes a production setting.
"""

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
REFERENCE = PROJECT / "tests/fisher_reference/w0wa"
LIKELIHOOD = "des_3pcf.joint_shear"
sys.path.insert(0, str(CORE))
import shared_test_units.worker_process  # noqa: E402

# Several projects have a file named cocoa_test_utils.py. Use this project's
# harness under the same unambiguous name as tests/data_vector/conftest.py.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        HARNESS_NAME,
        PROJECT / "tests/cocoa_test_utils.py",
    )
    sys.modules[HARNESS_NAME] = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(sys.modules[HARNESS_NAME])
    except BaseException:
        del sys.modules[HARNESS_NAME]
        raise
u = sys.modules[HARNESS_NAME]

if __name__ == "__main__":
    # MPI distributes independent points. Cobaya itself runs locally.
    os.environ["COBAYA_NOMPI"] = "1"
    u.serial_blas(os.environ)
    sys.path.insert(0, str(PROJECT / "interface"))

import numpy as np
import yaml
from cobaya.input import update_info
from cobaya.yaml import yaml_load_file
import cosmolike_des_3pcf_interface as ci
from shared_test_units import common, survey_points_and_blocks as survey_points

LIMIT = 0.2
SEED = 10137
GROUP_SIZE = 25
TOTAL = 3 * GROUP_SIZE
SIGMA8 = (0.6, 1.0)

# The line-of-sight Gauss-Legendre order doubles. For the expensive
# triangle grids use the smaller steps of the project's Fisher ladder.
# Each pair gives the reference multiplier and its next refinement.
FACTORS = {
    "xi_ell_boost": (2.0, 3.0),
    "xi_theta_boost": (2.0, 3.0),
    "chi_boost": (2.0, 4.0),
    "kernel_boost": (2.0, 3.0),
    "source_boost": (2.0, 3.0),
    "power_table_boost": (1.5, 2.0),
    "triangle_boost": (1.25, 1.5),
    "multipole_boost": (1.25, 1.5),
    "angular_boost": (1.25, 1.5),
    "fft_boost": (1.25, 1.5),
}


def settings(baseline):
    """Return independent dictionaries for the baseline and each refinement.

    baseline is the example's threepcf_accuracy dictionary or None.
    The native resolver supplies defaults for the unlisted factors.
    """
    ordinary = dict(ci.init_3pcf_accuracy(value=baseline))
    rows = {"ordinary": ordinary}
    reference = ordinary.copy()
    finer = ordinary.copy()
    for key, (first, second) in FACTORS.items():
        trial = ordinary.copy()
        trial[key] *= first
        rows[key] = trial
        reference[key] *= first
        finer[key] *= second

    rows["reference"] = reference
    rows["finer"] = finer
    return rows


def read_case(case):
    """Read EXAMPLE_EVALUATE<case>.yaml and check its two theory producers.

    Return the raw input for Cobaya, a separate proposal input, and the
    trial controls. Refuse an unexpected physics or CAMB setting.
    """
    path = PROJECT / f"EXAMPLE_EVALUATE{case}.yaml"
    source = yaml_load_file(str(path))
    camb = source["theory"]["camb"]["extra_args"]
    expected = {
        "halofit_version": "mead2020",
        "standard_neutrino_neff": 3.046,
        "AccuracyBoost": 1.0,
        "k_per_logint": 0,
        "kmax": 5.0,
    }
    for key, value in expected.items():
        if camb.get(key) != value:
            raise ValueError(f"{path.name} requires CAMB {key}={value}.")

    proposal = update_info(deepcopy(source))
    like = proposal["likelihood"][LIKELIHOOD]
    if like["use_emulator"] or source["theory"]["bihalofit"]["use_emulator"]:
        raise ValueError("The numerical check requires CAMB and BiHalofit.")
    if source["params"]["nnu"] != 3.046 or source["params"]["mnu"] != 0.06:
        raise ValueError("Expected N_eff = 3.046 and mnu = 0.06 eV.")

    # The Fisher file uses (w, w0pwa). These examples fix (w, wa).
    # Condition both coordinates without adding a parameter to Cobaya.
    if case != 6:
        if source["params"]["w"] != -1 or source["params"]["wa"] != 0:
            raise ValueError("The fixed dark energy coordinates must give ΛCDM.")
        proposal["params"]["w0pwa"] = {"value": -1.0, "drop": True}

    trials = settings(like["threepcf_accuracy"])
    for name, controls in trials.items():
        if dict(ci.init_3pcf_accuracy(value=controls)) != controls:
            raise ValueError(f"Native settings disagree for {name}.")
    return source, proposal, trials


def fingerprint(
    case,  # numbered example
    trials,  # resolved controls in the order of the scan
):
    """Identify the inputs whose predictions and draws can be combined.

    Hash the example, measurement and proposal files, theory and metric
    sources, native extension and scan code. Missing inputs stop the check.
    """
    example = PROJECT / f"EXAMPLE_EVALUATE{case}.yaml"
    source = yaml_load_file(str(example))
    dataset = PROJECT / "data" / source["likelihood"][LIKELIHOOD]["data_file"]
    paths = [
        example,
        dataset,
        Path(__file__),
        Path(ci.__file__),
        PROJECT / "interface/cosmolike_des_3pcf_interface.py",
        PROJECT / "tests/cocoa_test_utils.py",
        CORE / "cosmolike_notebook_utils/fisher.py",
        CORE / "shared_test_units/common.py",
        CORE / "shared_test_units/survey_points_and_blocks.py",
    ]
    for line in dataset.read_text().splitlines():
        key, _, value = line.partition("#")[0].partition("=")
        if key.strip().endswith("_file") and value.strip():
            paths.append(dataset.parent / value.strip())

    for pattern in ("*.yaml", "*.py"):
        paths.extend(sorted((PROJECT / "likelihood").glob(pattern)))
    for pattern in ("*.yaml", "*.py"):
        paths.extend(sorted((CORE / "theory/bihalofit").glob(pattern)))
    for pattern in ("*.c", "*.cpp", "*.h", "*.hpp"):
        paths.extend(sorted((CORE / "cosmolike/3pcf").rglob(pattern)))
    for path in sorted(REFERENCE.iterdir()):
        if path.is_file():
            paths.append(path)

    digest = hashlib.sha256(yaml.safe_dump(trials).encode())
    for path in paths:
        if not path.is_file():
            raise ValueError(
                f"Fingerprint input {path} is missing; restore it and restart."
            )
        digest.update(str(path.relative_to(PROJECT.parents[1])).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def sigma_model(source):
    """Build a CAMB-only model for the sigma8 cut from one Evaluate input.

    The proposal already applied the survey priors. Exclude their nuisance
    coordinates and the bispectrum here. The caller closes the model.
    """
    params = {}
    for key, value in source["params"].items():
        if not key.startswith("DES_"):
            params[key] = value
    return common.make_model(info={
        "likelihood": {"one": None},
        "theory": {"camb": deepcopy(source["theory"]["camb"])},
        "params": params,
    })


def ordered(
    parts,  # lists of (row index, value), one per rank
    count,  # number of rows in the input list
):
    """Restore the input order. A lost or duplicate row invalidates the test."""
    rows = [None] * count
    for part in parts:
        for index, value in part:
            if index < 0 or index >= count or rows[index] is not None:
                raise ValueError(f"Unexpected or repeated row {index}.")
            rows[index] = value
    if any(value is None for value in rows):
        raise ValueError("Missing point after MPI gather.")
    return rows


def gather_rows(
    comm,  # MPI communicator, or None in serial mode
    local,  # indexed work on this rank
    count,  # expected total
):
    """Return ordered results on all ranks so they use identical next steps."""
    if comm is None:
        parts = [local]
    else:
        parts = comm.allgather(local)
    return ordered(parts=parts, count=count)


def assigned(
    count,  # number of independent points
    comm,  # MPI communicator, or None for one process
):
    """Return the row indices assigned to this rank at one accuracy setting."""
    if comm is None:
        return range(count)
    return range(comm.rank, count, comm.size)


def draw(
    source,  # unmodified Cobaya example
    proposal,  # conditional Fisher input
    comm,  # MPI communicator or None
):
    """Return 25 focused and 50 broad points with their CAMB sigma8.

    Refill the inner region and outer shell separately after the sigma8
    cut. MPI completion order never affects which points are kept.
    """
    options = {
        "info": proposal,
        "reference_dir": REFERENCE,
        "bounded": True,
    }
    names, center, covariance = survey_points.fisher_region(**options)
    precision = np.linalg.inv(covariance)
    inner, outer = common.focused_limits(dimension=len(names))
    quotas = [common.FOCUSED_INNER, common.FOCUSED_SHELL, 2 * GROUP_SIZE]
    focused = []
    broad = []
    with sigma_model(source) as model:
        for batch in range(20):
            near, wide = survey_points.draw_points(
                seed=SEED + batch,
                count=GROUP_SIZE,
                **options,
            )
            candidates = []
            groups = []
            if quotas[0] or quotas[1]:
                for point in near:
                    offset = np.array([point[key] for key in names]) - center
                    radius = float(offset @ precision @ offset)
                    if not np.isfinite(radius) or radius > outer:
                        raise ValueError("Focused draw outside the 95% region.")
                    group = 0 if radius <= inner else 1
                    if quotas[group]:
                        candidates.append(point)
                        groups.append(group)
            if quotas[2]:
                candidates.extend(wide)
                groups.extend([2] * len(wide))

            local = []
            for index in assigned(count=len(candidates), comm=comm):
                value = common.camb_sigma8(model=model, point=candidates[index])
                if not np.isfinite(value):
                    raise ValueError(f"CAMB sigma8 failed at batch {batch}, row {index}.")
                local.append((index, value))

            values = gather_rows(
                comm=comm,
                local=local,
                count=len(candidates),
            )
            for index, value in enumerate(values):
                group = groups[index]
                if not quotas[group] or not SIGMA8[0] <= value <= SIGMA8[1]:
                    continue
                record = (candidates[index], value, group, batch, index)
                if group == 2:
                    broad.append(record)
                else:
                    focused.append(record)
                quotas[group] -= 1

            if comm is None or comm.rank == 0:
                print(f"Progress: {len(focused)} focused, {len(broad)} broad points",
                      flush=True)
            if sum(quotas) == 0:
                return focused + broad
    raise ValueError(f"Too few admissible draws. Still needed {quotas}.")


def predict(
    source,  # one Evaluate configuration
    controls,  # native factors for one trial
    points,  # ordered joint parameter dictionaries
    comm,  # MPI communicator or None
):
    """Return retained joint predictions and the retained covariance.

    Each worker uses one model for its subset of the points. Also save the
    shear contribution after applying the same linear map, so a mixed
    compression matrix need never be split into putative shear and Map3 rows.
    """
    info = deepcopy(source)
    like = info["likelihood"][LIKELIHOOD]
    like["threepcf_accuracy"] = controls.copy()
    like["omp_threads"] = int(os.environ["OMP_NUM_THREADS"])
    info.pop("sampler", None)
    info.pop("output", None)
    info["timing"] = False

    start = time.perf_counter()
    local = []
    covariance = None
    indices = assigned(count=len(points), comm=comm)
    if indices:
        with common.make_model(info=info) as model:
            likelihood = model.likelihood[LIKELIHOOD]
            if likelihood.accuracy != controls:
                raise ValueError("Loaded controls differ from the requested trial.")
            covariance = np.array(ci.get_joint_covariance(), copy=True)
            for index in indices:
                posterior = model.logposterior(
                    params_values=points[index],
                    cached=False,
                )
                if not np.isfinite(posterior.logpost):
                    raise ValueError(f"Nonfinite posterior at row {index + 1}.")

                full = np.array(likelihood.last_datavector, copy=True)
                joint = np.array(ci.select_joint_data_vector(prediction=full))
                full[likelihood.map_indices] = 0.0
                shear = np.array(ci.select_joint_data_vector(prediction=full))
                if not np.isfinite(joint).all() or not np.isfinite(shear).all():
                    raise ValueError(f"Nonfinite prediction at row {index + 1}.")
                local.append((index, (joint, shear)))

    # Time only the work before the collective wait. Rank zero always owns
    # the first point, even when there are more ranks than points.
    elapsed = time.perf_counter() - start
    seconds = [elapsed]
    if comm is not None:
        seconds = comm.allgather(elapsed)
        first = comm.bcast(covariance, root=0)
        if indices and not np.array_equal(first, covariance):
            raise ValueError("Different retained covariances on MPI ranks.")
        covariance = first

    vectors = gather_rows(
        comm=comm,
        local=local,
        count=len(points),
    )
    return np.asarray(vectors), covariance, seconds


def distances(
    candidate,  # (points, 2, modes), joint and shear predictions
    target,  # corresponding predictions with stricter controls
    precision,  # inverse retained covariance in the same basis
):
    """Return joint, shear, Map3 and signed cross terms per point.

    Only the joint distance sets the accuracy limit. The two contributions
    share the same precision. Their cross term can have either sign.
    """
    if candidate.shape != target.shape or candidate.shape[1:] != (2, len(precision)):
        raise ValueError("Prediction and precision dimensions disagree.")
    if not np.isfinite(candidate).all() or not np.isfinite(target).all():
        raise ValueError("Invalid nonfinite prediction; rerun the affected setting.")
    if not np.isfinite(precision).all():
        raise ValueError("Invalid nonfinite precision; check the retained covariance.")
    delta = candidate - target
    joint = delta[:, 0]
    shear = delta[:, 1]
    aperture = joint - shear
    scores = np.empty((len(delta), 4))
    for column, residual in enumerate((joint, shear, aperture)):
        scores[:, column] = np.sum((residual @ precision) * residual, axis=1)
    scores[:, 3] = 2 * np.sum((shear @ precision) * aperture, axis=1)

    if not np.isfinite(scores).all() or np.any(scores[:, :3] < 0):
        raise ValueError("Invalid covariance-weighted prediction distance.")
    return scores


def report(
    records,  # named (points, 4) arrays from distances()
    folder,  # destination for summaries and point-by-point scores
    stage,  # scan or nmodels
):
    """Save the measured errors and return whether the numerical checks pass.

    Broad misses with ordinary settings diagnose accuracy away from the
    forecast region. The focused ordinary result must agree with both
    refined predictions. An unstable reference invalidates either comparison.
    """
    required_names = {"ordinary", "ordinary_vs_finer", "reference_vs_finer"}
    for name in required_names:
        if name not in records:
            raise ValueError(f"Missing {name} scores; rerun the complete stage.")
    expected_count = 2 * GROUP_SIZE if stage == "scan" else TOTAL
    for name, scores in records.items():
        if scores.shape != (expected_count, 4) or not np.isfinite(scores).all():
            raise ValueError(
                f"Invalid {name} scores with shape {scores.shape}; expected "
                f"{(expected_count, 4)} finite values. Rerun the stage."
            )
        if np.any(scores[:, :3] < 0):
            raise ValueError(f"Invalid negative {name} distance; check the covariance.")

    header = (
        "comparison\tsample\tcount\tmedian\tmaximum\tmisses\tworst_row"
        "\tgate\tstatus"
    )
    lines = [header]
    failed = []
    checked = 0
    print("Comparison with combined refinement     focused           broad")
    print("                                   median  max  miss   median  max  miss")
    for name, scores in records.items():
        cells = []
        for sample, start, stop in [
            ("focused", 0, GROUP_SIZE),
            ("broad", GROUP_SIZE, len(scores)),
        ]:
            values = scores[start:stop, 0]
            worst = int(np.argmax(values))
            median = float(np.median(values))
            maximum = float(values[worst])
            misses = int(np.count_nonzero(values >= LIMIT))
            cells.append(f"{median:6.2f} {maximum:6.2f} {misses:3d}")
            gate = name == "reference_vs_finer" or (
                sample == "focused" and name in ("ordinary", "ordinary_vs_finer")
            )
            status = "advisory"
            if gate:
                checked += len(values)
                status = "fail" if misses else "pass"
                for index in np.flatnonzero(values >= LIMIT):
                    failed.append(
                        f"{name}, {sample} row {start + index + 1}, "
                        f"Δχ²={values[index]:.4g}"
                    )
            lines.append(
                f"{name}\t{sample}\t{len(values)}\t{median:.17g}\t"
                f"{maximum:.17g}\t{misses}\t{start + worst + 1}\t"
                f"{'required' if gate else 'advisory'}\t{status}"
            )
        print(f"{name:<32} {cells[0]}   {cells[1]}")

    np.savez(folder / f"{stage}_scores.npz", **records)
    (folder / f"{stage}.tsv").write_text("\n".join(lines) + "\n")
    print(f"{checked} checked, {checked - len(failed)} passed, {len(failed)} failed")
    for message in failed:
        print(f"FAIL {message}")
    return not failed


def save_draw(
    folder,  # one case in the current run
    stamp,  # digest of the case inputs
    rows,  # accepted rows in focused, then broad order
):
    """Save a numeric matrix with named columns and the generating seeds."""
    names = list(rows[0][0])
    samples = []
    for point, sigma8, group, batch, index in rows:
        values = [point[name] for name in names]
        samples.append(values + [sigma8, group, SEED + batch, index])
    np.savez(
        folder / "points.npz",
        stamp=stamp,
        names=names,
        samples=samples,
    )


def read_draw(
    folder,  # folder containing points.npz
    stamp,  # expected digest of the current case
):
    """Check the scientific inputs and restore dictionaries in sample order."""
    with np.load(folder / "points.npz", allow_pickle=False) as saved:
        if saved["stamp"].item() != stamp:
            raise ValueError("Saved points belong to different case inputs.")
        names = saved["names"].tolist()
        rows = saved["samples"]
    if rows.shape != (TOTAL, len(names) + 4) or not np.isfinite(rows).all():
        raise ValueError("Incomplete or nonfinite sample.")
    groups = rows[:, -3]
    if (np.count_nonzero(groups[:GROUP_SIZE] == 0) != common.FOCUSED_INNER
            or np.count_nonzero(groups[:GROUP_SIZE] == 1) != common.FOCUSED_SHELL
            or not np.all(groups[GROUP_SIZE:] == 2)):
        raise ValueError("Incorrect focused and broad point counts.")
    if np.any(rows[:, -4] < SIGMA8[0]) or np.any(rows[:, -4] > SIGMA8[1]):
        raise ValueError("Saved sigma8 outside the test region.")
    if len(np.unique(rows[:, :-4], axis=0)) != TOTAL:
        raise ValueError("Duplicate parameter point.")

    points = []
    for row in rows:
        points.append(dict(zip(names, row[:-4], strict=True)))
    return points


def measure(
    source,  # original example
    trials,  # independent controls keyed by setting name
    points,  # the 75 accepted draws
    args,  # command line including output and stage
    comm,  # MPI communicator or None
    stamp,  # fingerprint of all case and prediction inputs
):
    """Measure the 50-point scan or finish the 75-point accuracy check.

    Reuse the first 50 rows only for the same saved draw. Compare
    predictions in the same retained basis at a fixed covariance.
    """
    folder = args.output
    root = comm is None or comm.rank == 0
    point_id = hashlib.sha256((folder / "points.npz").read_bytes()).hexdigest()
    names = list(trials)
    block = points[:2 * GROUP_SIZE]
    sample = "25 focused and 25 broad points"
    prefix = {}
    covariance = None
    archive = folder / "scan_predictions.npz"
    if args.stage == "nmodels":
        names = ["ordinary", "reference", "finer"]
        block = points[2 * GROUP_SIZE:]
        sample = "25 additional broad points"
        with np.load(archive, allow_pickle=False) as saved:
            if saved["point_id"].item() != point_id:
                raise ValueError("The scan and N-model check have different draws.")
            if "stamp" not in saved:
                raise ValueError("Saved scan has no input fingerprint. Rerun scan.")
            if saved["stamp"].item() != stamp:
                raise ValueError("Saved scan predictions use changed inputs. Rerun scan.")
            covariance = saved["covariance"]
            if not np.isfinite(covariance).all():
                raise ValueError("Saved scan covariance is nonfinite. Rerun scan.")
            for name in names:
                prefix[name] = saved[name]
                if prefix[name].shape != (2 * GROUP_SIZE, 2, len(covariance)):
                    raise ValueError(f"Incomplete saved predictions for {name}.")
                if not np.isfinite(prefix[name]).all():
                    raise ValueError(
                        f"Nonfinite saved predictions for {name}. Rerun scan."
                    )

    predictions = {}
    work = []
    for number, name in enumerate(names, start=1):
        if root:
            print(f"Progress: {number}/{len(names)} {name}, {sample}", flush=True)
        values, current, seconds = predict(
            source=source,
            controls=trials[name],
            points=block,
            comm=comm,
        )
        if covariance is None:
            covariance = current
        if not np.array_equal(current, covariance):
            raise ValueError(f"The retained covariance changed for {name}.")
        if prefix:
            values = np.concatenate((prefix[name], values), axis=0)
        predictions[name] = values
        work.append(seconds)

    if not root:
        return True

    np.savez(
        folder / f"{args.stage}_predictions.npz",
        point_id=point_id,
        stamp=stamp,
        covariance=covariance,
        **predictions,
    )
    np.savetxt(
        folder / f"{args.stage}_rank_seconds.txt",
        work,
        header="Seconds by MPI rank. Row order " + " ".join(names),
    )
    precision = u.joint_precision(covariance=covariance)
    records = {}
    for name in names:
        if name in ("reference", "finer"):
            continue
        records[name] = distances(
            candidate=predictions[name],
            target=predictions["reference"],
            precision=precision,
        )
    records["ordinary_vs_finer"] = distances(
        candidate=predictions["ordinary"],
        target=predictions["finer"],
        precision=precision,
    )
    records["reference_vs_finer"] = distances(
        candidate=predictions["reference"],
        target=predictions["finer"],
        precision=precision,
    )
    return report(
        records=records,
        folder=folder,
        stage=args.stage,
    )


def main():
    """Run one stage, using MPI only when explicitly requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "draw", "scan", "nmodels"))
    parser.add_argument("--case", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()

    comm = None
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    root = comm is None or comm.rank == 0
    source, proposal, trials = read_case(args.case)
    if not hasattr(ci, "init_velocity_shear"):
        raise RuntimeError("Rebuild the DES 3PCF extension with the current interface.")
    stamp = fingerprint(case=args.case, trials=trials)
    folder = args.output
    if root:
        folder.mkdir(parents=True, exist_ok=True)

    if args.stage == "check":
        description = survey_points.point_source(
            info=proposal,
            reference_dir=REFERENCE,
            bounded=True,
        )
        # All six cases borrow a single proposal. Matching class names
        # alone do not imply the same dataset, alignment or compression.
        like = proposal["likelihood"][LIKELIHOOD]
        setup = {
            "case": args.case,
            "stamp": stamp,
            "data_file": like["data_file"],
            "proposal": "tests/fisher_reference/w0wa, sampling only",
            "conditioned": description["conditioned_fixed_parameters"],
            "prior_only": description["prior_only_parameters"],
            "seed": SEED,
            "sigma8": list(SIGMA8),
            "limit": LIMIT,
            "cosmolike": {},
            "theory": source["theory"],
            "settings": trials,
        }
        for key in ("accuracyboost", "integration_accuracy", "integration_accuracy_ss",
                    "ell_internal", "fpt_internal_boost", "power_nk", "power_nz",
                    "kmax_boltzmann", "projection_settings", "xi_ell", "xi_theta_count"):
            setup["cosmolike"][key] = like[key]
        if root:
            text = yaml.safe_dump(setup, sort_keys=False)
            (folder / "settings.yaml").write_text(text)
            print(f"Case {args.case}: {len(trials)} settings configured; "
                  "numerical predictions pending.")
        return 0

    with (folder / "settings.yaml").open() as stream:
        if yaml.safe_load(stream)["stamp"] != stamp:
            raise ValueError("Inputs changed after check. Start a fresh run.")
    if args.stage == "draw":
        rows = draw(
            source=source,
            proposal=proposal,
            comm=comm,
        )
        if root:
            save_draw(
                folder=folder,
                stamp=stamp,
                rows=rows,
            )
            print(f"Saved {GROUP_SIZE} focused and {2 * GROUP_SIZE} broad points.")
        return 0

    points = read_draw(folder=folder, stamp=stamp)
    passed = measure(
        source=source,
        trials=trials,
        points=points,
        args=args,
        comm=comm,
        stamp=stamp,
    )
    if comm is not None:
        passed = comm.bcast(passed, root=0)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
