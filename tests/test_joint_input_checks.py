"""Check the joint likelihood inputs, cache restoration and shear calibration.

Two inputs could produce an apparently successful likelihood although they
are invalid.

1. A covariance whose two triangles disagree. The Cholesky factorization
   of ci.init_joint_data reads one triangle, so it would silently use one
   of two different symmetric matrices. The symmetry test must work in
   correlation units, (C_ij - C_ji)/sqrt(C_ii C_jj): Map3 entries are many
   orders of magnitude below xi entries, and a tolerance in the matrix's
   own units accepts an asymmetric small block.

2. A compression trained on the same simulations as the finite-simulation
   covariance. The Percival likelihood treats the compression T as fixed;
   a T trained on the mocks is a random function of them. The production
   likelihood must refuse a compression file that records such training.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_joint_input_checks.py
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


# A two-entry asymmetric covariance: its triangles hold 1.5 and 0.1, so
# its two symmetric completions (copy the upper or the lower triangle)
# give different chi2.
ASYMMETRIC = np.array([[2.0, 1.5], [0.1, 2.0]])
SYMMETRIC = np.array([[2.0, 0.8], [0.8, 2.0]])


def init(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    data,  # measurement vector in joint survey row order
    covariance,  # joint covariance in the same row order as the data
    compression=None,  # optional linear map from survey rows to retained modes
):
    """Install one small joint dataset with every row selected.

    Arguments:
      compiled         = the project extension;
      data, covariance = the measurement and its covariance;
      compression      = optional [nmode, nrow] linear compression matrix; None
                         installs the uncompressed dataset.
    """
    compiled.init_joint_data(
        data=np.ascontiguousarray(data, dtype=np.float64),
        covariance=np.ascontiguousarray(covariance, dtype=np.float64),
        indices=np.arange(len(data), dtype=np.int32),
        compression=(np.empty((0, 0)) if compression is None
                     else np.ascontiguousarray(compression, dtype=np.float64)),
    )


@pytest.mark.parametrize("scale", [1.0, 1.0e-20])
@pytest.mark.parametrize("transpose", [False, True])
def test_asymmetric_covariance_is_refused_at_every_scale(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    scale,  # overall scaling applied to the trial covariance
    transpose,  # whether to transpose the asymmetric test covariance
):
    """Both orientations are refused, whatever the overall units."""
    matrix = scale * (ASYMMETRIC.T if transpose else ASYMMETRIC)
    with pytest.raises(ValueError, match="not symmetric"):
        init(
            compiled,
            data=np.zeros(2),
            covariance=matrix,
        )


def test_asymmetric_small_block_is_refused(compiled):
    """A small-amplitude block next to a unit block is judged on its own scale."""
    matrix = np.eye(3)
    matrix[1:, 1:] = 1.0e-20 * ASYMMETRIC
    with pytest.raises(ValueError, match="not symmetric"):
        init(
            compiled,
            data=np.zeros(3),
            covariance=matrix,
        )


def test_nonpositive_diagonal_is_refused(compiled):
    """A zero variance leaves the correlation scale undefined."""
    matrix = np.diag([1.0, 0.0])
    with pytest.raises(ValueError, match="positive diagonal"):
        init(
            compiled,
            data=np.zeros(2),
            covariance=matrix,
        )


def test_chi2_is_unchanged_by_the_units_of_each_row(compiled):
    """Rescaling each row with its covariance leaves chi2 unchanged.

    The rows get scales from 1 to 1e-20, as xi and Map3 differ in size;
    every scaled matrix is symmetric and must be accepted.
    """
    # Step 1: a random positive definite 4 x 4 covariance and a residual.
    rng = np.random.default_rng(seed=4)
    factor = rng.standard_normal((4, 4))
    covariance = factor @ factor.T + 4.0 * np.eye(4)
    covariance = 0.5 * (covariance + covariance.T)
    data = rng.standard_normal(4)
    prediction = rng.standard_normal(4)
    init(
        compiled,
        data=data,
        covariance=covariance,
    )
    reference = compiled.compute_joint_chi2(prediction=prediction)

    # Step 2: the same quantities in other units, row by row.
    scales = np.array([
        1.0,
        1.0e-6,
        1.0e-12,
        1.0e-20,
    ])
    scaled = scales[:, None] * covariance * scales[None, :]
    init(
        compiled,
        data=scales * data,
        covariance=scaled,
    )
    value = compiled.compute_joint_chi2(prediction=scales * prediction)
    assert value == pytest.approx(reference, rel=1.0e-12)


def test_compressed_covariance_is_checked_and_used(compiled):
    """A compression with small rows works; a degenerate one is refused."""
    # Step 1: a symmetric covariance with one small row, and a compression.
    covariance = np.diag([
        1.0,
        1.0,
        1.0e-20,
    ])
    covariance[:2, :2] = SYMMETRIC
    data = np.array([
        0.3,
        -0.2,
        2.0e-10,
    ])
    transform = np.array([[
        1.0,
        0.5,
        0.0,
    ], [
        0.0,
        0.0,
        1.0e10,
    ]])
    init(
        compiled,
        data=data,
        covariance=covariance,
        compression=transform,
    )

    # Step 2: chi2 of the compressed vector, computed directly.
    prediction = np.zeros(3)
    residual = transform @ (data - prediction)
    compressed_covariance = transform @ covariance @ transform.T
    expected = residual @ np.linalg.solve(compressed_covariance, residual)
    chi2 = compiled.compute_joint_chi2(prediction=prediction)
    assert chi2 == pytest.approx(expected, rel=1.0e-12)

    # Step 3: a compression row of zeros leaves a zero variance.
    degenerate = np.array([[
        1.0,
        0.5,
        0.0,
    ], [
        0.0,
        0.0,
        0.0,
    ]])
    with pytest.raises(ValueError, match="positive diagonal"):
        init(
            compiled,
            data=data,
            covariance=covariance,
            compression=degenerate,
        )


def dataset_copy(
    directory,  # pytest tmp_path
    compression_file,  # absolute path or "" for no compression
    mock_count,  # finite-simulation count; 0 selects the Gaussian likelihood
):
    """Write case 5's dataset with absolute input paths into directory.

    Arguments:
      directory        = pytest tmp_path.
      compression_file = absolute path or "" for no compression.
      mock_count       = finite-simulation count; 0 selects the Gaussian
                         likelihood.
    Returns:
      the file name of the written dataset.
    """
    absolute = (
        "data_file",
        "cov_file",
        "nz_source_file",
    )
    lines = []
    for line in (PROJECT / "data/des_y3_joint5_sim.dataset").read_text().splitlines():
        key = line.split("=")[0].strip()
        if key in absolute:
            line = f"{key} = {PROJECT / 'data' / line.split('=')[1].strip()}"
        elif "compression_file" == key:
            line = f"compression_file = {compression_file}"
        elif "mock_count" == key:
            line = f"mock_count = {mock_count}"
        lines.append(line)
    name = f"case5_{mock_count}_{Path(compression_file).stem or 'none'}.dataset"
    (directory / name).write_text("\n".join(lines) + "\n")
    return name


def test_production_likelihood_refuses_mock_trained_compression(tmp_path):
    """The real likelihood class enforces the recorded training independence."""
    from cobaya.likelihoods.des_3pcf.joint_shear import joint_shear

    # Step 1: the selected row labels, from the uncompressed dataset (with
    # the Gaussian likelihood: 480 rows and 796 mocks admit no normalized
    # finite-simulation density without compression).
    plain = joint_shear(
        info={
            "path": str(tmp_path),
            "data_file": dataset_copy(
                tmp_path,
                "",
                0,
            ),
        },
    )
    labels = np.array(plain.rows.labels, copy=True)
    assert 480 == labels.size

    # Step 2: two archives that differ only in the recorded training.
    archives = {}
    for independent in (True, False):
        path = tmp_path / f"compression_{str(independent).lower()}.npz"
        np.savez(
            path,
            matrix=np.eye(480)[:80],
            input_labels=labels,
            output_labels=np.array([f"mode_{i}" for i in range(80)]),
            metadata=np.asarray(
                json.dumps(
                    {"covariance_training_independent": independent},
                ),
            ),
        )
        archives[independent] = path

    # Step 3: an independent training is accepted; one on the mocks is refused.
    accepted = joint_shear(
        info={
            "path": str(tmp_path),
            "data_file": dataset_copy(
                tmp_path,
                archives[True],
                796,
            ),
        },
    )
    assert 480 == accepted.rows.values.size
    with pytest.raises(ValueError, match="trained on the simulations"):
        refused_file = dataset_copy(
            tmp_path,
            archives[False],
            796,
        )
        joint_shear(info={"path": str(tmp_path), "data_file": refused_file})

    # Step 4: the Gaussian likelihood (mock_count = 0) makes no such assumption.
    joint_shear(
        info={
            "path": str(tmp_path),
            "data_file": dataset_copy(
                tmp_path,
                archives[False],
                0,
            ),
        },
    )


# Check that the joint dataset keeps no state from an earlier dataset.
#
# ci.init_joint_data replaces the whole joint state: data, covariance,
# selected rows, compression, the Cholesky factor and the finite-simulation
# settings. Dataset A, then a dataset B that differs in every one of these
# (size, selected rows, compression shape, mock count), then A again must
# give exactly what a fresh interpreter gives for A alone. A refused
# dataset must leave no dataset at all, not the previous one.
#
# The finite-simulation settings are the mock count and parameter count of
# a covariance estimated from simulations. With mocks the likelihood uses
# the Percival et al. form, whose exponent get_joint_exponent returns;
# without mocks it is Gaussian and the exponent is zero. Results are
# compared through float.hex(), the exact text form of a double, so the
# comparison with the child process is bit for bit.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_joint_input_checks.py

# Each dataset is built from a seed, so the child interpreter rebuilds the
# same arrays. A has six rows, keeps five and compresses them to three with
# 400 mocks; B has nine rows, keeps four, no compression, Gaussian.
DATASETS = """
import shared_test_units.worker_process
import numpy as np
def dataset(name):
    if name == "A":
        size = 6
        kept = [5, 0, 2, 3, 1]
        modes = 3
        mocks = 400
        seed = 1
    else:
        size = 9
        kept = [8, 1, 4, 6]
        modes = 0
        mocks = 0
        seed = 2
    rng = np.random.default_rng(seed)
    factor = rng.standard_normal((size, size))
    covariance = factor @ factor.T + size * np.eye(size)
    covariance = 0.5 * (covariance + covariance.T)
    compression = (rng.standard_normal((modes, len(kept))) if modes
                   else np.empty((0, 0)))
    return dict(data=rng.standard_normal(size), covariance=covariance,
                indices=np.array(kept, dtype=np.int32), compression=compression,
                mock_count=mocks, parameter_count=2 if mocks else 0)
def summary(compiled, name):
    prediction = np.random.default_rng(7).standard_normal(dataset(name)["data"].size)
    return dict(chi2=compiled.compute_joint_chi2(prediction=prediction).hex(),
                loglike=compiled.compute_joint_loglike(prediction=prediction).hex(),
                exponent=float(compiled.get_joint_exponent()).hex(),
                data=[value.hex() for value in compiled.get_joint_data()],
                covariance=[value.hex()
                            for value in compiled.get_joint_covariance().ravel()])
"""

FRESH = DATASETS + """
import json
import cosmolike_des_3pcf_interface as compiled
compiled.init_joint_data(**dataset("A"))
print(json.dumps(summary(compiled, "A")))
"""


def test_dataset_sequence_matches_a_fresh_interpreter(compiled):
    """A, B, A in one process equals A in a fresh interpreter, bit for bit."""
    namespace = {}
    # exec runs the DATASETS source (the same text the child programs
    # run) with namespace as its globals; the functions it defines stay
    # in namespace.
    exec(DATASETS, namespace)
    dataset, summary = namespace["dataset"], namespace["summary"]

    # Step 1: A, then B (checked against its own expected size), then A.
    compiled.init_joint_data(**dataset("A"))
    first = summary(compiled, "A")
    assert 0.0 < float.fromhex(first["exponent"])
    compiled.init_joint_data(**dataset("B"))
    assert 4 == compiled.get_joint_data().size
    # B is Gaussian: no finite-simulation exponent survives from A.
    assert 0.0 == compiled.get_joint_exponent()
    compiled.init_joint_data(**dataset("A"))
    again = summary(compiled, "A")
    assert again == first

    # Step 2: a fresh interpreter that only ever saw A.
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            "-c",
            FRESH,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    fresh = json.loads(result.stdout.strip().splitlines()[-1])
    assert fresh == first


def test_refused_dataset_leaves_no_dataset(compiled):
    """After a refused init_joint_data, nothing can be scored.

    A caller that catches the refusal must not go on scoring predictions
    against the dataset installed before it.
    """
    namespace = {}
    # exec runs the DATASETS source (the same text the child programs
    # run) with namespace as its globals; the functions it defines stay
    # in namespace.
    exec(DATASETS, namespace)
    dataset = namespace["dataset"]

    # Step 1: a valid dataset that scores.
    compiled.init_joint_data(**dataset("A"))
    prediction = np.zeros(dataset("A")["data"].size)
    assert np.isfinite(compiled.compute_joint_chi2(prediction=prediction))

    # Step 2: a refused dataset: one entry between two selected rows
    # breaks the symmetry of the selected covariance.
    refused = dataset("B")
    first, second = refused["indices"][:2]
    refused["covariance"] = refused["covariance"].copy()
    refused["covariance"][first, second] += 0.5
    with pytest.raises(ValueError, match="not symmetric"):
        compiled.init_joint_data(**refused)

    # Step 3: neither the old nor the refused dataset is active.
    with pytest.raises(ValueError, match="Initialize joint data"):
        compiled.compute_joint_chi2(prediction=prediction)
    with pytest.raises(ValueError):
        compiled.get_joint_exponent()


# Check the multiplicative shear calibration of the Cobaya likelihood.
#
# Terms used in this file:
#   m_i = multiplicative shear calibration of source bin i; the measured
#       shear is (1 + m_i) times the true shear.
#   row factor = the product of (1 + m_i) over the shear legs of a row: two
#       legs for a xi row, three for a Map3 row.
#
# The likelihood applies the row factors after the projection, so changing
# only m_1..m_4 must rescale every row by the ratio of its new and old
# factors, to rounding. Returning to the first point must give the first
# data vector bit for bit: no state of the displaced point may survive.
# Every evaluation passes cached=False: Cobaya otherwise serves a revisited
# point from its state cache without calling logp, and last_datavector
# would still hold the previous point's vector.
# The test runs EXAMPLE_EVALUATE3 (CAMB, the bispectrum block and the joint
# xi + Map3 likelihood) at its fiducial point.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_joint_input_checks.py

def row_factors(
    bins,  # source-bin labels for the shear legs of each survey row
    point,  # parameter dictionary with DES_M1..DES_M4
):
    """Return the product of (1 + m_i) over the shear legs of each row.

    Arguments:
      bins  = [nrow, 3] zero-based source bins; xi rows hold -1 in the third
              column.
      point = parameter dictionary with DES_M1..DES_M4.
    Returns:
      one factor per row.
    """
    factors = np.ones(bins.shape[0])
    for row in range(bins.shape[0]):
        for source in bins[row]:
            if 0 <= source:
                factors[row] *= 1.0 + point[f"DES_M{source + 1}"]
    return factors


def test_calibration_rescales_each_row_and_restores():
    """Only m_i changes: rows scale by their factor ratio; A/B/A restores."""
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    # ----------------------------------------------------------------------
    # EXAMPLE_EVALUATE3 at its fiducial point, CAMB taken from Cocoa.
    # ----------------------------------------------------------------------
    info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE3.yaml"))
    first = dict(info["sampler"]["evaluate"]["override"])
    info.pop("sampler")
    info.pop("output")
    info["theory"]["camb"]["path"] = str(COCOA / "external_modules/code/CAMB")

    # ----------------------------------------------------------------------
    # The displaced point changes only the four calibrations.
    # ----------------------------------------------------------------------
    second = dict(first)
    second.update(
        DES_M1=0.04,
        DES_M2=-0.02,
        DES_M3=0.01,
        DES_M4=-0.03,
    )

    with get_model(info_or_yaml_or_file=info) as model:
        likelihood = model.likelihood["des_3pcf.joint_shear"]
        bins = np.array(likelihood.rows.bins, copy=True)

        model.logposterior(params_values=first, cached=False)
        baseline = np.array(likelihood.last_datavector, copy=True)
        model.logposterior(params_values=second, cached=False)
        displaced = np.array(likelihood.last_datavector, copy=True)
        model.logposterior(params_values=first, cached=False)
        restored = np.array(likelihood.last_datavector, copy=True)

    # ----------------------------------------------------------------------
    # Both probes are present and every row is computed.
    # ----------------------------------------------------------------------
    assert np.any(0 > bins[:, 2]) and np.any(0 <= bins[:, 2])
    assert np.all(np.isfinite(baseline)) and np.any(0.0 != baseline)

    ratio = row_factors(bins=bins, point=second) / row_factors(bins=bins, point=first)
    np.testing.assert_allclose(
        displaced,
        baseline * ratio,
        rtol=1.0e-14,
        atol=0.0,
    )
    np.testing.assert_array_equal(restored.view(np.uint64), baseline.view(np.uint64))
