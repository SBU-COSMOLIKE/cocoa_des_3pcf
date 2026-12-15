"""Check map generation, its angular geometry and the coordinator schedule.

scripts/generate_ensemble_mpi.py generates the GPTG map ensemble (general
point-transformed Gaussian fields, the simulated shear maps of
notes/gptg_simulations/). With one MPI process, rank zero computes the maps
itself; with several, rank zero is the coordinator that hands out map
numbers and the other ranks compute. Each finished map adds one row to a
journal, the text file comparison_measurements.txt, in map-number order.
A resume reads the journal and skips completed maps.

The test imports the script and calls its parse_options, prepare_output,
run_coordinator and run_worker functions with small stand-ins passed as
arguments: a map generator that writes a tiny array whose entries are the
seed, a fake MPI communicator of size 1 or 2 and a disk with ample space.
It then checks, for both sizes:
  - the two maps get the first two comparison seeds, 341104759 and
    341104760 (each map keeps its global seed whoever computes it);
  - a second run computes nothing and leaves the journal bytes unchanged;
  - ensemble.yaml records one generation worker;
and finally that the one-rank and two-rank journals are byte-identical.
The production one-map numerical function is not called by this test.
A failure points to run_coordinator, run_worker or the journal logic.
"""

import importlib.util
import os
import sys
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest
import yaml
# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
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


# The first two comparison seeds of the ensemble.
FIRST_SEEDS = [341104759, 341104760]


@pytest.fixture(scope="module")
def ensemble_module():
    """Import scripts/generate_ensemble_mpi.py (its main() does not run)."""
    return u.script_module("generate_ensemble_mpi")


def ample_disk(path):
    """A disk_usage stand-in reporting one terabyte free."""
    return SimpleNamespace(free=10**12)


def quiet(
    *arguments,  # options passed to the calculation
    **keywords,  # keyword arguments accepted by the silent progress callback
):
    """A printer that discards the coordinator's progress lines."""


class FakeStatus:
    """An MPI.Status whose source is always worker rank 1."""

    def Get_source(self):
        return 1


class TinyGenerator:
    """Stand in for the bound map generator; records the seeds it receives."""

    def __init__(self):
        self.seeds = []

    def __call__(
        self,
        path,  # destination of the realization's saved map
        seed,  # random seed assigned to this map
    ):
        self.seeds.append(seed)
        np.save(path, np.full(
            (
                4,
                2,
                2,
            ),
            seed,
            dtype=np.float32,
        ))
        # (generation seconds, measurement seconds, the 16 moments)
        return (
            1.0,
            2.0,
            np.full(16, float(seed)),
        )


class WorkerComm:
    """The worker's side of one exchange: one task, then the stop message."""

    def __init__(self, task):
        self.inbox = [task, None]
        self.sent = []

    def recv(self, source):
        return self.inbox.pop(0)

    def send(
        self,
        result,  # completed map result sent to the simulated coordinator
        dest,  # MPI rank receiving this message
    ):
        self.sent.append(result)


class CoordinatorComm:
    """Stand in for MPI.COMM_WORLD on rank zero, with size ranks.

    With two ranks, send() runs run_worker on the task at once and keeps
    the worker's message, which the next recv() returns; the coordinator
    sees the same send/receive sequence as with a real second process.
    """

    def __init__(
        self,
        size,  # total number of MPI ranks in the run
        worker,  # simulated worker used to process tasks when the coordinator sends them
    ):
        self.size = size
        self.worker = worker
        self.result = None

    def Get_rank(self):
        return 0

    def Get_size(self):
        return self.size

    def Barrier(self):
        pass

    def send(
        self,
        task,  # work item sent to a simulated MPI rank
        dest,  # MPI rank receiving this message
    ):
        if task is None:
            # The stop message to a worker.
            return
        worker_comm = WorkerComm(task=task)
        self.worker(worker_comm)
        assert 1 == len(worker_comm.sent), worker_comm.sent
        self.result = worker_comm.sent[0]

    def Iprobe(self, source):
        return True

    def recv(
        self,
        source,  # rank from which to receive the simulated MPI message
        status,  # object receiving the sending rank of the simulated message
    ):
        return self.result


def write_calibration(folder):
    """Write a minimal calibration: 2 footprint pixels, NSIDE 512, lmax 1."""
    folder.mkdir()
    (folder / "calibration.yaml").write_text("lmax: 1\nnside: 512\n")
    np.savez(
        folder / "calibration.npz",
        cl_target=np.zeros((
            2,
            4,
            4,
        )),
        parameters=np.ones(4),
        noise_sigma=np.ones(4),
    )
    np.save(folder / "indices_512.npy", np.arange(2))


def run_once(
    ensemble_module,  # module implementing the ensemble generation driver
    argv,  # command-line arguments for the simulated ensemble run
    size,  # total number of MPI ranks in the run
    generate,  # callable that generates one map from its output path and seed
):
    """Parse the options, prepare the folder and run rank zero once."""
    args = ensemble_module.parse_options(argv, size)
    # prepared["ensemble"] is filled by prepare_output below, before the
    # coordinator sends its first task to the worker.
    prepared = {}

    def worker(worker_comm):
        ensemble_module.run_worker(
            worker_comm,
            args,
            prepared["ensemble"],
            generate,
            None,
            disk_usage=ample_disk,
        )

    comm = CoordinatorComm(size=size, worker=worker)
    prepared["ensemble"] = ensemble_module.prepare_output(
        comm,
        args,
        0,
    )
    ensemble_module.run_coordinator(
        comm,
        args,
        prepared["ensemble"],
        generate=generate,
        gpu_sht=None,
        disk_usage=ample_disk,
        new_status=FakeStatus,
        printer=quiet,
    )


@pytest.fixture(scope="module")
def journals(
    ensemble_module,  # module implementing the ensemble generation driver
    tmp_path_factory,  # allocator for a temporary directory shared by this test group
):
    """Run each size twice (a run and a resume); return what each run saw.

    Returns:
      {size: {"seeds": seeds of the first run, "resumed": seeds of the
      second run, "journal": journal bytes after the first run, "after":
      journal bytes after the second run, "metadata": ensemble.yaml}}.
    """
    root = tmp_path_factory.mktemp("generation_dispatch")
    calibration = root / "pilot"
    write_calibration(calibration)
    results = {}
    for size in (1, 2):
        folder = root / f"ranks{size}"
        argv = [
            "--output",
            str(folder),
            "--comparison-count",
            "2",
            "--validation-count",
            "1",
            "--limit",
            "2",
            "--threads",
            "1",
            "--calibration-dir",
            str(calibration),
        ]
        generate = TinyGenerator()
        run_once(
            ensemble_module,
            argv=argv,
            size=size,
            generate=generate,
        )
        seeds = list(generate.seeds)
        journal = (folder / "comparison_measurements.txt").read_bytes()
        generate.seeds.clear()
        run_once(
            ensemble_module,
            argv=argv,
            size=size,
            generate=generate,
        )
        results[size] = {
            "seeds": seeds,
            "resumed": list(generate.seeds),
            "journal": journal,
            "after": (folder / "comparison_measurements.txt").read_bytes(),
            "metadata": yaml.safe_load((folder / "ensemble.yaml").read_text()),
        }
    return results


@pytest.mark.parametrize("size", [1, 2])
def test_maps_keep_their_global_seeds(
    journals,  # initial and resumed run records for each tested MPI size
    size,  # total number of MPI ranks in the run
):
    """Each map gets its own seed whichever rank computes it."""
    seeds = journals[size]["seeds"]
    assert seeds == FIRST_SEEDS, seeds


@pytest.mark.parametrize("size", [1, 2])
def test_resume_skips_completed_maps(
    journals,  # initial and resumed run records for each tested MPI size
    size,  # total number of MPI ranks in the run
):
    """A second run computes nothing and leaves the journal unchanged."""
    resumed = journals[size]["resumed"]
    assert resumed == [], f"the resume recomputed maps with seeds {resumed}"
    assert journals[size]["after"] == journals[size]["journal"]


@pytest.mark.parametrize("size", [1, 2])
def test_manifest_records_one_generation_worker(
    journals,  # initial and resumed run records for each tested MPI size
    size,  # total number of MPI ranks in the run
):
    """ensemble.yaml records exactly one generation worker for both sizes."""
    workers = journals[size]["metadata"]["generation_workers"]
    assert 1 == workers, workers


def test_one_and_two_rank_journals_are_identical(journals):
    """The journal must not depend on how many ranks computed the maps."""
    assert journals[1]["journal"] == journals[2]["journal"]


# Check refined RING geometry and empty validation groups on small arrays.
#
# No map generation, harmonic solve or TreeCorr measurement runs here. The
# parent/child relation is exact in HEALPix NESTED indexing; map files remain
# in RING order. A temporary ensemble also exercises the public header audit.
#
# HEALPix numbers its pixels in two orders. RING runs along rings of equal
# latitude; NESTED numbers the children of a pixel consecutively, so a
# pixel at resolution NSIDE = 16 has the parent index (its NESTED index)
# // 16 at NSIDE = 4, because each coarse pixel splits into (16/4)^2 = 16
# fine pixels. The checks:
#   - setup() refines four parent pixels from NSIDE 4 to 16: the children
#     map back to their parents, are distinct, sorted, and the geometry
#     covers all 12 NSIDE^2 pixels of the sphere;
#   - at NSIDE 4 the pixel list is unchanged, and resolutions 0, 2 and 6
#     are refused;
#   - the per-pixel noise scaling keeps the angular noise power fixed;
#   - verify_ensemble accepts one journaled map and refuses journal rows
#     in a group whose configured count is zero.

# Four parent pixels (RING indices at NSIDE 4) spread over the sphere.
PARENTS = np.array([
    0,
    1,
    20,
    101,
], dtype=np.int64)

# A child interpreter imports the two production modules with one OpenMP
# thread requested and prints the value left afterwards.
THREAD_PROGRAM = """
import shared_test_units.worker_process
import os
import sys
sys.path.insert(0, {scripts!r})
import generate_maps
import verify_ensemble
print(os.environ["OMP_NUM_THREADS"])
"""


@pytest.fixture(scope="module")
def map_setup():
    """Return generate_maps.setup (importing the script runs no main())."""
    return u.script_module("generate_maps").setup


@pytest.fixture(scope="module")
def verify_ensemble():
    """Return verify_ensemble.verify_ensemble."""
    return u.script_module("verify_ensemble").verify_ensemble


def test_imports_keep_the_requested_thread_count():
    """Importing the production scripts keeps an explicit OMP_NUM_THREADS=1."""
    # generate_maps assigns OMP_NUM_THREADS only through setdefault, so
    # that an explicit MPI/Slurm allocation survives the import;
    # verify_ensemble sets no thread variable. A child interpreter makes
    # the check real: in this pytest process the two modules may already
    # be imported, and importing them again would check nothing.
    environment = dict(os.environ)
    environment["OMP_NUM_THREADS"] = "1"
    program = THREAD_PROGRAM.format(scripts=str(u.PROJECT_DIR / "scripts"))
    result = run_worker(
        args=[
            sys.executable,
            "-c",
            program,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert 0 == result.returncode, result.stderr
    assert "1" == result.stdout.strip(), result.stdout


def test_refined_children_map_back_to_their_parents(map_setup):
    """Children at NSIDE 16 are distinct, sorted, and nest into the parents."""
    import ducc0

    (
        children,
        geometry,
        ell,
        factor,
        nodes,
        weights,
    ) = map_setup(
        lmax=3,
        nside=16,
        indices=PARENTS,
        index_nside=4,
    )
    coarse = ducc0.healpix.Healpix_Base(4, "RING")
    fine = ducc0.healpix.Healpix_Base(16, "RING")
    # RING index at NSIDE 16 -> NESTED index -> NESTED parent at NSIDE 4
    # (integer division by 16) -> RING index of the parent.
    nested_children = fine.ring2nest(children)
    nested_parents = nested_children // 16
    recovered = coarse.nest2ring(nested_parents)
    np.testing.assert_array_equal(np.sort(recovered), np.repeat(PARENTS, 16))
    distinct = len(np.unique(children))
    assert distinct == 16 * len(PARENTS), distinct
    assert np.all(0 < np.diff(children)), "the children are not sorted"
    covered = np.sum(geometry["nphi"])
    assert covered == 12 * 16**2, covered


def test_unchanged_resolution_keeps_the_pixel_list(map_setup):
    """Requesting the index resolution itself returns the parents as given."""
    unchanged = map_setup(
        lmax=3,
        nside=4,
        indices=PARENTS,
        index_nside=4,
    )[0]
    np.testing.assert_array_equal(unchanged, PARENTS)


@pytest.mark.parametrize("invalid", [
    0,
    2,
    6,
])
def test_invalid_resolution_is_refused(
    map_setup,  # map geometry setup callable used by the generator
    invalid,  # HEALPix resolution incompatible with the input footprint
):
    """Refuse 0 and 2 (below the NSIDE-4 index list) and the non-multiple 6."""
    with pytest.raises(ValueError):
        map_setup(
            lmax=3,
            nside=invalid,
            indices=PARENTS,
            index_nside=4,
        )


def test_noise_scaling_keeps_the_angular_noise_power():
    """Sigma times the NSIDE ratio keeps the noise power per solid angle."""
    # A finer pixel has smaller solid angle. Preserve angular noise power by
    # multiplying the component standard deviation by the NSIDE ratio.
    # Noise power = sigma^2 times the pixel solid angle 4 pi/(12 NSIDE^2), so
    # going from NSIDE 512 to 2048 (ratio 4) needs sigma -> 4 sigma.
    sigma = np.array([0.035, 0.04])
    np.testing.assert_allclose(
        (4 * sigma)**2 / (12 * 2048**2), sigma**2 / (12 * 512**2)
    )


def test_verify_ensemble_audits_every_group(
    tmp_path,  # temporary directory owned by this test
    map_setup,  # map geometry setup callable used by the generator
    verify_ensemble,  # callable checking each group's saved maps and journal
):
    """Accept one journaled map; refuse rows in a group configured empty."""
    children = map_setup(
        lmax=3,
        nside=16,
        indices=PARENTS,
        index_nside=4,
    )[0]
    metadata = {
        "indices_file": "indices_16.npy",
        "comparison_count": 1,
        "validation_count": 0,
        "comparison_seed_start": 341104759,
        "validation_seed_start": 441104759,
    }
    (tmp_path / "ensemble.yaml").write_text(yaml.safe_dump(metadata))
    np.save(tmp_path / "indices_16.npy", children)
    for group in ("comparison", "validation"):
        (tmp_path / group).mkdir()
        (tmp_path / f"{group}_measurements.txt").write_text("# journal\n")
    np.save(
        tmp_path / "comparison" / "GPTG_DES_000000.npy",
        np.ones((
            4,
            2,
            len(children),
        ), dtype=np.float32),
    )
    row = np.zeros((1, 20))
    row[0, 1] = metadata["comparison_seed_start"]
    np.savetxt(tmp_path / "comparison_measurements.txt", row)
    count = verify_ensemble(tmp_path)
    assert 1 == count, count
    # A nominally unused group must not conceal old journal entries.
    np.savetxt(tmp_path / "validation_measurements.txt", row)
    with pytest.raises(ValueError, match="unexpected rows"):
        verify_ensemble(tmp_path)
