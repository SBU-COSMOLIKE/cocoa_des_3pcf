"""Exercise the actual coordinator with fake MPI messages, never TreeCorr.

scripts/measure_full_joint_mpi.py measures the 480-entry joint vector (400
xi rows, 80 Map3 rows) of every simulated map. Rank zero, the coordinator,
gives whole maps to workers; each map is split into tasks, and every
finished task's rows are saved to map_<number>.txt as a checkpoint, so an
interrupted run resumes where it stopped. A map is ready for measurement
when its .npy.ready marker file exists.

The tests import the script and call its run_coordinator and merge_shards
functions, passing a fake communicator, clock and printer as arguments,
on a small file tree:
  - map zero is complete, map one has one completed task, map two has
    none, and map three becomes ready only after the first send;
  - only maps one, two and three are assigned, map one with its 29
    remaining tasks, and a worker is never given a second map before its
    last task returns;
  - the saved rows of maps zero and one are kept, every map ends finite,
    and the old COMPLETE.txt is renamed rather than overwritten;
  - a shard (a run over a subrange of map numbers into its own folder)
    leaves the main results byte-for-byte unchanged;
  - an older measurement definition, an older vector header or a
    different smoke_pixels value is refused before any metadata is
    rewritten or any work is sent, and so is a folder without metadata;
  - merge_shards refuses such shards before copying anything and
    merges consistent ones.
A failure names the assertion; look at run_coordinator or merge_shards.
"""

from collections import deque
import importlib.util
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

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


@pytest.fixture(scope="module")
def joint():
    """Import scripts/measure_full_joint_mpi.py (its main() does not run)."""
    return u.script_module("measure_full_joint_mpi")


class FakeStatus:
    """The one MPI.Status method the coordinator reads: Get_source."""

    def __init__(self):
        self.rank = None

    def Get_source(self):
        return self.rank


class FakeClock:
    """A clock that advances by step_seconds every time it is read.

    The coordinator rescans the .ready markers when ten seconds have
    passed; a step longer than ten makes every loop iteration rescan.
    """

    def __init__(self, step_seconds):
        self.step_seconds = step_seconds
        self.now = 0.0

    def __call__(self):
        value = self.now
        self.now += self.step_seconds
        return value


class FakeComm:
    """Stand in for MPI.COMM_WORLD on the coordinator's side, with 3 ranks.

    send() records an assignment and queues the replies a worker would
    return, one per task; recv() hands them back in order. late_marker is
    a .ready file created after the first send, a map that becomes ready
    while the coordinator runs.
    """

    def __init__(self, late_marker):
        self.late_marker = late_marker
        # Finished tasks waiting to be received, oldest first.
        self.queue = deque()
        # Ranks that received a map and have not returned its last task.
        self.busy = set()
        # Every (map number, task list) handed out.
        self.assignments = []

    def Get_size(self):
        return 3

    def send(
        self,
        task,  # work item sent to a simulated MPI rank
        dest,  # MPI rank receiving this message
    ):
        if task is None:
            # The stop message; it must only go to a rank that owes nothing.
            assert dest not in self.busy, f"rank {dest} stopped while busy"
            return
        assert dest not in self.busy, (
            f"rank {dest} was given a second map before finishing its first"
        )
        self.busy.add(dest)
        number, jobs = task
        self.assignments.append((number, jobs))
        for job in jobs:
            is_last = job == jobs[-1]
            self.queue.append((
                dest,
                number,
                job,
                is_last,
            ))
        self.late_marker.touch()

    def Iprobe(self, source):
        return 0 < len(self.queue)

    def recv(
        self,
        source,  # rank from which to receive the simulated MPI message
        status,  # object receiving the sending rank of the simulated message
    ):
        (
            rank,
            number,
            job,
            is_last,
        ) = self.queue.popleft()
        status.rank = rank
        if is_last:
            self.busy.remove(rank)
        # Tasks below ten are xi tasks (40 rows); the rest are Map3 (4 rows).
        if 10 > job:
            row_count = 40
        else:
            row_count = 4
        return (
            number,
            job,
            np.full(row_count, number + 1.0),
            1.0,
        )


def quiet(
    *arguments,  # options passed to the calculation
    **keywords,  # keyword arguments accepted by the silent progress callback
):
    """A printer that discards the coordinator's progress lines."""


def no_wait(seconds):
    """A sleep that returns at once."""


def metadata_text(
    joint,  # module implementing the joint map measurement and checkpoint handling
    smoke_pixels=0,  # optional limit on the number of pixels used for a short run
):
    """Return the first two lines of a current measurement.txt."""
    return (
        f"measurement_revision={joint.MEASUREMENT_REVISION}\n"
        f"smoke_pixels={smoke_pixels}; smoke outputs are not science vectors.\n"
    )


def coordinator_arguments(
    start,  # first global map number in the requested range
    stop,  # exclusive upper bound on global map numbers
):
    """Return the options run_coordinator reads, for a four-map ensemble."""
    return SimpleNamespace(
        count=4,
        start=start,
        stop=stop,
        wait_for_ready=True,
        smoke_pixels=0,
    )


def run(
    joint,  # module implementing the joint map measurement and checkpoint handling
    folder,  # directory containing the saved maps and their progress records
    output,  # destination for the calculation results
    start,  # first global map number in the requested range
    stop,  # exclusive upper bound on global map numbers
):
    """Run the coordinator once on folder; return its fake communicator."""
    comm = FakeComm(late_marker=folder / "comparison" / "GPTG_DES_000003.npy.ready")
    joint.run_coordinator(
        comm,
        coordinator_arguments(start=start, stop=stop),
        folder,
        output,
        clock=FakeClock(step_seconds=11.0),
        sleep=no_wait,
        new_status=FakeStatus,
        printer=quiet,
    )
    return comm


def make_checkpoint_tree(
    joint,  # module implementing the joint map measurement and checkpoint handling
    folder,  # directory containing the saved maps and their progress records
):
    """Write map zero complete, map one with one task done, maps 1-2 ready.

    Returns:
      output = the full_joint_480/ measurement folder inside folder.
    """
    output = folder / "full_joint_480"
    output.mkdir()
    for group in ("comparison", "validation"):
        (folder / group).mkdir()
    (output / "measurement.txt").write_text(metadata_text(joint))
    header = joint.VECTOR_HEADER
    np.savetxt(
        output / "map_000000.txt",
        np.full(480, 7.0),
        header=header,
    )
    # Task zero of map one is done: its 20 xi+ and 20 xi- rows are saved.
    partial = np.full(480, np.nan)
    partial[:20] = 9.0
    partial[200:220] = 9.0
    np.savetxt(
        output / "map_000001.txt",
        partial,
        header=header,
    )
    for number in (1, 2):
        (folder / "comparison" / f"GPTG_DES_{number:06d}.npy.ready").touch()
    (output / "COMPLETE.txt").write_text("old smaller target")
    return output


def test_whole_map_ownership_and_resume(
    tmp_path,  # temporary directory owned by this test
    joint,  # module implementing the joint map measurement and checkpoint handling
):
    """Assign only incomplete maps, keep saved rows, honor late arrivals."""
    output = make_checkpoint_tree(joint=joint, folder=tmp_path)
    comm = run(
        joint=joint,
        folder=tmp_path,
        output=output,
        start=0,
        stop=4,
    )
    assigned = []
    for number, jobs in comm.assignments:
        assigned.append(number)
    assert assigned == [
        1,
        2,
        3,
    ], assigned
    assert comm.assignments[0][1] == list(range(1, 30)), comm.assignments[0][1]
    for number in range(4):
        values = np.loadtxt(output / f"map_{number:06d}.txt")
        assert np.all(np.isfinite(values)), f"map {number} has unfinished rows"
    saved = np.loadtxt(output / "map_000000.txt")
    np.testing.assert_array_equal(saved, np.full(480, 7.0))
    first_row = np.loadtxt(output / "map_000001.txt")[0]
    assert 9.0 == first_row, f"map one's saved row became {first_row}"
    assert (output / "COMPLETE.before_4.txt").exists()
    complete = (output / "COMPLETE.txt").read_text()
    assert complete.startswith("4 full joint"), complete


def test_shard_leaves_main_results_unchanged(
    tmp_path,  # temporary directory owned by this test
    joint,  # module implementing the joint map measurement and checkpoint handling
):
    """A run over map IDs [2, 4) writes only into its own shard folder."""
    output = make_checkpoint_tree(joint=joint, folder=tmp_path)
    run(
        joint=joint,
        folder=tmp_path,
        output=output,
        start=0,
        stop=4,
    )
    original = (output / "map_000002.txt").read_bytes()
    shard = tmp_path / "full_joint_480_shards" / "2_4"
    shard.mkdir(parents=True)
    comm = run(
        joint=joint,
        folder=tmp_path,
        output=shard,
        start=2,
        stop=4,
    )
    assigned = []
    for number, jobs in comm.assignments:
        assigned.append(number)
    assert assigned == [2, 3], assigned
    assert (output / "map_000002.txt").read_bytes() == original
    complete = (shard / "COMPLETE.txt").read_text()
    assert complete.startswith("2 full joint"), complete


@pytest.mark.parametrize("case", [
    "definition",
    "header",
    "smoke_pixels",
])
def test_legacy_checkpoint_is_refused_before_any_write(
    tmp_path,  # temporary directory owned by this test
    joint,  # module implementing the joint map measurement and checkpoint handling
    case,  # named input configuration selected for this comparison
):
    """Refuse an older folder before rewriting metadata or sending work."""
    make_checkpoint_tree(joint=joint, folder=tmp_path)
    metadata = metadata_text(joint)
    header = joint.VECTOR_HEADER
    if "definition" == case:
        metadata = "legacy definition\n"
    elif "header" == case:
        header = "old vector"
    else:
        metadata = metadata_text(joint, smoke_pixels=24)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "measurement.txt").write_text(metadata)
    np.savetxt(
        legacy / "map_000000.txt",
        np.full(480, 7.0),
        header=header,
    )
    before = (legacy / "measurement.txt").read_bytes()
    comm = FakeComm(late_marker=tmp_path / "comparison" / "GPTG_DES_000003.npy.ready")
    with pytest.raises(ValueError, match="Legacy measurement|smoke_pixels mismatch"):
        joint.run_coordinator(
            comm,
            coordinator_arguments(start=2, stop=4),
            tmp_path,
            legacy,
            clock=FakeClock(step_seconds=11.0),
            sleep=no_wait,
            new_status=FakeStatus,
            printer=quiet,
        )
    assert (legacy / "measurement.txt").read_bytes() == before
    assert comm.assignments == [], comm.assignments


def test_checkpoint_without_metadata_is_refused(
    tmp_path,  # temporary directory owned by this test
    joint,  # module implementing the joint map measurement and checkpoint handling
):
    """Saved vectors without measurement.txt are not a new, empty run."""
    vector = np.full(480, 7.0)
    np.savetxt(
        tmp_path / "map_000000.txt",
        vector,
        header=joint.VECTOR_HEADER,
    )
    with pytest.raises(ValueError):
        joint.check_measurement_revision(tmp_path)


def test_merge_refuses_legacy_shards_then_merges_consistent_ones(
    tmp_path,  # temporary directory owned by this test
    joint,  # module implementing the joint map measurement and checkpoint handling
):
    """Validate every shard before the main folder changes, then fill it."""
    metadata = metadata_text(joint)
    header = joint.VECTOR_HEADER
    target = tmp_path / "full_joint_480"
    good = tmp_path / "full_joint_480_shards" / "0_1"
    bad = tmp_path / "full_joint_480_shards" / "1_2"
    for directory in (
        target,
        good,
        bad,
    ):
        directory.mkdir(parents=True)
        (directory / "measurement.txt").write_text(metadata)
    np.savetxt(
        good / "map_000000.txt",
        np.full(480, 1.0),
        header=header,
    )

    # A shard with an older vector header.
    np.savetxt(
        bad / "map_000001.txt",
        np.full(480, 2.0),
        header="old vector",
    )
    with pytest.raises(ValueError, match="Legacy measurement"):
        joint.merge_shards(tmp_path, printer=quiet)
    assert list(target.glob("map_*.txt")) == []
    assert (target / "measurement.txt").read_text() == metadata

    # A shard measured on a different pixel subset.
    np.savetxt(
        bad / "map_000001.txt",
        np.full(480, 2.0),
        header=header,
    )
    (bad / "measurement.txt").write_text(metadata_text(joint, smoke_pixels=24))
    with pytest.raises(ValueError, match="smoke_pixels mismatch"):
        joint.merge_shards(tmp_path, printer=quiet)
    assert list(target.glob("map_*.txt")) == []

    # Consistent shards merge.
    (bad / "measurement.txt").write_text(metadata)
    joint.merge_shards(tmp_path, printer=quiet)
    np.testing.assert_array_equal(
        np.loadtxt(target / "map_000000.txt"),
        np.full(480, 1.0),
    )
    np.testing.assert_array_equal(
        np.loadtxt(target / "map_000001.txt"),
        np.full(480, 2.0),
    )
    joint.check_measurement_revision(target)


def test_global_id_inverts_group_and_local(joint):
    """The map-number layout maps every one of the 40000 IDs back to itself."""
    for number in range(40000):
        group, local = joint.group_and_local(number)
        assert joint.global_id(group, local) == number, (
            number,
            group,
            local,
        )
