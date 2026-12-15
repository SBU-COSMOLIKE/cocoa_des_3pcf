"""Measure all 400 xi and 80 finite-triangle Map3 entries with MPI.

Credits: Mike Jarvis and TreeCorr contributors provide the estimators and
aperture conversion. Binning follows Gomes et al. arXiv:2503.03964v2, with
an explicit lower-edge >=8 arcmin cut on the original 20-bin side bank.

NSIDE512 pixels have equal weights; these are not the original NSIDE1024
catalogue measurements. No claim of exact published covariance reproduction.

What one map costs. The 480-entry vector of one GPTG map is split into
30 tasks:

  - 10 tasks measure the 10 source-bin pairs (20 xi_+ and 20 xi_-
    angular bins each, from TreeCorr's two-point GGCorrelation);
  - 20 tasks measure the 20 source-bin triples (Map3 at the 4 aperture
    radii 7, 14, 25 and 40 arcmin, from TreeCorr's three-point
    GGGCorrelation in the LogMultipole binning, converted to
    side-angle-side (SAS) bins and then to Map3).

The three-point tasks cost far more than the two-point ones.

How the work is shared. Rank zero is the coordinator: it hands each
worker a whole map with its unfinished tasks, receives every task result
as soon as it is ready, and is the only rank that writes files.

  - The output is one text vector map_<ID>.txt per map, with NaN (not a
    number) in the entries not yet measured.
  - Saving after every task is the checkpoint: a resubmitted job reads
    these vectors and computes only the missing entries.
  - Other ranks use one CPU each; BLAS and native threads are one. No
    map copies are saved.

Measurement IDs. The global ID of a vector (0 to 39999) names a map of
the comparison or validation group of the ensemble, in the fixed layout
of the table in notes/covariance_from_simulations/MAPS_README.md, so
results stay valid when the ensemble grows:

  - IDs 0-9999 = comparison maps 0-9999;
  - IDs 10000-14999 = validation maps 0-4999;
  - IDs 15000-34999 = comparison maps 10000-29999;
  - IDs 35000-39999 = validation maps 5000-9999.

--start/--stop with --output-dir measure one ID range in its own shard
folder; --merge-shards (run once, without mpirun, after every job has
stopped) fills the main full_joint_480/ vectors from the shards and
refuses conflicting finite values. MEASUREMENT_REVISION names the
estimator; vectors measured under another revision are refused.

notes/covariance_from_simulations/MAPS_README.md (section "Running the
TreeCorr measurement") gives the Slurm commands;
scripts/EXAMPLE_GPTG_TREECORR_UOFA.sbatch is the submission file.
"""
import os
for name in (
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'OMP_NUM_THREADS',
):
    os.environ[name] = '1'
from collections import deque
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import time
import numpy as np
from astropy_healpix import HEALPix
from astropy.io import fits
from mpi4py import MPI
import treecorr

PROJECT = Path(__file__).resolve().parents[1]


MEASUREMENT_REVISION = 'shared-pixel-auto-polarization-v1'
VECTOR_HEADER = (f'measurement_revision={MEASUREMENT_REVISION}\n'
                 'xip[200] xim[200] Map3[80]; NaN means unfinished')

# The fixed row layout of the 480-entry vector: the 10 source-bin pairs,
# the 20 source-bin triples and the 4 Map3 aperture radii (arcmin).
PAIRS = list(combinations_with_replacement(range(4), 2))
TRIPLES = list(combinations_with_replacement(range(4), 3))
RADII = np.array([
    7.,
    14.,
    25.,
    40.,
])
# The Map3 side bank: 20 log bins from 0.5 to 80 arcmin; FIRST_SIDE is the
# first bin whose lower edge is at least 8 arcmin.
SIDE_EDGES = np.geomspace(
    .5,
    80.,
    21,
)
FIRST_SIDE = np.flatnonzero(8. <= SIDE_EDGES)[0]
TASKS_PER_MAP = 30


def task_rows(job):
    """Return the vector rows one task fills, in the fixed 480-row layout.

    Rows 0..199 are xi-plus (10 source pairs x 20 angular bins), rows
    200..399 xi-minus in the same pair order, rows 400..479 Map3 (20
    source triples x 4 aperture radii). Task 0..9 measures one source
    pair (its xi-plus and xi-minus rows together); task 10..29 measures
    one source triple.
    """
    if 10 > job:
        xip_rows = np.arange(20 * job, 20 * job + 20)
        xim_rows = 200 + xip_rows
        return np.concatenate((xip_rows, xim_rows))
    triple = job - 10
    return np.arange(400 + 4 * triple, 400 + 4 * triple + 4)


# Global map IDs never move when the ensemble grows: IDs 0-9999 are
# comparison maps 0-9999, 10000-14999 validation maps 0-4999, 15000-34999
# comparison maps 10000-29999 and 35000-39999 validation maps 5000-9999.
# New comparison maps append first, then new validation maps; moving the
# old validation boundary would reuse saved results for the wrong skies.
def global_id(
    group,  # ensemble group containing the realization
    local,  # realization index within the group
):
    """Return the global map ID of map number local of one group."""
    if 'comparison' == group:
        if 10000 > local:
            return local
        return local + 5000
    if 5000 > local:
        return local + 10000
    return local + 30000


def group_and_local(number):
    """Return (group, local map number) of one global map ID."""
    if 10000 > number:
        return 'comparison', number
    if 15000 > number:
        return 'validation', number - 10000
    if 35000 > number:
        return 'comparison', number - 5000
    return 'validation', number - 30000


def check_measurement_revision(
    output,  # a measurement folder (full_joint_480/ or a shard folder)
    smoke_pixels=None,  # optional limit on the number of pixels used for a short run
):
    """Refuse measurements of another revision before writing metadata or merging rows.

    Arguments:
      output       = a measurement folder (full_joint_480/ or a shard folder).
      smoke_pixels = the run's --smoke-pixels value, or None to accept the recorded
                     one.
    Returns:
      the smoke_pixels value recorded in output/measurement.txt, or None
      when that file does not exist yet.
    Raises:
      ValueError when measurement.txt or a map vector carries another
      revision, or the smoke_pixels value differs.
    """
    metadata = output / 'measurement.txt'
    expected = f'measurement_revision={MEASUREMENT_REVISION}'
    recorded_smoke = None
    if metadata.exists():
        lines = metadata.read_text().splitlines()
        if not lines or lines[0] != expected:
            raise ValueError(
                f'Legacy measurement definition in {output}: the first line of '
                f'measurement.txt is not {expected!r}; use a fresh folder.',
            )
        smoke = [line for line in lines if line.startswith('smoke_pixels=')]
        if 1 != len(smoke):
            raise ValueError(
                f'Missing smoke_pixels definition in {metadata}: found '
                f'{len(smoke)} smoke_pixels lines, expected one.',
            )
        recorded_smoke = int(smoke[0].split(';', 1)[0].split('=', 1)[1])
        # A smoke run (a quick test on only the first --smoke-pixels pixels)
        # uses a different pixel subset; its rows must never be resumed as a
        # full-footprint run.
        # Worker counts and requested map ranges may change on resubmission.
        if smoke_pixels is not None and recorded_smoke != smoke_pixels:
            raise ValueError(
                f'smoke_pixels mismatch in {output}: recorded {recorded_smoke}, '
                f'requested {smoke_pixels}; use a fresh folder.',
            )
    for path in output.glob('map_*.txt'):
        with path.open() as stream:
            first_line = stream.readline().strip()
        if not metadata.exists() or first_line != '# ' + expected:
            raise ValueError(
                f'Legacy measurement vector {path}: first line {first_line!r}, '
                f'expected {"# " + expected!r}; use a fresh folder.',
            )
    return recorded_smoke


def polarized_map3(
    catalogs,  # the four TreeCorr catalogues of one map (source bins 0-3)
    triple,  # (first, second, third) zero-based source bins, sorted
    radii,  # aperture radii in arcmin
    configuration,  # keyword arguments of treecorr.GGGCorrelation
    cache,  # dictionary {coefficient tuple: Map3 values} for this map
):
    """Measure one symmetric source triple through cached auto correlations.

    All four fields must share positions, pixel weights and the same mask.
    The three aperture radii must be equal at each requested radius. These
    are properties of this map runner, not assumptions for general catalogues.
    Only the four aperture values are cached; the dictionary is cleared for
    each new map. All source triples together require twenty auto evaluations.

    Why auto correlations only. TreeCorr's cross-correlation of three
    different fields keeps products of a pixel with itself when the fields
    share pixel positions, as the four source maps do here. Its auto
    correlation of one field excludes those coincident pixels. The cross
    term T(a, b, c) is therefore recovered from auto moments P of summed
    fields (a + b, a - b, a + b + c, ...), as the comments below derive.

    Arguments:
      catalogs      = the four TreeCorr catalogues of one map (source bins 0-3).
      triple        = (first, second, third) zero-based source bins, sorted.
      radii         = aperture radii in arcmin.
      configuration = keyword arguments of treecorr.GGGCorrelation.
      cache         = dictionary {coefficient tuple: Map3 values} for this map.
    Returns:
      float array [len(radii)], Map3 of the triple at each radius.
    """
    (
        first,
        second,
        third,
    ) = triple
    unit = np.eye(4, dtype=int)
    # P(a) is the auto aperture moment of shear field a. The common triangle
    # counts and mean geometry do not depend on shear, so P is cubic even
    # after normalization. Equal radii make its trilinear form symmetric.
    # P(a+b) = P(a) + 3 T(a,a,b) + 3 T(a,b,b) + P(b).
    # P(a-b) = P(a) - 3 T(a,a,b) + 3 T(a,b,b) - P(b).
    # Subtracting leaves 6 T(a,a,b) + 2 P(b); adding leaves
    # 2 P(a) + 6 T(a,b,b). This explains both factors of six below.
    if first == third:
        terms = [(1., unit[first])]
    elif first == second:
        terms = [
            (1/6, unit[first] + unit[third]),
            (-1/6, unit[first] - unit[third]),
            (-1/3, unit[third]),
        ]
    elif second == third:
        terms = [
            (1/6, unit[first] + unit[second]),
            (1/6, unit[first] - unit[second]),
            (-1/3, unit[first]),
        ]
    else:
        # In P(a+b+c), subtracting all three pair sums removes the mixed
        # terms with only two source labels. Each pure cube was subtracted
        # twice, so add the three pure cubes back. The remaining six terms
        # are the permutations of T(a,b,c), which are equal here.
        terms = [
            (1/6, unit[first] + unit[second] + unit[third]),
            (-1/6, unit[first] + unit[second]),
            (-1/6, unit[first] + unit[third]),
            (-1/6, unit[second] + unit[third]),
            (1/6, unit[first]),
            (1/6, unit[second]),
            (1/6, unit[third]),
        ]
    result = np.zeros(len(radii))
    for factor, coefficients in terms:
        key = tuple(coefficients)
        if key not in cache:
            if 1 == np.count_nonzero(coefficients):
                catalog = catalogs[int(np.argmax(coefficients))]
            else:
                # Catalogue shears already include the input flip_g2 sign.
                # Combining them must not apply that sign a second time.
                catalog = treecorr.Catalog(
                    ra=catalogs[0].ra,
                    dec=catalogs[0].dec,
                    ra_units='rad',
                    dec_units='rad',
                    g1=sum(c * cat.g1 for c, cat in zip(coefficients, catalogs)),
                    g2=sum(c * cat.g2 for c, cat in zip(coefficients, catalogs)),
                    w=catalogs[0].w,
                )
            corr = treecorr.GGGCorrelation(**configuration)
            # Always use the auto path: it excludes coincident pixels. The
            # mixed-field multipole paths retain unwanted self products when
            # different source fields occupy the same pixel positions.
            corr.process(
                cat1=catalog,
                num_threads=1,
            )
            sas = corr.toSAS(
                min_phi=.016,
                max_phi=3.126,
                nphi_bins=63,
                phi_units='radians',
            )
            cache[key] = sas.calculateMap3(R=radii)[0].copy()
        result += factor * cache[key]
    return result


def check_row_order():
    """Refuse bundled DES Y3 row files whose order differs from the layout.

    The xi rows must list the source pairs of PAIRS, 20 rows each, and the
    Map3 rows the triples of TRIPLES at the radii RADII, 4 rows each.

    Raises:
      ValueError naming the first row block that differs.
    """
    data = PROJECT / 'data/upstream_y3/data/dv'
    xi_file = data / 'sim_2pt-NLA-cosmoCosmogrid-04Nov24.fits'
    map3_file = data / 'sim_map3_emu-NLA-cosmoCosmogrid-24FEBRUARY2025_WITH_COV.fits'
    xrows = fits.getdata(xi_file, extname='xip')
    yrows = fits.getdata(map3_file, extname='map3')
    for index, pair in enumerate(PAIRS):
        block = slice(20 * index, 20 * index + 20)
        for column, source in (('BIN1', pair[0]), ('BIN2', pair[1])):
            found = xrows[column][block]
            if not np.all(found == source + 1):
                raise ValueError(
                    f'{xi_file.name}: xip rows {block.start}..{block.stop - 1} '
                    f'have {column} {found}, expected {source + 1}; the bundled '
                    'file does not follow the 480-row layout.',
                )
    for index, triple in enumerate(TRIPLES):
        block = slice(4 * index, 4 * index + 4)
        for position in range(3):
            column = f'BIN{position + 1}'
            found = yrows[column][block]
            if not np.all(found == triple[position] + 1):
                raise ValueError(
                    f'{map3_file.name}: map3 rows {block.start}..{block.stop - 1} '
                    f'have {column} {found}, expected {triple[position] + 1}; '
                    'the bundled file does not follow the 480-row layout.',
                )
        radii = yrows['THETA1'][block]
        if not np.allclose(
            radii,
            RADII,
            rtol=1.e-7,
            atol=0.,
        ):
            raise ValueError(
                f'{map3_file.name}: map3 rows {block.start}..{block.stop - 1} '
                f'have radii {radii}, expected {RADII}.',
            )


def merge_shards(
    maps_dir,  # the ensemble folder holding full_joint_480_shards/
    printer=print,  # the function that reports the number of updated vectors
):
    """Fill the main full_joint_480/ vectors from every shard folder.

    Run once without mpirun, after every writer has stopped. Entries saved
    by the original job are kept and gaps are filled from the shards.

    Arguments:
      maps_dir = the ensemble folder holding full_joint_480_shards/.
      printer  = the function that reports the number of updated vectors.
    Raises:
      ValueError for a shard of another revision or smoke_pixels value, a
      map ID outside its shard's range, a wrong vector shape, or two
      different finite values for one entry.
    """
    folder = maps_dir.resolve()
    output = folder / 'full_joint_480'
    shards = sorted((folder / 'full_joint_480_shards').glob('*_*'))
    # Validate every input before changing any output. Rows measured
    # under another measurement revision must never enter the merge.
    merge_smoke = check_measurement_revision(output)
    for shard in shards:
        shard_smoke = check_measurement_revision(shard, merge_smoke)
        if merge_smoke is None:
            merge_smoke = shard_smoke
    merged = 0
    for shard in shards:
        first_text, stop_text = shard.name.split('_')
        first = int(first_text)
        stop = int(stop_text)
        for path in sorted(shard.glob('map_*.txt')):
            number = int(path.stem.split('_')[1])
            if not first <= number < stop:
                raise ValueError(
                    f'Map ID {number} outside shard range [{first}, {stop}): {path}',
                )
            incoming = np.loadtxt(path)
            target = output / path.name
            if target.exists():
                existing = np.loadtxt(target)
            else:
                existing = np.full(480, np.nan)
            if incoming.shape != (480,) or existing.shape != (480,):
                raise ValueError(
                    f'Unexpected vector shape: {path} has {incoming.shape}, '
                    f'{target} has {existing.shape}; both must be (480,).',
                )
            both = np.isfinite(incoming) & np.isfinite(existing)
            if not np.array_equal(incoming[both], existing[both]):
                raise ValueError(
                    f'Conflicting saved entries for map {number}: {path} and '
                    f'{target} hold different finite values; keep one of them.',
                )
            fill = np.isfinite(incoming) & ~np.isfinite(existing)
            if np.any(fill):
                existing[fill] = incoming[fill]
                output.mkdir(parents=True, exist_ok=True)
                if not (output / 'measurement.txt').exists():
                    (output / 'measurement.txt').write_text(
                        (shard / 'measurement.txt').read_text(),
                    )
                temporary = target.with_suffix('.tmp')
                np.savetxt(
                    temporary,
                    existing,
                    header=VECTOR_HEADER,
                )
                temporary.replace(target)
                merged += 1
    printer(f'Updated {merged} map vectors from shard checkpoints.')


def ready_map_ids(folder):
    """Return the global IDs of every map with a .npy.ready marker."""
    ready = set()
    for group in ('comparison', 'validation'):
        for marker in (folder / group).glob('GPTG_DES_*.npy.ready'):
            # GPTG_DES_000003.npy.ready -> local map number 3.
            local = int(marker.name.split('_')[-1].split('.')[0])
            ready.add(global_id(group, local))
    return ready


def unfinished_tasks(
    output,  # the measurement folder holding the map_<ID>.txt vectors
    start,  # first global map number in the requested range
    stop,  # exclusive upper bound on global map numbers
):
    """List the unfinished tasks of every map ID in [start, stop).

    A task is unfinished when any of its vector rows is still NaN in the
    saved map_<ID>.txt (a missing file counts as all NaN).

    Arguments:
      output      = the measurement folder holding the map_<ID>.txt vectors.
      start, stop = the global map ID range of this job, stop exclusive.
    Returns:
      (pending, vectors): pending = [(map ID, [task numbers])] for every
      map with at least one unfinished task; vectors = {map ID: its
      480-entry vector, NaN where unfinished}.
    Raises:
      ValueError for a saved vector whose shape is not (480,).
    """
    pending = []
    vectors = {}
    for number in range(start, stop):
        path = output / f'map_{number:06d}.txt'
        if path.exists():
            values = np.loadtxt(path)
        else:
            values = np.full(480, np.nan)
        if values.shape != (480,):
            raise ValueError(
                f'Unexpected vector shape: {path} has {values.shape}, expected '
                '(480,); use a fresh folder.',
            )
        jobs = []
        for job in range(TASKS_PER_MAP):
            if not np.all(np.isfinite(values[task_rows(job)])):
                jobs.append(job)
        if jobs:
            pending.append((number, jobs))
            vectors[number] = values
    return pending, vectors


def run_coordinator(
    comm,  # the MPI communicator (send, recv, Iprobe, Get_size)
    args,  # parsed command-line options for this run
    folder,  # directory containing the saved maps and their progress records
    output,  # destination for the calculation results
    clock=time.monotonic,  # callable returning the current time for scheduling work
    sleep=time.sleep,  # callable that waits between worker-status checks
    new_status=MPI.Status,  # function returning an MPI status object
    printer=print,  # the function printing the progress lines
):
    """Hand whole maps to the workers and save every returned task.

    Arguments:
      comm       = the MPI communicator (send, recv, Iprobe, Get_size).
      args       = the parsed options (count, start, stop, wait_for_ready,
                   smoke_pixels).
      folder     = the ensemble folder.
      output     = the measurement folder.
      clock      = function returning seconds.
      sleep      = function waiting seconds.
      new_status = function returning an MPI status object.
      printer    = the function printing the progress lines.
    Raises:
      ValueError for a folder of another revision or smoke_pixels value,
      or a saved vector of the wrong shape, before any work is sent.
    Side effects:
      writes measurement.txt, map_<ID>.txt after every task, and
      COMPLETE.txt (an older one is renamed COMPLETE.before_<count>.txt).
    """
    size = comm.Get_size()
    check_measurement_revision(output, args.smoke_pixels)
    (output / 'measurement.txt').write_text(
        f'measurement_revision={MEASUREMENT_REVISION}\n'
        f'480 rows: 200 xi-plus, 200 xi-minus, 80 Map3.\n'
        f'TreeCorr {treecorr.__version__}; NSIDE512 RING; equal pixel weights.\n'
        f'Side bank .5..80, 20 log bins, keep lower edge >=8: index {FIRST_SIDE}, '
        f'minimum {SIDE_EDGES[FIRST_SIDE]:.17g} arcmin.\n'
        'Multipole max_n=100; 63 SAS bins, edges 0.016..3.126 radians.\n'
        'bin_slop=0; angle_slop=0; equal-radius auto polarization.\n'
        f'{size-1} MPI compute ranks; one coordinator; BLAS=1; native threads=1.\n'
        f'smoke_pixels={args.smoke_pixels}; smoke outputs are not science vectors.\n',
    )
    # Each task owns disjoint vector entries. Rank zero is the only writer.
    # Partial text vectors retain NaNs for unfinished tasks and can resume.
    pending, vectors = unfinished_tasks(
        output,
        args.start,
        args.stop,
    )
    # Sum worker task times separately for each map and measurement block.
    # These cover current-run work, not queue waits or previous allocations.
    block_seconds = {}
    # A completion marker from a smaller prefix is not proof that the
    # enlarged target finished. Keep its history while new tasks run.
    if pending and (output / 'COMPLETE.txt').exists():
        (output / 'COMPLETE.txt').rename(output / f'COMPLETE.before_{args.count}.txt')
    # Workers receive the next available whole map, never a fixed map slice.
    # Readiness markers are written only after rsync succeeds. A visible
    # .npy alone may be an interrupted partial upload.
    waiting = pending
    available = deque()
    idle = list(range(1, size))
    active = 0
    next_scan = 0.
    while waiting or available or active:
        if waiting and clock() >= next_scan:
            ready = set()
            if args.wait_for_ready:
                ready = ready_map_ids(folder)
            remaining = []
            for task in waiting:
                if not args.wait_for_ready or task[0] in ready:
                    available.append(task)
                else:
                    remaining.append(task)
            waiting = remaining
            next_scan = clock() + 10.
        while idle and available:
            comm.send(available.popleft(), dest=idle.pop())
            active += 1
        if not comm.Iprobe(source=MPI.ANY_SOURCE):
            sleep(.02)
            continue
        status = new_status()
        # The worker's message: (map ID, task number, result rows, seconds).
        (
            number,
            job,
            result,
            seconds,
        ) = comm.recv(source=MPI.ANY_SOURCE, status=status)
        two_point = 10 > job
        timing_key = (number, two_point)
        block_seconds[timing_key] = block_seconds.get(timing_key, 0.0) + seconds
        values = vectors[number]
        # Announce a block only when this result completes it. Checking
        # the previous state also avoids repeating milestones on resume.
        # block is a view of values: it sees the rows stored below.
        if two_point:
            block = values[:400]
            label = '2pt done'
        else:
            block = values[400:]
            label = '3pt done'
        block_was_complete = np.all(np.isfinite(block))
        values[task_rows(job)] = result
        path = output / f'map_{number:06d}.txt'
        temporary = path.with_suffix('.tmp')
        np.savetxt(
            temporary,
            values,
            header=VECTOR_HEADER,
        )
        temporary.replace(path)
        if not block_was_complete and np.all(np.isfinite(block)):
            printer(
                'map',
                number,
                label,
                'compute seconds this run',
                round(block_seconds.pop(timing_key), 3),
                'completed entries',
                f'{np.count_nonzero(np.isfinite(values))}/{values.size}',
                flush=True,
            )
        if np.all(np.isfinite(values)):
            del vectors[number]
            # Intermediate task messages checkpoint progress but do not
            # release the worker. It owns this map until all rows finish.
            idle.append(status.Get_source())
            active -= 1
    for worker in range(1, size):
        comm.send(None, dest=worker)
    (output / 'COMPLETE.txt').write_text(
        f'{args.stop - args.start} full joint vectors complete '
        f'for map IDs [{args.start}, {args.stop}).\n',
    )


def load_catalogs(
    path,  # the saved map file, float32 of shape (4, 2, npixel)
    ra,  # right ascensions of the retained footprint pixels
    dec,  # declinations of the retained footprint pixels
    pixel_count,  # number of pixels used
):
    """Return the four source-bin TreeCorr catalogues of one saved map.

    Arguments:
      path        = the saved map file, float32 of shape (4, 2, npixel).
      ra, dec     = the footprint pixel positions (astropy angles).
      pixel_count = number of pixels used; a smoke run reads fewer than the file holds,
                    so the map is sliced to the first pixel_count.
    Returns:
      a list of four treecorr.Catalog objects, source bins 0..3, with
      equal pixel weights and float64 shear copies of the float32 map.
    """
    maps = np.load(path, mmap_mode='r')
    catalogs = []
    for source in range(4):
        # The GPTG generator stores east/north components; TreeCorr uses
        # west/north, so flip_g2=True reverses the second component.
        catalogs.append(
            treecorr.Catalog(
                ra=ra.degree,
                dec=dec.degree,
                ra_units='deg',
                dec_units='deg',
                g1=np.array(maps[source, 0, :pixel_count], dtype=np.float64),
                g2=np.array(maps[source, 1, :pixel_count], dtype=np.float64),
                flip_g2=True,
            ),
        )
    return catalogs


def measure_task(
    job,  # the task number, 0..29 (see task_rows for the row layout)
    catalogs,  # load_catalogs' four source-bin catalogues of the map
    map3_cache,  # the per-map cache polarized_map3 fills and reads
):
    """Measure one task of one map: 40 xi rows (job < 10) or 4 Map3 rows.

    Arguments:
      job        = the task number, 0..29 (see task_rows for the row layout).
      catalogs   = load_catalogs' four source-bin catalogues of the map.
      map3_cache = the per-map cache polarized_map3 fills and reads.
    Returns:
      float array: the 20 xi_+ then 20 xi_- values of one source pair,
      or the 4 Map3 values of one source triple.
    """
    if 10 > job:
        first, second = PAIRS[job]
        corr = treecorr.GGCorrelation(
            min_sep=2.5,
            max_sep=250.,
            nbins=20,
            sep_units='arcmin',
            metric='Arc',
            bin_slop=0.,
            angle_slop=0.,
        )
        partner = None
        if first != second:
            partner = catalogs[second]
        corr.process(
            cat1=catalogs[first],
            cat2=partner,
            num_threads=1,
        )
        return np.r_[corr.xip, corr.xim]
    configuration = dict(
        bin_type='LogMultipole',
        min_sep=float(SIDE_EDGES[FIRST_SIDE]),
        max_sep=80.,
        nbins=20-FIRST_SIDE,
        max_n=100,
        sep_units='arcmin',
        metric='Arc',
        bin_slop=0.,
        angle_slop=0.,
    )
    return polarized_map3(
        catalogs=catalogs,
        triple=TRIPLES[job-10],
        radii=RADII,
        configuration=configuration,
        cache=map3_cache,
    )


def run_worker(
    comm,  # the MPI communicator (recv from and send to rank zero)
    args,  # the parsed options (smoke_pixels)
    folder,  # the ensemble folder holding indices_512.npy and the maps
    clock=time.monotonic,  # callable returning the current time for scheduling work
    sleep=time.sleep,  # callable that waits between worker-status checks
    printer=print,  # callable that emits progress messages
):
    """Measure the tasks of every map this rank receives, until None arrives.

    Arguments:
      comm   = the MPI communicator (recv from and send to rank zero).
      args   = the parsed options (smoke_pixels).
      folder = the ensemble folder holding indices_512.npy and the maps.
      clock, sleep, printer = as in run_coordinator.
    Raises:
      ValueError for a result of the wrong size or with nonfinite values.
    """
    indices = np.load(folder / 'indices_512.npy')
    if args.smoke_pixels:
        indices = indices[:args.smoke_pixels]
    ra, dec = HEALPix(nside=512, order='ring').healpix_to_lonlat(indices)
    cached_number = None
    catalogs = None
    map3_cache = {}
    while True:
        task = comm.recv(source=0)
        if task is None:
            return
        number, jobs = task
        # Keep all thirty tomographic calculations for a map on one worker.
        # A resumed map receives only unfinished jobs. Send each result back
        # immediately so the coordinator can save it before the next job ends.
        for job in jobs:
            started = clock()
            if cached_number != number:
                group, local_number = group_and_local(number)
                path = folder / group / f'GPTG_DES_{local_number:06d}.npy'
                if not path.exists():
                    printer(f'rank {comm.Get_rank()}: waiting for {path}', flush=True)
                    while not path.exists():
                        sleep(10)
                catalogs = load_catalogs(
                    path,
                    ra,
                    dec,
                    len(indices),
                )
                cached_number = number
                map3_cache.clear()
            result = measure_task(
                job,
                catalogs,
                map3_cache,
            )
            expected_shape = (len(task_rows(job)),)
            if result.shape != expected_shape or not np.isfinite(result).all():
                raise ValueError(
                    f'Map {number}, task {job}: result shape {result.shape} '
                    f'(expected {expected_shape}) with '
                    f'{np.count_nonzero(~np.isfinite(result))} nonfinite values; '
                    'inspect the saved map file.',
                )
            # The message run_coordinator unpacks: (map ID, task, rows, seconds).
            comm.send((
                number,
                job,
                result,
                clock()-started,
            ), dest=0)


def parse_options(argv=None):
    """Parse the command line and return the options (argv=None reads sys.argv)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--count',
        type=int,
        default=40000,
        help='Number of global map IDs in the layout (1..40000).',
    )
    parser.add_argument(
        '--start',
        type=int,
        default=0,
        help='First global map ID assigned to this job.',
    )
    parser.add_argument(
        '--stop',
        type=int,
        default=None,
        help='Exclusive final global map ID; defaults to --count.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='Separate checkpoint directory for a concurrent map range.',
    )
    parser.add_argument(
        '--merge-shards',
        action='store_true',
        help='After all jobs stop, combine saved shard entries '
             'into full_joint_480.',
    )
    parser.add_argument(
        '--maps-dir',
        type=Path,
        default=PROJECT / 'chains/gptg_ensemble_15000',
        help='Ensemble folder with comparison/, validation/ and '
             'indices_512.npy.',
    )
    parser.add_argument(
        '--smoke-pixels',
        type=int,
        default=0,
        help='Use only the first N footprint pixels (a quick test, '
             'not science); 0 uses all.',
    )
    parser.add_argument(
        '--wait-for-ready',
        action='store_true',
        help='Only dispatch maps with a completed-transfer '
             '.npy.ready marker.',
    )
    return parser.parse_args(argv)


def main(
    argv=None,  # command-line options (None reads sys.argv)
    comm=None,  # the MPI communicator (None uses MPI.COMM_WORLD)
):
    """Run the merge, the coordinator or a worker, as the options and rank select.

    With --merge-shards the function merges the shard vectors and returns.
    Otherwise every rank checks the bundled DES Y3 row order (source pairs,
    triples and radii) against the released FITS files; rank zero then lists
    the unfinished tasks of each map ID in [start, stop) and hands out whole
    maps, and every other rank measures the tasks it receives.

    Arguments:
      argv = command-line options (None reads sys.argv).
      comm = the MPI communicator (None uses MPI.COMM_WORLD).
    Raises:
      ValueError for invalid ID ranges, fewer than two MPI ranks, a shard
      or vector of another revision, a conflicting merge, or a nonfinite
      measurement.
    """
    args = parse_options(argv)
    if args.merge_shards:
        merge_shards(args.maps_dir)
        return
    if not 1 <= args.count <= 40000:
        raise ValueError(f'--count {args.count} must be between 1 and 40000.')
    if args.stop is None:
        args.stop = args.count
    if not 0 <= args.start < args.stop <= args.count:
        raise ValueError(
            f'Require 0 <= start < stop <= count; got start {args.start}, '
            f'stop {args.stop}, count {args.count}.',
        )
    if args.start and args.output_dir is None:
        raise ValueError(
            f'A nonzero start ({args.start}) needs a separate --output-dir.')
    if comm is None:
        comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    if 2 > size:
        raise ValueError(
            f'Found {size} MPI rank; use mpiexec with one coordinator and at '
            'least one worker.',
        )
    folder = args.maps_dir.resolve()
    if args.output_dir is not None:
        output = args.output_dir.resolve()
    elif args.smoke_pixels:
        output = folder / 'full_joint_smoke'
    else:
        output = folder / 'full_joint_480'
    if args.output_dir is not None and output == folder / 'full_joint_480':
        raise ValueError(
            f'A range must not share the main output directory {output}; '
            'choose another --output-dir.',
        )
    if 0 == rank:
        output.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    check_row_order()
    if 0 == rank:
        run_coordinator(
            comm,
            args,
            folder,
            output,
        )
        return
    run_worker(
        comm,
        args,
        folder,
    )


if '__main__' == __name__:
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
