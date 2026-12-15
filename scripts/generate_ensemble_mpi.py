"""Generate (or resume) the GPTG shear-map ensemble with MPI workers.

Each map is one synthetic DES Y3 sky: four source bins, two shear
components, on the footprint pixels, drawn with the GPTG method of
generate_maps.py (a Gaussian field, a fitted point transformation, shear
from the transformed convergence, white shape noise). The ensemble has
two groups, "comparison" and "validation", each with its own range of
random seeds, so the same map number in the two groups is a different sky.

How the work is shared. MPI runs several copies of this program (ranks):

  - Rank zero is the coordinator: it hands out map numbers, one at a
    time, to the other ranks (the workers) and is the only rank that
    writes the journals.
  - A journal is the text file <group>_measurements.txt, with one line
    per finished map: number, seed, timings, and the 8 second and 8
    third aperture moments measured on it.
  - Every worker calls the same generate_one calculation defined below.
    A map's seed depends only on its global map number, never on the
    rank or the order of the work, so a rerun gives the same sky.
  - Maps are stored as float32 and saved atomically (written to a
    temporary file, then renamed in one step). Journal lines are written
    in map-number order even when workers finish out of order.
  - An interruption can leave a saved map ahead of its journal line; the
    resumed run reads that file back and measures it again.
  - With one MPI process, rank zero computes the maps itself, with no
    separate coordinator.

One rank coordinates; every other rank generates maps with --threads
native transform threads, and BLAS always uses one thread. --gpu-workers
of the generating ranks may run their scalar transforms on the GPU
through Metal (Apple's GPU interface, used here through the MLX package);
--gpu-pipeline overlaps a Metal worker's CPU shear stage with the next
bin's GPU work. Timing tests of worker counts and overlap use freshly
generated maps.

Calibration. The first launch copies calibration.yaml and calibration.npz
(written by generate_maps.py fit) into the output folder if no copy is
there yet. Every later launch reads that copy and refuses to continue if
its SHA-256 hash changed, so one ensemble never mixes two calibrations.

--calibration-dir names the folder to copy from, so another machine needs
only those files, not the large simulation archive they were fitted to.

--nside refines pixels inside the original footprint. The harmonic cutoff
and the fitted transformation of the calibration stay unchanged; this is
an engineering test of finer pixels, not a calibration of new small-scale
power.

Independent pixel noise is rescaled to preserve its angular power. Use a
separate output folder for each resolution.

notes/covariance_from_simulations/MAPS_README.md (section "Running map
generation") gives the Slurm commands;
scripts/EXAMPLE_GPTG_GENERATE_UOFA.sbatch is the submission file.
"""
import os
# One thread in every BLAS library: parallelism belongs to the MPI ranks
# and the native transform threads, not to nested linear-algebra pools.
for name in (
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
):
    os.environ[name] = '1'
import argparse
from functools import partial
import hashlib
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import numpy as np
import yaml
from mpi4py import MPI
import ducc0
from generate_maps import (
    PROJECT, OUTPUT, COMPARISON_SEED_START, VALIDATION_SEED_START,
    SOLVER_MAXITER, SOLVER_EPSILON, setup, gaussian_spectra, aperture_weights,
    normalized_transform, transform,
)
from verify_ensemble import verify_ensemble

# Disk space that must stay free after all remaining maps are saved (50 GB).
RESERVE_BYTES = 50_000_000_000


def map_file_bytes(pixel_count):
    """Return the exact size of one saved map file in bytes.

    4 bins x 2 shear components x pixel_count float32 values (4 bytes
    each), plus the 128-byte NumPy header.
    """
    return 4*2*pixel_count*4 + 128


def generate_one(
    path,  # destination of the realization's saved map
    seed,  # random seed assigned to this map
    record,  # calibration metadata for the map generator
    data,  # calibration arrays for spectra, field transforms and shape noise
    indices,  # indices of the retained survey footprint pixels
    geometry,  # HEALPix ring geometry for the spherical harmonic transforms
    ell,  # angular multipole values used by the calculation
    factor,  # harmonic conversion factor from convergence to E-mode shear
    nodes,  # nodes for Gaussian quadrature over the latent normal field
    weights,  # quadrature weights for the latent normal field
    roots,  # covariance square root at each harmonic degree for the source bins
    variance,  # variance of the latent field in each source bin
    first,  # aperture weights applied to the first shear component
    second,  # aperture weights applied to the second shear component
    workers,  # native transform threads
    precision="float64",  # floating-point precision for the map and harmonic arrays
    point_device="cpu",  # device used for the pointwise field transformation
    diagnostics=None,  # optional list that receives per-bin stage timings
    point_batch=1,  # number of source maps transformed together on the selected device
    gpu_sht=None,  # GPU harmonic transform, or None on a CPU worker
    gpu_pipeline=False,  # whether CPU shear synthesis may overlap scalar GPU work
):
    """Generate one seed, atomically save float32, and measure decoded pixels.

    Serial and MPI drivers call this identical kernel. The seed depends on
    the global map number, never the MPI rank or task order. An existing map
    is read and remeasured after an interrupted save-to-journal transition.
    No physics, transform settings or random draw ordering depends on MPI.

    Arguments:
      record, data    = the calibration.yaml record and calibration.npz arrays (target
                        spectra, point-transform parameters, pixel noise sigma).
      indices, geometry, ell, factor, nodes, weights = the footprint pixels and
          transform tables returned by generate_maps.setup.
      roots, variance = per-ell square roots of the Gaussian spectral matrices and the
                        target convergence variances (gaussian_spectra).
      first, second   = aperture weights applied to the two shear components.

      precision, point_device, point_batch, gpu_sht, gpu_pipeline = the arithmetic and
          device choices of main's command options.

      seed            = its random seed.
      workers         = native transform threads.

      path            = output .npy file of this map.
      diagnostics     = optional list that receives per-bin stage timings.
    Returns:
      (generation seconds, measurement seconds, values[16]): values are
      the second and third aperture moments of 4 bins x 2 components,
      measured on the float32 pixels as saved.
    Side effects:
      writes path unless it already exists.
    """
    # Single precision applies to the large map/harmonic arrays. Calibration
    # integrals and the common random stream remain double precision.
    if precision not in ("float64", "float32"):
        raise ValueError("precision must be float64 or float32")
    if point_device not in ("cpu", "metal"):
        raise ValueError("point_device must be cpu or metal")
    if point_batch not in (1, 4) or (4 == point_batch and "metal" != point_device):
        raise ValueError("point_batch=4 requires the Metal point device")
    if "metal" == point_device:
        if "float32" != precision:
            raise ValueError("Metal point evaluation requires float32")
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("Apple Metal GPU is unavailable")
    started = time.monotonic()
    if path.exists():
        # A completed file may precede its journal row if the
        # process stopped between the atomic save and flush.
        shear_maps = np.load(file=path).astype(np.float64)
        if shear_maps.shape != (
            4,
            2,
            len(indices),
        ):
            raise ValueError(
                f'Unexpected saved map shape {shear_maps.shape} in {path}, expected '
                f'{(4, 2, len(indices))}; delete the damaged file and resume.',
            )
    elif gpu_sht is not None:
        from gpu_map_generation import generate_gpu_map
        shear_maps, gpu_diagnostics = generate_gpu_map(
            sht=gpu_sht,
            seed=seed,
            record=record,
            data=data,
            roots=roots,
            variance=variance,
            ell=ell,
            factor=factor,
            indices=indices,
            geometry=geometry,
            nodes=nodes,
            weights=weights,
            threads=workers,
            pipeline=gpu_pipeline,
        )
    else:
        rng = np.random.default_rng(seed=seed)
        white = rng.normal(size=(len(ell), 4))
        white = (white+1j*rng.normal(size=white.shape))/np.sqrt(2.)
        white[:record['lmax']+1] = np.sqrt(2.)*white[:record['lmax']+1].real
        alms = np.einsum(
            'nij,nj->ni',
            roots[ell],
            white,
        ).T
        if "float32" == precision:
            alms = alms.astype(np.complex64)
        shear_maps = np.empty((
            4,
            2,
            len(indices),
        ))
        if 4 == point_batch:
            # Batch the four source-bin sky fields into one GPU submission.
            # CPU transforms produce these fields first. Separate MPI workers
            # can still do CPU transforms while this rank uses the GPU.
            batch_start = time.monotonic()
            gaussian_batch = np.stack(
                [
                    ducc0.sht.synthesis(
                        alm=alms[source:source+1],
                        spin=0,
                        lmax=record['lmax'],
                        nthreads=workers,
                        **geometry,
                    )
                    for source in range(4)
                ],
            )
            batch_synthesis_end = time.monotonic()
            means = []
            normalizations = []
            for source in range(4):
                values = transform(
                    gaussian=nodes,
                    parameters=data['parameters'][source],
                )
                mean = weights @ values
                means.append(mean)
                normalizations.append(np.sqrt(weights @ (values-mean)**2))
            with mx.stream(mx.gpu):
                g = mx.array(gaussian_batch)
                parameters = mx.array(data['parameters'].astype(np.float32))
                a1 = parameters[:, 0, None, None]
                a2 = parameters[:, 1, None, None]
                b = parameters[:, 2, None, None]
                x0 = parameters[:, 3, None, None]
                transition = parameters[:, 4, None, None]
                mean = mx.array(np.asarray(means, dtype=np.float32)[:, None, None])
                norm = np.asarray(normalizations, dtype=np.float32)[:, None, None]
                norm = mx.array(norm)
                amplitude = mx.array(np.sqrt(variance).astype(np.float32)[:, None, None])
                value = (mx.exp(a1*g-a1*a1/2.)+b*g)*mx.exp(
                    (a2-a1)/transition*mx.logaddexp(
                        mx.array(0., dtype=mx.float32),
                        transition*(g-x0),
                    ),
                )
                kappa_gpu = amplitude*(value-mean)/norm
                mx.eval(kappa_gpu)
                kappa_batch = np.array(kappa_gpu)
            batch_point_end = time.monotonic()
            del gaussian_batch
        for source in range(4):
            if 4 == point_batch:
                kappa = kappa_batch[source]
                # Amortize the batch stages over four bins for the profiler.
                stage_start = time.monotonic()
                synthesis_end = stage_start+(batch_synthesis_end-batch_start)/4.
                point_end = synthesis_end+(batch_point_end-batch_synthesis_end)/4.
            else:
                stage_start = time.monotonic()
                gaussian = ducc0.sht.synthesis(
                    alm=alms[source:source+1],
                    spin=0,
                    lmax=record['lmax'],
                    nthreads=workers,
                    **geometry,
                )
                synthesis_end = time.monotonic()
                if "float64" == precision:
                    kappa = np.sqrt(variance[source])*normalized_transform(
                        gaussian=gaussian,
                        parameters=data['parameters'][source],
                        nodes=nodes,
                        weights=weights,
                    )
                else:
                    # The fixed Gaussian expectation is evaluated accurately once
                    # per bin; it must not be estimated from this random sky.
                    values = transform(
                        gaussian=nodes,
                        parameters=data['parameters'][source],
                    )
                    mean = weights @ values
                    normalization = np.sqrt(weights @ (values-mean)**2)
                    amplitude = np.float32(np.sqrt(variance[source]))
                    (
                        a1,
                        a2,
                        b,
                        x0,
                        transition,
                    ) = data['parameters'][source].astype(
                        np.float32,
                    )
                    if "cpu" == point_device:
                        kappa = amplitude*(transform(
                            gaussian=gaussian,
                            parameters=data['parameters'][source].astype(np.float32),
                        )-np.float32(mean))/np.float32(normalization)
                    else:
                        # Only the point transformation runs on the GPU. ducc0's
                        # spin transforms and iterative solve still use CPU threads.
                        # Evaluate before timing/copying: MLX operations are lazy.
                        with mx.stream(mx.gpu):
                            g = mx.array(gaussian)
                            value = (mx.exp(float(a1)*g-float(a1*a1/2.))
                                     + float(b)*g)*mx.exp(
                                         float((a2-a1)/transition)*mx.logaddexp(
                                             mx.array(0., dtype=mx.float32),
                                             float(transition)*(g-float(x0)),
                                         ),
                                     )
                            kappa_gpu = float(amplitude)*(
                                value-float(np.float32(mean))
                            )/float(np.float32(normalization))
                            mx.eval(kappa_gpu)
                            kappa = np.array(kappa_gpu)
                point_end = time.monotonic()
            solve_start = time.monotonic()
            result = ducc0.sht.pseudo_analysis(
                map=kappa,
                spin=0,
                lmax=record['lmax'],
                maxiter=SOLVER_MAXITER,
                epsilon=SOLVER_EPSILON,
                nthreads=workers,
                **geometry,
            )
            if result[1] not in (1, 2):
                raise RuntimeError(f'Harmonic solver did not converge: {result[1:]}')
            solve_end = time.monotonic()
            shear_factor = factor.astype(np.float32) if "float32" == precision else factor
            shear = ducc0.sht.synthesis(
                alm=result[0]*shear_factor,
                spin=2,
                mode='GRAD_ONLY',
                lmax=record['lmax'],
                nthreads=workers,
                **geometry,
            )[:, indices]
            shear_end = time.monotonic()
            if diagnostics is not None:
                diagnostics.append(
                    [
                        source,
                        synthesis_end-stage_start,
                        point_end-synthesis_end,
                        solve_end-solve_start,
                        shear_end-solve_end,
                        result[1],
                        result[2],
                        result[3],
                        result[4],
                    ],
                )
            shear[1] *= record['second_component_sign_for_ducc']
            shear += data['noise_sigma'][source]*rng.normal(size=shear.shape)
            shear_maps[source] = shear
    made = time.monotonic()
    if not path.exists():
        temporary = path.with_suffix('.npy.tmp')
        # Only the stored pixels are rounded. Decode those same
        # values to float64 before filtering so the journal can
        # be reproduced exactly from the saved map.
        stored_maps = shear_maps.astype(np.float32)
        with temporary.open(mode='wb') as output:
            np.save(
                file=output,
                arr=stored_maps,
            )
        temporary.replace(path)
        shear_maps = stored_maps.astype(np.float64)
    aperture = first @ shear_maps[:, 0].T + second @ shear_maps[:, 1].T
    aperture = aperture.T.reshape(
        4,
        2,
        64,
    )
    values = np.concatenate(
        [
            (aperture**2).mean(axis=2).ravel(),
            (aperture**3).mean(axis=2).ravel(),
        ],
    )
    elapsed = time.monotonic()-made
    return (
        made-started,
        elapsed,
        values,
    )


def arithmetic_label(
    path,  # the map's output file; an existing file is kept, not remade
    args,  # the parsed command options (precision, devices, batching)
    gpu_sht,  # GPU harmonic transform, or None on a CPU worker
):
    """Name the numerical route that produced (or preserved) one map.

    The label goes into arithmetic_workers.txt, one line per map, so a
    numerical-mode change mid-ensemble stays traceable to exact map IDs.

    Arguments:
      path    = the map's output file; an existing file is kept, not remade.
      args    = the parsed command options (precision, devices, batching).
      gpu_sht = the Metal transform object of this rank, or None on a CPU-only rank.
    Returns:
      one short string, e.g. 'recovered', 'metal_sht_float32_pipeline' or
      'cpu_float64_batch1'.
    """
    if path.exists():
        # The file predates this task: it is read back and remeasured,
        # never regenerated under the current arithmetic.
        return 'recovered'
    if gpu_sht is not None:
        if args.gpu_pipeline:
            return 'metal_sht_float32_pipeline'
        return 'metal_sht_float32'
    return f'{args.point_device}_{args.precision}_batch{args.point_batch}'


def parse_options(
    argv,  # the options (None reads sys.argv)
    size,  # the number of MPI ranks
):
    """Parse and check the command line for a run with size MPI ranks.

    Arguments:
      argv = the options (None reads sys.argv).
      size = the number of MPI ranks.
    Returns:
      the parsed options, with --limit defaulting to both group sizes.
    Raises:
      ValueError for invalid counts, threads or limit; argparse exits for
      invalid option combinations.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--threads',
        type=int,
        default=4,
        help='Native transform threads per generating rank.',
    )
    parser.add_argument(
        '--nside',
        type=int,
        default=None,
        help='Pixel NSIDE; defaults to the frozen calibration '
             'resolution.',
    )
    parser.add_argument(
        '--calibration-dir',
        type=Path,
        default=OUTPUT,
        help='Folder containing the frozen calibration.yaml and '
             'calibration.npz.',
    )
    parser.add_argument(
        '--indices-file',
        type=Path,
        default=None,
        help='RING footprint IDs at the calibration NSIDE.',
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Stop after this many maps, comparison first; '
             'defaults to both group sizes.',
    )
    parser.add_argument(
        '--comparison-count',
        type=int,
        default=10000,
        help='Target number of comparison maps.',
    )
    parser.add_argument(
        '--validation-count',
        type=int,
        default=5000,
        help='Target number of validation maps.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=PROJECT / 'chains/gptg_ensemble_15000',
        help='Ensemble output folder.',
    )
    parser.add_argument(
        '--precision',
        choices=('float64', 'float32'),
        default='float64',
        help='Arithmetic precision of large map/harmonic arrays; storage is float32.',
    )
    parser.add_argument(
        '--point-device',
        choices=('cpu', 'metal'),
        default='cpu',
        help='Device for nonlinear pixel transformation; ducc0 stays on CPU.',
    )
    parser.add_argument(
        '--point-batch',
        type=int,
        choices=(1, 4),
        default=1,
        help='Source fields per Metal point-transform batch.',
    )
    parser.add_argument(
        '--gpu-workers',
        type=int,
        choices=(
            0,
            1,
            2,
        ),
        default=0,
        help='Number of workers using Metal scalar SHT/solve and CPU shear synthesis.',
    )
    parser.add_argument(
        '--gpu-pipeline',
        action='store_true',
        help='Overlap GPU scalar work with CPU shear for the '
             'previous bin.',
    )
    args = parser.parse_args(argv)
    if args.gpu_pipeline and not args.gpu_workers:
        parser.error('--gpu-pipeline requires a GPU worker')
    if args.gpu_workers and 'float32' != args.precision:
        parser.error('--gpu-workers requires --precision float32')
    if 4 == args.point_batch and 'metal' != args.point_device:
        parser.error('--point-batch 4 requires --point-device metal')
    if 'metal' == args.point_device and 'float32' != args.precision:
        parser.error('--point-device metal requires --precision float32')
    total = args.comparison_count + args.validation_count
    if args.limit is None:
        args.limit = total
    if not 1 <= args.comparison_count <= 100000000 or 0 > args.validation_count:
        raise ValueError(
            f'Got comparison count {args.comparison_count} and validation count '
            f'{args.validation_count}; use a positive comparison count and a '
            'nonnegative validation count.',
        )
    if 1 > args.threads or not 1 <= args.limit <= total:
        raise ValueError(
            f'Got --threads {args.threads} and --limit {args.limit}; use positive '
            f'threads and a limit between 1 and the group total {total}.',
        )
    generation_workers = max(1, size-1)
    if args.gpu_workers > generation_workers:
        parser.error('--gpu-workers must not exceed the number of generation ranks')
    return args


def prepare_output(
    comm,  # MPI communicator shared by the coordinator and workers
    args,  # parsed command-line options for this run
    rank,  # this process's MPI rank
):
    """Copy the calibration, build the geometry and refuse a changed ensemble.

    Every rank builds the same footprint and transform tables. Rank zero
    copies the calibration into the output folder before any rank reads
    it (only when no copy exists yet); the barrier makes every rank wait
    for that copy. One process and many follow the same preparation.

    Arguments:
      comm = the MPI communicator (Barrier).
      args = the parsed options.
      rank = this process's MPI rank.
    Returns:
      a namespace with folder, record (calibration.yaml), calibration_nside,
      nside, noise_scale, indices, geometry, ell, factor, nodes, weights,
      index_name and fit_hash (SHA-256 of calibration.npz).
    Raises:
      ValueError when the folder's ensemble.yaml or saved footprint
      disagrees with this run's NSIDE, harmonic cutoff or pixels.
    """
    folder = args.output.resolve()
    if 0 == rank:
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ('calibration.yaml', 'calibration.npz'):
            destination = folder / filename
            if not destination.exists():
                shutil.copy2(args.calibration_dir / filename, destination)
    comm.Barrier()
    record = yaml.safe_load((folder / 'calibration.yaml').read_text())
    calibration_nside = int(record['nside'])
    if args.nside is None:
        nside = calibration_nside
    else:
        nside = args.nside
    # Keep the fitted spectrum and point-transform parameters unchanged. The
    # target NSIDE controls only pixel geometry and its white-noise variance.
    # Noise power is sigma_pixel^2 * pixel_area, so sigma scales with NSIDE.
    noise_scale = nside/calibration_nside
    source_indices = args.indices_file
    if source_indices is None:
        index_file = f'indices_{calibration_nside}.npy'
        source_indices = args.calibration_dir / index_file
        if not source_indices.exists():
            source_indices = PROJECT / 'chains/rafael/maps_cov_512_v2' / index_file
    input_indices = np.load(source_indices, allow_pickle=False)
    (
        indices,
        geometry,
        ell,
        factor,
        nodes,
        weights,
    ) = setup(
        lmax=record['lmax'],
        nside=nside,
        indices=input_indices,
        index_nside=calibration_nside,
    )
    index_name = f'indices_{nside}.npy'
    # Refuse a changed geometry before initializing large worker arrays or
    # opening journals. An ensemble.yaml without the nside or lmax key reads
    # as the calibration values.
    if (folder / 'ensemble.yaml').exists():
        previous = yaml.safe_load((folder / 'ensemble.yaml').read_text())
        previous_nside = previous.get('nside', calibration_nside)
        if previous_nside != nside:
            raise ValueError(
                f'NSIDE changed from {previous_nside} to {nside}; use a separate '
                'output ensemble.',
            )
        previous_lmax = previous.get('lmax', record['lmax'])
        if previous_lmax != record['lmax']:
            raise ValueError(
                f'Harmonic cutoff changed from {previous_lmax} to {record["lmax"]}; '
                'use a separate ensemble.',
            )
    if (folder / index_name).exists():
        saved_indices = np.load(folder / index_name)
        if not np.array_equal(saved_indices, indices):
            raise ValueError(
                f'{folder / index_name} holds {len(saved_indices)} pixels that '
                f'differ from the {len(indices)} footprint pixels of this run; '
                'use a separate output ensemble.',
            )
    fit_hash = hashlib.sha256((folder / 'calibration.npz').read_bytes()).hexdigest()
    return SimpleNamespace(
        folder=folder,
        record=record,
        calibration_nside=calibration_nside,
        nside=nside,
        noise_scale=noise_scale,
        indices=indices,
        geometry=geometry,
        ell=ell,
        factor=factor,
        nodes=nodes,
        weights=weights,
        index_name=index_name,
        fit_hash=fit_hash,
    )


def prepare_generator(
    args,  # parsed command-line options for this run
    ensemble,  # prepared calibration and output information for the map ensemble
    rank,  # MPI rank of the current process
    size,  # total number of MPI ranks in the run
):
    """Load the calibration arrays and bind them into one map generator.

    Arguments:
      args       = the parsed options.
      ensemble   = prepare_output's namespace.
      rank, size = this process's MPI rank and the number of ranks.
    Returns:
      (generate, gpu_sht): generate(path=..., seed=...) calls generate_one
      with every array and option of this run; gpu_sht is this rank's
      Metal transform object, or None on a CPU-only rank.
    """
    # Copy the small calibration arrays into a dictionary owned by this
    # rank, so the noise rescaling cannot modify the calibration file or
    # another worker's input state.
    with np.load(ensemble.folder / 'calibration.npz') as saved:
        data = {name: saved[name] for name in saved.files}
    data['noise_sigma'] = data['noise_sigma']*ensemble.noise_scale
    (
        first,
        second,
        centers,
    ) = aperture_weights(
        indices=ensemble.indices,
        nside=ensemble.nside,
    )
    (
        latent,
        variance,
        repair,
        diagonal,
    ) = gaussian_spectra(
        cl=data['cl_target'],
        parameters=data['parameters'],
        nodes=ensemble.nodes,
        weights=ensemble.weights,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(latent)
    roots = eigenvectors*np.sqrt(np.maximum(eigenvalues, 0.))[:, None, :]
    gpu_sht = None
    # Last ranks own independent Metal contexts. They can overlap CPU shear
    # stages, but compete for GPU bandwidth; measure aggregate throughput.
    if args.gpu_workers and (1 == size or rank >= size-args.gpu_workers):
        from gpu_scalar_sht import MetalScalarSHT
        gpu_sht = MetalScalarSHT(ensemble.geometry, ensemble.record['lmax'])
    generate = partial(
        generate_one,
        record=ensemble.record,
        data=data,
        indices=ensemble.indices,
        geometry=ensemble.geometry,
        ell=ensemble.ell,
        factor=ensemble.factor,
        nodes=ensemble.nodes,
        weights=ensemble.weights,
        roots=roots,
        variance=variance,
        first=first,
        second=second,
        workers=args.threads,
        precision=args.precision,
        point_device=args.point_device,
        point_batch=args.point_batch,
        gpu_sht=gpu_sht,
        # CPU-only ranks ignore the overlap flag. On a Metal rank it
        # overlaps stages inside this one map; map ownership stays with
        # the MPI worker until save and measurement have both finished.
        gpu_pipeline=args.gpu_pipeline,
    )
    return generate, gpu_sht


def replay_journal(
    folder,  # the ensemble output folder
    group,  # 'comparison' or 'validation'
    seed_start,  # the group's first seed; map n must carry seed_start+n
    bytes_per_map,  # exact file size of one saved float32 map
):
    """Read one group's journal and return the map numbers already done.

    Each journal line is one finished map: number, seed, two timings and
    16 aperture moments (20 columns). A resumed run trusts a line only
    when the saved map file also exists with exactly the expected size;
    anything else means the folder was damaged and generation must not
    silently paper over it.

    Arguments:
      folder        = the ensemble output folder.
      group         = 'comparison' or 'validation'.
      seed_start    = the group's first seed; map n must carry seed_start+n.
      bytes_per_map = exact file size of one saved float32 map.
    Returns:
      the set of finished map numbers.
    Raises:
      ValueError naming the journal or map file for a short row, a
      duplicate number, a wrong seed, or a journaled map that is missing
      or truncated on disk.
    """
    journal = folder / f'{group}_measurements.txt'
    done = set()
    if not journal.exists():
        return done
    for line in journal.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        columns = line.split()
        if 20 != len(columns):
            raise ValueError(
                f'{journal}: a row has {len(columns)} columns, expected 20 '
                '(number, seed, two timings, 16 moments); the journal is '
                'damaged - do not resume into this folder.',
            )
        number = int(columns[0])
        if number in done or int(columns[1]) != seed_start + number:
            raise ValueError(
                f'{journal}: map {number} is duplicated or carries seed '
                f'{columns[1]} instead of {seed_start + number}.',
            )
        path = folder / group / f'GPTG_DES_{number:06d}.npy'
        if not path.exists() or path.stat().st_size != bytes_per_map:
            raise ValueError(
                f'{path}: journaled map absent or not {bytes_per_map} '
                'bytes; restore the file or use a fresh ensemble folder.',
            )
        done.add(number)
    return done


def read_journals(
    folder,  # directory containing the saved maps and their progress records
    args,  # parsed command-line options for this run
    bytes_per_map,  # exact file size of one saved map
):
    """List the missing maps of both groups and open their journals.

    Arguments:
      folder        = the ensemble output folder.
      args          = the parsed options.
      bytes_per_map = exact file size of one saved map.
    Returns:
      (pending, completed, streams): pending = [(group, number, seed)] of
      every map within --limit not yet journaled, comparison first;
      completed = the number already journaled within --limit; streams =
      {group: its journal opened for appending, line buffered}.
    """
    groups = [
        (
            'comparison',
            args.comparison_count,
            COMPARISON_SEED_START,
        ),
        (
            'validation',
            args.validation_count,
            VALIDATION_SEED_START,
        ),
    ]
    pending = []
    streams = {}
    completed = 0
    # offset = the number of maps of the groups before this one; --limit
    # counts the comparison group first.
    offset = 0
    for (
        group,
        count,
        seed_start,
    ) in groups:
        (folder / group).mkdir(exist_ok=True)
        done = replay_journal(
            folder,
            group,
            seed_start,
            bytes_per_map,
        )
        wanted = min(count, max(0, args.limit-offset))
        for number in range(wanted):
            if number in done:
                completed += 1
            else:
                pending.append((
                    group,
                    number,
                    seed_start+number,
                ))
        journal = folder / f'{group}_measurements.txt'
        streams[group] = journal.open('a', buffering=1)
        if 0 == journal.stat().st_size:
            streams[group].write(
                '# number seed generation_seconds '
                'save_measure_seconds moment2[8] moment3[8]\n',
            )
        offset += count
    return (
        pending,
        completed,
        streams,
    )


def write_manifest(
    args,  # parsed command-line options for this run
    ensemble,  # prepared calibration and output information for the map ensemble
    metadata,  # the previous ensemble.yaml contents ({} for a new folder)
    pending,  # maps still awaiting generation or recovery
    completed,  # number of maps already recorded in the journals
    size,  # the number of MPI ranks
):
    """Record this launch in ensemble.yaml and worker_history.txt.

    A change of numerical settings is appended to arithmetic_history;
    an older COMPLETE.txt or COMPLETENESS.txt is renamed before new maps
    are added.

    Arguments:
      args               = the parsed options.
      ensemble           = prepare_output's namespace.
      metadata           = the previous ensemble.yaml contents ({} for a new folder).
      pending, completed = read_journals' missing maps and journaled count.
      size               = the number of MPI ranks.
    """
    folder = ensemble.folder
    generation_workers = max(1, size-1)
    total = args.comparison_count + args.validation_count
    previous_arithmetic = {
        'precision': metadata.get('compute_precision', 'float64'),
        'point_device': metadata.get('point_device', 'cpu'),
        'point_batch': metadata.get('point_batch', 1),
        'gpu_workers': metadata.get('gpu_workers', 0),
        'gpu_pipeline': metadata.get('gpu_pipeline', False),
    }
    next_arithmetic = {
        'precision': args.precision,
        'point_device': args.point_device,
        'point_batch': args.point_batch,
        'gpu_workers': args.gpu_workers,
        'gpu_pipeline': args.gpu_pipeline,
    }
    if metadata and previous_arithmetic != next_arithmetic:
        # Keep the boundary explicit when a validated numerical backend
        # changes. Existing maps, including completed but unjournaled
        # saves, are never regenerated under the new arithmetic.
        kept = []
        for (
            group,
            number,
            seed,
        ) in pending:
            name = f'{group}/GPTG_DES_{number:06d}.npy'
            if (folder / name).exists():
                kept.append(name)
        metadata.setdefault('arithmetic_history', []).append(
            {
                'after_journaled_maps': completed,
                'previous': previous_arithmetic,
                'next': next_arithmetic,
                'existing_unjournaled_maps_kept': kept,
            },
        )
    metadata.update(
        calibration_sha256=ensemble.fit_hash,
        mpi_ranks=size,
        generation_workers=generation_workers,
        workers_per_rank=args.threads,
        gpu_workers=args.gpu_workers,
        gpu_pipeline=args.gpu_pipeline,
        blas_workers=1,
        map_dtype='float32',
        compute_precision=args.precision,
        point_device=args.point_device,
        point_batch=args.point_batch,
        map_shape=[
            4,
            2,
            len(ensemble.indices),
        ],
        comparison_count=args.comparison_count,
        validation_count=args.validation_count,
        comparison_seed_start=COMPARISON_SEED_START,
        validation_seed_start=VALIDATION_SEED_START,
    )
    if ensemble.nside == ensemble.calibration_nside:
        resolution_scope = 'original fitted resolution'
    else:
        resolution_scope = ('engineering pilot; frozen band-limited calibration, '
                            'not high-resolution DES validation')
    metadata.update(
        nside=ensemble.nside,
        lmax=int(ensemble.record['lmax']),
        calibration_nside=ensemble.calibration_nside,
        indices_file=ensemble.index_name,
        pixel_noise_sigma_multiplier=ensemble.noise_scale,
        footprint='all children of the supplied calibration RING pixels',
        resolution_scope=resolution_scope,
    )
    # An earlier smaller ensemble may already have passed its audit.
    # Archive those records before extending it so they cannot be mistaken
    # for completion of the new target. Existing maps stay untouched.
    if pending:
        for marker in ('COMPLETE.txt', 'COMPLETENESS.txt'):
            old = folder / marker
            if old.exists():
                old.rename(folder / f'{marker}.before_{total}')
    (folder / 'ensemble.yaml').write_text(yaml.safe_dump(metadata, sort_keys=False))
    with (folder / 'worker_history.txt').open('a') as history:
        history.write(
            f'MPI resume after {completed} journaled maps: '
            f'{generation_workers} generation ranks x {args.threads} transform '
            f'threads; BLAS=1; precision={args.precision}; '
            f'point_device={args.point_device}; point_batch={args.point_batch}.\n',
        )


def run_one_task(
    task,  # (position in the pending list, (group, number, seed))
    folder,  # directory containing the saved maps and their progress records
    args,  # parsed command-line options for this run
    generate,  # prepare_generator's bound map generator
    gpu_sht,  # this rank's Metal transform object, or None
    bytes_per_map,  # exact file size of one saved map
    disk_usage,  # function returning an object with the free bytes
):
    """Generate (or recover) one map after checking the disk reserve.

    Arguments:
      task          = (position in the pending list, (group, number, seed)).
      folder        = the ensemble folder.
      args          = the parsed options.
      generate      = prepare_generator's bound map generator.
      gpu_sht       = this rank's Metal transform object, or None.
      bytes_per_map = exact file size of one saved map.
      disk_usage    = function returning an object with the free bytes
                      (shutil.disk_usage).
    Returns:
      (position, generation seconds, measurement seconds, moments[16],
      arithmetic label): the message a worker sends to the coordinator.
    Raises:
      OSError when saving one more map would cut into the reserve.
    """
    position, (
        group,
        number,
        seed,
    ) = task
    path = folder / group / f'GPTG_DES_{number:06d}.npy'
    free = disk_usage(folder).free
    if free < RESERVE_BYTES + bytes_per_map:
        raise OSError(
            f'{free} bytes free in {folder}: one more map would leave less than '
            'the 50 GB reserve; free disk space and resume.',
        )
    arithmetic = arithmetic_label(
        path,
        args,
        gpu_sht,
    )
    (
        generation,
        measurement,
        values,
    ) = generate(path=path, seed=seed)
    return (
        position,
        generation,
        measurement,
        values,
        arithmetic,
    )


def run_coordinator(
    comm,  # the MPI communicator (Get_size, send, recv, Iprobe)
    args,  # parsed command-line options for this run
    ensemble,  # prepared calibration and output information for the map ensemble
    generate=None,  # callable that generates one map from its output path and seed
    gpu_sht=None,  # GPU harmonic transform, or None on a CPU worker
    clock=time.monotonic,  # callable returning the current time for scheduling work
    sleep=time.sleep,  # callable that waits between worker-status checks
    disk_usage=shutil.disk_usage,  # reader for free space in the output directory
    new_status=MPI.Status,  # callable that creates an MPI status object for a receive
    printer=print,  # callable that emits progress messages
):
    """List the missing maps, hand them out, and journal them in order.

    Rank zero reads the journals, lists the maps still missing, checks the
    free disk space and the recorded settings, and hands out the missing
    map numbers. With one MPI process it generates every map itself.
    Journal lines are written in map-number order, buffering results that
    arrive early. When the requested limit equals both group sizes, it
    finally runs verify_ensemble and writes COMPLETE.txt.

    Arguments:
      args              = the parsed options.
      ensemble          = prepare_output's namespace.
      generate, gpu_sht = prepare_generator's results (used with one rank).

      comm              = the MPI communicator (Get_size, send, recv, Iprobe).
      clock             = function returning seconds.
      sleep             = function waiting seconds.
      disk_usage        = as in run_one_task.
      new_status        = function returning an MPI status object.
      printer           = the function printing progress.
    Raises:
      ValueError or OSError (before any map is generated) for a changed
      calibration hash, an inconsistent journal or too little disk space.
    """
    size = comm.Get_size()
    folder = ensemble.folder
    total = args.comparison_count + args.validation_count
    manifest = folder / 'ensemble.yaml'
    metadata = {}
    if manifest.exists():
        metadata = yaml.safe_load(manifest.read_text())
    recorded_hash = metadata.get('calibration_sha256', ensemble.fit_hash)
    if recorded_hash != ensemble.fit_hash:
        raise ValueError(
            f'Frozen calibration hash changed from {recorded_hash} to '
            f'{ensemble.fit_hash}; do not mix ensembles.',
        )
    if not (folder / ensemble.index_name).exists():
        np.save(folder / ensemble.index_name, ensemble.indices)
    bytes_per_map = map_file_bytes(len(ensemble.indices))
    (
        pending,
        completed,
        streams,
    ) = read_journals(
        folder,
        args,
        bytes_per_map,
    )
    # Count the pending maps whose file does not exist yet: only those
    # consume new disk space (an existing unjournaled file is reused).
    unsaved = 0
    for (
        group,
        number,
        seed,
    ) in pending:
        if not (folder / group / f'GPTG_DES_{number:06d}.npy').exists():
            unsaved += 1
    free = disk_usage(folder).free
    if free < unsaved*bytes_per_map + RESERVE_BYTES:
        raise OSError(
            f'{free} bytes free in {folder}; {unsaved} remaining float32 maps '
            f'need {unsaved*bytes_per_map} bytes plus a 50 GB reserve.',
        )
    write_manifest(
        args,
        ensemble,
        metadata,
        pending,
        completed,
        size,
    )
    arithmetic_stream = (folder / 'arithmetic_workers.txt').open('a', buffering=1)
    if 0 == arithmetic_stream.tell():
        arithmetic_stream.write(
            '# group map_number worker_rank arithmetic; '
            'recovered means existing file kept\n',
        )
    # tasks yields (position in pending, (group, number, seed)).
    tasks = iter(enumerate(pending))
    active = 0
    for worker in range(1, size):
        task = next(tasks, None)
        comm.send(task, dest=worker)
        if task is not None:
            active += 1
    if 1 == size:
        active = len(pending)
    buffered = {}
    next_row = 0
    start = clock()
    while active:
        if 1 == size:
            # No messages to ourselves: do one map, then use the same
            # ordered journal writer as the multi-process path.
            result = run_one_task(
                next(tasks),
                folder,
                args,
                generate,
                gpu_sht,
                bytes_per_map,
                disk_usage,
            )
            finished_rank = 0
        else:
            # Blocking MPI receive can spin a CPU. Poll with a short sleep so
            # the coordinator does not compete with the workers' cores.
            while not comm.Iprobe(source=MPI.ANY_SOURCE):
                sleep(.02)
            status = new_status()
            result = comm.recv(source=MPI.ANY_SOURCE, status=status)
            finished_rank = status.Get_source()
        (
            position,
            generation,
            measurement,
            values,
            arithmetic,
        ) = result
        buffered[position] = (
            generation,
            measurement,
            values,
            finished_rank,
            arithmetic,
        )
        while next_row in buffered:
            (
                generation,
                measurement,
                values,
                worker_rank,
                arithmetic,
            ) = (
                buffered.pop(next_row))
            (
                group,
                number,
                seed,
            ) = pending[next_row]
            arithmetic_stream.write(f'{group} {number} {worker_rank} {arithmetic}\n')
            text = ' '.join(f'{value:.17e}' for value in values)
            streams[group].write(
                f'{number} {seed} {generation:.8f} {measurement:.8f} {text}\n',
            )
            completed += 1
            next_row += 1
            printer(
                'saved',
                completed,
                '/',
                args.limit,
                group,
                number,
                'elapsed_seconds',
                round(clock()-start, 3),
                flush=True,
            )
        # Dispatch by the rank that actually finished, not by map ID.
        # Ordered journal writes do not impose an all-worker barrier:
        # faster workers receive more maps while earlier IDs are buffered.
        if 1 == size:
            active -= 1
        else:
            task = next(tasks, None)
            comm.send(task, dest=finished_rank)
            if task is None:
                active -= 1
    arithmetic_stream.close()
    for stream in streams.values():
        stream.close()
    if args.limit == total:
        verify_ensemble(folder)
        (folder / 'COMPLETE.txt').write_text(
            f'{args.comparison_count} comparison and {args.validation_count} '
            'validation float32 maps saved.\n',
        )
    printer(
        'MPI generation target complete:',
        completed,
        flush=True,
    )


def run_worker(
    comm,  # the MPI communicator (recv from and send to rank zero)
    args,  # parsed command-line options for this run
    ensemble,  # prepared calibration and output information for the map ensemble
    generate,  # callable that generates one map from its output path and seed
    gpu_sht,  # GPU harmonic transform, or None on a CPU worker
    disk_usage=shutil.disk_usage,  # as in run_one_task
):
    """Generate every map the coordinator sends, until None arrives.

    Arguments:
      comm              = the MPI communicator (recv from and send to rank zero).
      args              = the parsed options.
      ensemble          = prepare_output's namespace.
      generate, gpu_sht = prepare_generator's results.
      disk_usage        = as in run_one_task.
    """
    bytes_per_map = map_file_bytes(len(ensemble.indices))
    while True:
        task = comm.recv(source=0)
        if task is None:
            return
        result = run_one_task(
            task,
            ensemble.folder,
            args,
            generate,
            gpu_sht,
            bytes_per_map,
            disk_usage,
        )
        # The message run_coordinator unpacks: (position, generation
        # seconds, measurement seconds, moments, arithmetic label).
        comm.send(result, dest=0)


def main(
    argv=None,  # command-line options (None reads sys.argv)
    comm=None,  # the MPI communicator (None uses MPI.COMM_WORLD)
):
    """Parse the options, prepare the calibration and run the coordinator or a worker.

    Every rank builds the same footprint and transform tables. Rank zero
    then runs run_coordinator; every other rank runs run_worker: receive
    one task, generate the map, send its moments back, until it receives
    None.

    Arguments:
      argv = command-line options (None reads sys.argv).
      comm = the MPI communicator (None uses MPI.COMM_WORLD).
    Raises:
      ValueError or OSError (before any map is generated) for invalid
      counts, a changed NSIDE, harmonic cutoff or calibration hash, an
      inconsistent journal, or too little disk space; argparse exits for
      invalid option combinations.
    """
    if comm is None:
        comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    args = parse_options(argv, size)
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    ensemble = prepare_output(
        comm,
        args,
        rank,
    )
    generate = None
    gpu_sht = None
    # With one MPI process, rank zero also computes maps. Otherwise only
    # worker ranks allocate the transform tables; the coordinator stays light.
    if 1 == size or 0 != rank:
        generate, gpu_sht = prepare_generator(
            args,
            ensemble,
            rank,
            size,
        )
    if 0 == rank:
        run_coordinator(
            comm,
            args,
            ensemble,
            generate,
            gpu_sht,
        )
        return
    run_worker(
        comm,
        args,
        ensemble,
        generate,
        gpu_sht,
    )


if '__main__' == __name__:
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
