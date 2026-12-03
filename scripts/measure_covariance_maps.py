"""Measure a small aperture-moment diagnostic from the CosmoGrid DES Y3 shear maps.

The input maps are the downloaded CosmoGrid DES Y3 shear maps in
chains/rafael/maps_cov_512_v2/ (data/README.md and the map download guide
notes/covariance_from_simulations/MAPS_README.md describe them). This is a
pilot for covariance estimation, not the published DES estimator.

What is measured:

  - tangential shear is integrated around 64 fixed, nearly unmasked
    centers with 30 and 60 arcminute Gaussian aperture filters;
  - the aperture value at a center is the sum over pixels of the pixel
    area times Q(theta) times the tangential shear, with the filter
    Q(x) = x^2 exp(-x^2/2) / (4 pi R^2) at x = theta/R;
  - the squared and cubed aperture values are averaged over centers,
    separately in each of four source bins.

Those 16 measurements retain noise self-products and use equal pixel
weights; they are not the catalogue xi/finite-triangle Map3 measurements.

The RING pixel ordering is supported by the footprint inspection. The code
assumes equatorial components with g1 along east and g2 at +45 degrees
from east toward north.

This shear-basis assumption needs producer confirmation. The run/cut/noise
interpretation also remains conditional on that confirmation.

Only one map is open at a time. No map copies or per-map figures are written.
Outputs are a small text table of moments, a table of primary aperture
values for the Gaussian-reference exercise, and input/geometry records.
Run from Cocoa, with astropy-healpix installed in the active environment:

  python projects/des_3pcf/scripts/measure_covariance_maps.py --max-runs 48

The default reads cut 0 and draws 0..3 of at most 48 runs. --all selects
every complete, settled map currently present, including the other cuts
and draws. It does not establish that the producer's entire release has
arrived.

After a completed pass, --all --resume appends newly arrived files to the
same small output tables without rereading previously measured maps.
"""

import argparse
import os
from pathlib import Path
import re
import time

# Preserve the caller's OpenMP allocation; use four only when none is set.
# This driver streams maps serially; sparse multiplication needs no thread pool.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from generate_maps import aperture_weights

PROJECT = Path(__file__).resolve().parents[1]


def main():
    """Stream selected complete maps into compact measured-vector tables.

    The filename list is fixed once at startup. Files modified during the
    previous two minutes are deferred, as are files whose NPY payload is
    incomplete. Size and timestamp are rechecked after measurement. These
    checks detect ordinary partial transfers, not corruption or a completed
    release; producer checksums are still needed for scientific use.

    Returns:
      nothing; prints counts, elapsed seconds, and output location.
    Side effects:
      Writes only small text files under the chosen chains/ directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Measure every complete map present, all cuts and draws.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append only maps not listed in the output's inputs.txt.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=48,
        help="Without --all: number of runs (cut 0, draws 0..3); "
             "at least three.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output folder inside des_3pcf/chains/; default "
             "covariance_maps_pilot (covariance_maps_full with --all).",
    )
    args = parser.parse_args()
    output = args.output
    if output is None:
        output = PROJECT / "chains" / "covariance_maps_pilot"
        if args.all:
            output = PROJECT / "chains" / "covariance_maps_full"
    output = output.resolve()
    if not output.is_relative_to((PROJECT / "chains").resolve()):
        raise ValueError("Generated measurements must stay in des_3pcf/chains/.")
    if 3 > args.max_runs:
        raise ValueError("--max-runs must be at least three.")
    # Completed passes can append newly downloaded files without rereading
    # hundreds of GB. The small manifest identifies exactly what was measured.
    previous = {}
    if args.resume:
        for line in (output / "inputs.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                (
                    name,
                    size,
                    modified,
                ) = line.split()
                previous[name] = (int(size), int(modified))
    folder = PROJECT / "chains/rafael/maps_cov_512_v2"
    records = []
    for path in sorted(folder.glob("ShearMaps*.npy")):
        match = re.fullmatch(
            r"ShearMaps_DESY3_run_(\d+)_ncut(\d+)_nreal(\d+)\.npy",
            path.name,
        )
        if match is not None:
            (
                run,
                cut,
                draw,
            ) = map(int, match.groups())
            records.append((
                run,
                cut,
                draw,
                path,
            ))
    records.sort()
    if not args.all:
        selected_runs = sorted({row[0] for row in records})[:args.max_runs]
        records = [
            row
            for row in records
            if row[0] in selected_runs and 0 == row[1] and 4 > row[2]
        ]
    indices = np.load(file=folder / "indices_512.npy", allow_pickle=False)
    if 1 != indices.ndim or np.unique(indices).size != indices.size:
        raise ValueError("Pixel IDs must be a one-dimensional unique list.")
    start = time.monotonic()
    with threadpool_limits(limits=1, user_api="blas"):
        (
            first,
            second,
            geometry,
        ) = aperture_weights(indices=indices)
        output.mkdir(parents=True, exist_ok=True)
        if args.resume:
            saved_geometry = np.loadtxt(fname=output / "centers.txt")
            if not np.allclose(
                saved_geometry,
                geometry,
                rtol=1.e-14,
                atol=0.,
            ):
                largest = np.max(np.abs(saved_geometry - geometry))
                raise ValueError(
                    f"{output / 'centers.txt'} differs from the aperture centers "
                    f"of this run (largest difference {largest:.3e}); resume "
                    "only into the folder of the same footprint.",
                )
        np.savetxt(
            fname=output / "centers.txt",
            X=geometry,
            header="pixel_id RA_deg Dec_deg retained_Q30 retained_Q60",
        )
        labels = []
        for order in (2, 3):
            for source in range(4):
                for radius in (30, 60):
                    labels.append(f"moment{order}_bin{source+1}_R{radius}arcmin")
        accepted = 0
        deferred = 0
        mode = "a" if args.resume else "w"
        with (output / "moments.txt").open(mode) as moments, \
             (output / "primary_apertures.txt").open(mode) as primary, \
             (output / "inputs.txt").open(mode) as inputs, \
             (output / "deferred.txt").open("w") as skipped:
            moments.write("# run cut draw " + " ".join(labels) + "\n")
            primary.write("# run followed by [source(4),radius(2),center(64)]\n")
            inputs.write("# filename bytes mtime_ns; no producer checksum available\n")
            for (
                run,
                cut,
                draw,
                path,
            ) in records:
                before = path.stat()
                if path.name in previous:
                    current = (before.st_size, before.st_mtime_ns)
                    if previous[path.name] != current:
                        raise ValueError(
                            f"Previously measured file changed: {path.name} "
                            f"(size, mtime_ns) {current}, recorded "
                            f"{previous[path.name]}; measure into a fresh folder.",
                        )
                    continue
                if 120. > time.time() - before.st_mtime:
                    skipped.write(path.name + " recently modified\n")
                    deferred += 1
                    continue
                try:
                    shear = np.load(
                        file=path,
                        mmap_mode="r",
                        allow_pickle=False,
                    )
                except (OSError, ValueError) as error:
                    skipped.write(path.name + " " + str(error) + "\n")
                    deferred += 1
                    continue
                expected_bytes = shear.offset + shear.size * shear.dtype.itemsize
                if (shear.shape != (
                    4,
                    2,
                    len(indices),
                ) or shear.dtype != np.float64
                        or expected_bytes != before.st_size):
                    skipped.write(path.name + " unexpected shape/type/payload length\n")
                    deferred += 1
                    del shear
                    continue
                # The sparse product performs the same angular integral in every
                # file. All four source bins are measured with identical centers.
                if not np.all(np.isfinite(shear)):
                    raise ValueError(f"Nonfinite shear in {path.name}; inspect input.")
                aperture = first @ shear[:, 0, :].T
                aperture += second @ shear[:, 1, :].T
                aperture = aperture.T.reshape(
                    4,
                    2,
                    64,
                )
                second_moment = np.mean(a=aperture**2, axis=2).ravel()
                third_moment = np.mean(a=aperture**3, axis=2).ravel()
                vector = np.concatenate((second_moment, third_moment))
                after = path.stat()
                del shear
                if (after.st_size != before.st_size
                        or after.st_mtime_ns != before.st_mtime_ns):
                    skipped.write(path.name + " changed during measurement\n")
                    deferred += 1
                    continue
                text = " ".join(f"{value:.17e}" for value in vector)
                moments.write(f"{run} {cut} {draw} " + text + "\n")
                if 0 == cut and 0 == draw:
                    text = " ".join(f"{value:.17e}" for value in aperture.ravel())
                    primary.write(f"{run} " + text + "\n")
                inputs.write(f"{path.name} {before.st_size} {before.st_mtime_ns}\n")
                accepted += 1
                if 0 == accepted % 100:
                    moments.flush()
                    print(f"Measured {accepted}/{len(records)} files", flush=True)
    elapsed = time.monotonic() - start
    record = (
        f"Selected files: {len(records)}\nMeasured files: {accepted + len(previous)}\n"
        f"Newly measured in this pass: {accepted}\n"
        f"Deferred files: {deferred}\nElapsed seconds (this pass): {elapsed:.3f}\n"
        f"OpenMP limit: {os.environ['OMP_NUM_THREADS']}\nBLAS workers: 1\n"
        "Pixel convention: RING/equatorial, geometry inference\n"
        "Shear basis: g1 east, g2 +45deg toward north, UNCONFIRMED\n"
        "Parent IDs: run labels, independence UNCONFIRMED\n"
        "Q radii: 30,60 arcmin; truncated at 4R; 64 fixed centers\n"
        "Rows: 8 raw squared moments then 8 raw cubed moments\n"
        "No noise self-product subtraction; no catalogue weights\n"
        "These are diagnostic moments, not the published xi/Map3 estimator.\n"
    )
    (output / "measurement.txt").write_text(record)
    print(record, flush=True)
    print(output, flush=True)


if "__main__" == __name__:
    main()
