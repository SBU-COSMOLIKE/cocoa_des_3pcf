"""Measure four DES xi-plus bins on saved GPTG maps without new skies.

This bounded joint test measures xi_+ of source bin four in the angular
bins 12..15 (zero-based) of the 20 log bins from 2.5 to 250 arcmin on the
saved comparison maps. The joint test pairs these with the eight cubic
aperture moments the generator already saved in its journal.

It is not the published 480-row statistic. Pixel weights are uniform.

Run with TreeCorr and astropy-healpix installed in Cocoa's environment:

    python projects/des_3pcf/scripts/measure_joint_xip.py --count 1500

Results are appended to chains/gptg_ensemble_15000/joint_xip_measurements.txt
(one line per map); a rerun skips the maps already listed there, and the
program waits for a map file that does not exist yet.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
# Keep a caller's OpenMP allocation; four TreeCorr threads otherwise.
os.environ.setdefault('OMP_NUM_THREADS', '4')
from pathlib import Path
import argparse
import time
import numpy as np
from astropy_healpix import HEALPix
import treecorr


def main():
    """Measure the four xi_+ bins on maps 0 .. count - 1 and append each result.

    Raises:
      ValueError when the measured angular bin edges differ from the
      expected log bin edges.
    Side effects:
      appends one line per map to joint_xip_measurements.txt.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    # Default sample: the first 1500 of the 10000 comparison maps. No
    # reason for this count is recorded in the repository.
    parser.add_argument(
        '--count',
        type=int,
        default=1500,
        help='Measure comparison maps 0 .. count - 1.',
    )
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / 'chains/gptg_ensemble_15000'
    output = folder / 'joint_xip_measurements.txt'
    completed = set()
    if output.exists():
        for line in output.read_text().splitlines():
            if line and not line.startswith('#'):
                completed.add(int(line.split()[0]))
    indices = np.load(folder / 'indices_512.npy')
    ra, dec = HEALPix(nside=512, order='ring').healpix_to_lonlat(indices)
    # [12:17] keeps the five edges that bound angular bins 12..15 of the
    # published 20-bin bank, whose 21 edges run from 2.5 to 250 arcmin.
    edges = np.geomspace(
        2.5,
        250.,
        21,
    )[12:17]
    with output.open('a', buffering=1) as stream:
        if not completed:
            stream.write('# map_index seconds xip_bin12 xip_bin13 xip_bin14 xip_bin15\n')
        for index in range(args.count):
            if index in completed:
                continue
            path = folder / 'comparison' / f'GPTG_DES_{index:06d}.npy'
            if not path.exists():
                print(f'waiting for {path}', flush=True)
                while not path.exists():
                    time.sleep(30)
            start = time.monotonic()
            shear = np.load(path, mmap_mode='r')
            # The GPTG generator stores east/north components; TreeCorr uses west/
            # north. Reflecting that basis reverses the second shear component.
            catalog = treecorr.Catalog(
                ra=ra.degree,
                dec=dec.degree,
                ra_units='deg',
                dec_units='deg',
                g1=np.asarray(shear[3, 0], dtype=np.float64),
                g2=np.asarray(shear[3, 1], dtype=np.float64),
                flip_g2=True,
            )
            correlation = treecorr.GGCorrelation(
                min_sep=edges[0],
                max_sep=edges[-1],
                nbins=4,
                sep_units='arcmin',
                bin_slop=0.,
                angle_slop=0.,
                metric='Arc',
            )
            correlation.process(
                cat1=catalog,
                num_threads=int(os.environ['OMP_NUM_THREADS']),
            )
            if not np.allclose(
                correlation.left_edges,
                edges[:-1],
                rtol=1.e-7,
                atol=0.,
            ):
                raise ValueError(
                    f'Measured bin edges {correlation.left_edges} differ from the '
                    f'expected edges {edges[:-1]}; check the TreeCorr version.',
                )
            elapsed = time.monotonic()-start
            text = ' '.join(f'{value:.17e}' for value in correlation.xip)
            stream.write(f'{index} {elapsed:.6f} ' + text + '\n')
            print(
                index,
                'seconds',
                elapsed,
                flush=True,
            )


if '__main__' == __name__:
    main()
