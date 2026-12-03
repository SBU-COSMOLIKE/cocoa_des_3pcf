"""Check every expected map and journal row without rescanning all pixels.

The audit reads a GPTG ensemble folder written by generate_ensemble_mpi.py
and checks exact IDs, seeds, finite recorded moments, NumPy headers,
float32 dtype, four-bin/two-component shape and complete file lengths.
It does not claim a fresh all-pixel finiteness scan or a physical validation.

From the Cocoa/ folder, with Cocoa activated:

    python projects/des_3pcf/scripts/verify_ensemble.py "$GPTG_OUTPUT_DIR"
"""
import argparse
from pathlib import Path
import numpy as np
import yaml


def verify_ensemble(folder):
    """Audit one ensemble folder and write COMPLETENESS.txt.

    For each group (comparison, validation):

      - the journal <group>_measurements.txt must have exactly one row
        per map, with columns number, seed, two timings and 16 aperture
        moments (20 in all);
      - the numbers must run 0, 1, ..., count - 1 and each seed must
        equal the group's seed start plus the number;
      - the set of GPTG_DES_*.npy files must equal the expected names,
        and every file must hold float32 values of shape (4, 2, npixel)
        with no missing or trailing bytes.

    The header is read through a memory map, so no pixel values are
    scanned.

    Arguments:
      folder = Path of the ensemble (holds ensemble.yaml and the groups).
    Returns:
      the number of maps checked.
    Raises:
      ValueError at the first failed check.
    Side effects:
      writes folder/COMPLETENESS.txt.
    """
    metadata = yaml.safe_load((folder / 'ensemble.yaml').read_text())
    indices = np.load(folder / metadata.get('indices_file', 'indices_512.npy'))
    shape = (
        4,
        2,
        len(indices),
    )
    comparison_count = int(metadata['comparison_count'])
    validation_count = int(metadata['validation_count'])
    checked = 0
    for (
        group,
        count,
        seed_start,
    ) in (
        (
            'comparison',
            comparison_count,
            int(metadata['comparison_seed_start']),
        ),
        (
            'validation',
            validation_count,
            int(metadata['validation_seed_start']),
        ),
    ):
        journal_path = folder / f'{group}_measurements.txt'
        if count:
            journal = np.loadtxt(journal_path, ndmin=2)
        else:
            # A comparison-only pilot still creates both group directories.
            # Its unused validation journal must contain only the header.
            for line in journal_path.read_text().splitlines():
                if line.strip() and not line.startswith('#'):
                    raise ValueError(
                        f'{group}: unexpected rows for an empty group in '
                        f'{journal_path}, first {line[:40]!r}',
                    )
            journal = np.empty((0, 20))
        if journal.shape != (count, 20):
            raise ValueError(
                f'{group}: journal {journal_path} has shape {journal.shape}, '
                f'expected ({count}, 20); rerun the generator to finish it.',
            )
        if not np.array_equal(journal[:, 0], np.arange(count)):
            raise ValueError(
                f'{group}: journal {journal_path} map numbers are not 0 .. '
                f'{count - 1} in order; the journal is damaged.',
            )
        if not np.array_equal(journal[:, 1], seed_start+np.arange(count)):
            raise ValueError(
                f'{group}: journal {journal_path} seeds are not {seed_start} + '
                'map number; the journal is damaged.',
            )
        if not np.isfinite(journal).all():
            raise ValueError(f'{group}: nonfinite journal entry')
        names = {f'GPTG_DES_{number:06d}.npy' for number in range(count)}
        actual = {path.name for path in (folder / group).glob('GPTG_DES_*.npy')}
        if actual != names:
            missing = sorted(names - actual)
            unexpected = sorted(actual - names)
            raise ValueError(
                f'{group}: {len(missing)} missing map files (first: {missing[:3]}) '
                f'and {len(unexpected)} unexpected ones (first: {unexpected[:3]}).',
            )
        for number in range(count):
            path = folder / group / f'GPTG_DES_{number:06d}.npy'
            values = np.load(
                path,
                mmap_mode='r',
                allow_pickle=False,
            )
            if values.shape != shape or values.dtype != np.dtype('float32'):
                raise ValueError(
                    f'{path}: dtype {values.dtype} and shape {values.shape}, '
                    f'expected float32 and {shape}.',
                )
            if path.stat().st_size != values.offset+values.nbytes:
                raise ValueError(
                    f'{path}: {path.stat().st_size} bytes, expected '
                    f'{values.offset+values.nbytes}; the file is truncated or has '
                    'trailing bytes.',
                )
            del values
            checked += 1
    (folder / 'COMPLETENESS.txt').write_text(
        f'{checked} maps verified: {comparison_count} comparison + '
        f'{validation_count} validation.\n'
        'Exact IDs/seeds, finite journal moments, shape/dtype and file sizes pass.\n'
        'Headers checked without a full-pixel rescan. TreeCorr not run.\n',
    )
    return checked


if '__main__' == __name__:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    arguments = parser.parse_args()
    print('Verified maps:', verify_ensemble(arguments.folder))
