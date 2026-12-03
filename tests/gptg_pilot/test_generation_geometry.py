"""Check refined RING geometry and empty validation groups on small arrays.

No map generation, harmonic solve or TreeCorr measurement runs here. The
parent/child relation is exact in HEALPix NESTED indexing; map files remain
in RING order. A temporary ensemble also exercises the public header audit.

HEALPix numbers its pixels in two orders. RING runs along rings of equal
latitude; NESTED numbers the children of a pixel consecutively, so a
pixel at resolution NSIDE = 16 has the parent index (its NESTED index)
// 16 at NSIDE = 4, because each coarse pixel splits into (16/4)^2 = 16
fine pixels. The checks:
  - setup() refines four parent pixels from NSIDE 4 to 16: the children
    map back to their parents, are distinct, sorted, and the geometry
    covers all 12 NSIDE^2 pixels of the sphere;
  - at NSIDE 4 the pixel list is unchanged, and resolutions 0, 2 and 6
    are refused;
  - the per-pixel noise scaling keeps the angular noise power fixed;
  - verify_ensemble accepts one journaled map and refuses journal rows
    in a group whose configured count is zero.
"""

import importlib.util
import os
import subprocess
import sys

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
    result = subprocess.run(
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
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1", result.stdout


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
    assert np.all(np.diff(children) > 0), "the children are not sorted"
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
    assert count == 1, count
    # A nominally unused group must not conceal old journal entries.
    np.savetxt(tmp_path / "validation_measurements.txt", row)
    with pytest.raises(ValueError, match="unexpected rows"):
        verify_ensemble(tmp_path)
