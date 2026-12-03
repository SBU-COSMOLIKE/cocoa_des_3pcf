"""Check shared-pixel Map3 polarization on tiny spherical catalogues.

Map3 of three source bins (i, j, k) is the third moment of the aperture
mass, a cubic quantity in the shear fields. When all bins share pixels,
masks and weights, a mixed moment can be recovered from auto moments of
sums and differences of fields, as a product xy follows from squares in
((x + y)^2 - (x - y)^2)/4. This "polarization" identity needs auto
measurements of 20 combined fields for four bins: each bin alone, the six
pairwise sums, the six pairwise differences and the four triple sums.
polarized_map3 in scripts/measure_full_joint_mpi.py implements it; the
tests import the script and call that function.

No production map is opened. Direct triangle enumeration supplies an
independent reference, including the source-permutation normalization:
TreeCorr cross-correlations of the separate catalogues with
algo='triangle' and LogSAS binning (side-angle-side triangle bins). The
multipole check tests cubic linearity, not angular-truncation convergence.

Tolerances: 2e-12 relative for dyadic shears (small multiples of 1/1024,
exactly representable, so only the algebra is tested); 3e-7 for random
shears, because TreeCorr stores weighted shears in single precision; 2e-11
for the multipole cubic reconstruction. The cache checks require exact
equality: resumed, shuffled or partial requests must reproduce the
uninterrupted values bit for bit, and a new map (shears doubled) must give
exactly 8 times the moments, with no value left from the previous map.
"""

import importlib.util
from itertools import combinations, combinations_with_replacement
import os
import sys

import numpy as np
import pytest
import treecorr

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

TRIPLES = list(combinations_with_replacement(range(4), 3))
RADII = np.array([
    7.0,
    14.0,
    25.0,
    40.0,
])
SIDE_EDGES = np.geomspace(
    0.5,
    80.0,
    21,
)
FIRST_SIDE = np.flatnonzero(SIDE_EDGES >= 8.0)[0]
ANGULAR = dict(
    min_phi=0.016,
    max_phi=3.126,
    nphi_bins=63,
    phi_units="radians",
)


@pytest.fixture(scope="module")
def measure():
    """Return polarized_map3 of scripts/measure_full_joint_mpi.py."""
    return u.script_module("measure_full_joint_mpi").polarized_map3


@pytest.fixture(scope="module")
def sky():
    """Return 24 positions near (0, -35) degrees and the two shear sets.

    Returns:
      dict with "ra" and "dec" in degrees, "dyadic" shears (multiples of
      1/1024, shape (4 bins, 2 components, 24)) and "random" Gaussian
      shears of the same shape.
    """
    rng = np.random.default_rng(221129)
    ra = rng.uniform(
        -45,
        45,
        24,
    ) / (60 * np.cos(np.deg2rad(-35)))
    dec = -35 + rng.uniform(
        -45,
        45,
        24,
    ) / 60
    # TreeCorr stores weighted shears as complex<float>. Dyadic inputs and
    # their small integer sums are exactly representable, separating algebra
    # errors from the rounding introduced by constructing a combined shear
    # catalogue.
    dyadic = rng.integers(
        -32,
        33,
        size=(
            4,
            2,
            24,
        ),
    ) / 1024.0
    random = np.random.default_rng(39211).normal(
        0.0,
        0.03,
        dyadic.shape,
    )
    return {
        "ra": ra,
        "dec": dec,
        "dyadic": dyadic,
        "random": random,
    }


def catalog(
    sky,  # synthetic sky positions and shear arrays used for the measurement
    values,  # shear values attached to the test sky positions
):
    """Return a TreeCorr catalogue of one shear field at the sky positions."""
    return treecorr.Catalog(
        ra=sky["ra"],
        dec=sky["dec"],
        ra_units="deg",
        dec_units="deg",
        g1=values[0],
        g2=values[1],
        flip_g2=True,
    )


def sas_configuration():
    """Return the side bins of the production Map3 measurement."""
    return dict(
        min_sep=SIDE_EDGES[FIRST_SIDE],
        max_sep=80.0,
        nbins=20 - FIRST_SIDE,
        sep_units="arcmin",
        metric="Arc",
        bin_slop=0.0,
        angle_slop=0.0,
    )


def multipole_configuration():
    """Return the production multipole configuration of the auto calls."""
    configuration = sas_configuration()
    configuration.update(bin_type="LogMultipole", max_n=100)
    return configuration


def combination_keys():
    """Return the 20 coefficient vectors of the polarization identity."""
    unit = np.eye(4, dtype=int)
    keys = []
    for row in unit:
        keys.append(tuple(row))
    for i, j in combinations(range(4), 2):
        keys.append(tuple(unit[i] + unit[j]))
        keys.append(tuple(unit[i] - unit[j]))
    for (
        i,
        j,
        k,
    ) in combinations(range(4), 3):
        keys.append(tuple(unit[i] + unit[j] + unit[k]))
    assert len(keys) == 20, len(keys)
    return keys


def direct_map3(
    catalogs,  # source-bin shear catalogs used for the aperture measurement
    triple,  # three source-bin indices selecting the measured aperture product
):
    """Measure Map3 of one source triple by explicit triangle enumeration."""
    (
        i,
        j,
        k,
    ) = triple
    corr = treecorr.GGGCorrelation(
        bin_type="LogSAS",
        **sas_configuration(),
        **ANGULAR,
    )
    if i == k:
        corr.process(
            catalogs[i],
            num_threads=1,
            algo="triangle",
        )
    elif i == j:
        corr.process(
            catalogs[k],
            catalogs[i],
            ordered=False,
            num_threads=1,
            algo="triangle",
        )
    elif j == k:
        corr.process(
            catalogs[i],
            catalogs[j],
            ordered=False,
            num_threads=1,
            algo="triangle",
        )
    else:
        corr.process(
            catalogs[i],
            catalogs[j],
            catalogs[k],
            ordered=False,
            num_threads=1,
            algo="triangle",
        )
    return corr.calculateMap3(R=RADII)[0]


@pytest.mark.parametrize("shear_name, tolerance", [("dyadic", 2e-12), ("random", 3e-7)])
def test_polarization_matches_direct_triangles(
    measure,  # module implementing the map measurement
    sky,  # synthetic sky positions and shear arrays used for the measurement
    shear_name,  # key selecting the synthetic shear field
    tolerance,  # absolute or relative comparison tolerance used in this test
):
    """Fill the cache with direct-SAS auto measurements of the 20 sums.

    The production polarization coefficients must then reproduce explicit
    mixed triples. Ordinary inputs also test the small rounding difference
    between a summed field and separately stored fields; TreeCorr's
    complex<float> leaf storage prevents machine-precision equality, so the
    test uses a normwise error (nearly zero moments define no useful
    relative tolerance).
    """
    shear = sky[shear_name]
    catalogs = []
    for values in shear:
        catalogs.append(catalog(sky, values))
    cache = {}
    for key in combination_keys():
        corr = treecorr.GGGCorrelation(
            bin_type="LogSAS",
            **sas_configuration(),
            **ANGULAR,
        )
        combined = np.einsum(
            "i,ijk->jk",
            key,
            shear,
        )
        corr.process(
            catalog(sky, combined),
            num_threads=1,
            algo="triangle",
        )
        cache[key] = corr.calculateMap3(R=RADII)[0]
    predictions = []
    references = []
    for triple in TRIPLES:
        predictions.append(measure(
            catalogs,
            triple,
            RADII,
            {},
            cache,
        ))
        references.append(direct_map3(catalogs, triple))
    difference = np.linalg.norm(np.array(predictions) - references)
    error = difference / np.linalg.norm(references)
    print(
        "Direct spherical SAS relative difference:",
        error,
        "tolerance:",
        tolerance,
    )
    assert error < tolerance, error


def test_multipole_cubic_reconstruction(
    measure,  # module implementing the map measurement
    sky,  # synthetic sky positions and shear arrays used for the measurement
):
    """The 20 cached auto calls predict a fresh measurement of any sum.

    This also tests the radian coordinates and shear sign used when
    production creates the combined catalogues.
    """
    shear = sky["dyadic"]
    catalogs = []
    for values in shear:
        catalogs.append(catalog(sky, values))
    configuration = multipole_configuration()
    cache = {}
    values = []
    for triple in TRIPLES:
        values.append(measure(
            catalogs,
            triple,
            RADII,
            configuration,
            cache,
        ))
    assert len(cache) == 20, len(cache)
    for cached in cache.values():
        assert cached.shape == (4,), cached.shape
    for coefficients in (np.array([
        1,
        2,
        -1,
        1,
    ]), np.array([
        2,
        -1,
        3,
        -2,
    ])):
        predicted = np.zeros(4)
        for (
            i,
            j,
            k,
        ), value in zip(TRIPLES, values):
            # Number of distinct orderings of the triple (i, j, k).
            if i == k:
                multiplicity = 1
            elif i == j or j == k:
                multiplicity = 3
            else:
                multiplicity = 6
            product = coefficients[i] * coefficients[j] * coefficients[k]
            predicted += multiplicity * product * value
        corr = treecorr.GGGCorrelation(**configuration)
        combined = np.einsum(
            "i,ijk->jk",
            coefficients,
            shear,
        )
        corr.process(catalog(sky, combined), num_threads=1)
        actual = corr.toSAS(**ANGULAR).calculateMap3(R=RADII)[0]
        error = np.linalg.norm(predicted - actual) / np.linalg.norm(actual)
        print("Multipole cubic reconstruction relative difference:", error)
        assert error < 2e-11, error


def uninterrupted(
    measure,  # module implementing the map measurement
    catalogs,  # source-bin shear catalogs used for the aperture measurement
):
    """Measure every triple in order with a fresh cache."""
    configuration = multipole_configuration()
    cache = {}
    full = []
    for triple in TRIPLES:
        full.append(measure(
            catalogs,
            triple,
            RADII,
            configuration,
            cache,
        ))
    assert len(cache) == 20, len(cache)
    return np.array(full)


def test_resumed_requests_reproduce_the_uninterrupted_values(
    measure,  # module implementing the map measurement
    sky,  # synthetic sky positions and shear arrays used for the measurement
):
    """Shuffled or partial requests through the cache match bit for bit.

    A resumed map can request only a subset of triples and can reach cached
    sums in a different order. Ordinary random shears are used here.
    """
    catalogs = []
    for values in sky["random"]:
        catalogs.append(catalog(sky, values))
    configuration = multipole_configuration()
    full = uninterrupted(measure, catalogs)
    cache = {}
    shuffled = np.empty_like(full)
    for index in np.random.default_rng(923).permutation(len(TRIPLES)):
        shuffled[index] = measure(
            catalogs,
            TRIPLES[index],
            RADII,
            configuration,
            cache,
        )
    np.testing.assert_array_equal(shuffled, full)
    assert len(cache) == 20, len(cache)
    for unfinished in (
        [1],
        [5, 19],
        [
            19,
            18,
            4,
            11,
        ],
    ):
        cache = {}
        partial = []
        for index in unfinished:
            partial.append(
                measure(
                    catalogs,
                    TRIPLES[index],
                    RADII,
                    configuration,
                    cache,
                )
            )
        np.testing.assert_array_equal(np.array(partial), full[unfinished])


def test_new_map_does_not_reuse_cached_values(
    measure,  # module implementing the map measurement
    sky,  # synthetic sky positions and shear arrays used for the measurement
):
    """Doubling every shear multiplies every cubic moment by exactly eight.

    A worker clears its dictionary when it loads the next map; no value of
    the previous map may survive in the cleared cache.
    """
    catalogs = []
    for values in sky["random"]:
        catalogs.append(catalog(sky, values))
    full = uninterrupted(measure, catalogs)
    doubled_catalogs = []
    for values in sky["random"]:
        doubled_catalogs.append(catalog(sky, 2 * values))
    doubled = uninterrupted(measure, doubled_catalogs)
    np.testing.assert_array_equal(doubled, 8 * full)
