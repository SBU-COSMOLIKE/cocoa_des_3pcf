"""Check which halo coordinates belong to a large-area covariance.

The large-area quadratic halo response is a Fourier integral at zero
center momentum. Displaced shear interpolation and halo-center offsets
therefore cannot alter it. Cubic responses still need radial profiles.
These tests use small controlled arrays, not survey-accuracy settings.
"""

import importlib.util
import os
import sys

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
def model(compiled):
    """Share the same immutable physical model across the array comparisons."""
    return u.make_covariance_model(compiled=compiled)


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
@pytest.mark.parametrize("selection", ["joint", "quadratic"])
def test_large_area_profile_lookup_settings_are_irrelevant(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    model,  # prepared physical model supplying the requested predictions
    adapter_name,  # name of the production or notebook interface to exercise
    selection,  # subset of survey observables to retain in the calculation
):
    """Changing an unused profile reader leaves every covariance term exact."""
    adapter = getattr(compiled, adapter_name)
    inputs = u.covariance_arguments()
    if "quadratic" == selection:
        for name in (
            "row_kind",
            "row_fields",
            "theta",
            "theta_weight",
        ):
            inputs[name] = np.ascontiguousarray(inputs[name][1:])
    expected = adapter.physical_covariance(model=model, inputs=inputs)
    changed = dict(inputs)
    changed["profile_radius"] = np.asarray([
        0.0,
        1.e-6,
        0.01,
        0.08,
    ])
    changed["profile_upsample"] = 3
    actual = adapter.physical_covariance(model=model, inputs=changed)
    # view(np.uint64) reinterprets the eight bytes of each float64 as an
    # unsigned integer, so this equality is bit for bit: it distinguishes
    # -0.0 from 0.0, which the float comparison == treats as equal.
    for value, reference in zip(actual, expected):
        np.testing.assert_array_equal(value.view(np.uint64), reference.view(np.uint64))


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
def test_large_area_quadratic_offsets_are_irrelevant(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    model,  # prepared physical model supplying the requested predictions
    adapter_name,  # name of the production or notebook interface to exercise
):
    """Quadratic-only rows need no finite halo-offset Hankel quadrature.

    The independent long-mode window integral remains present and unchanged;
    the modified radius/dr here describe halo-center offsets, not that window.
    The comparison includes xi+, xi- and an unequal-radius Map2 row.
    """
    adapter = getattr(compiled, adapter_name)
    inputs = u.covariance_arguments()
    for name in (
        "row_kind",
        "row_fields",
        "theta",
        "theta_weight",
    ):
        inputs[name] = np.ascontiguousarray(inputs[name][1:])
    expected = adapter.physical_covariance(model=model, inputs=inputs)
    changed = dict(inputs)
    changed["radius"] = np.asarray([
        1.e-7,
        1.e-4,
        0.02,
    ])
    changed["dr"] = np.asarray([
        1.e-7,
        2.e-4,
        0.01,
    ])
    actual = adapter.physical_covariance(model=model, inputs=changed)
    # Bit-for-bit comparison through the integer view, as in the test above.
    for value, reference in zip(actual, expected):
        np.testing.assert_array_equal(value.view(np.uint64), reference.view(np.uint64))


def test_xi_only_skips_unused_triangle_extent_and_reuses_shapes(
    compiled,  # native covariance calculation with selectable OpenMP threads
    model,  # physical model shared by the compared calculations
):
    """A large-area xi request ignores phi even above the triangle limit.

    Duplicate xi shapes use different source pairs. The small phi rule is
    an independent reference for the large unused rule. Exact output across
    one and four threads also checks that each shared kernel is complete
    before other rows copy it.
    """
    inputs = u.covariance_arguments()
    for name in ("row_kind", "row_fields", "theta", "theta_weight"):
        rows = np.ascontiguousarray(inputs[name][1:3])
        inputs[name] = np.ascontiguousarray(np.concatenate((rows, rows)))
    inputs["row_fields"][2:, :2] = [[2, 2], [3, 3]]
    inputs["ell"], inputs["dell"] = u.logarithmic_rule(
        lower=10.0,
        upper=8000.0,
        count=1536,
    )
    try:
        compiled.set_omp_threads(nthreads=1)
        expected = compiled.production.physical_covariance(model=model, inputs=inputs)
        nphi = 1024
        assert inputs["ell"].size**2 * nphi > np.iinfo(np.int32).max
        inputs["phi"] = (np.arange(nphi) + 0.5) * (2.0 * np.pi / nphi)
        inputs["dphi"] = np.full(shape=nphi, fill_value=2.0 * np.pi / nphi)
        for nthreads in (1, 4):
            compiled.set_omp_threads(nthreads=nthreads)
            actual = compiled.production.physical_covariance(model=model, inputs=inputs)
            for value, reference in zip(actual, expected):
                np.testing.assert_array_equal(
                    value.view(np.uint64), reference.view(np.uint64)
                )
    finally:
        compiled.set_omp_threads(nthreads=1)
