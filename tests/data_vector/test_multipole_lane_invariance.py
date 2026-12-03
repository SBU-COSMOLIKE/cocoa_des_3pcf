"""Keep an existing multipole unchanged when only its SIMD lane changes.

A new output query or a higher retained Legendre order does not change
the integrand of any existing coefficient. SIMD (single instruction,
multiple data) lets the compiled loop process several float64 values
per instruction; a count that is not a multiple of that vector width
leaves a scalar tail evaluated one value at a time. The compiler must
use the same rounding for a scalar tail and a vector lane. These checks
isolate that requirement from physical resolution changes: all triangle
nodes, angular weights and interpolation cells remain fixed.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s \
        ./projects/des_3pcf/tests/data_vector/test_multipole_lane_invariance.py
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


def prepared_grid(
    model,  # prepared physical model supplying the requested predictions
    adapter,  # public interface to exercise (production or notebook)
    settings,  # numerical settings used to prepare this calculation
):
    """Prepare the same ordered TATT source triplet through either adapter."""
    arguments = {
        "bins": np.asarray([
            0,
            1,
            0,
        ], dtype=np.int32),
        "parameters": {
            "a1": 0.4,
            "a2": 0.7,
            "bta": 0.3,
        },
        "settings": settings,
    }
    if "notebook" == adapter:
        return model.projection_grid_notebook(**arguments)
    return model.projection_grid(**arguments)


def read_multipoles(
    grid,  # prepared bispectrum projection grid used for interpolation
    adapter,  # public interface to exercise (production or notebook)
    ell,  # angular multipole values used by the calculation
):
    """Read coefficients without changing the retained projection grid."""
    if "notebook" == adapter:
        return grid.multipoles_notebook(ell=ell)
    return grid.multipoles(ell=ell)


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_added_query_keeps_existing_multipoles(
    physical_model,  # owned model supplying power and the projected bispectrum
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """Appending one ell moves the third query from tail to vector lane."""
    settings = u.compact_grid_settings(reference_mode=reference_mode)
    grid = prepared_grid(
        model=physical_model,
        adapter=adapter,
        settings=settings,
    )
    ell = np.asarray([
        130.0,
        280.0,
        610.0,
        970.0,
    ])
    three = read_multipoles(
        grid=grid,
        adapter=adapter,
        ell=ell[:3].copy(),
    )
    four = read_multipoles(
        grid=grid,
        adapter=adapter,
        ell=ell,
    )
    u.assert_bits(
        actual=four[:, :3, :3],
        expected=three,
        context=f"{adapter}: added ell query",
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("reference_mode", [0, 1])
def test_added_order_keeps_existing_multipoles(
    physical_model,  # owned model supplying power and the projected bispectrum
    adapter,  # public interface to exercise (production or notebook)
    reference_mode,  # selector for the reference interpolation used in the comparison
):
    """Preparing L=3 must not change the L=2 angular integral."""
    settings = u.compact_grid_settings(reference_mode=reference_mode)
    settings["lmax"] = 2
    low = prepared_grid(
        model=physical_model,
        adapter=adapter,
        settings=settings,
    )
    settings["lmax"] = 3
    high = prepared_grid(
        model=physical_model,
        adapter=adapter,
        settings=settings,
    )
    # Four requested nodes keep the interpolation reader entirely in SIMD,
    # isolating the scalar tail in the earlier Legendre preparation.
    ell = np.asarray([
        130.0,
        280.0,
        610.0,
        970.0,
    ])
    low_values = read_multipoles(
        grid=low,
        adapter=adapter,
        ell=ell,
    )
    high_values = read_multipoles(
        grid=high,
        adapter=adapter,
        ell=ell,
    )
    u.assert_bits(
        actual=high_values[:3],
        expected=low_values,
        context=f"{adapter}: added Legendre order",
    )
