"""Test the source-processing cells students run in EXAMPLE_EVALUATE3.

The source preprocessing is taught in the notebook itself: negative n(z)
samples are clipped to zero, and each curve is divided by its remaining
(positive) trapezoidal area. These checks execute its actual cells, which
the notebook marks with persistent cell IDs, compare hand-integrated areas
and reproduce the bundled source samples. They do not run its Cobaya
model, Fisher derivatives or any maps.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_prepare_demo_sources.py
"""

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest
from astropy.io import fits

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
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


PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT / "EXAMPLE_EVALUATE3.ipynb"


def run_cell(
    identity,  # persistent cell ID in the notebook
    namespace,  # test inputs and prior cell results
):
    """Execute one identified teaching cell with explicitly supplied arrays.

    Arguments:
      identity  = persistent cell ID in the notebook.
      namespace = test inputs and prior cell results.
    Returns:
      nothing; results remain in namespace as in a notebook kernel.
    """
    source = u.notebook_cell(filename=NOTEBOOK.name, identifier=identity)
    exec(compile(
        source,
        str(NOTEBOOK) + ":" + identity,
        "exec",
    ), namespace)


def toy_inputs():
    """Return an irregular midpoint grid whose first bin has area 1.325.

    Its positive trapezoidal area is 1.375 and its negative magnitude is
    0.05. The sample at z=0 is negative, making clipping observable.
    """
    return {
        "np": np,
        "redshift": np.array([
            0.0,
            0.5,
            1.5,
            3.0,
        ]),
        "densities": np.array([[
            -0.2,
            1.0,
            0.5,
            0.0,
        ]]),
    }


def test_notebook_clipping_accounting_and_input_preservation():
    """Check all three areas independently and retain the original arrays."""
    state = toy_inputs()
    original = state["densities"].copy()
    run_cell(identity="source-normalize", namespace=state)
    np.testing.assert_allclose(state["signed_area"], [1.325])
    np.testing.assert_allclose(state["positive_area"], [1.375])
    np.testing.assert_allclose(state["negative_area"], [0.05])
    np.testing.assert_allclose(state["normalized"], [[
        0.0,
        1.0/1.375,
        0.5/1.375,
        0.0,
    ]])
    np.testing.assert_array_equal(state["densities"], original)


@pytest.mark.parametrize(
    "problem",
    [
        "nonfinite_z",
        "negative_z",
        "repeated_z",
        "reversed_z",
        "nonfinite_density",
        "zero_area",
        "negative_area",
        "wrong_shape",
    ],
)
def test_notebook_refuses_invalid_source_inputs(problem):
    """Clipping must not conceal invalid coordinates or unusable curves."""
    state = toy_inputs()
    if "nonfinite_z" == problem:
        state["redshift"][1] = np.inf
    elif "negative_z" == problem:
        state["redshift"][0] = -0.1
    elif "repeated_z" == problem:
        state["redshift"][1] = 0.0
    elif "reversed_z" == problem:
        state["redshift"] = state["redshift"][::-1]
    elif "nonfinite_density" == problem:
        state["densities"][0, 1] = np.nan
    elif "zero_area" == problem:
        state["densities"][:] = 0.0
    elif "negative_area" == problem:
        state["densities"][:] = -1.0
    else:
        state["densities"] = np.zeros(shape=(1, 3))
    with pytest.raises(ValueError):
        run_cell(identity="source-normalize", namespace=state)


def test_notebook_reproduces_bundled_source_samples():
    """Run the read, calculation and comparison cells on the included FITS."""
    state = {
        "np": np,
        "fits": fits,
        "project": PROJECT,
    }
    run_cell(identity="source-read", namespace=state)
    original = state["source_path"].read_bytes()
    run_cell(identity="source-normalize", namespace=state)
    run_cell(identity="source-verify", namespace=state)
    assert 12 == np.count_nonzero(0.0 > state["densities"][0])
    assert state["source_path"].read_bytes() == original
