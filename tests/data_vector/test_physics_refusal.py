"""Invalid physical-model inputs must stop with the C contract's message.

Two cases ("missing_baseline", "curved") are refused with a catchable
ValueError and therefore run inside this pytest process. The remaining
cases end in the C core's fatal diagnostic and exit(1), which would
terminate pytest itself, so each one runs in a child Python process:
the parent re-runs this very file (python <this file> --case <name>),
and invalid_physics_input below performs exactly one bad construction
per case.

The child cases: "underflow" makes a triangle side ratio too small for
double precision; "fractional" and "fractional_matrix" send source-bin
labels with a non-integer dtype to the notebook adapter; "wide_signed"
and "wide_unsigned" send labels outside the int32 range. The parent
requires the intended diagnostic, exit status 1, and no Python
traceback or sanitizer message, so the stop is the contract check and
not an accident.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_physics_refusal.py
"""

import argparse
import importlib.util
import os
from pathlib import Path
import re
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest

from theory.bihalofit.variance import reference_physics_model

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


def invalid_physics_input(case):
    """Call a fatal boundary in a child process, where exit(1) is isolated."""
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "interface"))
    import cosmolike_des_3pcf_interface as compiled

    compiled.set_omp_threads(nthreads=1)
    inputs = u.physical_inputs()
    if "missing_baseline" == case:
        compiled.PhysicsModel(**inputs)
    if "curved" == case:
        inputs["omega_de"] = 0.65
    model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    sides = np.asarray([[
        10.0,
        15.0,
        20.0,
    ]], dtype=np.float64)
    if "underflow" == case:
        sides[0] = [
            np.nextafter(0.0, 1.0),
            1.0e10,
            1.0e10,
        ]
        model.matter(
            sides=sides,
            redshifts=np.asarray([0.0]),
            component=1,
        )
    elif "fractional" == case:
        model.projected_notebook(
            sides=sides, bins=np.asarray([
                0.9,
                1.1,
                0.2,
            ])
        )
    elif "wide_signed" == case:
        model.projected_notebook(
            sides=sides,
            bins=np.asarray([
                -(2**32),
                1,
                0,
            ], dtype=np.int64),
        )
    elif "wide_unsigned" == case:
        model.projected_notebook(
            sides=sides,
            bins=np.asarray([
                2**32,
                1,
                0,
            ], dtype=np.uint64),
        )
    elif "fractional_matrix" == case:
        model.projection_grids_notebook(
            bins=np.asarray([[
                0.9,
                1.1,
                0.2,
            ]])
        )
    print("Invalid physical input returned")


@pytest.mark.parametrize(
    "case, expected",
    [
        ("missing_baseline", "theory-supplied matter bispectrum is required"),
        (
            "curved",
            "flat geometry requires abs(omega_m + omega_de - 1) <= 1e-8",
        ),
        ("underflow", "triangle side ratio underflows double precision"),
        ("fractional", "notebook source bins must have integer dtype"),
        ("fractional_matrix", "notebook source bins must have integer dtype"),
        ("wide_signed", "notebook source bins exceed int32 range"),
        ("wide_unsigned", "notebook source bins exceed int32 range"),
    ],
)
def test_invalid_physics_is_refused(
    case,  # named input configuration selected for this comparison
    expected,  # error text required for the rejected physical configuration
):
    """Require the intended C diagnostic, not an import or loader failure."""
    if case in ("missing_baseline", "curved"):
        with pytest.raises(ValueError, match=re.escape(expected)):
            invalid_physics_input(case=case)
        return
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            str(Path(__file__)),
            "--case",
            case,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    message = result.stdout + result.stderr
    assert 1 == result.returncode, message
    assert expected in message
    assert "Traceback" not in message
    assert "runtime error:" not in message
    assert "Invalid physical input returned" not in message


def test_notebook_keeps_strided_int64_labels(compiled):
    """Integer dtype conversion preserves labels and negative strides."""
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())
    sides = np.asarray([[
        10.0,
        15.0,
        20.0,
    ]], dtype=np.float64)
    original = np.asarray([
        0,
        1,
        1,
    ], dtype=np.int64)
    bins = original[::-1]
    assert 0 > bins.strides[0]
    expected = model.projected(sides=sides, bins=bins.astype(np.int32))
    actual = model.projected_notebook(sides=sides, bins=bins)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(original, np.asarray([
        0,
        1,
        1,
    ]))


if "__main__" == __name__:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    arguments = parser.parse_args()
    invalid_physics_input(case=arguments.case)
