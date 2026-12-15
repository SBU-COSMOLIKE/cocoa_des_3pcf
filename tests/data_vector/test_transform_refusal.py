"""Invalid transform inputs must stop with the C contract's own message.

The compiled TransformPlan validates its inputs in C and, on a violation,
prints one diagnostic and calls exit(1). exit(1) would terminate pytest
itself, so every invalid call runs in a child Python process: the parent
re-runs this very file (python <this file> <case>), and invalid_call below
performs exactly one bad construction per case. The parent then requires
the intended diagnostic, exit status 1, and no Python traceback or
sanitizer message, so the stop is the contract check and not an accident.

The cases: "unaligned" builds a float64 array one byte off its natural
alignment (a bytearray one byte longer than needed, read from offset 1);
"nonuniform" bends one node of the logarithmic ell grid; "negative_phi"
moves an opening angle outside (0, pi); "bad_index" requests a radial
index outside the Fourier grid; "nonfinite" plants a NaN (not-a-number)
in ell; "wrong_multipoles" sends a b_L array whose shape does not match
the plan.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_transform_refusal.py
"""

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest


def invalid_call(case):
    """Perform one invalid call in this file's isolated child process."""
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "interface"))
    import cosmolike_des_3pcf_interface as compiled

    compiled.set_omp_threads(nthreads=1)
    ell = np.geomspace(
        start=0.1,
        stop=10.0,
        num=12,
    )
    phi = np.array([0.4, 1.2])
    indices = np.array([3, 5], dtype=np.int32)
    if "unaligned" == case:
        storage = bytearray(ell.nbytes + 1)
        shifted = np.ndarray(
            shape=ell.shape,
            dtype=np.float64,
            buffer=storage,
            offset=1,
        )
        shifted[:] = ell
        ell = shifted
    elif "nonuniform" == case:
        ell[4] *= 1.02
    elif "negative_phi" == case:
        phi[0] = -0.1
    elif "bad_index" == case:
        indices[1] = 12
    elif "nonfinite" == case:
        ell[4] = np.nan
    plan = compiled.production.TransformPlan(
        ell=ell,
        phi=phi,
        indices=indices,
        lmax=2,
        mmax=3,
    )
    if "wrong_multipoles" == case:
        plan.natural_components(b_l=np.zeros((
            2,
            12,
            12,
        )))
    print("Invalid transform returned")


@pytest.mark.parametrize(
    "case,diagnostic",
    [
        ("unaligned", "unaligned array"),
        ("nonuniform", "uniformly spaced in logarithm"),
        ("negative_phi", "phi must lie in (0,pi)"),
        ("bad_index", "radial index outside Fourier grid"),
        ("nonfinite", "finite values"),
        ("wrong_multipoles", "multipoles mismatch plan shape"),
    ],
)
def test_invalid_transform_stops(
    case,  # named input configuration selected for this comparison
    diagnostic,  # expected diagnostic fragment for the rejected input
):
    """The contract check, rather than a sanitizer, names the failure."""
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            str(Path(__file__)),
            case,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    message = result.stdout + result.stderr
    assert 1 == result.returncode, message
    assert diagnostic in message
    assert "runtime error:" not in message
    assert "Traceback" not in message
    assert "Invalid transform returned" not in message


if "__main__" == __name__:
    invalid_call(case=sys.argv[1])
