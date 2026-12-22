"""Check the compiled quadrature rules against independent references.

The compiled interface exposes the Gauss-Legendre rules the projection
integrals use. The references are numpy's own node algorithm, analytic
polynomial moments, a resolved high-frequency cosine integral, and the
two integrals (of x and of 1/x) that distinguish a dx measure from an
accidental dln x measure in the logarithmic rule. A final check feeds
the native xi transform three multipole grids in an A/B/A sequence (the
function docstring defines it) and requires bitwise restoration.

Passing means the rules agree with the references at rounding level
(atol 3e-15 to 2e-11, growing with the node count) and the native
transform never reuses out-of-date quadrature weights. A second check edits the
borrowed xi quadratures in place and compares with a fresh native process.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_quadrature.py
"""

from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest

from shared_test_units.worker_process import run_worker

from cobaya.likelihoods.des_3pcf.survey import survey_rows
from cosmolike_des_3pcf_interface import quadrature


def test_xi_pair_weights_refuse_unaligned_float64(compiled):
    """A C-contiguous float64 view must also align each native double read.

    A worker isolates the native fatal error from pytest. A one-byte offset
    leaves the table C-contiguous while making its double pointer unaligned.
    The worker must exit before it returns a normalized xi weight row.

    Returns:
      nothing; checks the native refusal and its alignment diagnostic.
    """
    # Use the exact binary pytest loaded even for an isolated debug build.
    program = """
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import cosmolike_des_3pcf_interface as compiled
raw = bytearray(1 + 2*8)
weights = np.ndarray((1, 2), dtype=np.float64, buffer=raw, offset=1)
weights[:] = 1.0
assert weights.flags.c_contiguous and not weights.flags.aligned
compiled.xi_bin_weights(
    kind=["xip"], angles=np.array([[0.001, 0.002, 0.0015]]),
    count=2, pair_weight=weights)
print("accepted unaligned weights", flush=True)
"""
    result = run_worker(
        args=[sys.executable, "-B", "-c", program, str(Path(compiled.__file__).parent)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "pair weights has an unaligned buffer" in output, output
    assert "accepted unaligned weights" not in output, output


@pytest.mark.parametrize("count", [
    8,
    64,
    256,
])
def test_rule_agrees_with_independent_companion_matrix(count):
    """Independent node algorithms implement the same integration rule."""
    reference_nodes, reference_weights = leggauss(deg=count)
    nodes, weights = quadrature(
        lower=-1.0,
        upper=1.0,
        count=count,
    )
    np.testing.assert_allclose(
        nodes,
        reference_nodes,
        rtol=0.0,
        atol=3.0e-15,
    )
    np.testing.assert_allclose(
        weights,
        reference_weights,
        rtol=0.0,
        atol=6.0e-14,
    )


@pytest.mark.parametrize("count", [4096, 8192])
def test_fine_rule_resolves_oscillations_and_low_moments(count):
    """A resolved oscillation and polynomial moments have analytic integrals."""
    nodes, weights = quadrature(
        lower=-1.0,
        upper=1.0,
        count=count,
    )
    assert np.all(0.0 < weights)
    assert np.all(0.0 < np.diff(nodes))
    for degree in (
        0,
        2,
        8,
        20,
    ):
        value = weights @ nodes**degree
        np.testing.assert_allclose(
            value,
            2.0 / (degree + 1),
            rtol=0.0,
            atol=2.0e-11,
        )
    frequency = 1000.0
    integral = weights @ np.cos(frequency * nodes)
    exact = 2.0 * np.sin(frequency) / frequency
    np.testing.assert_allclose(
        integral,
        exact,
        rtol=0.0,
        atol=2.0e-11,
    )


def test_logarithmic_rule_includes_one_jacobian():
    """Integrating x and 1/x distinguishes dx from an accidental dlnx measure."""
    nodes, weights = quadrature(
        lower=0.01,
        upper=100.0,
        count=128,
        logarithmic=True,
    )
    np.testing.assert_allclose(
        weights @ nodes,
        (100.0**2 - 0.01**2) / 2,
        rtol=2.0e-13,
    )
    np.testing.assert_allclose(
        weights @ (1.0 / nodes),
        np.log(100.0 / 0.01),
        rtol=2.0e-13,
    )


def test_xi_quadrature_changes_and_restores_without_retained_state(compiled):
    """The native integral consumes each supplied grid, including A/B/A edits.

    A/B/A means: evaluate xi with the multipole grid A, then with a changed
    grid B (every ell doubled), then with A again. B must change the result,
    and the second A must reproduce the first bit for bit, so the native
    transform keeps no state from one call to the next. The constant
    spectra and two source bins are a toy input, not a DES prediction.
    """
    rows = survey_rows(
        nbin=2,
        aperture_radii=[],
        xi_edges=[0.001, 0.002],
    )
    ell = np.array([
        30.0,
        100.0,
        500.0,
    ])
    weights = np.array([
        20.0,
        80.0,
        300.0,
    ])
    theta, theta_weight = compiled.xi_bin_weights(
        kind=rows.kind.tolist(),
        angles=np.ascontiguousarray(rows.angles),
        count=3,
        pair_weight="uniform_area",
    )
    spectra = np.ones((rows.values.size, ell.size)) * 1.0e-8
    arguments = dict(
        ell=ell,
        dell=weights,
        theta=theta,
        theta_weight=theta_weight,
        sign=np.where(
            "xim" == rows.kind,
            -1,
            1,
        ).astype(np.int32),
        spectra_e=spectra,
        spectra_b=np.zeros_like(spectra),
    )
    baseline = compiled.production.xi_from_power(**arguments)
    changed = compiled.production.xi_from_power(**dict(arguments, ell=2.0*ell))
    assert not np.array_equal(changed, baseline)
    np.testing.assert_array_equal(
        compiled.production.xi_from_power(**arguments),
        baseline,
    )


def test_xi_plan_rebuilds_after_in_place_geometry_edits(compiled, tmp_path):
    """Mutating borrowed quadrature arrays must rebuild the cached xi plan.

    Keep each NumPy object and pointer fixed while changing its values.
    A fresh process computes the same native route with no earlier plan.
    Restoring the values must restore the original result bit for bit.
    """
    ell = np.geomspace(20.0, 1800.0, 12)
    dell = np.gradient(ell)
    theta = np.array([
        [0.003, 0.005, 0.007],
        [0.009, 0.012, 0.015],
    ])
    theta_weight = np.array([
        [0.25, 0.5, 0.25],
        [0.25, 0.5, 0.25],
    ])
    spectrum = 1.0e-8/(1.0 + (ell/200.0)**2)
    spectra_e = np.vstack((spectrum, 0.7*spectrum))
    spectra_b = 0.1*spectra_e
    arguments = {
        "ell": ell,
        "dell": dell,
        "theta": theta,
        "theta_weight": theta_weight,
        "spectra_e": spectra_e,
        "spectra_b": spectra_b,
        "sign": np.array([1, -1], dtype=np.int32),
    }
    baseline = compiled.production.xi_from_power(**arguments)
    factors = {"ell": 1.1, "dell": 1.25, "theta": 1.2}
    program = """
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import cosmolike_des_3pcf_interface as native
with np.load(sys.argv[2]) as data:
    result = native.production.xi_from_power(**dict(data.items()))
np.save(sys.argv[3], result)
"""
    for name in (*factors, "theta_weight", "sign"):
        target = arguments[name]
        original = target.copy()
        address = target.__array_interface__["data"][0]
        if "theta_weight" == name:
            target[0] = [0.5, 0.25, 0.25]
        elif "sign" == name:
            target[0] *= -1
        else:
            target *= factors[name]
        assert target.__array_interface__["data"][0] == address
        changed = compiled.production.xi_from_power(**arguments)
        assert not np.array_equal(changed, baseline), name

        inputs = tmp_path/f"{name}.npz"
        expected_path = tmp_path/f"{name}.npy"
        np.savez(inputs, **arguments)
        result = run_worker(
            args=[sys.executable, "-B", "-c", program,
                  str(Path(compiled.__file__).parent),
                  str(inputs), str(expected_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert changed.tobytes() == np.load(expected_path).tobytes(), name

        np.copyto(target, original)
        restored = compiled.production.xi_from_power(**arguments)
        assert restored.tobytes() == baseline.tobytes(), name
