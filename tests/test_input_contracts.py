"""Check the native input contracts and integer types of the two interface routes.

Each child process imports the built module and performs one small invalid
call. Its failure must come from the component's input contract, rather
than a missing import or a numerical result containing NaN or infinity.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_input_contracts.py
"""

from pathlib import Path
import sys
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import pytest
import numpy as np


WORKER = Path(__file__).with_name("refusal_worker.py")


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize(
    "case",
    [
        "collinear",
        "underflow",
        "radius_overflow",
        "negative_width",
        "negative_gram_weight",
        "nonfinite",
        "result_overflow",
        "field_index",
        "triangle_shape",
        "asymmetric_pair",
    ],
)
def test_invalid_inputs_stop(
    case,  # named input configuration selected for this comparison
    adapter,  # public interface to exercise (production or notebook)
):
    """Inspect the expected process exit without intercepting core behavior."""
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            str(WORKER),
            case,
            adapter,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    message = result.stdout + result.stderr
    expected = {
        "collinear": "phi must lie strictly between zero and pi",
        "underflow": "geometry is not representable",
        "radius_overflow": "geometry is not representable",
        "negative_width": "bin widths must be",
        "negative_gram_weight": "weights violates its lower bound",
        "nonfinite": "must be finite",
        "result_overflow": "Gram result must be finite",
        "field_index": "field index out of range",
        "triangle_shape": "aperture component and triangle axes disagree",
        "asymmetric_pair": "pair must be symmetric",
        "unaligned": "weights has an unaligned buffer",
    }
    if "notebook" == adapter:
        expected["negative_gram_weight"] = "Gram weights must be nonnegative"
        expected["triangle_shape"] = (
            "real/imaginary cube shapes and triangle counts must agree"
        )
        expected["result_overflow"] = "Gram result is not finite"
    assert 1 == result.returncode
    assert expected[case] in message
    assert "Invalid input returned" not in message
    assert "ModuleNotFoundError" not in message
    assert "Traceback" not in message
    assert "runtime error:" not in message  # The explicit guard precedes UBSan.


def test_unaligned_production_buffer_stops():
    """Borrowed double storage must be aligned before C can read its values."""
    test_invalid_inputs_stop(case="unaligned", adapter="production")


# Check integer dtypes on the two routes of xi_from_power.
#
# The notebook route copies its inputs, so it accepts integer arrays of any
# width (NumPy's default int64, for example) after a range check and
# converts them to the C int. The production route borrows the buffer
# (reads the caller's memory without a copy), so it requires int32. A dtype
# refusal ends the process, so the refusals
# run in child interpreters and the test reads their diagnostics.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_input_contracts.py

# Small valid inputs: two rows (one xi+, one xi-), three separation nodes
# per row with weights that sum to one, and smooth power spectra.
INPUTS = """
import numpy as np
ell = np.geomspace(2.0, 3000.0, 64)
dell = np.gradient(ell)
theta = np.radians(np.array([[10.0, 12.0, 14.0], [20.0, 24.0, 28.0]]) / 60.0)
weight = np.full((2, 3), 1.0 / 3.0)
spectra_e = np.tile(1.0e-9 / (1.0 + ell / 100.0)**2, (2, 1))
spectra_b = 1.0e-3 * spectra_e
calibration = np.array([0.01, -0.02])
"""


def xi(
    route,  # public interface supplying the xi calculation
    sign,  # +1 for a xi+ row and -1 for a xi- row
    bins,  # the two source bins of each row
):
    """Evaluate xi_from_power on one route with the shared inputs.

    Arguments:
      route = compiled.notebook or compiled.production;
      sign  = +1 for a xi+ row, -1 for a xi- row, one entry per row;
      bins  = the two source bins of each row.
    Returns:
      the xi values of the two rows.
    """
    namespace = {}
    # exec runs the INPUTS source (the same text the child programs run)
    # with namespace as its globals; the arrays it assigns stay there.
    exec(INPUTS, namespace)
    return route.xi_from_power(
        ell=namespace["ell"],
        dell=namespace["dell"],
        theta=namespace["theta"],
        theta_weight=namespace["weight"],
        spectra_e=namespace["spectra_e"],
        spectra_b=namespace["spectra_b"],
        sign=sign,
        bins=bins,
        calibration=namespace["calibration"],
    )


def test_notebook_route_converts_int64(compiled):
    """int64 sign and bins give the int32 result bit for bit."""
    sign = np.array([1, -1])
    bins = np.array([[0, 1], [1, 1]])
    reference = xi(
        compiled.notebook,
        sign.astype(np.int32),
        bins.astype(np.int32),
    )
    converted = xi(
        compiled.notebook,
        sign.astype(np.int64),
        bins.astype(np.int64),
    )
    assert np.array_equal(reference.view(np.uint64), converted.view(np.uint64))
    # The production route gives the same numbers for int32 inputs, to
    # rounding (rtol 1e-14).
    production = xi(
        compiled.production,
        sign.astype(np.int32),
        bins.astype(np.int32),
    )
    assert np.allclose(
        production,
        reference,
        rtol=1.0e-14,
        atol=0.0,
    )


def test_reconstructed_dtype_and_integer_notebook_multipoles(compiled):
    """Serialization changes dtype identity without changing its meaning."""
    import pickle

    inputs = {}
    exec(INPUTS, inputs)
    args = dict(
        dell=inputs["dell"], theta=inputs["theta"], theta_weight=inputs["weight"],
        spectra_e=inputs["spectra_e"], spectra_b=inputs["spectra_b"],
        sign=np.array([1, -1], dtype=np.int32),
    )
    ell = np.arange(2., 66.)
    restored = pickle.loads(pickle.dumps(ell))
    for route in (compiled.production, compiled.notebook):
        expected = route.xi_from_power(ell=ell, **args)
        np.testing.assert_array_equal(route.xi_from_power(ell=restored, **args), expected)
    np.testing.assert_array_equal(
        compiled.notebook.xi_from_power(ell=ell.astype(int), **args), expected,
    )


CHILD = """
import shared_test_units.worker_process
import numpy as np
import cosmolike_des_3pcf_interface as compiled
{inputs}
route = getattr(compiled, {route!r})
sign = np.array({sign!r}, dtype={dtype!r})
route.xi_from_power(ell=ell, dell=dell, theta=theta, theta_weight=weight,
                    spectra_e=spectra_e, spectra_b=spectra_b, sign=sign)
print("evaluated")
"""


@pytest.mark.parametrize(
    "route,sign,dtype,message",
    [
    # Production borrows the buffer: int64 stays refused.
        (
            "production",
            [1, -1],
            "int64",
            "wrong dtype",
        ),
    # Notebook converts only values the C int can hold.
        (
            "notebook",
            [1, 2**40],
            "int64",
            "exceeds the range",
        ),
    ],
)
def test_integer_refusals(
    route,  # public interface supplying the xi calculation
    sign,  # +1 for a xi+ row and -1 for a xi- row
    dtype,  # array element type tested at the integer interface
    message,  # expected diagnostic fragment for the rejected input
):
    """The refusal names the dtype or the range problem."""
    program = CHILD.format(
        inputs=INPUTS,
        route=route,
        sign=sign,
        dtype=dtype,
    )
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            "-c",
            program,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert 0 != result.returncode, output
    assert "evaluated" not in output
    assert message in output, output


def test_shape_noise_keeps_real_list_support_and_rejects_masks(compiled):
    """The notebook accepts real lists and refuses masked source counts."""
    noise = compiled.shape_noise(number_density=[2.0], sigma_component=[0.3])
    assert noise.shape == (1, 1)
    masked = np.ma.array([2.0], mask=[True])
    with pytest.raises(ValueError, match="MaskedArray"):
        compiled.shape_noise(number_density=masked, sigma_component=[0.3])


def test_covariance_inputs_rejects_complex_before_grid_preparation(compiled):
    """A complex angle cannot lose its imaginary part in the typed caster."""
    with pytest.raises(TypeError, match="real numeric"):
        compiled.covariance_inputs(
            kind=["map3"], bins=np.array([[0, 0, 0]], dtype=np.int32),
            angles=np.array([[1.0+5.0j]*3]), noise=np.eye(1),
            grids={}, physical={}, theta_count=64, pair_weight=None,
        )


def test_masked_joint_data_leaves_no_dataset(compiled):
    """A masked data vector clears the previous dataset before refusal."""
    valid = dict(
        data=np.ones(1), covariance=np.eye(1),
        indices=np.array([0], dtype=np.int32),
        compression=np.empty((0, 0)),
    )
    compiled.init_joint_data(**valid)
    masked = dict(valid, data=np.ma.array([1.0], mask=[True]))
    with pytest.raises(ValueError, match="MaskedArray"):
        compiled.init_joint_data(**masked)
    with pytest.raises(ValueError, match="Initialize joint data"):
        compiled.compute_joint_chi2(prediction=np.ones(1))


def test_transform_rejects_mask_and_non_real_notebook_dtype(compiled):
    """Both transform routes inspect the original array dtype and mask."""
    ell, indices = compiled.aligned_fft_grid(
        theta_lower=[0.001, 0.002, 0.004], dlnt=np.log(2.0),
        ell_min=0.1, ell_max=1.e5, minimum_size=32,
    )
    assert ell.size >= 32 and len(indices) == 3
    with pytest.raises(ValueError, match="MaskedArray"):
        compiled.aligned_fft_grid(
            theta_lower=np.ma.array([0.01, 0.02], mask=[False, True]),
            dlnt=np.log(2.0), ell_min=0.1, ell_max=1000.0,
            minimum_size=32,
        )
    with pytest.raises(ValueError, match="real numeric"):
        compiled.notebook.legendre_coupling(
            np.array(["2026-01-01"], dtype="datetime64[D]"), 2, 2, 0,
        )


def test_masked_wide_source_labels_fail_before_integer_narrowing(compiled):
    """A masked int64 value cannot wrap into a valid source-bin label."""
    bins = np.ma.array([[0, 1, 2**40]],
                       mask=[[False, False, True]], dtype=np.int64)
    with pytest.raises(ValueError, match="MaskedArray"):
        compiled.covariance_inputs(
            kind=["map3"], bins=bins,
            angles=np.array([[0.01, 0.02, 0.03]]), noise=np.eye(2),
            grids={}, physical={}, theta_count=64, pair_weight=None,
        )
