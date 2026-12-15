"""Check which state a retained projected-grid interpolation map may reuse.

The direct grid-to-aperture entry keeps geometric interpolation indices
inside a transform plan. Cosmology, source weights and IA can change while
those indices remain valid, but the sampled physical multipoles must always
be read again. Changed interpolation axes instead require a new map, even
when their sizes and endpoints agree. These two cases need separate tests.

The reference is the existing two-step calculation: grid.multipoles followed
by plan.aperture_from_multipoles. Every state uses a fresh reference plan;
selected states also run that route alone in fresh Python interpreters.
The controlled model and aperture inputs come from tests/cocoa_test_utils.py.
This file adds no physical formula or survey-accuracy claim. Comparisons
include every float64 bit, and ordinary tests request at most four OpenMP
workers with serial BLAS.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_grid_transform_reuse.py
"""

import importlib.util
import os
from pathlib import Path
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


PROJECT = Path(__file__).resolve().parents[2]
STATES = (
    "baseline",
    "ia",
    "nla",
    "bins",
    "sources",
    "cosmology",
    "physical_grid_boost",
    "bounds",
    "grow",
    "shrink",
    "multipole_boost",
    "reference",
    "reference_interior",
)
FRESH_STATES = (
    "baseline",
    "ia",
    "cosmology",
    "reference_interior",
)


def grid_case(state):
    """Specify one controlled state without changing the transform geometry."""
    case = u.base_case()
    case["bins"] = [
        0,
        1,
        0,
    ]
    if "ia" == state:
        case["ia"]["a2"] = 0.9
    elif "nla" == state:
        case["ia"].update(
            a2=0.0,
            bta=0.0,
            ct=0.0,
        )
    elif "bins" == state:
        case["bins"] = [
            1,
            0,
            0,
        ]
    elif state in ("sources", "cosmology"):
        case["physical"]["variant"] = state
    elif "physical_grid_boost" == state:
        case["grid"]["table_boost"] = 3
    elif "bounds" == state:
        case["grid"].update(ell_min=0.5, ell_max=2.0e5)
    elif "grow" == state:
        case["grid"].update(nell=7, npsi=11)
    elif "shrink" == state:
        case["grid"].update(nell=4, npsi=5)
    elif "multipole_boost" == state:
        case["grid"]["multipole_boost"] = 3
    elif "reference" == state:
        case["grid"]["reference_mode"] = 1
    elif "reference_interior" == state:
        # Both reference psi axes contain seven nodes and share endpoints;
        # moving the logarithmic/linear join changes only interior values.
        case["grid"].update(
            reference_mode=1,
            npsi_log=3,
            npsi_linear=4,
        )
    elif "lmax_mismatch" == state:
        case["grid"]["lmax"] = 4
    elif "baseline" != state:
        raise ValueError(f"Unknown grid-transform state: {state}")
    return case


def prepare_grid(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    state,  # model configuration used for this evaluation
):
    """Build an independent physical model and its owned projected table."""
    case = grid_case(state=state)
    inputs = u.specified_physical_inputs(specification=case["physical"])
    model = reference_physics_model(factory=compiled.production.PhysicsModel, **inputs)
    return model.projection_grid(
        bins=np.asarray(case["bins"], dtype=np.int32),
        parameters=case["ia"],
        settings=case["grid"],
    )


@pytest.fixture(scope="module")
def grid_bank(compiled):
    """Retain small independent grids; only the tested plan shares query state."""
    compiled.set_omp_threads(nthreads=1)
    grids = {}
    for state in STATES:
        grids[state] = prepare_grid(compiled=compiled, state=state)
    return grids


@pytest.fixture(scope="module")
def old_outputs(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    grid_bank,  # collection of projection grids with independently varied settings
):
    """Freeze the existing route's answer before retained-plan mutations."""
    outputs = {}
    for state in STATES:
        outputs[state] = u.old_route(compiled=compiled, grid=grid_bank[state]).copy()
    return outputs


def run_child(
    mode,  # calculation mode requested in the isolated process
    name,  # grid state to evaluate in the isolated process
    output=None,  # destination for the calculation results
):
    """Run a reference or deliberate refusal in a separate serial interpreter.

    The child receives its thread limits before importing NumPy or the C
    extension. Output files, when requested, belong to pytest's temporary
    directory. A refusal exits its child process without terminating pytest.
    """
    arguments = [
        sys.executable,
        "-B",
        str(Path(__file__)),
        mode,
        name,
    ]
    if output is not None:
        arguments.append(str(output))
    environment = os.environ.copy()
    for environment_name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        environment[environment_name] = "1"
    environment["OMP_THREAD_LIMIT"] = "4"
    return run_worker(
        args=arguments,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )


@pytest.fixture(scope="module")
def fresh_outputs(tmp_path_factory):
    """Use fresh old-route processes for representative physical and axis keys."""
    directory = tmp_path_factory.mktemp(basename="grid_transform_references")
    outputs = {}
    for state in FRESH_STATES:
        destination = directory / f"{state}.npy"
        result = run_child(
            mode="reference",
            name=state,
            output=destination,
        )
        assert 0 == result.returncode, result.stdout + result.stderr
        outputs[state] = np.load(file=destination, allow_pickle=False)
    return outputs


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("workers", [
    1,
    2,
    4,
])
def test_grid_map_reuses_geometry_and_refills_physics(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    grid_bank,  # collection of projection grids with independently varied settings
    old_outputs,  # results retained from the original grid calculations
    fresh_outputs,  # reference results computed after fresh initialization
    adapter,  # public interface to exercise (production or notebook)
    workers,  # number of workers used by the native calculation
):
    """A/B/A changes agree bitwise with fresh predictions, without restarting.

    The input ell array is overwritten before the first lazy query creation.
    The plan must therefore use its exact owned copy. Every returned aperture
    array is also overwritten; it must not alias future interpolation or FFT
    scratch. Physical and geometric changes are followed by the original
    grid, checking refill and map reconstruction in both directions.
    """
    try:
        (
            plan,
            arguments,
            weights,
        ) = u.plan_and_weights(compiled=compiled, workers=workers)
        arguments["ell"][:] = np.nan
        sequence = []
        for state in STATES:
            sequence.append(state)
            if "baseline" != state:
                sequence.append("baseline")
        # Consecutive irregular grids have identical sizes and endpoints.
        # This transition detects keys that omit their interior coordinates.
        sequence.extend((
            "reference",
            "reference_interior",
            "reference",
            "baseline",
        ))
        for state in sequence:
            actual = u.retained_route(
                compiled=compiled,
                adapter=adapter,
                plan=plan,
                grid=grid_bank[state],
                weights=weights,
            )
            context = f"{adapter}, {workers} workers, grid={state}"
            u.assert_bits(
                actual=actual,
                expected=old_outputs[state],
                context=context,
            )
            if state in fresh_outputs:
                u.assert_bits(
                    actual=actual,
                    expected=fresh_outputs[state],
                    context=context,
                )
            actual[:] = np.nan
        # Retained plans may have greater worker capacity than the current
        # request. The query map has no per-worker storage to reinterpret.
        compiled.set_omp_threads(nthreads=1)
        restored = u.retained_route(
            compiled=compiled,
            adapter=adapter,
            plan=plan,
            grid=grid_bank["baseline"],
            weights=weights,
        )
        u.assert_bits(
            actual=restored,
            expected=old_outputs["baseline"],
            context="Retained worker capacity after global request changes",
        )
    finally:
        compiled.set_omp_threads(nthreads=1)


def test_grid_changes_reach_physical_values_and_exact_axes(
    grid_bank,  # collection of projection grids with independently varied settings
    old_outputs,  # results retained from the original grid calculations
):
    """Check that each named transition reaches the state it is meant to test."""
    baseline = grid_bank["baseline"].axes()
    for state in (
        "ia",
        "nla",
        "bins",
        "sources",
        "cosmology",
        "physical_grid_boost",
    ):
        axes = grid_bank[state].axes()
        for name in ("log_ell", "log_psi"):
            u.assert_bits(
                actual=axes[name],
                expected=baseline[name],
                context=state,
            )
        assert not np.array_equal(
            a1=old_outputs[state].view(dtype=np.uint64),
            a2=old_outputs["baseline"].view(dtype=np.uint64),
        ), f"The {state} change did not reach the aperture prediction."
    for state in (
        "bounds",
        "grow",
        "shrink",
        "multipole_boost",
        "reference",
    ):
        axes = grid_bank[state].axes()
        unchanged = True
        for name in ("log_ell", "log_psi"):
            unchanged = unchanged and np.array_equal(
                a1=axes[name].view(dtype=np.uint64),
                a2=baseline[name].view(dtype=np.uint64),
            )
        assert not unchanged, f"The {state} change did not reach query geometry."
    first = grid_bank["reference"].axes()["log_psi"]
    second = grid_bank["reference_interior"].axes()["log_psi"]
    assert first.shape == second.shape
    u.assert_bits(
        actual=first[[0, -1]],
        expected=second[[0, -1]],
        context="Irregular-axis endpoints must agree for this test",
    )
    assert not np.array_equal(a1=first[1:-1], a2=second[1:-1])


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_grid_lmax_mismatch_stops_before_transform(adapter):
    """A different physical L extent is refused before writing plan scratch."""
    result = run_child(mode="refusal", name=adapter)
    message = result.stdout + result.stderr
    assert 1 == result.returncode, message
    assert "projected-grid multipoles mismatch the transform plan" in message
    assert "runtime error:" not in message
    assert "Traceback" not in message
    assert "Mismatched grid returned" not in message


def child_entry():
    """Select one fresh reference or invalid-input call in this child process."""
    sys.path.insert(0, str(PROJECT / "interface"))
    import cosmolike_des_3pcf_interface as compiled

    compiled.set_omp_threads(nthreads=1)
    mode = sys.argv[1]
    name = sys.argv[2]
    if "reference" == mode:
        grid = prepare_grid(compiled=compiled, state=name)
        result = u.old_route(compiled=compiled, grid=grid)
        np.save(
            file=sys.argv[3],
            arr=result,
            allow_pickle=False,
        )
    elif "refusal" == mode:
        grid = prepare_grid(compiled=compiled, state="lmax_mismatch")
        (
            plan,
            _,
            weights,
        ) = u.plan_and_weights(compiled=compiled, workers=1)
        u.retained_route(
            compiled=compiled,
            adapter=name,
            plan=plan,
            grid=grid,
            weights=weights,
        )
        print("Mismatched grid returned")
    else:
        raise ValueError(f"Unknown child operation: {mode}")


if "__main__" == __name__:
    child_entry()
