"""Covariance setting changes in one Python process, checked bit for bit.

Each reference state is evaluated in a separate interpreter before it is
compared with an evolving notebook-style session. The small fixed rules
test state ownership and rebuilding, not integration accuracy or speed.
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


AXES = (
    "ell",
    "window_ell",
    "radius",
    "profile_radius",
    "k",
    "mass",
    "phi",
    "theta",
)
WEIGHTS = (
    "dell",
    "window_dell",
    "dr",
    "dk",
    "dmass",
    "dphi",
    "theta_weight",
)
SCALARS = {
    "area": 1.4e-5,
    "center_window": 2,
    "profile_upsample": 5,
    "st_a": 0.76,
    "st_p": 0.34,
    "st_norm": 0.35,
    "delta_c": 1.72,
    "collapse_model": 1,
    "concentration_a": 11.0,
    "concentration_b": -0.09,
    "concentration_c": -1.12,
    "concentration_pivot": 2.4e12,
    "baryon_strength": 0.7,
}
LABEL_STATES = (
    "noise",
    "source_labels",
    "aperture_radius",
    "row_fields",
    "row_kind",
)
SAME_SIZE = (
    tuple("axis_" + key for key in AXES)
    + tuple("weight_" + key for key in WEIGHTS)
    + tuple("scalar_" + key for key in SCALARS)
    + LABEL_STATES
    + (
        "finite",
        "analytic",
        "analytic_edges",
    )
)
STATE_NAMES = (
    "base",
    "grow",
    "shrink",
    "pure_xi",
    "model_b",
) + SAME_SIZE


def state_inputs(name):
    """Apply one named change, leaving unrelated same-sized arrays intact."""
    values = u.base_inputs(size=name if name in ("grow", "shrink") else "base")
    if name.startswith("axis_"):
        key = name.removeprefix("axis_")
        if "phi" == key:
            values[key] += 0.07 * (2.0 * np.pi / values[key].size)
        else:
            values[key] *= 1.035
    elif name.startswith("weight_"):
        key = name.removeprefix("weight_")
        if "theta_weight" == key:
            values[key][1:3] = [0.6, 0.4]
        elif "dphi" == key:
            values[key] *= np.linspace(
                0.9,
                1.1,
                values[key].size,
            )
            values[key] *= 2.0 * np.pi / np.sum(values[key])
        else:
            values[key] *= np.linspace(
                0.93,
                1.09,
                values[key].size,
            )
    elif name.startswith("scalar_"):
        key = name.removeprefix("scalar_")
        values[key] = SCALARS[key]
    elif "noise" == name:
        values["noise"] *= 1.4
        values["noise"][0, 1] = values["noise"][1, 0] = 0.4e-9
    elif "source_labels" == name:
        values["field_source"][0] = 1
    elif "aperture_radius" == name:
        values["field_radius"][0] *= 1.12
    elif "row_fields" == name:
        values["row_fields"][0] = [
            0,
            1,
            1,
        ]
    elif "row_kind" == name:
        values["row_kind"][1] = 3
    elif "finite" == name:
        values["large_area"] = 0
    elif name in ("analytic", "analytic_edges"):
        values["noise_mode"] = 1
        if "analytic_edges" == name:
            # Hold the finite signal quadrature fixed to isolate the exact
            # NN edge dependence. Every node remains inside the annulus.
            values["theta_edges"][1:3] = [0.0014, 0.0036]
    elif "pure_xi" == name:
        values["field_source"] = np.asarray([0, 1], dtype=np.int32)
        values["field_radius"] = np.zeros(shape=2)
        values["row_kind"] = np.asarray([2, 3], dtype=np.int32)
        values["row_fields"] = np.asarray([[
            0,
            1,
            0,
        ], [
            0,
            1,
            0,
        ]], dtype=np.int32)
        for key in (
            "theta",
            "theta_weight",
            "theta_edges",
        ):
            values[key] = values[key][1:3].copy()
    elif "model_b" == name:
        values["noise"] = np.diag([
            2.0e-9,
            3.0e-9,
            4.0e-9,
        ])
        values["field_source"][[1, 3]] = 2
    if name in ("axis_profile_radius", "scalar_profile_upsample"):
        # The large-area xi response has a direct Fourier zero mode; it
        # does not read interpolated endpoints. Exercise these controls in
        # the finite-window calculation where they change an actual result.
        values["large_area"] = 0
    return values


def evaluate(
    adapter,  # public interface to exercise (production or notebook)
    model,  # initialized Cobaya model
    inputs,  # covariance calculation arguments for the selected survey geometry
):
    """Return named owned outputs and require finite scientific results."""
    mean, terms = adapter.physical_covariance(model=model, inputs=inputs)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(terms))
    return {"mean": mean, "terms": terms}


def assert_bits(
    actual,  # result produced by the route under test
    expected,  # reference result to compare with the calculated values
    context,  # calculation or comparison named in a failure message
):
    """Compare all floating-point bits, including the sign bit of zero."""
    for key in expected:
        assert actual[key].shape == expected[key].shape, (context, key)
        assert actual[key].dtype == expected[key].dtype, (context, key)
        assert actual[key].tobytes() == expected[key].tobytes(), (context, key)


def origin_state(name):
    """Return a reference differing by exactly the setting under test."""
    if "analytic_edges" == name:
        return "analytic"
    if name in ("axis_profile_radius", "scalar_profile_upsample"):
        return "finite"
    return "base"


def assert_reached(
    name,  # input-state change whose numerical effect is being checked
    outputs,  # results after this state change
    references,  # independently calculated results for the comparison states
):
    """A state that changes no output cannot demonstrate invalidation."""
    baseline = references[origin_state(name)]
    if "base" != name:
        assert any(
            outputs[key].tobytes() != baseline[key].tobytes()
            for key in outputs
        ), name
    # These routes have a specific output family, independent of other
    # changed labels. Reaching it rules out a silent ignored option.
    selected = {
        "axis_profile_radius": 4,
        "scalar_profile_upsample": 4,
        "scalar_center_window": 5,
        "analytic": 0,
        "analytic_edges": 0,
    }
    if name in selected:
        term = selected[name]
        assert not np.array_equal(outputs["terms"][term], baseline["terms"][term]), name


@pytest.fixture(scope="module")
def fresh_references(tmp_path_factory):
    """Each adapter/state gets a new process with exactly one covariance call."""
    directory = tmp_path_factory.mktemp("covariance_fresh_states")
    references = {}
    for adapter_name in ("production", "notebook"):
        references[adapter_name] = {}
        for state in STATE_NAMES:
            destination = directory / f"{adapter_name}_{state}.npz"
            result = run_worker(
                args=[
                    sys.executable,
                    "-B",
                    str(Path(__file__)),
                    adapter_name,
                    state,
                    str(destination),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            assert 0 == result.returncode, result.stdout + result.stderr
            with np.load(destination, allow_pickle=False) as archive:
                references[adapter_name][state] = {
                    key: archive[key].copy()
                    for key in ("mean", "terms")
                }
        for state, outputs in references[adapter_name].items():
            assert_reached(
                state,
                outputs,
                references[adapter_name],
            )
    return references


def dimension_signature(inputs):
    """Include every count that controls covariance workspace allocation."""
    keys = (
        "field_source",
        "row_kind",
        "ell",
        "radius",
        "window_ell",
        "profile_radius",
        "mass",
        "phi",
        "k",
    )
    return tuple(inputs[key].size for key in keys) + (inputs["theta"].shape[1],)


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
def test_dimension_and_mode_round_trips(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    fresh_references,  # results of a fresh calculation at the same settings
    adapter_name,  # name of the production or notebook interface to exercise
):
    """Grow, shrink, remove cubic rows, and restore the original live model."""
    base = dimension_signature(state_inputs("base"))
    grown = dimension_signature(state_inputs("grow"))
    small = dimension_signature(state_inputs("shrink"))
    assert all(a < b for a, b in zip(base, grown))
    assert all(a > b for a, b in zip(base, small))
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.model_inputs("a"))
    adapter = getattr(compiled, adapter_name)
    sequence = (
        "base",
        "grow",
        "shrink",
        "grow",
        "pure_xi",
        "finite",
        "analytic",
        "base",
        "pure_xi",
        "base",
    )
    for name in sequence:
        result = evaluate(
            adapter,
            model,
            state_inputs(name),
        )
        assert_bits(
            result,
            fresh_references[adapter_name][name],
            name,
        )


def overwrite_same_shape(
    target,  # existing array to overwrite without changing its shape
    source,  # replacement array values in the same layout
):
    """Edit caller buffers in place, preserving every NumPy array identity."""
    for key, value in source.items():
        if isinstance(value, np.ndarray):
            assert target[key].shape == value.shape, key
            identity = id(target[key])
            np.copyto(target[key], value)
            assert id(target[key]) == identity
        else:
            target[key] = value


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
def test_individual_in_place_setting_changes(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    fresh_references,  # results of a fresh calculation at the same settings
    adapter_name,  # name of the production or notebook interface to exercise
):
    """Same-size edits must invalidate by value, not by pointer or dimensions."""
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.model_inputs("a"))
    adapter = getattr(compiled, adapter_name)
    inputs = state_inputs("base")
    for name in SAME_SIZE + tuple(reversed(SAME_SIZE)) + ("base",):
        origin = origin_state(name)
        baseline = state_inputs(origin)
        requested = state_inputs(name)
        if "base" != name:
            changed = [
                key
                for key in requested
                if not np.array_equal(requested[key], baseline[key])
            ]
            assert 1 == len(changed), (name, changed)
        overwrite_same_shape(inputs, baseline)
        prior = evaluate(
            adapter,
            model,
            inputs,
        )
        assert_bits(
            prior,
            fresh_references[adapter_name][origin],
            origin,
        )
        overwrite_same_shape(inputs, requested)
        result = evaluate(
            adapter,
            model,
            inputs,
        )
        assert_bits(
            result,
            fresh_references[adapter_name][name],
            name,
        )


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
def test_old_models_and_owned_arrays(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    fresh_references,  # results of a fresh calculation at the same settings
    adapter_name,  # name of the production or notebook interface to exercise
):
    """Old model objects, input buffers and returned arrays have separate lives."""
    constructor_a = u.model_inputs("a")
    constructor_b = u.model_inputs("b")
    first = reference_physics_model(factory=compiled.PhysicsModel, **constructor_a)
    second = reference_physics_model(factory=compiled.PhysicsModel, **constructor_b)
    # These remain valid arrays but no longer describe either owned model.
    for supplied in (constructor_a, constructor_b):
        supplied["p_linear0"] *= 1.07
        supplied["p_nonlinear"] *= 1.13
        supplied["sources"][0] = supplied["sources"][-1]
    adapter = getattr(compiled, adapter_name)
    originals = None
    for name, model in (
        ("base", first),
        ("model_b", second),
        ("grow", first),
        ("model_b", second),
        ("base", first),
    ):
        output = evaluate(
            adapter,
            model,
            state_inputs(name),
        )
        assert_bits(
            output,
            fresh_references[adapter_name][name],
            name,
        )
        if originals is None:
            originals = output
        else:
            assert_bits(
                originals,
                fresh_references[adapter_name]["base"],
                "old output",
            )
    inputs = state_inputs("base")
    if "notebook" == adapter_name:
        # Two-dimensional arrays now have column-major storage. One-
        # dimensional arrays are strided views into independently owned pads.
        for key, value in list(inputs.items()):
            if isinstance(value, np.ndarray):
                if 2 == value.ndim:
                    inputs[key] = np.asfortranarray(value)
                else:
                    backing = np.zeros(shape=2 * value.size, dtype=value.dtype)
                    backing[::2] = value
                    inputs[key] = backing[::2]
    owned = evaluate(
        adapter,
        first,
        inputs,
    )
    overwrite_same_shape(inputs, state_inputs("noise"))
    assert_bits(
        owned,
        fresh_references[adapter_name]["base"],
        "input edit",
    )
    changed = evaluate(
        adapter,
        first,
        inputs,
    )
    assert_bits(
        changed,
        fresh_references[adapter_name]["noise"],
        "edited view",
    )
    owned["mean"].fill(123.0)
    owned["terms"].fill(-456.0)
    restored = evaluate(
        adapter,
        first,
        state_inputs("base"),
    )
    assert_bits(
        restored,
        fresh_references[adapter_name]["base"],
        "output edit",
    )
    assert_bits(
        changed,
        fresh_references[adapter_name]["noise"],
        "other output",
    )


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
def test_worker_count_changes(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    fresh_references,  # results of a fresh calculation at the same settings
    adapter_name,  # name of the production or notebook interface to exercise
):
    """Changing worker count preserves the prescribed integration order."""
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.model_inputs("a"))
    adapter = getattr(compiled, adapter_name)
    try:
        for threads in (
            1,
            2,
            1,
            2,
        ):
            compiled.set_omp_threads(nthreads=threads)
            for name in (
                "grow",
                "finite",
                "analytic",
                "shrink",
                "base",
            ):
                actual = evaluate(
                    adapter,
                    model,
                    state_inputs(name),
                )
                assert_bits(
                    actual,
                    fresh_references[adapter_name][name],
                    (threads, name),
                )
    finally:
        compiled.set_omp_threads(nthreads=1)


def reference_worker(
    adapter_name,  # name of the production or notebook interface to exercise
    state,  # model configuration used for this evaluation
    destination,  # file receiving the independent covariance reference
):
    """Load only the requested model and perform one isolated native call."""
    project = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(project / "interface"))
    import cosmolike_des_3pcf_interface as compiled

    compiled.set_omp_threads(nthreads=1)
    version = "b" if "model_b" == state else "a"
    model = reference_physics_model(
        factory=compiled.PhysicsModel,
        **u.model_inputs(version),
    )
    output = evaluate(
        getattr(compiled, adapter_name),
        model,
        state_inputs(state),
    )
    np.savez(destination, **output)


if "__main__" == __name__:
    reference_worker(
        adapter_name=sys.argv[1],
        state=sys.argv[2],
        destination=sys.argv[3],
    )
