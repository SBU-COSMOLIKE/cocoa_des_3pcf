"""Run one deliberately invalid call in a separate Python process.

The C++ adapters follow the core's stop-on-invalid-input convention. A
separate process allows a test to inspect that diagnostic without ending
the other checks. No method is replaced and no production state is shared
between the child process and its caller.

Usage:
  python refusal_worker.py <case> <production|notebook>
  python refusal_worker.py supplied <case>

The first form runs one invalid adapter call (run_case); the second runs
one supplied-bispectrum refusal (run_supplied_case). The environment
variable THREEPCF_TEST_INTERFACE, when set by the parent test, names the
folder of the compiled extension under test; without it the worker uses
the project's own interface/ folder.
"""

import importlib.util
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))
import shared_test_units.worker_process  # noqa: E402

import numpy as np


sys.path.insert(0, str(PROJECT / "interface"))

from theory.bihalofit.variance import reference_physics_model  # noqa: E402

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


def run_case(
    case,  # named malformed geometry or covariance input
    adapter_name,  # production or notebook adapter
):
    """Make one invalid call, which must terminate before returning data.

    Arguments:
        case         = named malformed geometry or covariance input.
        adapter_name = production or notebook adapter.

    Returns:
        Nothing on the expected failure path. Returning indicates a defect.
    """
    import cosmolike_des_3pcf_interface as compiled

    compiled.set_omp_threads(nthreads=1)
    if "production" == adapter_name:
        adapter = compiled.production
    else:
        adapter = compiled.notebook

    if case in (
        "collinear",
        "underflow",
        "radius_overflow",
        "negative_width",
    ):
        phi = np.array([0.8])
        filters = np.array([[
            1.0,
            1.0,
            1.0,
        ]])
        width = 0.1
        if "collinear" == case:
            phi[0] = 0.0
        elif "underflow" == case:
            phi[0] = 1.0e-180
        elif "radius_overflow" == case:
            filters[0, 1] = 1.0e200
        else:
            width = -0.1
        adapter.aperture_weights(
            d2=np.array([2.0]),
            d3=np.array([1.0]),
            phi=phi,
            dlnd=width,
            dphi=0.1,
            filters=filters,
        )
    elif "negative_gram_weight" == case:
        adapter.connected_gram(
            responses=np.ones((2, 3)),
            weights=np.array([
                1.0,
                -0.1,
                1.0,
            ]),
        )
    elif "nonfinite" == case:
        adapter.connected_gram(
            responses=np.array([[1.0, np.nan]]), weights=np.ones(2)
        )
    elif "result_overflow" == case:
        adapter.connected_gram(responses=np.full((2, 3), 1.0e200), weights=np.ones(3))
    elif "field_index" == case:
        adapter.gaussian_aperture_covariance(
            triplets=np.array([[
                0,
                0,
                1,
            ]], dtype=np.int32),
            pair=np.ones((
                1,
                1,
                2,
            )),
            pair_zero=np.ones((1, 1)),
            radial_weights=np.ones(2),
        )
    elif "triangle_shape" == case:
        adapter.aperture_apply(
            wr=np.ones((
                1,
                4,
                3,
            )),
            wi=np.zeros((
                1,
                4,
                3,
            )),
            gr=np.ones((
                1,
                4,
                2,
            )),
            gi=np.zeros((
                1,
                4,
                2,
            )),
        )
    elif "asymmetric_pair" == case:
        pair = np.ones((
            2,
            2,
            3,
        ))
        pair[0, 1] = 0.7
        adapter.gaussian_aperture_covariance(
            triplets=np.array([[
                0,
                1,
                0,
            ]], dtype=np.int32),
            pair=pair,
            pair_zero=np.ones((2, 2)),
            radial_weights=np.ones(3),
        )
    elif "unaligned" == case:
        storage = bytearray(25)
        weights = np.ndarray(
            shape=(3,),
            dtype=np.float64,
            buffer=storage,
            offset=1,
        )
        weights[:] = 1.0
        adapter.connected_gram(responses=np.ones((2, 3)), weights=weights)
    elif "pixel_covariance" == case:
        model = reference_physics_model(
            factory=adapter.PhysicsModel,
            **u.physical_inputs(),
            pixel_window=np.ones(10),
        )
        adapter.physical_covariance(model=model, inputs=u.covariance_arguments())
    else:
        raise ValueError(f"Unknown refusal case: {case}")
    raise RuntimeError("Invalid input returned a numerical result.")


def run_supplied_case(case):
    """Run one deliberate fatal supplied-bispectrum query.

    Arguments:
        case = refusal scenario named by
            test_supplied_baseline.test_supplied_refusals_in_fresh_process.

    Returns:
        Nothing; C is expected to terminate the child with exit code one.
    """
    interface = os.environ.get("THREEPCF_TEST_INTERFACE", str(PROJECT / "interface"))
    sys.path.insert(0, interface)
    import cosmolike_des_3pcf_interface as compiled

    compiled.set_omp_threads(nthreads=1)
    if case in (
        "missing_baseline",
        "cleared_baseline",
        "out_of_date_baseline",
    ) or case.startswith("variance_sampling_"):
        inputs = u.physical_inputs()
        u.install_bridge(
            compiled=compiled,
            inputs=inputs,
            install_scalars=False,
        )
        if "missing_baseline" != case:
            compiled.core.set_baseline_bispectrum(
                baseline=u.baseline_input(),
                omega_m_z=np.full(inputs["z"].shape, 0.3),
                sigma8=0.8,
            )
            compiled.core.model_from_core()
        if "cleared_baseline" == case:
            compiled.core.set_baseline_bispectrum(baseline=None)
        if "out_of_date_baseline" == case:
            compiled.core.set_cosmological_parameters(
                omega_matter=0.31,
                omega_baryon=0.05,
                hubble=70.0,
                omega_nu_h2=0.0,
            )
        if case.startswith("variance_sampling_"):
            sampling = compiled.core.variance_sampling()
            axis = case.removeprefix("variance_sampling_")
            sampling[axis] += 1
            compiled.core.set_variance_sampling(**sampling)
        compiled.core.model_from_core()
        raise AssertionError("A missing or out-of-date B was accepted.")
    baseline = u.baseline_input()
    if "nonfinite" == case:
        baseline["log_bispectrum"][0] = np.nan
    inputs = u.supplied_inputs()
    if "background_size" == case:
        inputs["omega_m_z"] = inputs["omega_m_z"][:-1].copy()
    factory = compiled.production.PhysicsModelWithBispectrum
    model = reference_physics_model(
        factory=factory,
        **inputs,
        baseline=baseline,
    )
    component = 0
    if "one_halo" == case:
        component = 2
    if "three_halo" == case:
        component = 3
    scale = 0.3
    if "domain" == case:
        scale = 1.0e10
    sides = np.array([[
        scale,
        scale,
        scale,
    ]])
    model.matter(
        sides=sides,
        redshifts=np.array([0.4]),
        component=component,
    )
    raise AssertionError("the requested refusal did not stop the native query")


if "__main__" == __name__:
    if "supplied" == sys.argv[1]:
        run_supplied_case(case=sys.argv[2])
    else:
        run_case(case=sys.argv[1], adapter_name=sys.argv[2])
