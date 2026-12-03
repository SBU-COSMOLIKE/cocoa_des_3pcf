"""Check paired matter feedback without assuming a P-to-B scaling relation.

Constant independent responses have exact projected predictions. Multilinear
log responses test the uniform-coordinate reader between input nodes, while
the IA split tests the declared fixed-quadratic-IA approximation. Smooth
test tables are numerical references, not hydro simulations.

The paired feedback model multiplies the matter power by R_P^A and the
matter bispectrum by R_B^A, where A is the sampled feedback_amplitude
and R_P, R_B are the supplied response tables. The toy pair used here
(u.paired_input) has constant responses R_P = 0.8 and R_B = 0.6, so
every scaled prediction has a closed form.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_feedback.py
"""

import importlib.util
import os
import sys

import numpy as np
import pytest

from native_inputs import two_point_spectra
from theory.bacco_bispectrum.response import feedback_power_tables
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

# The two-point TATT comparison runs the compiled des_y3 interface (its
# CFASTPT two-point route); that test is skipped when Python cannot find
# des_y3's compiled interface.
DES_Y3_INTERFACE = u.PROJECT_DIR.parent / "des_y3" / "interface"


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_independent_power_and_bispectrum_scalings(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Pure NLA scales by R_P and R_B independently and restores at A=0."""
    pair = u.paired_input()
    inputs = u.physical_inputs()
    factory = getattr(compiled, adapter).PhysicsModel
    model = reference_physics_model(
        factory=factory,
        **inputs,
        feedback=dict(pair.native),
    )
    reference = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    ell = np.array([
        100.0,
        210.0,
        350.0,
    ])
    bins2 = np.array([0, 1], dtype=np.int32)
    bins3 = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    sides = np.array([[
        100.0,
        210.0,
        250.0,
    ], [
        200.0,
        270.0,
        340.0,
    ]])
    parameters = {"a1": 0.6}
    power_method = model.nla_power
    bispectrum_method = model.projected
    if adapter == "notebook":
        power_method = model.nla_power_notebook
        bispectrum_method = model.projected_notebook
    original_p = reference.nla_power(
        ell=ell,
        bins=bins2,
        parameters=parameters,
    )
    original_b = reference.projected(
        sides=sides,
        bins=bins3,
        parameters=parameters,
    )
    for amplitude in (
        0.0,
        1.0,
        -0.3,
        0.0,
    ):
        selected = dict(parameters, feedback_amplitude=amplitude)
        actual_p = power_method(
            ell=ell,
            bins=bins2,
            parameters=selected,
        )
        actual_b = bispectrum_method(
            sides=sides,
            bins=bins3,
            parameters=selected,
        )
        np.testing.assert_allclose(
            actual_p,
            original_p * 0.8**amplitude,
            rtol=3.0e-14,
        )
        np.testing.assert_allclose(
            actual_b,
            original_b * 0.6**amplitude,
            rtol=3.0e-14,
        )
        if amplitude == 0.0:
            np.testing.assert_array_equal(actual_p, original_p)
            np.testing.assert_array_equal(actual_b, original_b)
    modified = feedback_power_tables(
        model=model,
        tables=inputs,
        amplitude=1.0,
    )
    np.testing.assert_allclose(modified["p_nonlinear"], inputs["p_nonlinear"] * 0.8)
    np.testing.assert_array_equal(modified["p_linear0"], inputs["p_linear0"])


def test_feedback_leaves_quadratic_ia_exactly_fixed(compiled):
    """Changing A must not change even the residual's interpolation scale."""
    pair = u.paired_input()
    model = reference_physics_model(
        factory=compiled.PhysicsModel,
        **u.physical_inputs(),
        feedback=dict(pair.native),
    )
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    sides = np.array([[
        120.0,
        180.0,
        250.0,
    ], [
        200.0,
        270.0,
        340.0,
    ]])
    parameters = {
        "a1": 0.4,
        "a2": 0.7,
        "bta": 0.9,
        "ct": 0.2,
    }
    settings = u.compact_grid_settings(reference_mode=0)
    settings.update(signed_baseline=1, residual_scaling=1)
    baseline = model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    residual = baseline.projected(sides=sides, component=2)
    for amplitude in (
        0.5,
        1.0,
        0.0,
    ):
        selected = dict(parameters, feedback_amplitude=amplitude)
        grid = model.projection_grid(
            bins=bins,
            parameters=selected,
            settings=settings,
        )
        np.testing.assert_array_equal(grid.projected(sides=sides, component=2), residual)
        np.testing.assert_allclose(
            grid.projected(sides=sides, component=1),
            baseline.projected(sides=sides, component=1) * 0.6**amplitude,
            rtol=5.0e-14,
        )


@pytest.mark.parametrize("boost", [1, 3])
def test_multilinear_log_response_and_input_ownership(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    boost,  # refinement multiplier for the interpolation tables
):
    """Analytic linear coordinate dependence survives cubic preparation exactly."""
    pair = u.paired_input(boost=boost)
    native = dict(pair.native)
    native["z"] = np.linspace(
        0.0,
        2.0,
        5,
    )
    native["logk"] = np.linspace(
        -12.0,
        12.0,
        6,
    )
    native["logu"] = np.linspace(
        -40.0,
        0.0,
        7,
    )
    native["log_power"] = np.full(shape=30, fill_value=np.log(0.8))
    (
        z,
        logk,
        logu,
        v,
    ) = np.meshgrid(
        native["z"],
        native["logk"],
        native["logu"],
        native["v"],
        indexing="ij",
    )
    native["log_bispectrum"] = (
        -0.03*z + 0.01*logk + 0.02*logu + 0.04*v + 0.004*z*logk + 0.003*logu*v
    ).ravel()
    model = reference_physics_model(
        factory=compiled.PhysicsModel,
        **u.physical_inputs(),
        feedback=native,
    )
    native["log_bispectrum"][:] = 500.0
    sides = np.array([
        [
            0.3,
            0.4,
            0.5,
        ],
        [
            0.8,
            1.0,
            1.3,
        ],
        [
            1.0e-12,
            1.0,
            1.0+5.0e-13,
        ],
    ])
    redshift = np.array([
        0.4,
        1.4,
        0.7,
    ])
    expected_log = -0.03*redshift + 0.01*np.log(sides[:, 1])
    expected_log += 0.02*np.log(sides[:, 0]/sides[:, 1])
    expected_log += 0.04*(sides[:, 2] - sides[:, 1])/sides[:, 0]
    expected_log += 0.004*redshift*np.log(sides[:, 1])
    expected_log += (0.003*np.log(sides[:, 0]/sides[:, 1])
                     * (sides[:, 2] - sides[:, 1])/sides[:, 0])
    for amplitude in (1.0, 0.3):
        expected = np.exp(amplitude * expected_log)
        actual = model.bispectrum_response(
            sides=sides,
            redshifts=redshift,
            amplitude=amplitude,
        )
        swapped = model.bispectrum_response_notebook(
            sides=sides[:, ::-1],
            redshifts=redshift,
            amplitude=amplitude,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1.0e-14,
        )
        np.testing.assert_allclose(
            swapped,
            expected,
            rtol=1.0e-14,
        )


def test_feedback_two_point_tatt_keeps_loop_terms_fixed(compiled):
    """Actual CFASTPT loops stay fixed while the nonlinear baseline is suppressed."""
    sys.path.insert(0, str(DES_Y3_INTERFACE))
    if importlib.util.find_spec("cosmolike_des_y3_interface") is None:
        pytest.skip(
            "des_y3's compiled interface is required for the two-point "
            "TATT loop comparison and is not built.",
        )
    import cosmolike_des_y3_interface as core

    tables = u.physical_inputs()
    tables["p_linear"] = tables["growth"][:, None]**2 * tables["p_linear0"]
    model = reference_physics_model(
        factory=compiled.PhysicsModel,
        **u.physical_inputs(),
        feedback=dict(u.paired_input().native),
    )
    adapter = dict(
        core=core,
        nbin=2,
        threads=1,
        ell_internal=32,
        accuracy_boost=0.5,
    )
    parameters = {
        "h": 0.7,
        "omega_b": 0.05,
        "mnu": 0.0,
    }
    ell = np.array([
        60.0,
        170.0,
        500.0,
    ])
    bins = np.array([[0, 1]], dtype=np.int32)
    references = None
    for amplitude in (
        0.0,
        1.0,
        0.0,
    ):
        modified = feedback_power_tables(
            model=model,
            tables=tables,
            amplitude=amplitude,
        )
        metadata = {"paired_feedback_amplitude": amplitude}
        ia = {
            "a1": 0.4,
            "a2": 0.7,
            "bta": 0.9,
            "feedback_amplitude": amplitude,
        }
        even, odd = two_point_spectra(
            **adapter,
            parameters=parameters,
            tables=modified,
            metadata=metadata,
            ia=ia,
            ell=ell,
            bins=bins,
        )
        baseline, unused = two_point_spectra(
            **adapter,
            parameters=parameters,
            tables=modified,
            metadata=metadata,
            ia=dict(
                ia,
                a2=0.0,
                bta=0.0,
            ),
            ell=ell,
            bins=bins,
        )
        residual = even - baseline
        if references is None:
            references = (
                baseline,
                residual,
                odd,
            )
        np.testing.assert_allclose(
            baseline,
            references[0] * 0.8**amplitude,
            rtol=2.0e-9,
        )
        np.testing.assert_allclose(
            residual,
            references[1],
            rtol=2.0e-9,
        )
        np.testing.assert_array_equal(odd, references[2])
