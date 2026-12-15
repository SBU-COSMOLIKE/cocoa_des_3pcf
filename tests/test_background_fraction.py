"""Check which expansion history the matter fit and halo covariance consume.

Controlled backgrounds separate the pressureless H(z) identity from an
exact provider table. They are component tests, not survey cosmologies.

The matter fraction Omega_m(z) here is the fraction the covariance
collapse threshold reads. A model object handed to Python owns a copy of
its input tables, so it must keep returning its original Omega_m(z)
values even after the process-global core inputs change under it; the
A/B/A sequences below (install state A, then B, then A again; the final
A must reproduce the first exactly) measure that ownership.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_background_fraction.py
"""

import importlib.util
import os
import sys

from pathlib import Path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest

from theory.bihalofit.variance import ReferenceVariance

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


@pytest.mark.parametrize("source_readers", [False, True])
@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_expansion_history_sets_pressureless_fraction(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    source_readers,  # upstream spline readers used for the independent comparison
    adapter,  # public interface to exercise (production or notebook)
):
    """E(z)=1+z gives the exactly linear fraction Omega_m0*(1+z)."""
    inputs = u.physical_inputs()
    inputs["source_readers"] = source_readers
    redshift = inputs["z"]
    inputs["chi"] = 2997.92458 * np.log1p(redshift)
    inputs["dz_dchi"] = (1.0 + redshift) / 2997.92458
    (
        fit,
        unused,
        record,
    ) = ReferenceVariance().prepare(tables=inputs)
    binding = getattr(compiled, adapter)
    # The provider applies the pressureless identity using its H(z) table.
    fraction = inputs["omega_m"] * (1.0 + redshift)**3
    fraction /= (2997.92458 * inputs["dz_dchi"])**2
    model = binding.PhysicsModel(
        **inputs,
        baseline=u.baseline_input(),
        omega_m_z=fraction,
    )
    query = np.linspace(
        start=0.0,
        stop=2.0,
        num=57,
    )
    expected = inputs["omega_m"] * (1.0 + query)
    np.testing.assert_allclose(
        actual=model.background_matter_fraction(redshifts=query),
        desired=expected,
        rtol=2.0e-14,
        atol=0.0,
    )
    # The copied expansion history already specifies this background. Changing
    # unused CPL scalars must not introduce a second expansion model.
    inputs["w0"] = -0.7
    inputs["wa"] = 0.4
    other = binding.PhysicsModel(
        **inputs,
        baseline=u.baseline_input(),
        omega_m_z=fraction,
    )
    np.testing.assert_array_equal(
        x=model.background_matter_fraction(redshifts=query),
        y=other.background_matter_fraction(redshifts=query),
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_exact_fraction_is_owned_without_refitting_supplied_b(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """An explicit Omega_m(z) table wins over the fraction derived from H(z).

    The table may come with its own redshift axis (omega_m_redshift);
    the model must interpolate on that axis instead of refitting from
    the stored expansion history, and must keep its own copy when the
    caller later edits the array.
    """
    inputs = u.physical_inputs()
    (
        fit,
        unused,
        record,
    ) = ReferenceVariance().prepare(tables=inputs)
    axis = np.linspace(
        start=0.0,
        stop=2.0,
        num=17,
    )
    fraction = 0.3 + 0.07 * axis
    binding = getattr(compiled, adapter)
    first = binding.PhysicsModel(
        **inputs,
        baseline=u.baseline_input(),
        omega_m_z=fraction,
        omega_m_redshift=axis,
    )
    saved = fraction.copy()
    fraction += 0.2
    second = binding.PhysicsModel(
        **inputs,
        baseline=u.baseline_input(),
        omega_m_z=fraction,
        omega_m_redshift=axis,
    )
    np.testing.assert_allclose(
        actual=first.background_matter_fraction(redshifts=axis),
        desired=saved,
        rtol=2.0e-15,
        atol=0.0,
    )
    sides = np.asarray([[
        0.03,
        0.04,
        0.05,
    ], [
        0.1,
        0.2,
        0.25,
    ]])
    query = np.asarray([0.2, 1.0])
    for component in (0, 1):
        np.testing.assert_array_equal(
            x=first.matter(
                sides=sides,
                redshifts=query,
                component=component,
            ),
            y=second.matter(
                sides=sides,
                redshifts=query,
                component=component,
            ),
        )
    # The background affects covariance's collapse threshold. The supplied
    # B is an independent owned input and is not refitted after this change.
    assert np.any(
        first.background_matter_fraction(redshifts=query)
                  != second.background_matter_fraction(redshifts=query),
    )
    parameters = {
        "a1": 0.4,
        "a2": 0.7,
        "bta": 0.3,
    }
    np.testing.assert_array_equal(
        x=first.ia(
            sides=sides,
            redshifts=query,
            parameters=parameters,
        ),
        y=second.ia(
            sides=sides,
            redshifts=query,
            parameters=parameters,
        ),
    )


def test_bridge_fraction_replacement_clear_and_old_owner(compiled):
    """A/B/A, identical resends and clearing preserve the declared ownership."""
    inputs = u.physical_inputs()
    u.install_bridge(
        compiled=compiled,
        inputs=inputs,
        install_scalars=True,
    )
    core = compiled.core
    first_values = 0.3 + 0.07 * inputs["z"]
    core.set_baseline_bispectrum(
        baseline=u.baseline_input(),
        sigma8=0.8,
        omega_m_z=first_values,
    )
    first = core.model_from_core()
    first_result = first.background_matter_fraction(redshifts=inputs["z"])
    core.set_baseline_bispectrum(
        baseline=u.baseline_input(),
        sigma8=0.8,
        omega_m_z=first_values.copy(),
    )
    assert core.model_from_core() is first
    core.set_baseline_bispectrum(
        baseline=u.baseline_input(),
        sigma8=0.8,
        omega_m_z=first_values + 0.2,
    )
    second = core.model_from_core()
    assert second is not first
    core.set_baseline_bispectrum(
        baseline=u.baseline_input(),
        sigma8=0.8,
        omega_m_z=first_values,
    )
    restored = core.model_from_core()
    np.testing.assert_array_equal(
        x=restored.background_matter_fraction(redshifts=inputs["z"]),
        y=first_result,
    )
    core.set_baseline_bispectrum(baseline=None)
    np.testing.assert_array_equal(
        x=first.background_matter_fraction(redshifts=inputs["z"]),
        y=first_result,
    )
    core.initial_setup()


@pytest.mark.parametrize("case", [
    "out_of_date",
    "massive",
    "shape",
    "axis",
])
def test_inconsistent_fraction_is_refused(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    case,  # named input configuration selected for this comparison
):
    """Reach the intended guard in a fresh process, including the neutrino case."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(u.CORE_DIR),
            str(u.INTERFACE_DIR),
            str(u.PROJECT_DIR / "scripts"),
            str(u.TESTS_DIR),
        ],
    )
    code = u.CHILD_HARNESS_IMPORT + '''
import numpy as np
import cosmolike_des_3pcf_interface as compiled
from theory.bihalofit.variance import ReferenceVariance
inputs = u.physical_inputs()
case = sys.argv[1]
if case in ("out_of_date", "massive"):
    u.install_bridge(compiled=compiled, inputs=inputs, install_scalars=True)
    core = compiled.core
    if case == "out_of_date":
        fraction = np.full(inputs["z"].size, 0.3)
        core.set_baseline_bispectrum(
            baseline=u.baseline_input(), sigma8=0.8, omega_m_z=fraction
        )
    core.set_cosmological_parameters(
        omega_matter=0.31, omega_baryon=0.05, hubble=70.0,
        omega_nu_h2=0.001 if case == "massive" else 0.0,
    )
    core.model_from_core()
else:
    fit, unused, record = ReferenceVariance().prepare(tables=inputs)
    values = np.full(inputs["z"].size, 0.3)
    if case == "shape":
        values = values[:-1]
        compiled.production.PhysicsModel(
            **inputs, baseline=u.baseline_input(), omega_m_z=values,
        )
    else:
        compiled.production.PhysicsModel(
            **inputs, baseline=u.baseline_input(), omega_m_z=values,
            omega_m_redshift=inputs["z"] + 0.01,
        )
'''
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            "-c",
            code,
            case,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    expected = {
        "out_of_date": "supplied matter bispectrum is out of date",
        "massive": "theory-supplied matter bispectrum",
        "shape": "Omega_m(z) must match its redshift axis",
        "axis": "Omega_m(z) must cover [0,zmax]",
    }
    output = result.stdout + result.stderr
    assert 0 != result.returncode, output
    assert expected[case] in output, output
    assert "runtime error:" not in result.stderr, output
