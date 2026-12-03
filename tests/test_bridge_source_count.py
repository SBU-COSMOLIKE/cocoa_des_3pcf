"""Check that the bridge forgets the bin count of its source table on reset.

The core bridge records how many source bins its stored n(z) table was
installed for. A notebook can install a table, rebuild the core with
initial_setup, and declare sources again without restarting the kernel.
The reset must then forget the old count, so the bridge refuses until a
matching table is installed instead of trusting a count that belongs to a
table no longer there. Bridge refusals end the process, so each case runs
in a child interpreter and the test reads its diagnostic.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_bridge_source_count.py
"""

import importlib.util
import os
import subprocess
import sys

import pytest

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


# The child installs the small controlled inputs of test_supplied_baseline
# at two source bins and builds one model, then runs one case.
PROGRAM = """
{harness}
import numpy as np
import cosmolike_des_3pcf_interface as compiled

compiled.set_omp_threads(nthreads=1)
inputs = u.physical_inputs()
core = compiled.core
fraction = np.full(shape=inputs["z"].shape, fill_value=0.3)
u.install_bridge(compiled=compiled, inputs=inputs, install_scalars=True)
core.set_baseline_bispectrum(baseline=u.baseline_input(varying=False),
                             omega_m_z=fraction, sigma8=0.8)
core.model_from_core()

if "after_reset" == {case!r}:
    # Rebuild the core and reinstall everything except the source table.
    core.initial_setup()
    core.set_cosmological_parameters(omega_matter=0.3, omega_baryon=0.05,
                                     hubble=70.0, omega_nu_h2=0.0)
    wave = np.log10(inputs["k"])
    linear = inputs["growth"][:, None]**2 * inputs["p_linear0"][None, :]
    core.set_linear_power_spectrum(log10k=wave, z=inputs["z"],
                                   lnP=np.log(linear).ravel(order="F"))
    core.set_non_linear_power_spectrum(
        log10k=wave, z=inputs["z"],
        lnP=np.log(inputs["p_nonlinear"]).ravel(order="F"))
    core.set_distances(z=inputs["z"], chi=inputs["chi"])
    core.set_growth(z=inputs["z"], G=(1.0 + inputs["z"]) * inputs["growth"])
    core.set_source_sample_size(ntomo=2)
    core.set_nuisance_shear_photoz(bias=np.zeros(shape=2))
    core.set_los(z=inputs["los_z"])
    core.set_resolution(kernel_nz=101, source_readers=1, table_boost=8,
                        fit_nz=33)
    core.set_scalars(ns=0.965, sigma8=0.8, w0=-1.0, wa=0.0)
    core.set_baseline_bispectrum(baseline=u.baseline_input(varying=False),
                                 omega_m_z=fraction, sigma8=0.8)
else:
    # Declare a third bin without installing a matching table.
    core.set_source_sample_size(ntomo=3)

core.model_from_core()
print("model built")
"""


@pytest.mark.parametrize(
    "case,message",
    [
    # After the reset the table is gone and its count must be 0, not the
    # 2 of the table installed before initial_setup.
        ("after_reset", "installed for 0 bins but 2 are declared"),
    # Without a reset the stored table still has 2 bins.
        ("without_reset", "installed for 2 bins but 3 are declared"),
    ],
)
def test_source_count_follows_the_stored_table(
    case,  # named input configuration selected for this comparison
    message,  # the text the native refusal must contain
):
    """The refusal names the count of the table actually stored.

    Arguments:
      case = "after_reset" (initial_setup, then everything except the
        source table is installed again) or "without_reset" (a third bin
        is declared without a matching table);
      message = the text the native refusal must contain.
    """
    program = PROGRAM.format(harness=u.CHILD_HARNESS_IMPORT, case=case)
    result = subprocess.run(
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
    assert "model built" not in output, output
    assert message in output, output


# Two installers write the one source table, redshift.shear_zdist_table:
# the ordinary core (set_source_sample) and the 3pcf bridge
# (core.set_source_sample). Both read the bin count stored with the table,
# redshift.shear_zdist_table_nbin. A private copy of the count in either
# installer would go out of date when the other one replaced the table,
# and a 3 -> 2 -> 3 sequence would then read past the allocation. The
# sequence runs in both orders and must succeed.
MIXED = """
import numpy as np
import cosmolike_des_3pcf_interface as compiled

z = np.linspace(0.01, 2.0, 60)
def table(count):
    curves = [np.exp(-((z - 0.3 * (index + 1)) / 0.2)**2) for index in range(count)]
    return np.ascontiguousarray(np.column_stack([z] + curves))
def ordinary(count):
    compiled.init_source_sample_size(Ntomo=count)
    compiled.set_source_sample(nofz=table(count))
def bridge(count):
    compiled.core.set_source_sample_size(ntomo=count)
    compiled.core.set_source_sample(nofz=table(count))

compiled.initial_setup()
first, second = (ordinary, bridge) if "ordinary_first" == {case!r} else (bridge, ordinary)
first(3)
second(2)
first(3)
print("installed")
"""


@pytest.mark.parametrize("case", ["ordinary_first", "bridge_first"])
def test_mixed_installers_share_the_source_count(case):
    """Alternating the two source installers 3 -> 2 -> 3 must not crash."""
    result = subprocess.run(
        args=[
            sys.executable,
            "-B",
            "-c",
            MIXED.format(case=case),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert 0 == result.returncode, output
    assert "installed" in output, output


def test_both_resets_clear_the_joint_dataset():
    """ci.initial_setup and ci.core.initial_setup must both forget the data.

    A notebook that resets through either and then scores a new prediction
    must be refused, not scored against the previous dataset.
    """
    import numpy as np
    import cosmolike_des_3pcf_interface as compiled

    for reset in (compiled.initial_setup, compiled.core.initial_setup):
        data = np.array([
            1.0,
            2.0,
            3.0,
        ])
        compiled.init_joint_data(
            data=data,
            covariance=np.eye(3),
            indices=np.arange(3, dtype=np.int32),
            compression=np.empty((0, 0)),
            mock_count=0,
            parameter_count=0,
        )
        assert np.isfinite(compiled.compute_joint_loglike(prediction=data))
        reset()
        with pytest.raises(ValueError, match="Initialize joint data"):
            compiled.compute_joint_loglike(prediction=data)
