"""Check native array-size limits and source table counts across bridge resets.

A product of positive C int counts can overflow even though each axis count
is individually valid. The source and feedback setters scan and copy flat
arrays using those products, so their size checks must precede both the
multiplications and the first input read. These tests never allocate a
large table. They pass one NaN value as an unread sentinel and require the
specific size error, which also proves the NaN scan was not reached.

Each refusal runs in a child process because the native error contract
calls exit(1). The parent pytest process must survive to inspect the error.
No matter model, integration or survey prediction is constructed.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_bridge_sizes.py
"""

import ctypes
import importlib.util
import os
from pathlib import Path
import sys
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import pytest
# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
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


# Derive the bound from the same C int type ctypes passes to the exported
# functions. This does not assume that a pointer and an integer have equal
# widths, and it needs no guessed public-struct layout.
INT_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_int) - 1)) - 1


# The native scalar/pointer prototypes below match threepcf.h.
# The shared object is the same explicit file selected by pytest's compiled
# fixture. Importing it initializes the module before ctypes calls its C API.
REFUSAL_CALL = r"""
import shared_test_units.worker_process
import ctypes
from pathlib import Path
import sys

binary = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(binary.parent))
import cosmolike_des_3pcf_interface

if Path(cosmolike_des_3pcf_interface.__file__).resolve() != binary:
    raise RuntimeError("The child imported a different extension.")
library = ctypes.CDLL(name=str(binary))
pointer_type = ctypes.POINTER(ctypes.c_double)
sentinel = ctypes.c_double(float("nan"))
pointer = ctypes.pointer(sentinel)
counts = []
for value in sys.argv[3:]:
    counts.append(int(value))
if sys.argv[2] == "sources":
    function = library.threepcf_bridge_set_sources
    function.argtypes = [
        pointer_type,
        pointer_type,
        ctypes.c_int,
        ctypes.c_int,
    ]
    function.restype = None
    function(pointer, pointer, counts[0], counts[1])
else:
    function = library.threepcf_bridge_set_feedback
    function.argtypes = [
        pointer_type,
        ctypes.c_int,
        pointer_type,
        ctypes.c_int,
        pointer_type,
        ctypes.c_int,
        pointer_type,
        ctypes.c_int,
        pointer_type,
        pointer_type,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
    ]
    function.restype = None
    # The final controls request ordinary upsampling, boundary holding and
    # zero response amplitude. Only the table dimensions are invalid.
    function(pointer, counts[0], pointer, counts[1], pointer, counts[2],
             pointer, counts[3], pointer, pointer, 2, 1, 0.0)
raise RuntimeError("The oversized request unexpectedly returned.")
"""


@pytest.mark.parametrize(
    "kind,counts",
    [
        ("sources", (INT_MAX, 2)),
        ("sources", (2, INT_MAX)),
        ("feedback", (
            INT_MAX,
            4,
            4,
            4,
        )),
        ("feedback", (
            4,
            INT_MAX,
            4,
            4,
        )),
        ("feedback", (
            4,
            4,
            INT_MAX,
            4,
        )),
        ("feedback", (
            4,
            4,
            4,
            INT_MAX,
        )),
    ],
)
def test_bridge_refuses_overflow_before_array_reads(
    compiled,  # compiled DES 3PCF interface under test
    kind,  # sources or feedback native setter
    counts,  # positive axis counts whose product exceeds INT_MAX
):
    """This test refuses a flat size that cannot fit the core's int count.

    A one-value NaN sentinel makes the order of validation observable without
    allocating gigabytes. The intended size error must occur before scanning
    even the first axis value; a later NaN error cannot satisfy this test.

    Arguments:
        compiled = extension selected by pytest's project fixture.
        kind     = sources or feedback native setter.
        counts   = positive axis counts whose product exceeds INT_MAX.
    Returns:
        None; assertions require exit(1) and the precise size error.
    Side effects:
        Starts one short child interpreter, which exits during validation.
    """
    environment = dict(os.environ)
    # No numerical model is evaluated, but child imports must still obey the
    # project's rule that BLAS uses one worker and OpenMP receives the cores.
    u.serial_blas(environment)
    environment["OMP_NUM_THREADS"] = "1"
    # OMP_THREAD_LIMIT caps any team a loaded library starts on its own;
    # 6 keeps a stray team small while leaving headroom above the one
    # requested worker.
    environment["OMP_THREAD_LIMIT"] = "6"
    command = [
        sys.executable,
        "-c",
        REFUSAL_CALL,
        str(Path(compiled.__file__).resolve()),
        kind,
    ]
    for count in counts:
        command.append(str(count))
    result = run_worker(
        args=command,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    assert 1 == result.returncode, output
    if "sources" == kind:
        assert "source table count" in output, output
    else:
        assert "feedback table count" in output, output
    assert "exceeds INT_MAX" in output, output
    assert "contains NaN" not in output, output
    assert "runtime error:" not in output, output


# Check that the bridge forgets the bin count of its source table on reset.
#
# The core bridge records how many source bins its stored n(z) table was
# installed for. A notebook can install a table, rebuild the core with
# initial_setup, and declare sources again without restarting the kernel.
# The reset must then forget the old count, so the bridge refuses until a
# matching table is installed instead of trusting a count that belongs to a
# table no longer there. Bridge refusals end the process, so each case runs
# in a child interpreter and the test reads its diagnostic.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_bridge_sizes.py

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
    core.set_los(los_zmin=inputs["los_zmin"], nlos=inputs["nlos"])
    core.set_resolution(kernel_nz=101, source_readers=1, table_boost=8)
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
      case    = "after_reset" (initial_setup, then everything except the source
                table is installed again) or "without_reset" (a third bin is
                declared without a matching table);
      message = the text the native refusal must contain.
    """
    program = PROGRAM.format(harness=u.CHILD_HARNESS_IMPORT, case=case)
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
import shared_test_units.worker_process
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
    result = run_worker(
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


def test_log_quadrature_rejects_collapsed_transformed_bounds():
    """A nonempty interval in radius can have identical log endpoints."""
    import numpy as np
    import cosmolike_des_3pcf_interface as native

    lower = 1e100
    upper = np.nextafter(lower, np.inf)
    with pytest.raises(ValueError, match="transformed bounds"):
        native.quadrature(lower, upper, 4, logarithmic=True)


def test_compression_rejects_zero_rows():
    """Only a zero by zero matrix means no compression."""
    import numpy as np
    import cosmolike_des_3pcf_interface as native

    data = np.array([1.0, 2.0])
    covariance = np.eye(2)
    indices = np.array([0, 1], dtype=np.int32)
    compression = np.empty((0, 2))
    try:
        with pytest.raises(ValueError, match="at least one output row"):
            native.init_joint_data(
                data=data,
                covariance=covariance,
                indices=indices,
                compression=compression,
            )
    finally:
        native.reset_joint_data()


def test_compression_overflow_rejected_before_publish():
    """Keep nonfinite compressed data out of the joint likelihood."""
    import numpy as np
    import cosmolike_des_3pcf_interface as native

    data = np.array([1e200, 1.0])
    covariance = np.diag([1e-300, 1.0])
    indices = np.array([0, 1], dtype=np.int32)
    compression = np.diag([1e200, 1.0])
    try:
        with pytest.raises(ValueError, match="finite"):
            native.init_joint_data(
                data=data,
                covariance=covariance,
                indices=indices,
                compression=compression,
            )
    finally:
        native.reset_joint_data()
