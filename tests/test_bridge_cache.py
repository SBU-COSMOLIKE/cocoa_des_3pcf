"""Separate immutable matter preparation from each query's IA parameters.

The model owns power, background, source and optional four-dimensional
bispectrum tables. IA amplitudes and feedback amplitude belong to a query;
changing them must change the prediction without preparing those tables
again. Identity and build-generation checks measure that reuse directly.
The controlled inputs below test state handling, not survey convergence.

A/B/A below means: install state A, then a changed state B, then A again.
B must change the result, and the final A must reproduce the first A
exactly, so no state survives from B.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_bridge_cache.py
"""

import ctypes
import gc
import importlib.util
import os
import shlex
import shutil
import sys

from pathlib import Path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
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

# Unequal angular multipoles and alternating source bins prevent accidental
# triangle/source symmetries from removing a changed IA coefficient's effect.
ANGULAR_SIDES = np.array(object=[[
    120.0,
    180.0,
    250.0,
]])
# Matter wave numbers are in h/Mpc and lie inside the supplied response table.
MATTER_SIDES = np.array(object=[[
    0.3,
    0.4,
    0.5,
]])
TRIPLET = np.array(object=[
    0,
    1,
    0,
], dtype=np.int32)


def projected(
    *,
    model,  # immutable owner of matter, distance and source tables
    parameters,  # query's intrinsic-alignment and feedback dictionary
):
    """Read one ordered, non-equilateral projected bispectrum.

    Keeping the source order fixed avoids averaging away an IA response.

    Arguments:
        model      = immutable owner of matter, distance and source tables.
        parameters = query's intrinsic-alignment and feedback dictionary.
    Returns:
        Array of length one containing the projected angular bispectrum.
    """
    return model.projected(
        sides=ANGULAR_SIDES,
        bins=TRIPLET,
        parameters=parameters,
    )


@pytest.fixture(autouse=True)
def reset_after_case(compiled):
    """Clear the global core inputs after each test, even when it fails.

    Pytest resumes the code after yield during cleanup. A failure can therefore
    leave no source or response override for the following test.

    Arguments:
        compiled = extension selected by the test session.
    Returns:
        Yields no value, then resets the process-global core state.
    """
    yield
    compiled.core.initial_setup()


@pytest.mark.parametrize("supplied", [False, True])
@pytest.mark.parametrize("changed", [
    "a1",
    "eta1",
    "a2",
    "eta2",
    "bta",
    "ct",
])
def test_alignment_changes_reuse_model(
    compiled,  # extension selected by the test session
    supplied,  # select constant supplied B or the internal matter fit
    changed,  # one IA coefficient to vary while the other inputs stay fixed
):
    """Change one IA coefficient from A to B and back to A on one model.

    An unchanged owner alone could conceal an old query dictionary. Requiring
    a changed prediction at B and exact recovery at A tests both contracts.

    Arguments:
        compiled = extension selected by the test session.
        supplied = select constant supplied B or the internal matter fit.
        changed  = one IA coefficient to vary while the other inputs stay fixed.
    """
    core = u.install_state(compiled=compiled, supplied=supplied)
    first = core.model_from_core()
    generation = core.model_generation()
    parameters = core.ia_parameters_from_core()
    before = projected(model=first, parameters=parameters)
    u.install_alignment(core=core, changed=changed)
    current = core.ia_parameters_from_core()
    assert current != parameters
    assert core.model_from_core() is first
    assert core.model_generation() == generation
    after = projected(model=first, parameters=current)
    assert not np.array_equal(before, after)
    np.testing.assert_array_equal(
        projected(model=first, parameters=parameters), before,
    )
    u.install_alignment(core=core)
    assert core.ia_parameters_from_core() == parameters
    assert core.model_from_core() is first
    np.testing.assert_array_equal(
        projected(model=first, parameters=core.ia_parameters_from_core()),
        before,
    )


@pytest.mark.parametrize("changed", [
    "power_mode",
    "ct_mode",
    "suppress_only",
])
def test_query_prescriptions_reuse_model(
    compiled,  # extension selected by the test session
    changed,  # power_mode, ct_mode or suppress_only selector
):
    """Change a query selector without rebuilding the common tables.

    All three power prescriptions are already prepared. A selector chooses
    which table to read; it is not an input to their preparation.

    Arguments:
        compiled = extension selected by the test session.
        changed  = power_mode, ct_mode or suppress_only selector.
    """
    core = u.install_state(compiled=compiled, supplied=True)
    first = core.model_from_core()
    generation = core.model_generation()
    before_parameters = core.ia_parameters_from_core()
    before = projected(model=first, parameters=before_parameters)
    settings = {
        "power_mode": 1,
        "ct_mode": 0,
        "suppress_only": 0,
    }
    if "power_mode" == changed:
        settings[changed] = 2
    else:
        settings[changed] = 1
    core.set_prescriptions(**settings)
    current = core.ia_parameters_from_core()
    assert current[changed] == settings[changed]
    assert core.model_from_core() is first
    assert core.model_generation() == generation
    after = projected(model=first, parameters=current)
    if "suppress_only" == changed:
        # This selector caps the legacy feedback transfer. With fb=0 it
        # has no physical contribution, so equality is the expected result.
        np.testing.assert_array_equal(after, before)
    else:
        assert not np.array_equal(after, before)
    core.set_prescriptions(
        power_mode=1,
        ct_mode=0,
        suppress_only=0,
    )
    assert core.model_from_core() is first
    np.testing.assert_array_equal(
        projected(model=first, parameters=core.ia_parameters_from_core()),
        before,
    )


@pytest.mark.parametrize("supplied", [False, True])
def test_feedback_amplitude_and_old_grid(
    compiled,  # extension selected by the test session
    supplied,  # select constant supplied B or the internal matter fit
):
    """Change the response amplitude while an old projected grid is retained.

    In pure NLA every term uses the same constant B response, so multiplying
    the original projection by 0.6**amplitude gives an independent expectation.
    The grid stores an earlier projection and must survive resets unchanged.

    Arguments:
        compiled = extension selected by the test session.
        supplied = select constant supplied B or the internal matter fit.
    """
    core = u.install_state(compiled=compiled, supplied=supplied)
    u.install_alignment(core=core, linear_only=True)
    response = dict(u.paired_input().native)
    core.set_feedback(feedback=response, amplitude=0.0)
    first = core.model_from_core()
    generation = core.model_generation()
    parameters = core.ia_parameters_from_core()
    before = projected(model=first, parameters=parameters)
    grid = first.projection_grid(
        bins=TRIPLET,
        parameters=parameters,
        settings=u.compact_grid_settings(reference_mode=0),
    )
    grid_before = grid.projected(sides=ANGULAR_SIDES)
    for amplitude in (
        0.7,
        -0.3,
        0.0,
    ):
        core.set_feedback(feedback=response, amplitude=amplitude)
        current = core.ia_parameters_from_core()
        assert current["feedback_amplitude"] == amplitude
        assert core.model_from_core() is first
        assert core.model_generation() == generation
        actual = projected(model=first, parameters=current)
        np.testing.assert_allclose(
            actual=actual,
            desired=before * 0.6**amplitude,
            rtol=5.0e-14,
        )
        np.testing.assert_array_equal(grid.projected(sides=ANGULAR_SIDES),
                                      grid_before)
    np.testing.assert_array_equal(actual, before)
    core.set_feedback(feedback={}, amplitude=0.0)
    assert core.model_from_core() is not first
    core.initial_setup()
    np.testing.assert_array_equal(projected(model=first, parameters=parameters),
                                  before)
    del first
    gc.collect()
    np.testing.assert_array_equal(grid.projected(sides=ANGULAR_SIDES), grid_before)


@pytest.mark.parametrize("changed", [
    "ns",
    "sigma8",
    "w0",
    "wa",
    "omega_m",
])
def test_physical_scalars_still_rebuild(
    compiled,  # extension selected by the test session
    changed,  # ns, sigma8, w0, wa or omega_m scalar
):
    """Require a rebuilt model after every physical scalar change.

    Reducing the key to actual model dependencies must retain cosmological
    inputs. Older model owners must also keep their previous numerical arrays.

    Arguments:
        compiled = extension selected by the test session.
        changed  = ns, sigma8, w0, wa or omega_m scalar.
    """
    core = u.install_state(compiled=compiled)
    first = core.model_from_core()
    generation = core.model_generation()
    before = first.matter(sides=MATTER_SIDES, redshifts=np.array(object=[0.4]))
    settings = {
        "ns": 0.965,
        "sigma8": 0.8,
        "w0": -1.0,
        "wa": 0.0,
    }
    if "omega_m" == changed:
        core.set_cosmological_parameters(
            omega_matter=0.31,
            omega_baryon=0.05,
            hubble=70.0,
            omega_nu_h2=0.0,
        )
    else:
        settings[changed] += 0.01
        core.set_scalars(**settings)
    core.set_baseline_bispectrum(
        baseline=u.baseline_input(varying=True),
        omega_m_z=np.full(u.physical_inputs()["z"].shape, 0.3),
        sigma8=0.8,
    )
    assert core.model_from_core() is not first
    assert core.model_generation() == generation + 1
    np.testing.assert_array_equal(
        first.matter(sides=MATTER_SIDES, redshifts=np.array(object=[0.4])),
        before,
    )
    if "omega_m" == changed:
        core.set_cosmological_parameters(
            omega_matter=0.3,
            omega_baryon=0.05,
            hubble=70.0,
            omega_nu_h2=0.0,
        )
    else:
        core.set_scalars(
            ns=0.965,
            sigma8=0.8,
            w0=-1.0,
            wa=0.0,
        )
    core.set_baseline_bispectrum(
        baseline=u.baseline_input(varying=True),
        omega_m_z=np.full(u.physical_inputs()["z"].shape, 0.3),
        sigma8=0.8,
    )
    restored = core.model_from_core()
    assert core.model_generation() == generation + 2
    np.testing.assert_array_equal(
        restored.matter(sides=MATTER_SIDES, redshifts=np.array(object=[0.4])),
        before,
    )


@pytest.mark.parametrize(
    "changed",
    [
        "z",
        "logk",
        "logu",
        "v",
        "log_power",
        "log_bispectrum",
        "boost",
        "clamp",
    ],
)
def test_feedback_table_changes_still_rebuild(
    compiled,  # extension selected by the test session
    changed,  # response array name, boost or clamp control
):
    """Replace each part of a prepared feedback definition, one at a time.

    Unlike its amplitude, a table axis, value, boundary rule or upsampling
    factor affects table preparation and must produce a different owner.

    Arguments:
        compiled = extension selected by the test session.
        changed  = response array name, boost or clamp control.
    """
    core = u.install_state(compiled=compiled, supplied=True)
    response = dict(u.paired_input().native)
    core.set_feedback(feedback=response, amplitude=0.4)
    first = core.model_from_core()
    generation = core.model_generation()
    parameters = core.ia_parameters_from_core()
    before = projected(model=first, parameters=parameters)
    replacement = dict(response)
    if "boost" == changed:
        replacement[changed] = 3
    elif "clamp" == changed:
        replacement[changed] = 0
    elif "logu" == changed:
        replacement[changed] = response[changed] * 1.01
    elif "v" == changed:
        replacement[changed] = response[changed] * 0.99
    else:
        replacement[changed] = response[changed] + 0.01
    core.set_feedback(feedback=replacement, amplitude=0.4)
    second = core.model_from_core()
    assert second is not first
    assert core.model_generation() == generation + 1
    assert core.model_from_core() is second
    np.testing.assert_array_equal(projected(model=first, parameters=parameters),
                                  before)
    core.set_feedback(feedback=response, amplitude=0.4)
    restored = core.model_from_core()
    assert restored is not second
    np.testing.assert_array_equal(projected(model=restored, parameters=parameters),
                                  before)


# This helper uses the actual public C types. Python never invents a struct
# layout or replaces a native function. A native caller is allowed to send
# the bridge's borrowed arrays back with a changed upsampling factor; that
# call must finish copying all inputs before it frees the old allocation.
ALIAS_SOURCE = r"""
#include <stddef.h>
#include "cosmolike/3pcf/threepcf_core_bridge.h"

int resubmit_feedback_view(
  const int boost, // new dense-grid ratio; must differ from the installed one
  const int count, // capacity of the concatenated output array
  double* output // copied axes, log P response and log B response
)
{
  const physics_input_3pcf* input = threepcf_bridge_refresh();
  if (NULL == input
      || NULL == input->feedback
      || NULL == output) {
    return 1;
  }
  const feedback_input_3pcf values = *input->feedback;
  const int expected = values.nz + values.nk + values.nu + values.nv
    + values.nz*values.nk + values.nz*values.nk*values.nu*values.nv;
  if (count != expected
      || boost == values.boost) { return 2; }
  threepcf_bridge_set_feedback(values.z, values.nz, values.logk, values.nk,
    values.logu, values.nu, values.v, values.nv, values.log_power,
    values.log_bispectrum, boost, values.clamp, 0.3);
  input = threepcf_bridge_refresh();
  if (NULL == input
      || NULL == input->feedback) { return 3; }
  const feedback_input_3pcf* updated = input->feedback;
  if (boost != updated->boost) { return 4; }
  const int sizes[6] = {values.nz, values.nk, values.nu, values.nv,
    values.nz*values.nk, values.nz*values.nk*values.nu*values.nv};
  const double* arrays[6] = {updated->z, updated->logk, updated->logu,
    updated->v, updated->log_power, updated->log_bispectrum};
  int offset = 0;
  for (int field=0; field<6; field++) {
    for (int node=0; node<sizes[field]; node++) {
      output[offset++] = arrays[field][node];
    }
  }
  return 0;
}

int resubmit_source_view(
  const int count, // capacity of axis plus source-density outputs
  const double* sources, // replacement densities, one row per source bin
  double* output // copied source axis followed by all density rows
)
{
  const physics_input_3pcf* input = threepcf_bridge_refresh();
  if (NULL == input
      || NULL == input->source_z
      || NULL == sources
      || NULL == output) { return 1; }
  const int nsource = input->nsource;
  const int nbin = input->nbin;
  if (count != nsource + nbin*nsource) { return 2; }
  threepcf_bridge_set_sources(input->source_z, sources, nbin, nsource);
  input = threepcf_bridge_refresh();
  if (NULL == input) { return 3; }
  for (int node=0; node<nsource; node++) {
    output[node] = input->source_z[node];
  }
  for (int node=0; node<nbin*nsource; node++) {
    output[nsource + node] = input->sources[node];
  }
  return 0;
}

int resubmit_prefix_view(
  const int field, // 0 selects LOS nodes; 1 selects the pixel window
  const int count, // shorter valid prefix of the installed array
  double* output // copied prefix after setter replacement
)
{
  const physics_input_3pcf* input = threepcf_bridge_refresh();
  if (NULL == input
      || NULL == output
      || 2 > count) { return 1; }
  if (0 == field) {
    if (count >= input->nlos) { return 2; }
    threepcf_bridge_set_los(input->los_z, count);
  } else if (1 == field) {
    if (count >= input->nwindow) { return 2; }
    threepcf_bridge_set_pixel_window(input->window, count);
  } else { return 4; }
  input = threepcf_bridge_refresh();
  if (NULL == input) { return 3; }
  const double* values = 0 == field ? input->los_z : input->window;
  for (int node=0; node<count; node++) { output[node] = values[node]; }
  return 0;
}
"""


@pytest.fixture(scope="module")
def alias_helper(
    compiled,  # selected extension whose exported C functions are linked
    tmp_path_factory,  # pytest helper creating a temporary build directory
):
    """Compile a small C caller against the public C types, once per module.

    The C compiler determines every struct offset. Python passes only scalars
    and array addresses, so a future public layout edit cannot cause a test
    to read an unrelated memory field through a guessed ctypes definition.

    Arguments:
        compiled         = selected extension whose exported C functions are
                           linked.
        tmp_path_factory = pytest helper creating a temporary build directory.
    Returns:
        ctypes library owner with three explicitly declared call signatures.
    Raises:
        FileNotFoundError if the configured C compiler is unavailable.
        CalledProcessError if compiling the observation helper fails.
    Side effects:
        Writes a small C source and shared library into pytest's temporary path.
    """
    compiler = os.environ.get("C_COMPILER", os.environ.get("CC", "cc"))
    command = shlex.split(s=compiler)
    if not command or shutil.which(cmd=command[0]) is None:
        raise FileNotFoundError(f"C compiler {compiler!r} is unavailable.")
    directory = tmp_path_factory.mktemp(basename="bridge_feedback_alias")
    source = directory / "caller.c"
    library = directory / "caller.so"
    source.write_text(ALIAS_SOURCE)
    command.extend([
        "-std=c99",
        "-O0",
        "-fPIC",
    ])
    if "darwin" == sys.platform:
        command.extend([
            "-dynamiclib",
            "-undefined",
            "dynamic_lookup",
        ])
    else:
        command.append("-shared")
    command.extend(
        [
            "-I",
            str(u.CORE_DIR),
            str(source),
            compiled.__file__,
            "-o",
            str(library),
        ],
    )
    run_worker(
        args=command,
        check=True,
        capture_output=True,
        text=True,
    )
    owner = ctypes.CDLL(name=str(library))
    pointer = ctypes.POINTER(ctypes.c_double)
    owner.resubmit_feedback_view.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        pointer,
    ]
    owner.resubmit_source_view.argtypes = [
        ctypes.c_int,
        pointer,
        pointer,
    ]
    owner.resubmit_prefix_view.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        pointer,
    ]
    owner.resubmit_feedback_view.restype = ctypes.c_int
    owner.resubmit_source_view.restype = ctypes.c_int
    owner.resubmit_prefix_view.restype = ctypes.c_int
    return owner


def test_native_feedback_view_survives_new_boost(
    compiled,  # extension selected by the test session
    alias_helper,  # compiled C caller that reads the public input structure
):
    """Resubmit the borrowed native feedback arrays with a new boost.

    A setter may receive the arrays it currently owns. It must finish copying
    them before releasing that allocation; changing the boost forces this
    replacement even when every table value is unchanged.

    Arguments:
        compiled     = extension selected by the test session.
        alias_helper = compiled C caller that reads the public input structure.
    """
    core = u.install_state(compiled=compiled, supplied=True)
    response = dict(u.paired_input().native)
    # Nonconstant rows expose copying the wrong bytes even when every value
    # remains finite. The helper inspects inputs, not a physical projection.
    for name in ("log_power", "log_bispectrum"):
        count = response[name].size
        response[name] = np.linspace(
            start=-0.2,
            stop=-0.01,
            num=count,
        )
    core.set_feedback(feedback=response, amplitude=0.8)
    names = (
        "z",
        "logk",
        "logu",
        "v",
        "log_power",
        "log_bispectrum",
    )
    # Concatenation keeps the same six-array order as the typed C helper.
    fields = []
    for name in names:
        fields.append(response[name])
    # np.concatenate takes the array sequence as its first, positional
    # argument; that parameter has no keyword name.
    expected = np.concatenate(fields)
    actual = np.empty_like(prototype=expected)
    function = alias_helper.resubmit_feedback_view
    pointer = ctypes.POINTER(ctypes.c_double)
    # C calls are positional. The C compiler checks its own public struct
    # and setter call; this Python signature contains only scalars/one array.
    status = function(
        3,
        actual.size,
        actual.ctypes.data_as(pointer),
    )
    assert 0 == status, f"Native feedback resubmission failed with status {status}."
    np.testing.assert_array_equal(actual, expected)
    assert 0.3 == core.ia_parameters_from_core()["feedback_amplitude"]
    # The helper consumed refresh to inspect the input. Reset before a
    # Python owner factory is used; NULL on a cache hit remains the contract.
    core.initial_setup()


def test_native_source_axis_survives_density_replacement(
    compiled,  # extension selected by the test session
    alias_helper,  # compiled C caller that reads the public input structure
):
    """Replace the source densities while the source axis is still borrowed.

    The incoming redshift pointer still belongs to the old stored input. Both
    incoming arrays must be copied before either old allocation is released.

    Arguments:
        compiled     = extension selected by the test session.
        alias_helper = compiled C caller that reads the public input structure.
    """
    core = u.install_state(compiled=compiled)
    inputs = u.physical_inputs()
    core.set_sources(source_z=inputs["z"], sources=inputs["sources"])
    # A 10% density change forces replacement; this is a memory check only.
    replacement = np.ascontiguousarray(a=inputs["sources"] * 1.1)
    replacement = replacement.ravel()
    expected = np.concatenate((inputs["z"], replacement))
    actual = np.empty_like(prototype=expected)
    pointer = ctypes.POINTER(ctypes.c_double)
    status = alias_helper.resubmit_source_view(
        actual.size,
        replacement.ctypes.data_as(pointer),
        actual.ctypes.data_as(pointer),
    )
    assert 0 == status, f"Native source resubmission failed with status {status}."
    np.testing.assert_array_equal(actual, expected)
    core.initial_setup()


@pytest.mark.parametrize("field", ["los", "window"])
def test_native_shorter_prefix_survives_replacement(
    compiled,  # extension selected by the test session
    alias_helper,  # compiled C caller that reads the public input structure
    field,  # los for integration nodes, or window for the pixel window
):
    """Replace a stored array with its own shorter prefix.

    Changing the count forces reallocation. The retained prefix is still a
    borrowed view of the previous allocation until the setter copies it.

    Arguments:
        compiled     = extension selected by the test session.
        alias_helper = compiled C caller that reads the public input structure.
        field        = los for integration nodes, or window for the pixel
                       window.
    """
    core = u.install_state(compiled=compiled)
    if "los" == field:
        selector = 0
        values = u.physical_inputs()["los_z"]
    else:
        selector = 1
        values = np.linspace(
            start=1.0,
            stop=0.4,
            num=17,
        )
        core.set_pixel_window(window=values)
    expected = values[:-1]
    actual = np.empty_like(prototype=expected)
    pointer = ctypes.POINTER(ctypes.c_double)
    status = alias_helper.resubmit_prefix_view(
        selector,
        actual.size,
        actual.ctypes.data_as(pointer),
    )
    assert 0 == status, f"Native prefix resubmission failed with status {status}."
    np.testing.assert_array_equal(actual, expected)
    core.initial_setup()


def test_simultaneous_python_builds_share_one_owned_model(compiled):
    """Global-state preparation and copying must be one serialized operation.

    Both threads request the same uncached model. The bridge keeps Python's
    lock while reading global power and copying its scratch arrays, so only
    one assembly occurs; native OpenMP work remains available within it.
    """
    from concurrent.futures import ThreadPoolExecutor
    import threading

    core = u.install_state(compiled=compiled)
    before = core.model_generation()
    ready = threading.Barrier(parties=2)

    def build():
        ready.wait(timeout=20)
        return core.model_from_core()

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(build)
        second = workers.submit(build)
        left = first.result(timeout=60)
        right = second.result(timeout=60)
    assert left is right
    assert core.model_generation() == before + 1


# threepcf_bridge_refresh (cosmolike/3pcf/threepcf_core_bridge.h) returns the
# assembled model input once after the core's inputs change, and NULL while
# they stay the same; a non-NULL return snapshots the new inputs, so the
# change is reported only to the first caller. model_from_core must be that
# caller. Here the compiled helper resubmit_feedback_view calls the refresh
# first (and returns status 0). With no model cached yet, model_from_core
# must then refuse instead of handing out an empty owner. The refusal ends
# the process, so the sequence runs in a child interpreter.
SECOND_CONSUMER = """
{harness}
import ctypes
import numpy as np
import cosmolike_des_3pcf_interface as compiled

core = u.install_state(compiled=compiled, supplied=True)
response = dict(u.paired_input().native)
core.set_feedback(feedback=response, amplitude=0.8)
count = sum(response[name].size for name in
            ("z", "logk", "logu", "v", "log_power", "log_bispectrum"))
helper = ctypes.CDLL({helper!r})
pointer = ctypes.POINTER(ctypes.c_double)
helper.resubmit_feedback_view.argtypes = [ctypes.c_int, ctypes.c_int, pointer]
helper.resubmit_feedback_view.restype = ctypes.c_int
output = np.empty(count)
status = helper.resubmit_feedback_view(3, count, output.ctypes.data_as(pointer))
# flush: the native refusal ends the process without flushing Python.
print("helper status", status, flush=True)
core.model_from_core()
print("model built")
"""


def test_second_refresh_consumer_is_refused(alias_helper):
    """model_from_core stops when another caller consumed its refresh.

    The child prints "helper status 0" after the helper took the refresh
    and would print "model built" only if model_from_core returned. A pass
    needs the first line, a nonzero exit status, no second line and the
    native message naming the single-consumer rule.
    """
    program = SECOND_CONSUMER.format(
        harness=u.CHILD_HARNESS_IMPORT,
        helper=alias_helper._name,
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
    assert "helper status 0" in output, output
    assert 0 != result.returncode, output
    assert "model built" not in output, output
    assert "only threepcf_bridge_refresh consumer" in output, output
