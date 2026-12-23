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


def test_growth_rate_survives_both_setter_orders(compiled):
    """Both setters must leave the shared growth-rate table ready to read."""
    z = np.linspace(0.0, 2.0, 101)
    growth = (1.0 + z) ** 0.1  # D = G/(1+z) = (1+z)^-0.9.
    log10k = np.linspace(-2.0, 0.0, 8)
    power = (1.0 + z[:, None]) ** -1.8 * 10.0 ** (-log10k[None, :])
    log_power = np.log(power).ravel(order="F")
    distance = 3000.0 * z / (1.0 + 0.2 * z)

    def set_two_point():
        # The project's public two-point route calls set_growth from here.
        compiled.set_cosmology(
            omegam=0.3,
            H0=70.0,
            log10k_2D=log10k,
            z_2D=z,
            lnP_linear=log_power,
            lnP_nonlinear=log_power,
            G=growth,
            z_1D=z,
            chi=distance,
            omegab=0.05,
            z_G=z,
        )

    native = ctypes.CDLL(name=compiled.__file__)
    native.f_growth.argtypes = [ctypes.c_double]
    native.f_growth.restype = ctypes.c_double
    compiled.initial_setup()
    values = []

    set_two_point()
    values.append(native.f_growth(0.5))
    compiled.core.set_growth(z=z, G=growth)
    values.append(native.f_growth(0.5))
    compiled.core.set_growth(z=z, G=1.01 * growth)
    values.append(native.f_growth(0.5))

    compiled.initial_setup()
    compiled.core.set_growth(z=z, G=growth)
    values.append(native.f_growth(0.5))
    set_two_point()
    values.append(native.f_growth(0.5))

    for row, value in enumerate(values, start=1):
        print(f"growth row {row}: {value:.4f}")
    # Scaling G cancels in dlnD/dlna up to rounding. Identical inputs
    # must also give exactly the same rate, whichever setter ran first.
    np.testing.assert_allclose(values, 0.9, rtol=0.0, atol=2.0e-7)
    assert values[0] == values[1] == values[3] == values[4]


INVALID_GROWTH = """
from pathlib import Path
import sys
import numpy as np

binary = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(binary.parent))
import cosmolike_des_3pcf_interface as compiled

assert Path(compiled.__file__).resolve() == binary
z = np.linspace(0.0, 2.0, 101)
growth = (1.0 + z) ** 0.1
growth[5] = float(sys.argv[2])
compiled.core.initial_setup()
compiled.core.set_growth(z=z, G=growth)
"""


@pytest.mark.parametrize("bad_growth", [0.0, -1.0])
def test_bridge_growth_refuses_nonpositive_values(compiled, bad_growth):
    """The native growth setter must stop before dividing by G <= 0."""
    environment = dict(os.environ)
    u.serial_blas(environment)
    environment["OMP_NUM_THREADS"] = "1"
    result = run_worker(
        args=[sys.executable, "-B", "-c", INVALID_GROWTH,
              compiled.__file__, str(bad_growth)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    message = result.stdout + result.stderr
    assert result.returncode == 1, message
    assert "growth table must be finite with G > 0" in message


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
#include "cosmolike/3pcf/threepcf.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

// Direct C callers can select a reconstruction without the C++
// initializer's automatic sample reload.
void set_source_reconstruction(const int enabled)
{
  Ntable.photoz_histogram_akima = enabled;
  Ntable.random = cosmolike_next_tag();
}

void warm_source(void)
{
  (void) nz_source_photoz(0.1, 0);
}

double source_bound(void)
{
  // Read the installed bound directly. Calling zmax_source_photoz here
  // would warm the spline and could mask a missed update in the bridge.
  return redshift.shear_zdist_zall[RANGE_MAX];
}

uint64_t source_stamp(void)
{
  return redshift.random_shear;
}

int ell_dense(void)
{
  return Ntable.N_ell[NODES_DENSE];
}

int ell_coarse(void)
{
  return Ntable.N_ell[NODES_COARSE];
}

double fpt_fraction(void)
{
  return Ntable.FPT_internal_accuracy_boost;
}

int distance_buckets_match(const int n, const double first_chi)
{
  if (Ntable.chi_nz != n || Ntable.chi_nbucket != 2*n ||
      cosmology.chi_bucket == NULL ||
      cosmology.chi_bucket_min != first_chi) { return 0; }
  for (int b=0; b<Ntable.chi_nbucket; b++) {
    if (cosmology.chi_bucket[b] < 0 ||
        cosmology.chi_bucket[b] > n-2) { return 0; }
  }
  return 1;
}

double inverse_distance(const double chi_mpc_h)
{
  return a_chi(chi_mpc_h/cosmology.coverH0);
}

void select_python_ia_backend(void)
{
  nuisance.IA_code = 1;
  nuisance.random_ia = cosmolike_next_tag();
  nuisance.random_galaxy_bias = cosmolike_next_tag();
}

int ia_backend(void) { return nuisance.IA_code; }
uint64_t ia_stamp(void) { return nuisance.random_ia; }
uint64_t bias_stamp(void) { return nuisance.random_galaxy_bias; }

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
  const int count, // shorter valid prefix of the installed pixel window
  double* output // copied prefix after setter replacement
)
{
  const physics_input_3pcf* input = threepcf_bridge_refresh();
  if (NULL == input
      || NULL == output
      || 2 > count) { return 1; }
  if (count >= input->nwindow) { return 2; }
  threepcf_bridge_set_pixel_window(input->window, count);
  input = threepcf_bridge_refresh();
  if (NULL == input) { return 3; }
  for (int node=0; node<count; node++) { output[node] = input->window[node]; }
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
        ctypes library owner with explicitly declared call signatures.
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
        pointer,
    ]
    owner.resubmit_feedback_view.restype = ctypes.c_int
    owner.resubmit_source_view.restype = ctypes.c_int
    owner.resubmit_prefix_view.restype = ctypes.c_int
    owner.set_source_reconstruction.argtypes = [ctypes.c_int]
    owner.set_source_reconstruction.restype = None
    owner.warm_source.argtypes = []
    owner.warm_source.restype = None
    owner.source_bound.argtypes = []
    owner.source_bound.restype = ctypes.c_double
    owner.source_stamp.argtypes = []
    owner.source_stamp.restype = ctypes.c_uint64
    owner.distance_buckets_match.argtypes = [ctypes.c_int, ctypes.c_double]
    owner.distance_buckets_match.restype = ctypes.c_int
    owner.inverse_distance.argtypes = [ctypes.c_double]
    owner.inverse_distance.restype = ctypes.c_double
    owner.select_python_ia_backend.argtypes = []
    owner.ia_backend.restype = ctypes.c_int
    owner.ia_stamp.restype = ctypes.c_uint64
    owner.bias_stamp.restype = ctypes.c_uint64
    return owner


def test_distance_replacement_rebuilds_inverse_index(compiled, alias_helper):
    """A shorter bridge distance table must replace a_chi's old index."""
    core = compiled.core
    core.initial_setup()
    old_z = np.linspace(0.0, 2.0, 200)
    old_chi = 100.0 + 3000.0 * old_z / (1.0 + old_z)
    core.set_distances(z=old_z, chi=old_chi)
    assert alias_helper.distance_buckets_match(200, old_chi[0])

    z = np.linspace(0.0, 2.0, 50)
    chi = 3000.0 * z / (1.0 + z)
    core.set_distances(z=z, chi=chi)
    assert alias_helper.distance_buckets_match(50, chi[0])
    for i in (1, 12, 25, 48):
        assert alias_helper.inverse_distance(chi[i]) == pytest.approx(
            1.0 / (1.0 + z[i]), rel=2e-14,
        )


def test_ia_backend_reset_refreshes_both_cache_tags(compiled, alias_helper):
    """The bridge's Python-to-C FAST-PT switch invalidates IA and bias."""
    core = compiled.core
    core.initial_setup()
    core.init_IA(ia_model=1, ia_redshift_evolution=3, ia_code=0)
    alias_helper.select_python_ia_backend()
    before_ia = alias_helper.ia_stamp()
    before_bias = alias_helper.bias_stamp()
    core.init_IA(ia_model=1, ia_redshift_evolution=3, ia_code=0)
    assert alias_helper.ia_backend() == 0
    assert alias_helper.ia_stamp() != before_ia
    assert alias_helper.bias_stamp() != before_bias
    after_ia = alias_helper.ia_stamp()
    after_bias = alias_helper.bias_stamp()
    core.init_IA(ia_model=1, ia_redshift_evolution=3, ia_code=0)
    assert alias_helper.ia_stamp() == after_ia
    assert alias_helper.bias_stamp() == after_bias


@pytest.mark.parametrize("entry", ["likelihood", "project", "core"])
@pytest.mark.parametrize("ia_code", [0, 1, -1, -2**31, 2**31 - 1])
def test_ia_backend_selection(compiled, entry, ia_code):
    """Follow the likelihood option to native code and test each direct binding.

    The unsupported backend ends the process. Run each choice in a worker
    so a refusal is observable without terminating the rest of the suite.
    """
    program = """
import sys
sys.path.insert(0, sys.argv[1])
import cosmolike_des_3pcf_interface as ci
entry, code = sys.argv[2], int(sys.argv[3])
if entry == "likelihood":
    from cobaya.likelihoods.des_3pcf.joint_shear import joint_shear
    joint_shear(info={"path": sys.argv[4], "data_file": "des_y3_joint3_sim.dataset",
                      "IA_code": code, "omp_threads": 1})
else:
    ci.initial_setup()
    target = ci.init_IA if entry == "project" else ci.core.init_IA
    target(ia_model=1, ia_redshift_evolution=3, ia_code=code)
print("IA initialization completed")
"""
    result = run_worker(
        args=[sys.executable, "-B", "-c", program,
              str(Path(compiled.__file__).parent), entry, str(ia_code),
              str(u.PROJECT_DIR / "data")],
        capture_output=True, text=True, check=False, timeout=60,
    )
    output = result.stdout + result.stderr
    if 0 == ia_code:
        assert result.returncode == 0, output
        assert "IA initialization completed" in output
    else:
        assert result.returncode == 1, output
        assert "IA initialization completed" not in output
        assert ("3pcf bridge" if entry == "core" else "des_3pcf") in output
        assert "IA_code = 0" in output and "C-FAST-PT" in output


def test_bridge_restores_source_bounds_after_convention_switch(compiled, alias_helper):
    """Reinstalling an unchanged histogram must restore midpoint bounds."""
    core = compiled.core
    core.initial_setup()
    compiled.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
    core.set_source_sample_size(ntomo=1)
    z = np.linspace(0.01, 2.0, 60)
    table = np.column_stack([z, np.exp(-((z - 0.6) / 0.2)**2)])
    core.set_source_sample(nofz=table)
    midpoint_bound = alias_helper.source_bound()

    alias_helper.set_source_reconstruction(1)
    core.set_source_sample(nofz=table)
    alias_helper.warm_source()
    assert alias_helper.source_bound() != midpoint_bound

    alias_helper.set_source_reconstruction(0)
    core.set_source_sample(nofz=table)
    assert alias_helper.source_bound() == midpoint_bound

    # A caller may also use Akima between two bridge installs, returning
    # to the same flags and input data before the next install.
    stamp = alias_helper.source_stamp()
    alias_helper.set_source_reconstruction(1)
    alias_helper.warm_source()
    assert alias_helper.source_bound() != midpoint_bound
    alias_helper.set_source_reconstruction(0)
    core.set_source_sample(nofz=table)
    assert alias_helper.source_bound() == midpoint_bound
    assert alias_helper.source_stamp() == stamp
    core.set_source_sample(nofz=table)
    assert alias_helper.source_stamp() == stamp
    compiled.init_ntable_ell_internal(nell_internal=40)
    core.set_source_sample(nofz=table)
    assert alias_helper.source_stamp() == stamp


# At accuracyboost=0.3 the default configured coarse grid is larger than
# the boosted dense grid if the likelihood installs the former too late.
# Isolate this case because the native initializer exits on invalid counts.
GRID_SAMPLING = """
import ctypes
import math
from pathlib import Path
import sys

binary = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(binary.parent))
import cosmolike_des_3pcf_interface as compiled
from cobaya.likelihoods.des_3pcf.joint_shear import joint_shear

assert Path(compiled.__file__).resolve() == binary
helper = ctypes.CDLL(sys.argv[2])
helper.ell_dense.restype = ctypes.c_int
helper.ell_coarse.restype = ctypes.c_int
helper.fpt_fraction.restype = ctypes.c_double
boost = float(sys.argv[4])
ell = int(sys.argv[5])
fpt = float(sys.argv[6])
compiled.initial_setup()
dense = helper.ell_dense()
likelihood = joint_shear(info={
    "path": sys.argv[3],
    "data_file": "des_y3_joint3_sim.dataset",
    "accuracyboost": boost,
    "ell_internal": ell,
    "fpt_internal_boost": fpt,
    "omp_threads": 1,
})
expected = (math.ceil(dense * boost), math.ceil(ell * boost), fpt * boost)
resolved = (helper.ell_dense(), helper.ell_coarse(), helper.fpt_fraction())
assert resolved == expected, (resolved, expected)

compiled.init_accuracy_boost(accuracy_boost=boost)
repeated = (helper.ell_dense(), helper.ell_coarse(), helper.fpt_fraction())
assert repeated == expected, (repeated, expected)
"""


@pytest.mark.parametrize("boost,ell,fpt", [
    (2.0, 0, 0.4),
    (2.0, 84, 0.4),
    (0.3, 192, 0.5),
    (0.25, 192, 0.5),
])
def test_likelihood_boost_scales_configured_grids(compiled, alias_helper, boost, ell, fpt):
    """Check resolved native counts after initializing and repeating a boost."""
    environment = dict(os.environ)
    u.serial_blas(environment)
    environment["OMP_NUM_THREADS"] = "1"
    result = run_worker(
        args=[sys.executable, "-B", "-c", GRID_SAMPLING,
              compiled.__file__, alias_helper._name, str(u.PROJECT_DIR / "data"),
              str(boost), str(ell), str(fpt)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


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


def test_native_shorter_prefix_survives_replacement(
    compiled,  # extension selected by the test session
    alias_helper,  # compiled C caller that reads the public input structure
):
    """Replace the stored pixel window with its own shorter prefix.

    Changing the count forces reallocation. The retained prefix is still a
    borrowed view of the previous allocation until the setter copies it.
    The line of sight has no such case: its setter takes two scalars.

    Arguments:
        compiled     = extension selected by the test session.
        alias_helper = compiled C caller that reads the public input structure.
    """
    core = u.install_state(compiled=compiled)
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


# threepcf_bridge_refresh (cosmolike/3pcf/threepcf.h) returns the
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
