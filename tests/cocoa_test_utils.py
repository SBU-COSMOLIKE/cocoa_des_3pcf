"""Shared harness for the des_3pcf tests and test drivers.

The test files import everything they share from this module, never from
each other, so a reader always finds the origin of a name in one place.
The focused input modules beside it (toy_inputs.py, theory_inputs.py,
native_inputs.py, likelihood_example.py) stay separate files. The
sections marked (data_vector) carry the shared builders of the
tests/data_vector files.

Public names:
  - paths: TESTS_DIR, PROJECT_DIR, ROOT_DIR, INTERFACE_DIR, CORE_DIR,
    HARNESS_NAME, HARNESS_PATH, CHILD_HARNESS_IMPORT;
  - threads: BLAS_THREAD_VARIABLES, serial_blas;
  - notebooks: notebook_code_cells, notebook_cell, notebook_functions,
    amplitude_reports;
  - controlled inputs: physical_inputs, compact_grid_settings,
    supplied_inputs, baseline_input, paired_input, logarithmic_rule,
    covariance_arguments, pin_inputs;
  - core bridge state: install_bridge, install_alignment, install_state;
  - covariance: joint_precision;
  - covariance inputs: make_covariance_model, model_inputs, base_inputs;
  - BiHalofit comparison inputs: comparison_inputs,
    archived_equation_native_inputs, archived_legacy_variance_tables,
    query_triangles;
  - scripts: script_module;
  - data_vector physical models: base_case, specified_physical_inputs;
  - data_vector transform plans: small_transform_inputs, configuration,
    notebook_view, make_plan, natural, aperture_arguments, plan_and_weights,
    old_route, retained_route, assert_bits;
  - data_vector projection grids: alignment_parameters, source_bins,
    make_model, settings_for_test, make_grid, read_grid, direct_values,
    gravity_scale, physical_puv_knots;
  - data_vector BiHalofit comparisons: retired_matter, evaluate_triangles.

This module imports only the standard library when it loads. Drivers load
it before NumPy so they can set the BLAS thread variables first; every
function that needs NumPy imports it itself.

Every file that uses the harness loads it by path under the module name
"des_3pcf_cocoa_test_utils" and binds it to u:

    u = sys.modules["des_3pcf_cocoa_test_utils"]

A child interpreter started with python -c gets the same binding by
prepending CHILD_HARNESS_IMPORT to its program text. Every Cocoa project
names its harness tests/cocoa_test_utils.py (the file name follows
lsst_y1), so a plain "import cocoa_test_utils" would return whichever
project's copy a Python process imported first; des_3pcf never imports
it under the plain name.
"""

import json
from pathlib import Path
import sys
import types

# ---- paths ------------------------------------------------------------------

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TESTS_DIR.parent
ROOT_DIR = PROJECT_DIR.parents[1]
INTERFACE_DIR = PROJECT_DIR / "interface"
CORE_DIR = ROOT_DIR / "external_modules" / "code" / "cosmolike_core"

HARNESS_NAME = "des_3pcf_cocoa_test_utils"
HARNESS_PATH = TESTS_DIR / "cocoa_test_utils.py"

# Source lines that load this harness in a child interpreter started with
# python -c; they bind it to the name u, as in the test files.
CHILD_HARNESS_IMPORT = f"""
import importlib.util
import sys
sys.path.insert(0, {str(CORE_DIR)!r})
import shared_test_units.worker_process
harness_spec = importlib.util.spec_from_file_location(
    {HARNESS_NAME!r}, {str(HARNESS_PATH)!r})
u = importlib.util.module_from_spec(harness_spec)
sys.modules[{HARNESS_NAME!r}] = u
harness_spec.loader.exec_module(u)
"""

# ---- threads ----------------------------------------------------------------

# Thread-count variables of every linear-algebra (BLAS) library NumPy may
# load. A library reads its variable when it loads, so set them before the
# first NumPy import of the process.
BLAS_THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def serial_blas(environment):
    """Set every BLAS thread variable of environment to one thread.

    Arguments:
      environment = os.environ, or a dictionary for a child process.
    Returns:
      nothing; environment is changed in place.
    """
    for name in BLAS_THREAD_VARIABLES:
        environment[name] = "1"


# ---- notebooks --------------------------------------------------------------

# A notebook cell starting with this line holds only imports, constants
# and definitions; notebook_functions executes exactly those cells.
FUNCTIONS_MARKER = "# Functions of this notebook"


def read_notebook(filename):
    """Return the parsed .ipynb JSON of a project notebook.

    Arguments:
      filename = notebook path relative to the project folder.
    """
    return json.loads((PROJECT_DIR / filename).read_text(encoding="utf-8"))


def code_source(cell):
    """Return a code cell's Python source without IPython magic lines."""
    lines = []
    for line in "".join(cell["source"]).splitlines():
        if not line.startswith("%"):
            lines.append(line)
    return "\n".join(lines)


def notebook_code_cells(filename):
    """Return the source of every code cell of a notebook, in order.

    Arguments:
      filename = notebook path relative to the project folder.
    Returns:
      list of Python source strings; no cell is executed.
    """
    cells = []
    for cell in read_notebook(filename)["cells"]:
        if "code" == cell["cell_type"]:
            cells.append(code_source(cell))
    return cells


def notebook_cell(
    filename,  # notebook path relative to the project folder
    identifier,  # the cell's "id" field in the .ipynb JSON
):
    """Return the source of the code cell with a persistent cell ID.

    Arguments:
      filename   = notebook path relative to the project folder.
      identifier = the cell's "id" field in the .ipynb JSON.
    Raises:
      AssertionError naming the notebook and the missing ID.
    """
    for cell in read_notebook(filename)["cells"]:
        if cell.get("id") != identifier:
            continue
        assert "code" == cell["cell_type"], (
            f"Cell {identifier} of {filename} is not a code cell.")
        return code_source(cell)
    raise AssertionError(f"{filename} has no cell with ID {identifier}.")


def notebook_functions(filename):
    """Execute a notebook's definition cells and return what they define.

    Arguments:
      filename = notebook path relative to the project, for example
                 "EXAMPLE_FEEDBACK_SCENARIOS.ipynb".
    Returns:
      a module holding every name the definition cells define, registered
      in sys.modules (Cobaya looks up a theory class's module by name).
      PROJECT is set beforehand, as the notebook's setup cell sets it.
    Raises:
      ValueError if the notebook has no definition cell.
    """
    notebook = read_notebook(filename)
    name = "notebook_" + Path(filename).stem
    module = types.ModuleType(name)
    module.PROJECT = PROJECT_DIR
    sys.modules[name] = module
    # count = number of definition cells executed; zero means the notebook
    # lost its marker line, which the check below reports.
    count = 0
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        if "code" != cell["cell_type"] or not source.startswith(FUNCTIONS_MARKER):
            continue
        # compile names the cell in any traceback; exec runs it with the
        # module's namespace, so every name it defines lands in the module.
        code = compile(
            source,
            f"{filename}, cell {index}",
            "exec",
        )
        exec(code, module.__dict__)
        count += 1
    if 0 == count:
        raise ValueError(f"{filename} has no cell starting with {FUNCTIONS_MARKER!r}.")
    return module


IA_NOTEBOOK = "notes/intrinsic_alignments/EXAMPLE_FISHER_IA.ipynb"


def amplitude_reports(forecast):
    """Execute the visible amplitude-report cell on a small supplied forecast.

    Arguments:
      forecast = dictionary in the notebook's forecast format (names, fiducial,
                 s8_gradient, errors, information).
    Returns:
      the notebook's amplitude_forecasts entry for this toy forecast.
    """
    import numpy as np
    from cosmolike_notebook_utils import fisher as cnu

    source = notebook_cell(filename=IA_NOTEBOOK, identifier="example-fisher-ia-16")
    namespace = dict(
        np=np,
        cnu=cnu,
        forecasts={"toy": forecast},
    )
    exec(source, namespace)
    return namespace["amplitude_forecasts"]["toy"]


# ---- controlled inputs ------------------------------------------------------


def physical_inputs():
    """Return deterministic h/Mpc, Mpc/h and growth-normalized tables.

    Each source density vanishes at redshift zero. The nonlinear table
    deliberately evolves differently from D squared: this lets a test
    distinguish the source Pnl(k,0) D^2 rule from the optional full table.
    """
    import numpy as np

    k = np.geomspace(
        start=1.0e-5,
        stop=1.0e3,
        num=96,
    )
    redshift = np.linspace(
        start=0.0,
        stop=2.0,
        num=41,
    )
    linear = 2.0e4 * k / (1.0 + (k / 0.15) ** 2) ** 1.8
    nonlinear0 = linear * (1.0 + (k / 0.35) ** 2) ** 0.22
    nonlinear = nonlinear0[None, :] / (1.0 + redshift[:, None]) ** 2.4
    distance = 3000.0 * redshift / (1.0 + 0.35 * redshift)
    jacobian = (1.0 + 0.35 * redshift) ** 2 / 3000.0
    sources = np.empty(shape=(2, redshift.size), dtype=np.float64)
    sources[0] = redshift**2 * np.exp(-(redshift / 0.6) ** 1.5)
    sources[1] = redshift**2 * np.exp(-(redshift / 0.95) ** 1.5)
    return {
        "k": k,
        "p_linear0": linear,
        "z": redshift,
        "p_nonlinear": nonlinear,
        "chi": distance,
        "dz_dchi": jacobian,
        "growth": 1.0 / (1.0 + redshift),
        "sources": sources,
        "omega_m": 0.3,
        "omega_de": 0.7,
        "w0": -1.0,
        "wa": 0.0,
        "ns": 0.965,
        "sigma8": 0.8,
        "los_zmin": 0.005,
        "nlos": 25,
        "kernel_nz": 101,
        "source_readers": True,
        "table_boost": 8,
    }


def compact_grid_settings(reference_mode):
    """Small explicit grids exercise the machinery without a survey run."""
    return {
        "ell_min": 10.0,
        "ell_max": 1.0e5,
        "nr": 8,
        "nu": 9,
        "nv": 8,
        "np": 8,
        "npu_log": 3,
        "npu_linear": 8,
        "nell": 7,
        "npsi": 9,
        "nshape": 18,
        "npsi_log": 3,
        "npsi_linear": 7,
        "nmu_log": 4,
        "nmu_linear": 8,
        "lmax": 4,
        "reference_mode": reference_mode,
        "table_boost": 2,
        "multipole_boost": 2,
    }


def supplied_inputs():
    """Return physical arrays with an explicit background, without fit scalars.

    Returns:
        Fresh model inputs. Omega_m(z) is a controlled constant test table,
        deliberately distinct from the internal w0-wa background formula.
    """
    import numpy as np

    inputs = physical_inputs()
    for name in (
        "omega_de",
        "w0",
        "wa",
        "ns",
    ):
        del inputs[name]
    inputs["omega_m_z"] = np.full(shape=inputs["z"].shape, fill_value=0.3)
    return inputs


def baseline_input(
    *,
    amplitude=7.0,  # positive B normalization in (Mpc/h)^6
    boost=2,  # dense intervals per input interval
    varying=True,  # include known multilinear coordinate dependence when true
    clamp=0,  # explicit boundary policy; zero rejects queries outside the table
    zmax=2.0,  # upper redshift of the analytic bispectrum table
):
    """Return a fresh analytic ln B table in the native coordinate convention.

    Arguments:
        amplitude = positive B normalization in (Mpc/h)^6.
        boost     = dense intervals per input interval.
        varying   = include known multilinear coordinate dependence when true.
        clamp     = explicit boundary policy; zero rejects queries outside the
                    table.

    Returns:
        Dictionary of owned arrays and integer interpolation controls.
    """
    import numpy as np

    redshift = np.linspace(
        start=0.0,
        stop=zmax,
        num=4,
    )
    logk = np.linspace(
        start=-16.0,
        stop=16.0,
        num=5,
    )
    logu = np.linspace(
        start=-40.0,
        stop=0.0,
        num=6,
    )
    shape = np.linspace(
        start=0.0,
        stop=1.0,
        num=4,
    )
    coordinates = np.meshgrid(
        redshift,
        logk,
        logu,
        shape,
        indexing="ij",
    )
    values = np.full(shape=coordinates[0].shape, fill_value=np.log(amplitude))
    if varying:
        values += 0.03 * coordinates[0] + 0.02 * coordinates[1]
        values += 0.01 * coordinates[2] + 0.04 * coordinates[3]
        values += 0.005 * coordinates[0] * coordinates[1]
        values += 0.003 * coordinates[2] * coordinates[3]
    return {
        "z": redshift,
        "logk": logk,
        "logu": logu,
        "v": shape,
        "log_bispectrum": values.ravel(order="C"),
        "boost": boost,
        "clamp": clamp,
    }


def paired_input(
    power=0.8,  # constant feedback-to-baseline power ratio
    bispectrum=0.6,  # constant feedback-to-baseline bispectrum ratio
    boost=2,  # table refinement multiplier for the feedback inputs
):
    """Specify independent constant ratios over a broad explicit clamped domain."""
    import numpy as np
    from theory.bacco_bispectrum.response import FeedbackPair

    z = np.linspace(
        0.0,
        2.0,
        4,
    )
    logk = np.linspace(
        -12.0,
        12.0,
        4,
    )
    logu = np.linspace(
        -12.0,
        0.0,
        4,
    )
    v = np.linspace(
        0.0,
        1.0,
        4,
    )
    return FeedbackPair(
        z=z,
        logk=logk,
        logu=logu,
        v=v,
        log_power=np.full(shape=(4, 4), fill_value=np.log(power)),
        log_bispectrum=np.full(shape=(
            4,
            4,
            4,
            4,
        ), fill_value=np.log(bispectrum)),
        metadata={
            "name": "independent constant response test",
            "source_url": "analytic constant ratios; no hydro calibration",
            "matter_field": "total",
            "cosmology_dependence": "fixed_ratio",
            "ia_response": "nla_only",
            "amplitude_model": "log_response",
            "domain": "clamp",
        },
        boost=boost,
    )


def logarithmic_rule(
    lower,  # positive lower integration bound
    upper,  # positive upper integration bound
    count,  # order of the Gauss-Legendre integration rule
):
    """Return positive nodes and weights for an integral over dx.

    A Gauss-Legendre rule is constructed in ln(x). Multiplication by x
    converts its weights into dx; the C routines add no such Jacobian.
    """
    import numpy as np
    from numpy.polynomial.legendre import leggauss

    nodes, weights = leggauss(deg=count)
    half = 0.5 * np.log(upper / lower)
    center = 0.5 * np.log(upper * lower)
    values = np.exp(center + half * nodes)
    return values, weights * half * values


def covariance_arguments():
    """Return a small full-aperture/xi request, with each grid named.

    Fields zero and one are apertures in source bins zero and one. Fields
    two and three are unfiltered shear in those bins. The rows are Map3,
    xi+, xi-, and Map2. The wider profile grid encloses both displaced xi
    endpoints even at the largest halo-offset integration node.
    """
    import numpy as np

    ell, dell = logarithmic_rule(
        lower=10.0,
        upper=8000.0,
        count=8,
    )
    window, dwindow = logarithmic_rule(
        lower=0.02,
        upper=300.0,
        count=28,
    )
    radius, dr = logarithmic_rule(
        lower=1.0e-6,
        upper=0.03,
        count=32,
    )
    wave, dwave = logarithmic_rule(
        lower=1.0e-5,
        upper=500.0,
        count=192,
    )
    mass, dmass = logarithmic_rule(
        lower=1.0e11,
        upper=2.0e14,
        count=3,
    )
    nangle = 8
    angle = (np.arange(nangle) + 0.5) * (2.0 * np.pi / nangle)
    theta = np.zeros(shape=(4, 2), dtype=np.float64)
    theta[1:3] = [0.002, 0.003]
    theta_weight = np.zeros_like(theta)
    theta_weight[1:3] = [0.25, 0.75]
    return {
        "ell": ell,
        "dell": dell,
        "window_ell": window,
        "window_dell": dwindow,
        "phi": angle,
        "dphi": np.full(shape=nangle, fill_value=2.0 * np.pi / nangle),
        "radius": radius,
        "dr": dr,
        "profile_radius": np.concatenate(([0.0], np.geomspace(
            1.0e-7,
            0.04,
            96,
        ))),
        "k": wave,
        "dk": dwave,
        "mass": mass,
        "dmass": dmass,
        "field_source": np.asarray([
            0,
            1,
            0,
            1,
        ], dtype=np.int32),
        "field_radius": np.asarray([
            0.002,
            0.003,
            0.0,
            0.0,
        ]),
        "row_kind": np.asarray([
            1,
            2,
            3,
            0,
        ], dtype=np.int32),
        "row_fields": np.asarray(
            [
                [
                    0,
                    0,
                    1,
                ],
                [
                    2,
                    3,
                    0,
                ],
                [
                    2,
                    3,
                    0,
                ],
                [
                    0,
                    1,
                    0,
                ],
            ],
            dtype=np.int32,
        ),
        "theta": theta,
        "theta_weight": theta_weight,
        "noise": np.diag([2.0e-9, 3.0e-9]),
        "area": 0.2,
        "center_window": 1,
        "large_area": 1,
        "estimator": 0,
        "ia_model": 0,
        "st_a": 0.707,
        "st_p": 0.3,
        "st_norm": 0.3222,
        "delta_c": 1.686,
        "collapse_model": 0,
        "profile_upsample": 8,
        "concentration_a": 10.14,
        "concentration_b": -0.081,
        "concentration_c": -1.01,
        "concentration_pivot": 2.0e12,
        "baryon_strength": 0.0,
    }


def pin_inputs(
    path,  # output archive for the pinned numerical inputs
    dictionaries,  # named arrays and settings to preserve for the comparison
    numpy,  # imported NumPy module used for array operations
):
    """Save and reload inputs, preserving scalar/array distinctions."""
    saved = {}
    for group, mapping in dictionaries.items():
        for name, value in mapping.items():
            saved[group + "__" + name] = value
    numpy.savez(file=path, **saved)
    restored = {}
    with numpy.load(file=path, allow_pickle=False) as loaded:
        for group, mapping in dictionaries.items():
            restored[group] = {}
            for name, value in mapping.items():
                array = loaded[group + "__" + name]
                if numpy.isscalar(value):
                    restored[group][name] = array.item()
                else:
                    restored[group][name] = array.copy()
    return restored


# ---- core bridge state ------------------------------------------------------


def install_bridge(
    *,
    compiled,  # current compiled extension
    inputs,  # physical_inputs dictionary
    install_scalars,  # install legacy fit parameters only when requested
):
    """Install small controlled arrays in core structs, without building a model.

    Arguments:
        compiled        = current compiled extension.
        inputs          = physical_inputs dictionary.
        install_scalars = install legacy fit parameters only when requested.

    Returns:
        Nothing. Replaces the process-global core state after initial_setup.
    """
    import numpy as np

    core = compiled.core
    core.initial_setup()
    core.set_cosmological_parameters(
        omega_matter=0.3,
        omega_baryon=0.05,
        hubble=70.0,
        omega_nu_h2=0.0,
    )
    logarithmic_wave = np.log10(inputs["k"])
    linear = inputs["growth"][:, None]**2 * inputs["p_linear0"][None, :]
    core.set_linear_power_spectrum(
        log10k=logarithmic_wave,
        z=inputs["z"],
        lnP=np.log(linear).ravel(order="F"),
    )
    core.set_non_linear_power_spectrum(
        log10k=logarithmic_wave,
        z=inputs["z"],
        lnP=np.log(inputs["p_nonlinear"]).ravel(order="F"),
    )
    core.set_distances(z=inputs["z"], chi=inputs["chi"])
    core.set_growth(z=inputs["z"], G=(1.0 + inputs["z"]) * inputs["growth"])
    core.set_source_sample_size(ntomo=2)
    source_columns = np.column_stack((inputs["z"], inputs["sources"].T))
    core.set_source_sample(nofz=np.ascontiguousarray(source_columns))
    core.set_nuisance_shear_photoz(bias=np.zeros(shape=2))
    core.set_los(
        los_zmin=inputs["los_zmin"],
        nlos=inputs["nlos"],
    )
    core.set_resolution(
        kernel_nz=101,
        source_readers=1,
        table_boost=8,
    )
    if install_scalars:
        core.set_scalars(
            ns=0.965,
            sigma8=0.8,
            w0=-1.0,
            wa=0.0,
        )


def install_alignment(
    *,
    core,  # compiled module's process-global core bindings
    changed=None,  # coefficient name to increase by 0.15, or None
    linear_only=False,  # set quadratic and counterterm coefficients to zero
):
    """Install nonzero power-law intrinsic alignments.

    Every coefficient has a nonzero effect in the chosen test. Changing one
    coefficient therefore tests fresh physics as well as Python identity.

    Arguments:
        core        = compiled module's process-global core bindings.
        changed     = coefficient name to increase by 0.15, or None.
        linear_only = set quadratic and counterterm coefficients to zero.
    Returns:
        None. Updates the process-global intrinsic-alignment state.
    """
    import numpy as np

    values = {
        "a1": 0.4,
        "eta1": -0.2,
        "a2": 0.7,
        "eta2": 0.3,
        "bta": 0.9,
        "ct": 0.2,
    }
    if linear_only:
        values["a2"] = 0.0
        values["bta"] = 0.0
        values["ct"] = 0.0
    if changed is not None:
        values[changed] += 0.15
    core.init_IA(ia_model=1, ia_redshift_evolution=3, ia_code=0)
    core.set_nuisance_ia(
        A1=np.array(object=[values["a1"], values["eta1"]]),
        A2=np.array(object=[values["a2"], values["eta2"]]),
        B_TA=np.array(object=[values["bta"], 0.0]),
    )
    core.set_nuisance_ia_ct(ct=values["ct"])


def install_state(
    *,
    compiled,  # extension selected by the test session
    supplied=False,  # use a constant rather than varying analytic B table
):
    """Install a controlled background and absolute B.

    A complete state prevents reuse from an earlier test from hiding a missing
    dependency. The constant supplied bispectrum tests ownership rather than
    the accuracy of an empirical matter model.

    Arguments:
        compiled = extension selected by the test session.
        supplied = use a constant rather than varying analytic B table.
    Returns:
        The core binding after replacing its process-global input state.
    """
    import numpy as np

    inputs = physical_inputs()
    install_bridge(
        compiled=compiled,
        inputs=inputs,
        install_scalars=True,
    )
    core = compiled.core
    core.set_baseline_bispectrum(
        baseline=baseline_input(varying=not supplied),
        omega_m_z=np.full(shape=inputs["z"].shape, fill_value=0.3),
        sigma8=0.8,
    )
    install_alignment(core=core)
    return core


# ---- covariance -------------------------------------------------------------


def joint_precision(covariance):
    """Invert a joint covariance whose rows carry very different units.

    Arguments:
      covariance = the masked, compressed joint covariance, for example
                   ci.get_joint_covariance().
    Returns:
      precision = its inverse, exactly symmetric.
    Raises:
      ValueError if the covariance is asymmetric or has a non-positive
      diagonal entry.
    """
    import numpy as np
    from cosmolike_notebook_utils.fisher import symmetric_matrix

    covariance = symmetric_matrix(covariance, name="Joint covariance")
    # Xi and Map3 carry very different units. Remove those units before
    # solving; otherwise raw inversion can amplify floating-point asymmetry.
    diagonal = np.diag(covariance)
    if np.any(0.0 >= diagonal):
        raise ValueError("Joint covariance must have positive diagonal entries.")
    scale = np.sqrt(diagonal)
    correlation = covariance / np.outer(scale, scale)
    factor = np.linalg.cholesky(correlation)
    inverse_factor = np.linalg.solve(factor, np.eye(len(factor)))
    # If R=L L^T, then R^{-1}=L^{-T} L^{-1}. This Gram product computes
    # both triangles from the same factors and preserves their symmetry.
    return (inverse_factor.T @ inverse_factor) / np.outer(scale, scale)


# ---- covariance inputs ------------------------------------------------------


def make_covariance_model(compiled):
    """Construct a smooth test cosmology with two different source samples."""
    import numpy as np
    from theory.bihalofit.variance import reference_physics_model

    wave = np.geomspace(
        start=1.0e-5,
        stop=1.0e3,
        num=96,
    )
    redshift = np.linspace(
        start=0.0,
        stop=2.0,
        num=41,
    )
    linear = 2.0e4 * wave / (1.0 + (wave / 0.15) ** 2) ** 1.8
    nonlinear0 = linear * (1.0 + (wave / 0.35) ** 2) ** 0.22
    nonlinear = nonlinear0[None, :] / (1.0 + redshift[:, None]) ** 2.4
    sources = np.empty(shape=(2, redshift.size), dtype=np.float64)
    sources[0] = redshift**2 * np.exp(-(redshift / 0.6) ** 1.5)
    sources[1] = redshift**2 * np.exp(-(redshift / 0.95) ** 1.5)
    factory = compiled.PhysicsModel
    return reference_physics_model(
        factory=factory,
        k=wave,
        p_linear0=linear,
        z=redshift,
        p_nonlinear=nonlinear,
        chi=3000.0 * redshift / (1.0 + 0.35 * redshift),
        dz_dchi=(1.0 + 0.35 * redshift) ** 2 / 3000.0,
        growth=1.0 / (1.0 + redshift),
        sources=sources,
        omega_m=0.3,
        omega_de=0.7,
        w0=-1.0,
        wa=0.0,
        ns=0.965,
        sigma8=0.8,
        los_zmin=0.15,
        nlos=4,
        kernel_nz=101,
    )


def model_inputs(version):
    """Return one of two models for covariance A/B comparisons.

    Arguments:
      version = "a" or "b"; the two differ in cosmology, source count and
                preparation sizes, so reusing any part of one for the other is
                detectable.
    """
    import numpy as np

    alternate = "b" == version
    wave = np.geomspace(
        1.0e-5,
        1000.0,
        72 if alternate else 64,
    )
    z = np.linspace(
        0.0,
        2.0,
        29 if alternate else 25,
    )
    linear = (2.3e4 if alternate else 2.0e4) * wave
    linear /= (1.0 + (wave / 0.15) ** 2) ** 1.8
    nonlinear = linear * (1.0 + (wave / 0.35) ** 2) ** 0.22
    sources = np.asarray(
        [
            z**2 * np.exp(-(z / scale) ** 1.5)
            for scale in ([
                0.55,
                0.85,
                1.1,
            ] if alternate else [0.6, 0.95])
        ],
    )
    omega_m = 0.32 if alternate else 0.3
    return {
        "k": wave,
        "p_linear0": linear,
        "z": z,
        "p_nonlinear": nonlinear[None, :] / (1.0 + z[:, None]) ** 2.4,
        "chi": 3000.0 * z / (1.0 + 0.35 * z),
        "dz_dchi": (1.0 + 0.35 * z) ** 2 / 3000.0,
        "growth": 1.0 / (1.0 + z),
        "sources": sources,
        "omega_m": omega_m,
        "omega_de": 1.0 - omega_m,
        "w0": -1.0,
        "wa": 0.0,
        "ns": 0.965,
        "sigma8": 0.82 if alternate else 0.8,
        "los_zmin": 0.2,
        "nlos": 4 if alternate else 3,
        "kernel_nz": 81 if alternate else 65,
    }


def base_inputs(size="base"):
    """Build a joint request whose dimensions can grow and shrink together.

    Every additional field in the larger request is used by an added row.
    The smaller request retains both an aperture and a shear observable.
    Theta nodes have normalized uniform-area weights within explicit edges.
    """
    import numpy as np
    from numpy.polynomial.legendre import leggauss

    sizes = {
        "base": (
            5,
            8,
            8,
            18,
            2,
            5,
            2,
            96,
        ),
        "grow": (
            7,
            11,
            12,
            26,
            3,
            7,
            3,
            112,
        ),
        "shrink": (
            4,
            6,
            6,
            12,
            1,
            3,
            1,
            80,
        ),
    }
    (
        nl,
        nw,
        nr,
        npf,
        nm,
        na,
        nt,
        nk,
    ) = sizes[size]
    ell, dell = logarithmic_rule(
        12.0,
        2400.0,
        nl,
    )
    window, dwindow = logarithmic_rule(
        0.03,
        700.0,
        nw,
    )
    radius, dr = logarithmic_rule(
        1.0e-6,
        0.015,
        nr,
    )
    wave, dwave = logarithmic_rule(
        1.0e-5,
        500.0,
        nk,
    )
    mass, dmass = logarithmic_rule(
        1.0e11,
        1.0e14,
        nm,
    )
    phi = (np.arange(na) + 0.37) * (2.0 * np.pi / na)
    sources = [
        0,
        1,
        0,
        1,
    ]
    radii = [
        0.002,
        0.003,
        0.0,
        0.0,
    ]
    kinds = [
        1,
        2,
        3,
        0,
    ]
    fields = [
        [
            0,
            0,
            1,
        ],
        [
            2,
            3,
            0,
        ],
        [
            2,
            3,
            0,
        ],
        [
            0,
            1,
            0,
        ],
    ]
    if "grow" == size:
        sources += [0, 1]
        radii += [0.003, 0.002]
        kinds += [1, 2]
        fields += [[
            5,
            4,
            0,
        ], [
            2,
            2,
            0,
        ]]
    elif "shrink" == size:
        sources = [
            0,
            1,
            0,
        ]
        radii = [
            0.002,
            0.003,
            0.0,
        ]
        kinds = [
            1,
            2,
            0,
        ]
        fields = [
            [
                0,
                0,
                1,
            ],
            [
                2,
                2,
                0,
            ],
            [
                0,
                1,
                0,
            ],
        ]
    theta = np.zeros(shape=(len(kinds), nt))
    theta_weight = np.zeros_like(theta)
    edges = np.zeros(shape=(len(kinds), 2))
    nodes, weights = leggauss(deg=nt)
    for row, kind in enumerate(kinds):
        if 2 <= kind:
            edges[row] = [0.0015, 0.0035]
            theta[row] = 0.0025 + 0.001 * nodes
            theta_weight[row] = weights * theta[row]
            theta_weight[row] /= np.sum(theta_weight[row])
    return {
        "ell": ell,
        "dell": dell,
        "window_ell": window,
        "window_dell": dwindow,
        "phi": phi,
        "dphi": np.full(shape=na, fill_value=2.0 * np.pi / na),
        "radius": radius,
        "dr": dr,
        "profile_radius": np.concatenate(([0.0], np.geomspace(
            1.0e-7,
            0.05,
            npf,
        ))),
        "profile_upsample": 3,
        "k": wave,
        "dk": dwave,
        "mass": mass,
        "dmass": dmass,
        "field_source": np.asarray(sources, dtype=np.int32),
        "field_radius": np.asarray(radii, dtype=np.float64),
        "row_kind": np.asarray(kinds, dtype=np.int32),
        "row_fields": np.asarray(fields, dtype=np.int32),
        "theta": theta,
        "theta_weight": theta_weight,
        "theta_edges": edges,
        "noise": np.diag([2.0e-9, 3.0e-9]),
        "area": 1.0e-5,
        "center_window": 1,
        "large_area": 1,
        "noise_mode": 0,
        "estimator": 0,
        "ia_model": 0,
        "st_a": 0.707,
        "st_p": 0.3,
        "st_norm": 0.3222,
        "delta_c": 1.686,
        "collapse_model": 0,
        "concentration_a": 10.14,
        "concentration_b": -0.081,
        "concentration_c": -1.01,
        "concentration_pivot": 2.0e12,
        "baryon_strength": 0.0,
    }


# ---- BiHalofit comparison inputs --------------------------------------------


def _archived_bihalofit_inputs():
    """Read the existing manifest-authenticated Mac physical input arrays.

    The import stays here, not at module load: drivers import this harness
    before NumPy so they can set BLAS thread variables first.
    """
    import hashlib
    import numpy as np

    directory = TESTS_DIR / "data_vector/reference_bihalofit"
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / "frozen_inputs.npz"
    record = manifest["files"][path.name]
    assert path.stat().st_size == record["size_bytes"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    groups = {"native": {}, "supplied": {}}
    with np.load(file=path, allow_pickle=False) as saved:
        for key in saved.files:
            group, separator, name = key.partition("__")
            if separator and group in groups:
                value = saved[key]
                groups[group][name] = value.item() if value.ndim == 0 else value.copy()
    return groups


def archived_equation_native_inputs(generated):
    """Use exact original equation inputs while checking the live generator.

    The retired-C equation cases replace only their declared fit controls
    after this call. Every archived per-field hash is still checked by the
    owning test against reference_retired_c_bihalofit.json.
    """
    import numpy as np

    pinned = _archived_bihalofit_inputs()["native"]
    assert set(pinned) == set(generated)
    for name, current in generated.items():
        old = pinned[name]
        if isinstance(current, np.ndarray):
            assert isinstance(old, np.ndarray)
            assert current.shape == old.shape and current.dtype == old.dtype, name
            np.testing.assert_allclose(current, old, rtol=5.0e-14,
                                       atol=0.0, err_msg=f"generated {name}")
        elif name not in ("source_readers", "fit_nz", "table_boost",
                          "los_zmin", "nlos"):
            assert current == old, name
    return pinned


def archived_legacy_variance_tables(generated):
    """Rebuild the legacy toy table from exact saved Mac physical inputs.

    The toy's nonlinear power is P(k,0)/(1+z)^2, unlike the frozen four-row
    fixture's nonlinear table. Evaluate its binary64 operations in the
    original add/multiply/divide order, independent of NumPy vector loops.
    The caller checks every legacy archive hash before fitting.
    """
    import numpy as np

    groups = _archived_bihalofit_inputs()
    native = groups["native"]
    supplied = groups["supplied"]
    fixed = {}
    names = ("k", "p_linear0", "z", "chi", "dz_dchi", "growth",
             "sources", "omega_m", "omega_de", "w0", "wa", "ns", "sigma8")
    assert set(generated) == set(names) | {
        "p_nonlinear", "omega_m_z", "los_zmin", "nlos"
    }
    for name in names:
        old = native[name]
        current = generated[name]
        if isinstance(current, np.ndarray):
            assert isinstance(old, np.ndarray)
            assert current.shape == old.shape and current.dtype == old.dtype, name
            np.testing.assert_allclose(current, old, rtol=5.0e-14,
                                       atol=0.0, err_msg=f"generated {name}")
            fixed[name] = old.copy()
        else:
            assert current == old, name
            fixed[name] = old
    fixed["los_zmin"] = generated["los_zmin"]
    fixed["nlos"] = generated["nlos"]
    np.testing.assert_array_equal(supplied["omega_m_redshift"], fixed["z"])
    omega = supplied["omega_m_z"]
    np.testing.assert_allclose(generated["omega_m_z"], omega,
                               rtol=5.0e-14, atol=0.0,
                               err_msg="generated omega_m_z")
    fixed["omega_m_z"] = omega.copy()
    power = np.empty((fixed["z"].size, fixed["k"].size), dtype=np.float64)
    for row, redshift in enumerate(fixed["z"]):
        denominator = 1.0 + float(redshift)
        denominator = denominator*denominator
        for column, amplitude in enumerate(fixed["p_linear0"]):
            power[row, column] = float(amplitude)/denominator
    np.testing.assert_allclose(generated["p_nonlinear"], power,
                               rtol=5.0e-14, atol=0.0,
                               err_msg="generated p_nonlinear")
    fixed["p_nonlinear"] = power
    return fixed


def comparison_inputs(
    source_readers=False,  # upstream spline readers used for the independent comparison
    fit_nz=33,  # number of redshift nodes for the BiHalofit fit
):
    """Supply legacy Omega_m samples only for an identified equation test."""
    from theory.bihalofit.model import fit_redshifts

    native = physical_inputs()
    native["source_readers"] = source_readers
    native["fit_nz"] = fit_nz
    anchor = fit_redshifts(
        zmax=native["z"][-1],
        fit_nz=fit_nz,
        source_readers=source_readers,
    )
    # This is a comparison fixture, not the provider implementation. Choosing
    # identical old background values isolates the numerical equation port.
    matter = native["omega_m"] * (1.0 + anchor)**3
    omega = matter / (matter + native["omega_de"])
    supplied = {}
    for name in (
        "k",
        "p_linear0",
        "z",
        "growth",
        "ns",
        "sigma8",
    ):
        supplied[name] = native[name]
    supplied["omega_m_redshift"] = anchor
    supplied["omega_m_z"] = omega
    return native, supplied


def query_triangles():
    """Include unequal, flattened and strongly squeezed physical triangles."""
    import numpy as np

    sides = np.asarray(
        [
            [
                0.03,
                0.04,
                0.05,
            ],
            [
                0.17,
                0.11,
                0.23,
            ],
            [
                0.8,
                1.3,
                1.8,
            ],
            [
                2.0,
                2.3,
                4.1,
            ],
            [
                0.02,
                1.0,
                1.01,
            ],
            [
                6.0,
                9.0,
                11.0,
            ],
            [
                1.0e-10,
                1.0,
                1.0,
            ],
            [
                0.1,
                0.2,
                0.3,
            ],
        ],
        dtype=np.float64,
    )
    redshift = np.asarray([
        0.0,
        0.15,
        0.4,
        0.8,
        1.2,
        1.9,
        0.6,
        2.0,
    ])
    return sides, redshift


# ---- scripts ----------------------------------------------------------------


def script_module(name):
    """Import a program of the project's scripts/ folder as a module.

    The import runs the script's module-level code only; its main() runs
    when the script is started from the command line, never here. The
    scripts import each other by plain name, so scripts/ goes on sys.path.

    Arguments:
      name = module name, for example "measure_full_joint_mpi".
    Returns:
      the imported module.
    """
    import importlib

    folder = str(PROJECT_DIR / "scripts")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(name)


# ---- physical-model inputs (data_vector) ------------------------------------


def base_case():
    """Return the baseline specification of the setting-sequence tests.

    One dictionary holds the physical table sizes, the IA query and the
    transform grid. Every count is small enough for a fast test while
    every calculation stage stays active, so a changed setting cannot
    hide behind a stage that never ran.
    """
    return {
        "label": "baseline",
        "physical": {
            "nk": 32,
            "nz": 13,
            "nlos": 7,
            "nbin": 2,
            "kernel_nz": 9,
            "fit_nz": 9,
            "table_boost": 2,
            "source_readers": False,
            "variant": "baseline",
        },
        "ia": {
            "a1": 0.3,
            "eta1": 0.2,
            "a2": 0.5,
            "eta2": -0.3,
            "bta": 0.4,
            "ct": 0.2,
            "fb": 0.0,
            "power_mode": 1,
            "ct_mode": 0,
            "suppress_only": 0,
        },
        "grid": {
            "ell_min": 1.0,
            "ell_max": 1.0e5,
            "epmu": 1.0e-7,
            "nr": 5,
            "nu": 5,
            "nv": 5,
            "np": 5,
            "nshape": 9,
            "npu_log": 2,
            "npu_linear": 4,
            "nell": 5,
            "npsi": 7,
            "npsi_log": 2,
            "npsi_linear": 5,
            "nmu_log": 2,
            "nmu_linear": 5,
            "lmax": 3,
            "reference_mode": 0,
            "table_boost": 2,
            "multipole_boost": 2,
            "prepare_multipoles": 1,
        },
        "bins": None,
        "threads": 1,
        "mutate": False,
    }


def specified_physical_inputs(specification):
    """Return smooth test tables in the model's declared h-based units.

    Individual table perturbations test input identity; they are not a
    replacement cosmological prediction. Every source still vanishes at
    z=0, every grid stays ordered, and the background scalars remain flat.
    """
    import numpy as np

    k = np.geomspace(
        start=1.0e-5,
        stop=1.0e3,
        num=specification["nk"],
    )
    z = np.linspace(
        start=0.0,
        stop=2.0,
        num=specification["nz"],
    )
    linear = 2.0e4 * k / (1.0 + (k / 0.15)**2)**1.8
    nonlinear = (linear[None, :] * (1.0 + (k[None, :] / 0.35)**2)**0.22
                 / (1.0 + z[:, None])**2.4)
    sources = np.empty(shape=(specification["nbin"], z.size))
    for source in range(specification["nbin"]):
        sources[source] = z**2 * np.exp(-(z / (0.55 + 0.3 * source))**1.5)
    inputs = {
        "k": k,
        "p_linear0": linear,
        "z": z,
        "p_nonlinear": nonlinear,
        "chi": 3000.0 * z / (1.0 + 0.35 * z),
        "dz_dchi": (1.0 + 0.35 * z)**2 / 3000.0,
        "growth": 1.0 / (1.0 + z),
        "sources": sources,
        "omega_m": 0.3,
        "omega_de": 0.7,
        "w0": -1.0,
        "wa": 0.0,
        "ns": 0.965,
        "sigma8": 0.8,
        "los_zmin": 0.02,
        "nlos": specification["nlos"],
        "kernel_nz": specification["kernel_nz"],
        "fit_nz": specification["fit_nz"],
        "table_boost": specification["table_boost"],
        "source_readers": specification["source_readers"],
    }
    variant = specification["variant"]
    if "k" == variant:
        # Cocoa changes the bounds or count of a uniform log-k grid.
        # Move both endpoints at fixed count to test coordinate invalidation.
        log10k = np.linspace(
            start=np.log10(k[0] * 1.03),
            stop=np.log10(k[-1] * 1.07),
            num=k.size,
        )
        inputs["k"] = 10.0**log10k
    elif "z" == variant:
        # Vary the spacing on two uniform pieces while preserving zero,
        # the upper endpoint and the total count, as Cocoa producers do.
        split = z.size // 2
        low_z = np.linspace(
            start=0.0,
            stop=0.8,
            num=split + 1,
        )
        high_z = np.linspace(
            start=0.8,
            stop=z[-1],
            num=z.size - split,
        )
        inputs["z"] = np.concatenate((low_z, high_z[1:]))
    elif "linear" == variant:
        inputs["p_linear0"] *= 1.0 + 0.12 * np.tanh(np.log(k / 0.2))
    elif "nonlinear" == variant:
        inputs["p_nonlinear"] *= 1.0 + 0.1 / (1.0 + (k[None, :] / 0.4)**2)
    elif "distance" == variant:
        inputs["chi"] *= 1.04
        inputs["dz_dchi"] /= 1.04
    elif "jacobian" == variant:
        inputs["dz_dchi"] *= 1.0 + 0.06 * z
    elif "growth" == variant:
        inputs["growth"] /= (1.0 + z)**0.12
    elif "sources" == variant:
        inputs["sources"] *= 1.0 + 0.2 * z[None, :]
    elif "source_order" == variant:
        inputs["sources"] = sources[::-1].copy()
    elif "cosmology" == variant:
        inputs.update(
            omega_m=0.31,
            omega_de=0.69,
            w0=-0.9,
            wa=0.1,
            ns=0.98,
            sigma8=0.83,
        )
    return inputs


# ---- transform plans (data_vector) ------------------------------------------


def small_transform_inputs():
    """Return a finite asymmetric multipole table and small output grid."""
    import numpy as np

    ell = np.geomspace(
        start=0.03,
        stop=30.0,
        num=24,
    )
    phi = np.array([
        0.4,
        1.1,
        2.5,
    ])
    indices = np.array([
        7,
        11,
        15,
    ], dtype=np.int32)
    multipoles = np.zeros((
        4,
        ell.size,
        ell.size,
    ))
    for degree in range(4):
        multipoles[degree] = (-0.2) ** degree * np.exp(
            -0.4 * ell[:, None] - 0.2 * ell[None, :],
        )
    return (
        ell,
        phi,
        indices,
        multipoles,
    )


def configuration(case):
    """Return one declared transform geometry and the output it must affect.

    Each named scalar change is made relative to the same baseline. The
    large and small cases change allocation dimensions in opposite
    directions. No result-dependent refinement occurs in this test.

    Returns:
      (settings, reach): the settings dictionary of the case, and the
      name of the output family the change must be visible in ("real"
      for the transform output itself, or the weights, samples, Bessel
      or coupling tables).
    """
    values = {
        "nell": 12,
        "lmax": 3,
        "mmax": 3,
        "indices": [
            2,
            5,
            8,
        ],
        "phi": [
            0.43,
            1.11,
            2.03,
        ],
        "ell_scale": 1.0,
        "nu1": 1.01,
        "nu2": 1.01,
        "xy": 1.0,
        "dlnt": 0.09,
        "padding": 0,
        "window": True,
        "window_width": 0.5,
        "npsi": 12,
        "dphi": 0.0,
        "projection": "centroid",
        "convention": "fastnc",
        "ordered_legs": True,
        "nfilter": 3,
        "nsample": 2,
        "filter_scale": 1.0,
        "order1": 2,
        "order2": 3,
        "query_shift": 0.0,
        "threads": 1,
    }
    changes = {
        "baseline": {},
        "grow": {
            "nell": 24,
            "lmax": 5,
            "mmax": 6,
            "indices": [
                2,
                7,
                12,
                16,
            ],
            "phi": [
                0.3,
                0.7,
                1.1,
                1.5,
                2.1,
            ],
            "padding": 4,
            "nfilter": 4,
            "nsample": 3,
            "order1": 6,
            "order2": 7,
            "threads": 2,
        },
        "shrink": {
            "nell": 8,
            "lmax": 0,
            "mmax": 0,
            "indices": [3],
            "phi": [0.8],
            "npsi": 0,
            "nfilter": 1,
            "nsample": 1,
            "order1": 0,
            "order2": 0,
        },
        "ell_values": {"ell_scale": 1.17},
        "selected_values": {"indices": [
            1,
            4,
            7,
        ]},
        "selected_count": {"indices": [2, 7]},
        "phi_values": {"phi": [
            0.51,
            1.23,
            2.11,
        ]},
        "nu1": {"nu1": 0.81},
        "nu2": {"nu2": 1.34},
        "xy": {"xy": 1.23},
        "dlnt": {"dlnt": 0.15},
        "padding": {"padding": 2},
        "window": {"window": False},
        "window_width": {"window_width": 0.8},
        "npsi": {"npsi": 0},
        "dphi": {"dphi": 0.2},
        "projection": {"projection": "centroid_main"},
        "x_projection": {"projection": "X"},
        "convention": {"convention": "treecorr"},
        "ordered_legs": {"ordered_legs": False},
        "legendre_count": {"lmax": 5},
        "angular_count": {"mmax": 5},
        "filters": {"filter_scale": 1.1},
        "filter_count": {"nfilter": 4},
        "sample_count": {"nsample": 3},
        "bessel_orders": {"order1": 5, "order2": 4},
        "coupling_queries": {"query_shift": 0.04},
    }
    values.update(changes[case])
    reach = "real"
    if case in ("filters", "filter_count"):
        reach = "weights_real"
    elif "sample_count" == case:
        reach = "samples"
    elif "bessel_orders" == case:
        reach = "bessel"
    elif "coupling_queries" == case:
        reach = "coupling"
    return values, reach


def notebook_view(values):
    """Create a read-only strided view with the same numerical axis order.

    The notebook route must accept arrays that are neither writable nor
    contiguous (a view every second element of a larger buffer). Passing
    this view proves the route copies what it needs instead of borrowing
    the caller's memory.
    """
    import numpy as np

    shape = list(values.shape)
    shape[-1] *= 2
    storage = np.empty(shape, dtype=values.dtype)
    view = storage[..., ::2]
    view[...] = values
    view.setflags(write=False)
    return view


def make_plan(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    settings,  # numerical settings used to prepare this calculation
):
    """Construct an owned plan and retain its caller's mutable arguments."""
    import numpy as np

    ell = np.geomspace(
        start=20.0,
        stop=2000.0,
        num=settings["nell"],
    )
    ell *= settings["ell_scale"]
    arguments = {
        "ell": ell,
        "phi": np.asarray(settings["phi"], dtype=np.float64),
        "indices": np.asarray(settings["indices"], dtype=np.int32),
    }
    for name in (
        "lmax",
        "mmax",
        "nu1",
        "nu2",
        "xy",
        "dlnt",
        "padding",
        "window",
        "window_width",
        "npsi",
        "dphi",
        "projection",
        "convention",
        "ordered_legs",
    ):
        arguments[name] = settings[name]
    if "aperture_method" in settings:
        arguments["aperture_method"] = settings["aperture_method"]
    compiled.set_omp_threads(nthreads=settings["threads"])
    plan = compiled.production.TransformPlan(**arguments)
    return plan, arguments


def natural(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    plan,  # owned shear three-point transform plan with its angular geometry
    multipoles,  # ordered Fourier bispectrum multipoles supplied to the transform
):
    """Call the chosen C++ route while keeping the C geometry identical."""
    if "notebook" == adapter:
        return compiled.notebook.natural_components(
            plan=plan,
            b_l=notebook_view(values=multipoles),
        )
    return plan.natural_components(b_l=multipoles)


def aperture_arguments(
    plan,  # owned shear three-point transform plan with its angular geometry
    settings,  # numerical settings used to prepare this calculation
):
    """Give finite weights the same radial lower edges and chosen midpoint."""
    import numpy as np

    centers = plan.theta * np.exp(0.5 * settings["dlnt"])
    radius = float(np.median(centers)) * settings["filter_scale"]
    filters = np.empty((settings["nfilter"], 3))
    for index in range(settings["nfilter"]):
        filters[index] = radius * np.array(
            [
                0.8 + 0.1 * index,
                1.0 + 0.07 * index,
                1.2 + 0.13 * index,
            ],
        )
    return {
        "d2": centers,
        "d3": centers.copy(),
        "phi": np.asarray(settings["phi"], dtype=np.float64),
        "dlnd": settings["dlnt"],
        "dphi": 0.2,
        "filters": filters,
    }


def plan_and_weights(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    workers,  # number of workers used by the native calculation
    aperture_method="fft",  # original route for exact two-step references
):
    """Use ten Fourier nodes with the established three-side/angle selection.

    Returns the plan, its mutable caller arguments and a (real, imag)
    weight tuple of shape [3,4,27]. The aperture radii use the same radial
    bin representatives as the existing transform ownership tests.
    """
    settings, _ = configuration(case="baseline")
    # Ten is even but not divisible by four: the transform's final two
    # Fourier samples must follow the same arithmetic as its main blocks.
    settings["nell"] = 10
    settings["threads"] = workers
    settings["aperture_method"] = aperture_method
    plan, arguments = make_plan(compiled=compiled, settings=settings)
    weight_arguments = aperture_arguments(plan=plan, settings=settings)
    weights = compiled.production.aperture_weights(**weight_arguments)
    return (
        plan,
        arguments,
        weights,
    )


def old_route(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    grid,  # prepared bispectrum projection grid used for interpolation
):
    """Evaluate a fresh two-step plan without calling the retained-map entry."""
    (
        plan,
        arguments,
        weights,
    ) = plan_and_weights(compiled=compiled, workers=1)
    multipoles = grid.multipoles(ell=arguments["ell"], component=0)
    return plan.aperture_from_multipoles(
        b_l=multipoles,
        weights_real=weights[0],
        weights_imag=weights[1],
    )


def retained_route(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    plan,  # owned shear three-point transform plan with its angular geometry
    grid,  # prepared bispectrum projection grid used for interpolation
    weights,  # real and imaginary aperture contraction weights
):
    """Use borrowed production weights or read-only strided notebook copies."""
    if "notebook" == adapter:
        return compiled.notebook.aperture_from_grid(
            plan=plan,
            grid=grid,
            weights_real=notebook_view(values=weights[0]),
            weights_imag=notebook_view(values=weights[1]),
        )
    return plan.aperture_from_grid(
        grid=grid,
        weights_real=weights[0],
        weights_imag=weights[1],
    )


def assert_bits(
    actual,  # result produced by the route under test
    expected,  # reference result to compare with the calculated values
    context,  # calculation or comparison named in a failure message
):
    """Compare float64 bit patterns, including the sign of an exact zero."""
    import numpy as np

    assert actual.shape == expected.shape, context
    assert actual.dtype == expected.dtype == np.dtype(np.float64), context
    first = np.ascontiguousarray(actual).view(np.uint64)
    second = np.ascontiguousarray(expected).view(np.uint64)
    np.testing.assert_array_equal(
        first,
        second,
        err_msg=context,
    )


# ---- projection grids (data_vector) -----------------------------------------


def alignment_parameters(residual=True):
    """Choose modest IA coefficients and a fixed nonlinear power convention."""
    return {
        "a1": 0.4,
        "eta1": 0.2,
        "a2": 0.7 if residual else 0.0,
        "eta2": -0.3,
        "bta": 0.6 if residual else 0.0,
        "ct": 0.2 if residual else 0.0,
        "power_mode": 2,
    }


def source_bins():
    """Keep unequal ordered bins so a scalar side sort cannot hide a change."""
    import numpy as np

    return np.asarray([
        0,
        1,
        0,
    ], dtype=np.int32)


def make_model(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Build the same immutable physical model through either public adapter."""
    import numpy as np
    from theory.bihalofit.variance import reference_physics_model

    inputs = physical_inputs()
    if "notebook" == adapter:
        inputs["sources"] = np.asfortranarray(inputs["sources"])
        inputs["p_nonlinear"] = np.asfortranarray(inputs["p_nonlinear"])
        return reference_physics_model(factory=compiled.notebook.PhysicsModel, **inputs)
    return reference_physics_model(factory=compiled.production.PhysicsModel, **inputs)


def settings_for_test(
    reference_mode,  # selector for the reference interpolation used in the comparison
    scaling,  # selector for scaling the signed residual during interpolation
    multipoles=False,  # whether to prepare the projected bispectrum multipoles
):
    """Keep geometry fixed while choosing the signed residual representation."""
    settings = compact_grid_settings(reference_mode=reference_mode)
    settings["residual_scaling"] = scaling
    settings["prepare_multipoles"] = int(multipoles)
    settings["lmax"] = 3
    return settings


def make_grid(
    model,  # prepared physical model supplying the requested predictions
    adapter,  # public interface to exercise (production or notebook)
    parameters,  # physical parameters supplied to the projected model
    settings,  # numerical settings used to prepare this calculation
):
    """Call the borrowing or copying grid constructor with identical physics."""
    bins = source_bins()
    if "notebook" == adapter:
        return model.projection_grid_notebook(
            bins=bins,
            parameters=parameters,
            settings=settings,
        )
    return model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )


def read_grid(
    grid,  # prepared bispectrum projection grid used for interpolation
    adapter,  # public interface to exercise (production or notebook)
    sides,  # side lengths of the triangles to evaluate
    component,  # bispectrum or projected component to query
):
    """Read independent output arrays; notebook triangles use Fortran layout."""
    import numpy as np

    if "notebook" == adapter:
        return grid.projected_notebook(
            sides=np.asfortranarray(sides),
            component=component,
        )
    return grid.projected(sides=sides, component=component)


def direct_values(
    model,  # prepared physical model supplying the requested predictions
    sides,  # side lengths of the triangles to evaluate
    parameters,  # physical parameters supplied to the projected model
    component,  # bispectrum or projected component to query
):
    """Use physical radial quadrature without projected-table interpolation."""
    return model.projected(
        sides=sides,
        bins=source_bins(),
        parameters=parameters,
        component=component,
    )


def gravity_scale(
    model,  # prepared physical model supplying the requested predictions
    sides,  # side lengths of the triangles to evaluate
):
    """Use positive GGG to measure absolute errors at signed residual zeros."""
    import numpy as np

    parameters = alignment_parameters(residual=False)
    parameters["a1"] = 0.0
    values = direct_values(
        model=model,
        sides=sides,
        parameters=parameters,
        component=1,
    )
    assert np.all(0.0 < values), "The positive GGG error scale was not reached"
    return values


def physical_puv_knots(
    grid,  # prepared bispectrum projection grid used for interpolation
    settings,  # numerical settings used to prepare this calculation
):
    """Select original knots strictly inside the physical triangle region.

    A PUV triple has sides p*(u,v,1-u-v). Physical closure requires each
    fraction below one half and u+v above one half. Selecting upper-middle
    shape knots satisfies these conditions without approaching the zero-side
    corner. Dense upsampling retains each original knot at a known stride.
    """
    import numpy as np

    stride = settings["table_boost"]
    if settings["reference_mode"]:
        stride = 1
    axes = grid.axes()
    perimeter = np.exp(axes["log_p"][::stride])
    shape = axes["pu"][::stride]
    middle = shape.size // 2
    specifications = (
        (
            1,
            middle,
            middle + 1,
        ),
        (
            perimeter.size // 2,
            middle + 1,
            middle + 2,
        ),
        (
            perimeter.size - 2,
            middle + 2,
            middle,
        ),
    )
    triangles = []
    for (
        scale,
        first,
        second,
    ) in specifications:
        fractions = np.asarray(
            [
                shape[first],
                shape[second],
                1.0 - shape[first] - shape[second],
            ],
        )
        assert np.all(0.0 < fractions)
        assert np.all(0.5 > fractions)
        triangles.append(perimeter[scale] * fractions)
    return np.asarray(triangles, dtype=np.float64)


# ---- BiHalofit comparisons (data_vector) ------------------------------------


def retired_matter(
    case,  # named input configuration selected for this comparison
    component,  # bispectrum or projected component to query
):
    """Read the independent pre-removal C result and its recorded provenance."""
    import numpy as np

    path = TESTS_DIR / "data_vector" / "reference_retired_c_bihalofit.json"
    archive = json.loads(path.read_text())
    assert "ef64fb1" == archive["core_commit"]
    return np.asarray(archive["cases"][case]["matter"][component])


def evaluate_triangles(
    model,  # prepared physical model supplying the requested predictions
    sides,  # side lengths of the triangles to evaluate
    redshift,  # redshift at which to evaluate the model
    component=0,  # bispectrum or projected component to query
):
    """Map a [n,3] side array to the explicit broadcast query arguments."""
    return model.evaluate(
        k1=sides[:, 0],
        k2=sides[:, 1],
        k3=sides[:, 2],
        z=redshift,
        component=component,
    )
