"""Check the Fisher notebooks, their input configurations and derived forecasts.

Two groups of checks, neither running a forecast:

  - The synthetic examples 3 (NLA) and 4 (TATT) must declare no mask and
    no compression, their geometry keys must give the released row layout
    (200 xi+, 200 xi-, 80 Map3), and their ASCII covariance must keep the
    xi-Map3 cross block nonzero.
  - The native projection on tiny supplied tables must respond to the
    quadratic-IA power prescription (power_mode) and the IA signs, and
    revisiting the first prescription must reproduce its result bit for
    bit, so no state survives from the other mode.

Passing means both the published row bookkeeping and the IA state
handling of the compiled model hold; no tolerance beyond bitwise and
exact comparisons is involved.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_fisher_notebook.py
"""

import importlib.util
import os
from pathlib import Path
import sys
import numpy as np
import pytest
from getdist import IniFile
from cobaya.yaml import yaml_load_file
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
PROJECT = Path(__file__).resolve().parents[1]
import ast
from types import SimpleNamespace
from cosmolike_notebook_utils import fisher as cnu
from scipy.linalg import solve_triangular
from copy import deepcopy


@pytest.mark.parametrize("number", [3, 4])
def test_numbered_covariance_keeps_all_rows_and_the_cross_block(number):
    """Read the numbered YAML and its ASCII dataset, without initializing theory.

    Cases 3 and 4 (the synthetic NLA and TATT vectors) keep every row and
    the full joint covariance, including its xi-Map3 cross block.
    """
    from cobaya.likelihoods.des_3pcf.survey import (
        ARCMIN_TO_RADIAN, read_covariance, survey_rows)

    # Step 1: the dataset named by the example yaml.
    info = yaml_load_file(str(PROJECT / f"EXAMPLE_EVALUATE{number}.yaml"))
    dataset = info["likelihood"]["des_3pcf.joint_shear"]["data_file"]
    inputs = IniFile(str(PROJECT / "data" / dataset))
    assert "" == inputs.string("mask_file")
    assert "" == inputs.string("compression_file")

    # Step 2: the rows its geometry keys define: 200 xi+, 200 xi-, 80 Map3.
    radii = [float(value) for value in inputs.string("map3_radii_arcmin").split()]
    rows = survey_rows(
        nbin=inputs.int("source_ntomo"),
        aperture_radii=np.asarray(radii) * ARCMIN_TO_RADIAN,
        xi_edges=np.geomspace(
            inputs.float("theta_min_arcmin"),
            inputs.float("theta_max_arcmin"),
            inputs.int("n_theta") + 1,
        ) * ARCMIN_TO_RADIAN,
    )
    counts = []
    for kind in (
        "xip",
        "xim",
        "map3",
    ):
        counts.append(int(np.sum(rows.kind == kind)))
    assert counts == [
        200,
        200,
        80,
    ], f"xip, xim, map3 row counts are {counts}"

    # Step 3: the ASCII covariance covers all 480 rows, cross block included.
    covariance = read_covariance(path=inputs.relativeFileName("cov_file"), size=480)
    assert np.any(0.0 != covariance[:400, 400:]), "the xi-Map3 cross block is zero"
    # These Gaussian widths are read by the numbered likelihood; their
    # truncation bounds are not extra Gaussian Fisher information.
    assert 0.011 == info["params"]["DES_DZ_S3"]["prior"]["scale"]


def test_native_ia_signs_power_choices_and_restoration(compiled):
    """Check C projections on tiny supplied tables, without a forecast driver.

    The analytic bispectrum input of the harness (baseline_input) avoids a
    BiHalofit computation. Its power table does not evolve as the growth
    factor squared, D(z)^2, so changing the quadratic-IA power prescription
    produces a detectable physical change.

    The loop runs power_mode 2, then 0, then 2 again. Without IA (the
    first parameter set) the two modes must agree exactly; with IA they
    must differ, opposite IA signs must differ, and the final run must
    reproduce the first bit for bit (no state kept from mode 0).
    """
    from theory.bihalofit.variance import reference_physics_model

    model = reference_physics_model(
        factory=compiled.production.PhysicsModelWithBispectrum,
        **u.supplied_inputs(),
        baseline=u.baseline_input(),
    )
    ell = np.geomspace(
        30.0,
        3000.0,
        12,
    )
    sides = np.ascontiguousarray(np.repeat(
        ell[:, None],
        3,
        axis=1,
    ))
    triplets = np.array([[
        0,
        0,
        0,
    ], [
        1,
        1,
        1,
    ]], dtype=np.int32)
    results = []
    for mode in (
        2,
        0,
        2,
    ):
        signals = np.empty((
            3,
            2,
            12,
        ))
        for case, (
            a1,
            a2,
            bta,
        ) in enumerate(
            (
                (
                    0.0,
                    0.0,
                    0.0,
                ),
                (
                    -0.2,
                    0.4,
                    0.91,
                ),
                (
                    0.2,
                    -0.4,
                    0.91,
                ),
            ),
        ):
            for index, bins in enumerate(triplets):
                signals[case, index] = model.projected(
                    sides=sides,
                    bins=bins,
                    parameters={
                        "a1": a1,
                        "a2": a2,
                        "bta": bta,
                        "ct": 0.0,
                        "power_mode": mode,
                    },
                )
        results.append(signals)
    (
        nonlinear,
        linear,
        restored,
    ) = results
    assert np.all(np.isfinite(nonlinear))
    assert not np.array_equal(nonlinear[1], nonlinear[2])
    assert not np.array_equal(nonlinear[1:], linear[1:])
    np.testing.assert_array_equal(nonlinear[0], linear[0])
    np.testing.assert_array_equal(nonlinear, restored)


# Check the direct Cobaya notebook path without running a physical forecast.
#
# The notebooks must use the same likelihood prediction as the numbered examples.
# A small polynomial stand-in supplies that prediction here, so the tests can
# exercise the actual notebook function and the shared derivative operations.
# No CAMB, emulator, native projection or notebook calculation is launched.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_fisher_notebook.py

# These notebooks teach different physics with the same ordinary prediction call.
NOTEBOOKS = (
    "notes/intrinsic_alignments/EXAMPLE_FISHER_IA.ipynb",
    "EXAMPLE_FISHER_ACCURACY.ipynb",
    "notes/baryonic_feedback/EXAMPLE_FISHER_BACCO.ipynb",
)


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_cells_use_the_numbered_cobaya_path(filename):
    """Require the notebook to build the numbered Cobaya model directly.

    The listed names (FisherWorkflow, AccuracyStudy, run_3pcf, the
    *_wrappers modules) are separate forecast drivers and wrapper layers
    that this project does not use; none may appear in the notebook. Every
    cell must parse, and the notebook must load an example yaml, build the
    model with get_model, differentiate through cnu.differentiate and
    close the model.

    Arguments:
      filename = one of the public Fisher notebook examples.
    Returns:
      Nothing; assertions check the code without initializing any theory.
    """
    cells = u.notebook_code_cells(filename=filename)
    source = "\n".join(cells)
    for cell in cells:
        ast.parse(source=cell)
    for old_layer in (
        "FisherWorkflow",
        "AccuracyStudy",
        "run_3pcf",
        "run_fisher_accuracy",
        "cosmolike_des_3pcf_fisher_wrappers",
        "cosmolike_des_3pcf_bacco_wrappers",
        "cosmolike_des_3pcf_accuracy_wrappers",
    ):
        assert old_layer not in source
    assert "yaml_load_file" in source
    assert "get_model(info_or_yaml_or_file=" in source
    assert "cnu.differentiate(" in source
    assert "model.close()" in source


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_notebook_prediction_and_absolute_derivatives(filename):
    """Differentiate a negative and zero fiducial through the actual notebook call.

    The expected derivative follows analytically from a cubic polynomial.
    The fake interface has a nontrivial row selector, so this also checks that
    derivatives use the selected vector rather than the likelihood's full array.

    cnu.differentiate uses the five-point stencil
    [-f(2h) + 8 f(h) - 8 f(-h) + f(-2h)] / (12 h) at the step h and at h/2.
    The stencil is exact for polynomials up to degree four, so both results
    must equal the analytic derivative to rounding (atol 2e-14). The steps
    are absolute offsets, so the negative fiducial DES_A1_1 = -0.33 and the
    zero fiducial wa = 0 keep their meaning.

    Arguments:
      filename = notebook containing the get_dv function under test.
    Returns:
      Nothing; checks both finite-difference steps and Cobaya cache arguments.
    """
    likelihood = SimpleNamespace(last_datavector=None)
    calls = []

    class Model:
        """Supply deterministic likelihood values without any physical solver."""

        def update(self, params_values):
            """Set the retained vector from the coordinates DES_A1_1 and wa."""
            x = params_values["DES_A1_1"]
            y = params_values["wa"]
            likelihood.last_datavector = np.array([
                x + 3.0 * y,
                123.0,
                x**3 + 2.0 * y,
            ])

        def loglike(
            self,
            params_values,  # physical coordinates, with DES_A1_1 and wa
            return_derived,  # whether the caller requests derived parameter values
            cached,  # whether Cobaya may reuse a result for the same input
        ):
            """Record the Cobaya arguments of a notebook without an S8 forecast.

            Arguments:
              params_values = physical coordinates, with DES_A1_1 and wa.
              return_derived, cached = flags passed by the notebook.
            Returns:
              Finite scalar likelihood, independent of the stand-in data units.
            """
            calls.append((return_derived, cached))
            self.update(params_values=params_values)
            return -1.0

        def loglikes(
            self,
            params_values,  # physical coordinates, with DES_A1_1 and wa
            return_derived,  # whether the caller requests derived parameter values
            as_dict,  # whether to return named likelihood entries
            cached,  # whether Cobaya may reuse a result for the same input
        ):
            """Record the Cobaya arguments of a notebook with an S8 forecast.

            Arguments:
              params_values = physical coordinates, with DES_A1_1 and wa.
              return_derived, as_dict, cached = flags passed by the notebook.
            Returns:
              likelihood and derived dictionaries, as Cobaya returns them with
              as_dict=True; the stand-in sigma8 = 0.8 (1 + wa).
            """
            assert as_dict
            calls.append((return_derived, cached))
            self.update(params_values=params_values)
            return (
                {"des_3pcf.joint_shear": -1.0},
                {"sigma8": 0.8 * (1.0 + params_values["wa"])},
            )

    class Interface:
        """Select two rows, as the native dataset selector does in production."""

        @staticmethod
        def select_joint_data_vector(prediction):
            """Return the selected two-row vector from the three-row input.

            Arguments:
              prediction = full mean retained by the likelihood.
            Returns:
              First and third mean entries, in covariance order.
            """
            return prediction[[0, 2]]

    namespace = {
        "np": np,
        "model": Model(),
        "likelihood": likelihood,
        "ci": Interface,
        "sigma8_values": {},
    }
    functions = []
    for cell in u.notebook_code_cells(filename=filename):
        for node in ast.parse(source=cell).body:
            if isinstance(node, ast.FunctionDef) and node.name in ("get_dv", "get_s8"):
                functions.append(node)
    assert 1 == [node.name for node in functions].count("get_dv")
    definition = ast.Module(body=functions, type_ignores=[])
    exec(compile(
        definition,
        filename=filename,
        mode="exec",
    ), namespace)
    predict = namespace["get_dv"]
    point = {"DES_A1_1": -0.33, "wa": 0.0}
    steps = {"DES_A1_1": 0.01, "wa": 0.04}
    (
        names,
        center,
        first,
        second,
    ) = cnu.differentiate(
        predict=predict,
        parameters=point,
        steps=steps,
    )
    expected = np.array([[1.0, 3.0], [3.0 * point["DES_A1_1"]**2, 2.0]])
    assert names == ["DES_A1_1", "wa"]
    np.testing.assert_allclose(
        actual=first,
        desired=expected,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(
        actual=second,
        desired=expected,
        atol=2.0e-14,
    )
    np.testing.assert_allclose(actual=center, desired=[-0.33, -0.33**3])
    # Notebooks with an S8 forecast ask Cobaya for the derived sigma8.
    with_s8 = "get_s8" in namespace
    assert all(flags == (with_s8, False) for flags in calls)
    assert point == {"DES_A1_1": -0.33, "wa": 0.0}

    if with_s8:
        # S8 = sigma8 (Omega_m/0.3)^(1/2) with the stand-in sigma8: its
        # gradient at Omega_m = 0.3, wa = 0 is (0.8/0.6, 0.8). get_s8 reads
        # the sigma8 that get_dv recorded, evaluating new points first.
        s8_point = {
            "DES_A1_1": -0.33,
            "omegam": 0.3,
            "wa": 0.0,
        }
        (
            s8_names,
            s8_center,
            _,
            s8_h2,
        ) = cnu.differentiate(
            predict=namespace["get_s8"],
            parameters=s8_point,
            steps={"omegam": 0.003, "wa": 0.04},
        )
        assert s8_names == ["omegam", "wa"]
        np.testing.assert_allclose(
            actual=s8_center,
            desired=[0.8],
            rtol=1.0e-15,
        )
        np.testing.assert_allclose(
            actual=s8_h2[0],
            desired=[0.8 / 0.6, 0.8],
            rtol=1.0e-9,
        )

    # The accuracy notebook supplies offsets about zero to the shared noise
    # function. Its absolute displacement must remain 0.01 even at
    # DES_A1_1 = -0.33.
    offsets = cnu.make_offset_predictor(
        predict=predict,
        reference=point,
        names=names,
    )
    noise = cnu.get_stencil_noise(
        dv=offsets,
        index=0,
        h=steps["DES_A1_1"],
        CV=np.zeros(2),
        invcov=np.eye(2),
    )
    assert noise["eps"] == steps["DES_A1_1"]
    np.testing.assert_allclose(actual=noise["ddv"], desired=expected[:, 0])
    assert 1.0e-14 > noise["sigma"]


def test_joint_information_and_prior_are_counted_once():
    """Verify the notebook's shared Schur decomposition with an explicit matrix.

    A nonzero cross covariance changes the information supplied by the third
    row. Adding its raw information independently would fail this test.

    Returns:
      Nothing; checks likelihood addition and the single parameter prior.
    """
    covariance = np.array([
        [
            2.0,
            0.1,
            0.6,
        ],
        [
            0.1,
            1.0,
            -0.2,
        ],
        [
            0.6,
            -0.2,
            1.5,
        ],
    ])
    derivatives = np.array([
        [1.0, 0.0],
        [0.2, 1.0],
        [0.5, 1.2],
    ])
    result = cnu.compare_information(
        derivatives=derivatives,
        names=["a1", "m1"],
        kind=np.array([
            "xip",
            "xim",
            "map3",
        ]),
        covariance=covariance,
        priors={"m1": 0.2},
    )
    expected = derivatives.T @ np.linalg.solve(covariance, derivatives)
    np.testing.assert_allclose(actual=result["fisher_joint_likelihood"], desired=expected)
    np.testing.assert_allclose(
        actual=result["fisher_joint_likelihood"],
        desired=result["fisher_two_point_likelihood"]
        + result["fisher_conditional_three_point"],
    )
    # The Gaussian prior of width 0.2 on m1 adds 1/0.2^2 = 25 to its
    # diagonal entry, once.
    np.testing.assert_allclose(
        actual=result["fisher_joint"],
        desired=expected + np.diag([0.0, 25.0]),
    )


# Check the actual notebook's derived forecasts without a physical mean.
#
# The tests execute cells of notes/intrinsic_alignments/EXAMPLE_FISHER_IA.ipynb
# on toy inputs whose answers are known by hand, so the tolerances (2e-14)
# allow only rounding. They cover the S8 error and the Omega_m-S8 figure of
# merit, with S8 = sigma8 (Omega_m/0.3)^(1/2), and the whitened change of a
# derivative between two steps. Whitening means multiplying by the inverse
# Cholesky factor of the covariance, so each data row is measured in units
# of its own standard deviation and rows of very different size (xi and
# Map3) can be compared.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_fisher_notebook.py

def test_s8_error_keeps_cross_covariance_and_fom_ratio():
    """A negative Omega_m/sigma8 correlation reduces the S8 variance.

    The notebook takes dS8/dp from the forecast record (CAMB's sigma8 at the
    stencils). This toy uses the coordinates (Omega_m, sigma8) at
    Omega_m = 0.3, sigma8 = 0.8, where that gradient is (4/3, 1).
    """
    covariance = np.array([[0.0009, -0.0024], [-0.0024, 0.01]])
    forecast = {
        "names": ["omegam", "sigma8"],
        "fiducial": {"omegam": 0.3, "sigma8": 0.8},
        "s8_gradient": np.array([0.8 / (2.0 * 0.3), 1.0]),
        "errors": {},
        "information": {
            "fisher_two_point": np.linalg.inv(covariance),
            "fisher_joint": np.linalg.inv(0.25 * covariance),
        },
    }
    result = u.amplitude_reports(forecast)
    # Var(S8)=.0016+.01-.0064=.0052. Dropping the cross term gives .0116.
    np.testing.assert_allclose(
        result[False, "two_point"]["sigma_s8"],
        np.sqrt(0.0052),
        rtol=2.0e-14,
    )
    # The joint covariance is 0.25 times the two-point one, so the 2x2
    # determinant shrinks by 0.25^2 and FoM = 1/sqrt(det) grows by 4.
    ratio = result[False, "joint"]["omega_m_s8_fom"]
    ratio /= result[False, "two_point"]["omega_m_s8_fom"]
    np.testing.assert_allclose(
        ratio,
        4.0,
        rtol=2.0e-14,
    )


def test_derivative_change_preserves_small_aperture_units():
    """Execute the notebook's whitening assignments on a tiny aperture row.

    The second row has standard deviation u (aperture_unit) and
    derivatives u and 2u at the two steps. After whitening both rows read
    (1, 1) and (1, 2), so the relative change |(0, 1)| / |(1, 2)| is
    1/sqrt(5) whatever u is; u = 1e-8 checks that tiny Map3 units do not
    lose precision.
    """
    source = u.notebook_cell(filename=u.IA_NOTEBOOK, identifier="example-fisher-ia-12")
    tree = ast.parse(source)
    statements = []
    # Only the pure numerical assignments from the physical-model loop are
    # evaluated. Their code remains the notebook's actual implementation.
    # ast.walk yields nodes in no guaranteed source order, so the sort by
    # line number below restores the notebook's execution order.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id in
                   (
                       "factor",
                       "whitened_change",
                       "whitened_ref",
                       "change",
                   )
                for target in targets
            ):
                statements.append(node)
    statements.sort(key=lambda node: node.lineno)
    code = compile(
        ast.Module(body=statements, type_ignores=[]),
        "notebook",
        "exec",
    )
    for aperture_unit in (1.0e-8, 1.0):
        namespace = dict(
            np=np,
            solve_triangular=solve_triangular,
            covariance=np.diag([1.0, aperture_unit**2]),
            dh=np.array([[1.0], [aperture_unit]]),
            dh2=np.array([[1.0], [2*aperture_unit]]),
        )
        # exec runs the selected assignments with namespace as their
        # globals, as a notebook kernel would; the assigned "change"
        # stays in namespace for the check below.
        exec(code, namespace)
        np.testing.assert_allclose(
            namespace["change"],
            [1/np.sqrt(5.0)],
            rtol=2.0e-14,
        )


# Test the notebook's fixed-dark-energy calculation, with IA still varied.
#
# Fixing dark energy means holding w and wa at their fiducial values: their
# rows and columns are removed from the Fisher matrix before it is
# inverted, while the intrinsic-alignment amplitude DES_A1_1 stays a
# marginalized nuisance with its Gaussian prior counted once. The toy 5x5
# Fisher matrices have hand-computed inverses, so the tolerances (3e-14)
# allow only rounding. The cell under test is the amplitude-report cell of
# notes/intrinsic_alignments/EXAMPLE_FISHER_IA.ipynb.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -q ./projects/des_3pcf/tests/test_fisher_notebook.py

def toy_forecast():
    """Interleave dark energy and nuisance coordinates to test index selection.

    The coordinates are (Omega_m, w, DES_A1_1, sigma8, wa) at Omega_m = 0.3,
    sigma8 = 0.8, so the gradient of S8 = sigma8 (Omega_m/0.3)^(1/2) the
    notebook reads from the forecast record is (4/3, 0, 0, 1, 0).
    """
    names = [
        "omegam",
        "w",
        "DES_A1_1",
        "sigma8",
        "wa",
    ]
    likelihood = np.diag([
        1.0,
        2.0,
        1.0,
        2.0,
        1.0,
    ])
    likelihood[0, 1] = likelihood[1, 0] = 1.0
    likelihood[2, 3] = likelihood[3, 2] = 1.0
    prior = np.diag([
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
    ])
    return {
        "names": names,
        "fiducial": {
            "omegam": 0.3,
            "sigma8": 0.8,
            "w": -1.0,
            "wa": 0.0,
        },
        "s8_gradient": np.array([
            4/3,
            0.0,
            0.0,
            1.0,
            0.0,
        ]),
        "errors": {},
        "information": {
            "fisher_two_point": likelihood + prior,
            "fisher_joint": 2 * likelihood + prior,
        },
    }


def test_fixed_dark_energy_keeps_ia_marginalization_and_prior_once():
    """Known Gaussian variances distinguish fixing w from fixing all nuisances."""
    forecast = toy_forecast()
    original = deepcopy(forecast)
    reports = u.amplitude_reports(forecast)
    first, joint = reports[True, "two_point"], reports[True, "joint"]
    # Fixing w gives Var(Omega_m)=1 and 1/2. Marginalizing DES_A1_1 with its
    # single prior gives Var(sigma8)=2/3 and 3/8. grad(S8)=(4/3,1).
    np.testing.assert_allclose(
        first["sigma_s8"]**2,
        22/9,
        rtol=3.0e-14,
    )
    np.testing.assert_allclose(
        joint["sigma_s8"]**2,
        91/72,
        rtol=3.0e-14,
    )
    np.testing.assert_allclose(
        first["omega_m_s8_fom"],
        np.sqrt(3/2),
        rtol=3.0e-14,
    )
    np.testing.assert_allclose(
        joint["omega_m_s8_fom"] / first["omega_m_s8_fom"],
        4 * np.sqrt(2) / 3,
        rtol=3.0e-14,
    )
    assert first["names"] == [
        "omegam",
        "DES_A1_1",
        "sigma8",
    ], first["names"]
    np.testing.assert_allclose(
        first["parameter_covariance"][1, 1],
        2/3,
        rtol=3.0e-14,
    )
    np.testing.assert_allclose(
        joint["parameter_covariance"][1, 1],
        0.5,
        rtol=3.0e-14,
    )
    # Keeping dark energy marginalized is a different experiment.
    np.testing.assert_allclose(reports[False, "two_point"]["sigma_s8"]**2, 38/9)
    for key in forecast["information"]:
        np.testing.assert_array_equal(
            forecast["information"][key],
            original["information"][key],
        )
    assert forecast["fiducial"] == original["fiducial"]


def test_null_removed_direction_does_not_block_a_valid_fixed_forecast(capsys):
    """A null wa can be fixed; a null retained sigma8 must stay unresolved.

    A null direction is a parameter with no information (a zero row and
    column of the Fisher matrix). Fixing it removes the problem; keeping
    it must print the "Unconstrained Fisher direction" warning and leave
    that forecast out of the report instead of returning an infinite or
    arbitrary error.
    """
    forecast = toy_forecast()
    for matrix in forecast["information"].values():
        matrix[4, 4] = 0.0
    reports = u.amplitude_reports(forecast)
    assert (False, "joint") not in reports
    np.testing.assert_allclose(reports[True, "two_point"]["sigma_s8"]**2, 22/9)
    assert "Unconstrained Fisher direction" in capsys.readouterr().out
    for matrix in forecast["information"].values():
        matrix[3, :] = 0.0
        matrix[:, 3] = 0.0
    assert u.amplitude_reports(forecast) == {}
    assert "Unconstrained Fisher direction" in capsys.readouterr().out
