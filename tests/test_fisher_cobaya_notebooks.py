"""Check the direct Cobaya notebook path without running a physical forecast.

The notebooks must use the same likelihood prediction as the numbered examples.
A small polynomial stand-in supplies that prediction here, so the tests can
exercise the actual notebook function and the shared derivative operations.
No CAMB, emulator, native projection or notebook calculation is launched.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_fisher_cobaya_notebooks.py
"""

import ast
import importlib.util
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cosmolike_notebook_utils import fisher as cnu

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
