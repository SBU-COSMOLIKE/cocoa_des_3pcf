"""Check covariance-weighted degeneracy without a physical model call.

A derivative template is the change of the data vector caused by a chosen
change of one parameter (the derivative column times a display interval).
Two parameters are degenerate when the template of one (the "mimic") can
reproduce the template of the other (the "target"). compare_templates in
cosmolike_notebook_utils.3pcf.derivative_templates fits the mimic to the
target with the inverse covariance as the metric and reports the
coefficient and the residual, once on the two-point rows and once on the
joint vector. The inputs are three-row vectors with hand-computable
answers, so the tolerances allow only rounding.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_derivative_templates.py
"""

import ast
import importlib
import importlib.util
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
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


# The package segment "3pcf" starts with a digit, so it is not a valid
# Python identifier and a plain import statement cannot name it;
# importlib.import_module takes the dotted path as a string instead.
shared = importlib.import_module("cosmolike_notebook_utils.3pcf.derivative_templates")


def test_exact_two_point_degeneracy_has_measurable_aperture_residual():
    """The first two rows are proportional; the third distinguishes them."""
    result = shared.compare_templates(
        target=[
            1.0,
            2.0,
            3.0,
        ],
        mimic=[
            2.0,
            4.0,
            5.0,
        ],
        covariance=np.eye(3),
        two_point=np.array([
            True,
            True,
            False,
        ]),
    )
    assert result["two_point"]["coefficient"] == 0.5
    np.testing.assert_allclose(result["two_point"]["residual"], [
        0.0,
        0.0,
        0.5,
    ])
    assert result["two_point"]["residual_conditional_norm2"] == 0.25
    np.testing.assert_allclose(result["joint"]["coefficient"], 5.0 / 9.0)
    np.testing.assert_allclose(result["joint"]["residual_joint_norm2"], 1.0 / 9.0)
    np.testing.assert_allclose(result["joint"]["reproduced_fraction"], 125.0 / 126.0)


def test_correlations_units_and_row_permutations():
    """A covariance fit differs from a diagonal-error fit and survives units."""
    covariance = np.array([
        [
            2.0,
            0.4,
            0.3,
        ],
        [
            0.4,
            1.0,
            -0.2,
        ],
        [
            0.3,
            -0.2,
            1.5,
        ],
    ])
    target = np.array([
        1.0,
        2.0,
        3.0,
    ])
    mimic = np.array([
        2.0,
        3.0,
        -1.0,
    ])
    second = np.array([
        True,
        True,
        False,
    ])
    baseline = shared.compare_templates(
        target=target,
        mimic=mimic,
        covariance=covariance,
        two_point=second,
    )
    inverse = np.linalg.inv(covariance)
    coefficient = (mimic @ inverse @ target) / (mimic @ inverse @ mimic)
    np.testing.assert_allclose(baseline["joint"]["coefficient"], coefficient)
    diagonal_coefficient = np.sum(mimic * target / np.diag(covariance))
    diagonal_coefficient /= np.sum(mimic**2 / np.diag(covariance))
    assert abs(coefficient - diagonal_coefficient) > 0.01
    units = np.array([
        1.0,
        1.0,
        1.0e-8,
    ])
    order = np.array([
        2,
        0,
        1,
    ])
    scaled = covariance * units[:, None] * units[None, :]
    changed = shared.compare_templates(
        target=(target * units)[order],
        mimic=(mimic * units)[order],
        covariance=scaled[np.ix_(order, order)],
        two_point=second[order],
    )
    for name in ("two_point", "joint"):
        for key in (
            "cosine",
            "coefficient",
            "residual_joint_norm2",
        ):
            np.testing.assert_allclose(changed[name][key], baseline[name][key])
        np.testing.assert_allclose(
            baseline[name]["residual_joint_norm2"],
            baseline[name]["residual_two_point_norm2"]
            + baseline[name]["residual_conditional_norm2"],
        )
    np.testing.assert_allclose(changed["templates"], baseline["templates"][:, order])


def test_opposite_signs_remain_degenerate():
    """A mirror image has negative overlap but reproduced fraction one."""
    result = shared.compare_templates(
        target=[
            1.0,
            -2.0,
            3.0,
        ],
        mimic=[
            -2.0,
            4.0,
            -6.0,
        ],
        covariance=np.eye(3),
        two_point=np.array([
            True,
            True,
            False,
        ]),
    )
    np.testing.assert_allclose(result["joint"]["cosine"], -1.0)
    np.testing.assert_allclose(
        result["joint"]["residual"],
        0.0,
        atol=1.0e-14,
    )


@pytest.mark.parametrize("fault", [
    "zero",
    "nonpositive",
    "nonfinite",
    "mask",
])
def test_bad_scientific_inputs_are_refused(fault):
    """A zero target, an indefinite metric, a NaN and an empty mask all raise."""
    target = np.array([
        1.0,
        2.0,
        3.0,
    ])
    covariance = np.eye(3)
    second = np.array([
        True,
        True,
        False,
    ])
    if fault == "zero":
        target[:] = 0.0
    elif fault == "nonpositive":
        covariance[0, 1] = covariance[1, 0] = 2.0
    elif fault == "nonfinite":
        target[0] = np.nan
    else:
        second[:] = True
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        shared.compare_templates(
            target=target,
            mimic=[
                2.0,
                4.0,
                5.0,
            ],
            covariance=covariance,
            two_point=second,
        )


def test_named_columns_scales_and_display_are_preserved():
    """Stored column order and display intervals determine the drawn response."""
    result = {
        "parameter_names": np.array(["DES_A2_1", "DES_A1_1"]),
        "derivatives_h2": np.array([
            [2.0, 1.0],
            [4.0, 2.0],
            [5.0, 3.0],
        ]),
        "row_kind": np.array([
            "xip",
            "xim",
            "map3",
        ]),
        "row_labels": np.array([
            "first",
            "second",
            "third",
        ]),
        "fiducial_covariance": np.eye(3),
    }
    # Use the notebook's actual named-column selection. Its A1 display
    # interval is one; the mimic interval is an explicit physical displacement.
    source = u.notebook_cell(filename=u.IA_NOTEBOOK, identifier="example-fisher-ia-14")
    # Walk the cell's syntax tree for the assignment to "shapes" (the cell
    # has one; if an edit ever adds another, the last one wins, matching
    # the cell's own execution order for a reassigned name).
    assignment = None
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "shapes":
                assignment = node
    assert assignment is not None, (
        "Cell example-fisher-ia-14 no longer assigns shapes.")
    namespace = dict(
        response_plots=shared,
        derivatives=result["derivatives_h2"],
        names=list(result["parameter_names"]),
        mimic="DES_A2_1",
        mimic_scale=0.2,
        forecast={
            "covariance": result["fiducial_covariance"],
            "row_kind": result["row_kind"],
        },
    )
    # ast.Module wraps the one statement as a synthetic module
    # (type_ignores is a required empty field); exec runs it with
    # namespace as its globals, as a notebook kernel would, so the
    # assigned "shapes" lands in namespace.
    exec(
        compile(
            ast.Module(body=[assignment], type_ignores=[]),
            "notebook",
            "exec",
        ),
        namespace,
    )
    report = namespace["shapes"]
    # Target DES_A1_1 (second stored column, interval 1): [1, 2, 3].
    # Mimic DES_A2_1 (first stored column, interval 0.2): 0.2 * [2, 4, 5].
    np.testing.assert_allclose(report["templates"][0], [
        1.0,
        2.0,
        3.0,
    ])
    np.testing.assert_allclose(report["templates"][1], [
        0.4,
        0.8,
        1.0,
    ])
    panel = {
        "coordinate": np.array([
            1.0,
            2.0,
            3.0,
        ]),
        "templates": report["templates"],
        "residuals": np.array(
            [
            report["two_point"]["residual"], report["joint"]["residual"],
        ],
        ),
        "title": "Controlled responses",
        "coordinate_label": "Angle [arcmin]",
    }
    figure, axes = shared.plot_derivative_templates(
        panels=[panel],
        parameter_labels=["A1", "A2"],
        show=None,
    )
    np.testing.assert_array_equal(axes[0, 0].lines[0].get_ydata(), panel["templates"][0])
    np.testing.assert_array_equal(axes[1, 0].lines[1].get_ydata(), panel["residuals"][1])
    plt.close(figure)
    panel["coordinate"][0] = -1.0
    before = plt.get_fignums()
    assert shared.plot_derivative_templates(
        panels=[panel],
        parameter_labels=["A1", "A2"],
        show=None,
    ) == 0
    assert plt.get_fignums() == before
