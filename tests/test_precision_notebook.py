"""Check the precision-expansion teaching notebook and its simulation reader.

EXAMPLE_COVARIANCE_PME.ipynb teaches the precision matrix expansion (PME):
approximating the inverse of a covariance that is an analytic part plus a
simulation-estimated part by a truncated series, instead of inverting the
noisy sum. These tests execute the functions the notebook defines (loaded
through the harness, without starting a kernel) on controlled inputs.

Passing means the controlled study never inverts the singular sample
covariance and keeps separate truncation and finite-sample diagnostics,
and the simulation reader refuses mismatched rows, overlapping excluded
sky patches, and cutouts that share a parent simulation (which would
inflate the independent count).

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_precision_notebook.py
"""

import importlib.util
import os
import sys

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


notebook = u.notebook_functions("EXAMPLE_COVARIANCE_PME.ipynb")


def test_controlled_joint_sample_is_singular_without_requiring_its_inverse():
    """Truncation and finite-sample error have separate saved diagnostics."""
    report = notebook.controlled_precision_study(
        ndata=12,
        training_count=8,
        validation_count=100,
        seed=21,
    )
    assert 7 >= report["sample_rank_in_model_units"]
    assert report["sample_inverse_attempted"] is False
    assert report["training_stream"] != report["validation_stream"]
    assert 1.0 > report["true_residual_spectral_radius"]
    assert np.any(0.0 != report["system"]["truth"][:6, 6:])
    assert report["diagnostics"]["exact_second_order"]["positive"]
    error = report["diagnostics"]["truth"]["precision_error_eigenvalues"]
    np.testing.assert_allclose(
        error,
        0.0,
        atol=3.0e-14,
    )
    exact = report["diagnostics"]["truth"]["exact_variance_over_quoted"]
    np.testing.assert_allclose(
        exact,
        1.0,
        rtol=3.0e-14,
    )


def test_external_simulation_rows_and_parent_identity(tmp_path):
    """Patch count cannot silently replace the independent sky count."""
    system = notebook.controlled_joint_covariance(ndata=8)
    path = tmp_path / "joint.npz"
    vectors = np.arange(40, dtype=np.float64).reshape(5, 8)
    labels = system["row_labels"]
    kinds = system["row_kind"]
    parents = np.arange(5)
    np.savez(
        file=path,
        vectors=vectors,
        row_labels=labels,
        row_kind=kinds,
        parent_ids=parents,
        estimator=np.array("finite_sas"),
    )
    record = notebook.load_joint_simulations(
        path=path,
        expected_labels=labels,
        expected_kind=kinds,
        expected_estimator="finite_sas",
    )
    np.testing.assert_array_equal(record["vectors"], vectors)
    assert 5 == record["independent_count"]
    with pytest.raises(ValueError, match="overlap"):
        notebook.load_joint_simulations(
            path=path,
            expected_labels=labels,
            expected_kind=kinds,
            expected_estimator="finite_sas",
            excluded_parent_ids=[2],
        )
    with pytest.raises(ValueError, match="rows do not match"):
        notebook.load_joint_simulations(
            path=path,
            expected_labels=labels[::-1],
            expected_kind=kinds,
            expected_estimator="finite_sas",
        )
    parents[1] = parents[0]
    np.savez(
        file=path,
        vectors=vectors,
        row_labels=labels,
        row_kind=kinds,
        parent_ids=parents,
        estimator=np.array("finite_sas"),
    )
    with pytest.raises(ValueError, match="each cutout"):
        notebook.load_joint_simulations(
            path=path,
            expected_labels=labels,
            expected_kind=kinds,
            expected_estimator="finite_sas",
        )
