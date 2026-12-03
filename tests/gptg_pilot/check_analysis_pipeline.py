"""Check the companion notebook's covariance algebra without measuring maps.

The notebook notes/gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb estimates
a precision matrix (inverse covariance) from simulated data vectors with a
polynomial expansion around a reference covariance, keeping the two-point
block A at its exact supplied value. Each pair of independent simulations
gives one factor (identity minus the whitened pair covariance); the
estimator averages products of distinct factors, meaning no pair appears
twice in one product, and builds those averages with a one-pass
recurrence in estimates().

This script executes the notebook's own cells that define estimates and
check_fixed_block, then runs check_fixed_block. In a three-dimensional
example with known covariance it compares
  - the recurrence with explicit products over every subset of the six
    pairs, through sixth order (absolute tolerance 2e-12);
  - the closed cross-square formula with the explicit sum over distinct
    pairs (1e-14);
  - the mean of 512 repeated estimates with each order's polynomial
    target, within six Monte Carlo standard errors.
It executes no MPI, GPU or TreeCorr program and writes no simulation data.
A failure points to the estimates() cell of the notebook.
"""
import importlib.util
import os
import sys

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name. It imports only the
# standard library, so the thread variables below are set before NumPy.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "cocoa_test_utils.py",
    )
    harness_spec = importlib.util.spec_from_file_location(HARNESS_NAME, harness_path)
    sys.modules[HARNESS_NAME] = importlib.util.module_from_spec(harness_spec)
    try:
        harness_spec.loader.exec_module(sys.modules[HARNESS_NAME])
    except BaseException:
        del sys.modules[HARNESS_NAME]
        raise
u = sys.modules[HARNESS_NAME]

u.serial_blas(os.environ)
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402  (after the thread variables)

NOTEBOOK = "notes/gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb"
# Persistent cell IDs of the two definition cells: estimates() and
# check_fixed_block(). u.notebook_cell stops with the notebook name and
# the ID when a cell is missing.
DEFINITION_CELLS = ("2b49b53d", "6ced6e3f")

# The cells run in this dictionary, which plays the role of the notebook's
# global namespace; only the two definition cells are executed, never the
# measurement cells.
namespace = {"np": np, "PROJECT": u.PROJECT_DIR}
for identifier in DEFINITION_CELLS:
    source = u.notebook_cell(filename=NOTEBOOK, identifier=identifier)
    exec(compile(
        source,
        "companion notebook",
        "exec",
    ), namespace)
namespace["check_fixed_block"]()
