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
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from pathlib import Path
import json
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
notebook = json.loads((PROJECT / 'notes/gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb').read_text())
# The cells run in this dictionary, which plays the role of the notebook's
# global namespace; only the two definition cells are executed, never the
# measurement cells.
namespace = {'np': np, 'PROJECT': PROJECT}
for cell in notebook['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] == 'code' and (
        'def estimates(' in source or source.startswith('def check_fixed_block(')
    ):
        exec(compile(source, 'companion notebook', 'exec'), namespace)
namespace['check_fixed_block']()
