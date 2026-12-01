"""Shared pytest fixtures of the des_3pcf data_vector tests.

pytest reads a conftest.py before it imports the test files of its
folder and gives each fixture below to every test that names it as an
argument. The session-wide `compiled` fixture (the loaded extension)
comes from tests/conftest.py one folder up. Plain helper functions
live in tests/cocoa_test_utils.py, not here.
"""

import importlib.util
import os
import sys

import pytest

from theory.bihalofit.variance import reference_physics_model

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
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


@pytest.fixture(scope="module")
def physical_model(compiled):
    """Build one immutable toy model; parameter queries do not mutate it.

    scope="module": pytest builds one model per test file that uses it.
    """
    return reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())
