"""Load this project's compiled interface for small component checks.

The project has its own extension module, as the LSST Y1 project does.
The extension contains the three-point C calculations and their two C++
adapters. It does not install a cosmology or load survey data. Adding its
directory to the import search path selects this local build; it does not
replace any imported function or module.
"""

from pathlib import Path
import os
import sys

import pytest


PROJECT = Path(__file__).resolve().parents[1]  # Owns interface/ and tests/.
CORE = PROJECT.parents[1] / "external_modules" / "code" / "cosmolike_core"
sys.path.insert(0, str(PROJECT / "interface"))
# Some tests start separate Python processes (refusal_worker.py and the
# fresh-process state comparisons) that import the same modules. A child
# interpreter does not inherit this process's sys.path edits, but it does
# inherit environment variables, so the interface and core folders also go
# at the front of PYTHONPATH, before any value the user already set.
python_paths = [str(PROJECT / "interface"), str(CORE)]
if os.environ.get("PYTHONPATH"):
    python_paths.append(os.environ["PYTHONPATH"])
os.environ["PYTHONPATH"] = os.pathsep.join(python_paths)
# cosmolike_core holds the shared Fisher functions (cosmolike_notebook_utils)
# and the shared test helpers (shared_test_units/). They are source files, not
# an installed package, so their folder goes on the import path.
sys.path.insert(0, str(CORE))


@pytest.fixture(scope="session")
def compiled():
    """Return the project extension with a one-worker default.

    pytest runs this function once per test session (scope="session") and
    passes the same module to every test that has an argument named
    `compiled`.

    Returns:
        module = production and notebook adapters around the shared C code.

    The explicit thread setting keeps ordinary checks small. The thread
    comparison test changes it and restores it before returning.
    """
    import cosmolike_des_3pcf_interface

    cosmolike_des_3pcf_interface.set_omp_threads(nthreads=1)
    return cosmolike_des_3pcf_interface
