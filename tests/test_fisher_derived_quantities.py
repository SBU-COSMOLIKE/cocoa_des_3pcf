"""Check the actual notebook's derived forecasts without a physical mean.

The tests execute cells of notes/intrinsic_alignments/EXAMPLE_FISHER_IA.ipynb
on toy inputs whose answers are known by hand, so the tolerances (2e-14)
allow only rounding. They cover the S8 error and the Omega_m-S8 figure of
merit, with S8 = sigma8 (Omega_m/0.3)^(1/2), and the whitened change of a
derivative between two steps. Whitening means multiplying by the inverse
Cholesky factor of the covariance, so each data row is measured in units
of its own standard deviation and rows of very different size (xi and
Map3) can be compared.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_fisher_derived_quantities.py
"""

import ast
import importlib.util
import os
import sys

import numpy as np
from scipy.linalg import solve_triangular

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
