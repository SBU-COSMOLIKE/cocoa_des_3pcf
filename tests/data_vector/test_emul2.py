"""E5: matter-spectrum emulator accuracy against CAMB, plus a precision check.

E5 is the name the Cocoa projects share for the hybrid matter-emulator
study (lsst_y1 numbers its emulated-pipeline checks E1-E4 and this study
E5). An emulator is a trained network that approximates a Boltzmann-code
output. The study evaluates the full EMUL2 route of the project's EMUL2
example (use_emulator: 2: emulated H(z), distances, sigma8(z) and matter
power, the nonlinear power from the mead2020 (HMcode) emulator; no CAMB)
and a separate CAMB-only evaluation at mead2020, at 50 broad and 25
focused saved cosmologies (tests/fisher_reference/w0wa/), and scores each
prediction difference with the joint data covariance:
E = (d_emul - d_CAMB)^T C^-1 (d_emul - d_CAMB).
The --matter-power-only diagnostic of compare_emulator_camb.py swaps only
the matter spectra into a CAMB background, to separate the matter-power
emulator's error from the other emulators'; it is never the verdict.

The sweep runs compare_emulator_camb.py in a separate Python process, so
the compiled likelihood state of this pytest process is never touched. A
saved Fisher reference can add the 68% and 95% contours to its plot.

Pass and fail: missing emulator files skip the test. A missing CAMB
prediction, or a run with no valid comparison, fails it through the
driver's exit status. Large errors at broad-prior points are advisory,
because the emulator is an approximation whose error the study reports
rather than cuts. After a failure, look first in the output folder the
test prints, under chains/hybrid_emulator_tests/. Retraining the
emulator networks changes the saved predictions, so the reported
errors change with the installed network files.

The precision checks import the driver tests/compare_emulator_camb.py
by path, under the module name des_3pcf_emulator_driver, inside the
tests that need it; nothing in the driver is replaced.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_emul2.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))

from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DRIVER_NAME = "des_3pcf_emulator_driver"


def emulator_driver():
    """Return tests/compare_emulator_camb.py, imported by path once.

    Importing the driver runs its module-level setup (thread variables,
    import paths, the compiled interface); its main() does not run.
    """
    if DRIVER_NAME not in sys.modules:
        driver_spec = importlib.util.spec_from_file_location(
            DRIVER_NAME,
            PROJECT / "tests" / "compare_emulator_camb.py",
        )
        sys.modules[DRIVER_NAME] = importlib.util.module_from_spec(driver_spec)
        # If the driver fails while loading, drop the half-built module so
        # the next test reports this error, not a missing name.
        try:
            driver_spec.loader.exec_module(sys.modules[DRIVER_NAME])
        except BaseException:
            del sys.modules[DRIVER_NAME]
            raise
    return sys.modules[DRIVER_NAME]


class TestMatterSpectrumEmulator(unittest.TestCase):
    """E5: emulated matter spectra with an optional saved Fisher overlay.

    This uses the saved benchmark parameter tables, not the frozen
    reference vectors of the regression tests (this project has no E1-E4
    emulated-pipeline checks). It runs when the candidate code and
    networks are installed. Broad-prior
    accuracy exceedances and individual nonfinite candidate predictions are
    advisory. Missing CAMB predictions or a comparison with no valid vectors
    fail the test. Saved Fisher contours do not affect the numerical verdict.
    """

    def test_e5_matter_spectrum_accuracy(self):
        """Compare the fixed broad and focused emulator accuracy points.

        The test first checks that both saved tables hold their 50 and 25
        rows, then runs the driver with --advisory: the driver's exit
        status is nonzero only for incomplete calculations, not for large
        emulator errors.
        """
        project = PROJECT
        root = project.parents[1]
        code = Path(
            os.environ.get(
                "EMULATOR_CODE_DIR",
                root / "external_modules/code/emulators/emultrf",
            ),
        )
        data = Path(
            os.environ.get(
                "EMULATOR_DATA_DIR",
                root / "external_modules/data/emultrf",
            ),
        )
        # The CLI uses the installed linear network and the selected hybrid
        # nonlinear network. Missing installations are a skip, while an
        # installed but broken numerical pipeline is a failed test.
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data / "emulmps/w0wa_mead2020"
        required = [
            code / "emulmps/emulmps.py",
            code / "emulmps/emulmps_emul/emulmps_w0wa.py",
            linear / "emulator_npce.keras",
            linear / "metadata.joblib",
            nonlinear / "emulator_mead2020.keras",
            nonlinear / "metadata.joblib",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.skipTest(
                "Matter emulator inputs are not installed: " + ", ".join(missing),
            )

        # Each invocation gets its own output folder. Earlier scientific
        # results are retained, including failed draws and their provenance.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests"
        output = output / (stamp + "_" + str(os.getpid()))
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        print(
            "E5 matter-spectrum emulator accuracy:",
            output,
            flush=True,
        )
        frozen = project / "tests/fisher_reference/w0wa"
        prior = frozen / "prior_50.txt"
        focused = frozen / "focused_25.txt"
        # A missing row changes the denominator even when CAMB itself succeeds.
        # rows = the non-empty lines of the table that are not "#" comments.
        for path, count in ((prior, 50), (focused, 25)):
            rows = []
            for line in path.read_text().splitlines():
                if line.strip() and not line.startswith("#"):
                    rows.append(line)
            self.assertEqual(
                len(rows),
                count,
                str(path),
            )
        result = run_worker(
            [
                sys.executable,
                str(project / "tests/compare_emulator_camb.py"),
                "--points",
                str(prior),
                "--local-points",
                str(focused),
                "--advisory",
                "--output",
                str(output),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


class TestJointMetric(unittest.TestCase):
    """The driver's whitened inversion on entries of very different size.

    The xi rows and the Map3 rows of the joint covariance differ by many
    orders of magnitude ("whitening" = dividing each row and column by its
    own standard deviation, so every diagonal entry becomes one before the
    matrix is inverted; without it, raw inversion amplifies floating-point
    asymmetry by the scale ratio). get_precision in
    tests/compare_emulator_camb.py whitens, inverts the resulting
    correlation matrix through its Cholesky factor L (R = L L^T), and
    restores the scales. A three-row toy covariance with scales 1e-12,
    1e-6 and 1 and an exactly known correlation part makes every property
    checkable against direct linear algebra.

    The toy covariance enters through get_precision's covariance argument;
    nothing inside the driver is replaced.
    """

    # One lower-triangular factor defines the toy exactly: R = L L^T is the
    # correlation part, and the scales stretch it by 12 orders of magnitude,
    # the xi-to-Map3 ratio this check must survive.
    FACTOR = np.array([
        [
            1.0,
            0.0,
            0.0,
        ],
        [
            0.7,
            1.0,
            0.0,
        ],
        [
            0.4,
            -0.3,
            1.0,
        ],
    ])
    SCALE = np.array([
        1.0e-12,
        1.0e-6,
        1.0,
    ])

    def toy_covariance(self):
        """Return scale * (L L^T) * scale, the full three-row toy matrix."""
        correlation = self.FACTOR @ self.FACTOR.T
        return correlation * np.outer(self.SCALE, self.SCALE)

    def test_precision_is_symmetric_and_inverts_the_correlation(self):
        """P must be exactly symmetric, and R (scale P scale) = identity.

        In the whitened variables the exact inverse of R is known, so
        R times the rescaled precision must be the identity to 2e-15:
        a few double-precision roundings for entries of order one.
        """
        driver = emulator_driver()
        precision = driver.get_precision(covariance=self.toy_covariance())
        np.testing.assert_array_equal(precision, precision.T)
        whitened = precision * np.outer(self.SCALE, self.SCALE)
        correlation = self.FACTOR @ self.FACTOR.T
        np.testing.assert_allclose(
            correlation @ whitened,
            np.eye(3),
            atol=2.0e-15,
        )

    def test_quadratic_form_matches_the_cholesky_solve(self):
        """v^T P v must equal the sum of squares of L^-1 (v / scale).

        This is the identity the accuracy score E = delta^T C^-1 delta
        relies on, checked at one asymmetric vector with mixed signs.
        """
        driver = emulator_driver()
        precision = driver.get_precision(covariance=self.toy_covariance())
        vector = np.array([
            0.2,
            -0.4,
            0.8,
        ])
        solved = np.linalg.solve(self.FACTOR, vector)
        expected = np.sum(solved**2)
        actual = (vector * self.SCALE) @ precision @ (vector * self.SCALE)
        self.assertAlmostEqual(
            actual,
            expected,
            places=14,
            msg="The whitened inverse mis-weights the "
                "quadratic form across the scale gap.",
        )

    def test_asymmetric_covariance_is_refused(self):
        """An off-diagonal perturbation must stop with the symmetry error."""
        driver = emulator_driver()
        covariance = self.toy_covariance()
        covariance[0, 1] *= 1.1
        with self.assertRaisesRegex(ValueError, "asymmetric"):
            driver.get_precision(covariance=covariance)


if "__main__" == __name__:
    unittest.main(verbosity=2)
