"""E5: matter-spectrum emulator accuracy against CAMB, plus a precision check.

E5 is the name the Cocoa projects share for the hybrid matter-emulator
study (lsst_y1 numbers its emulated-pipeline checks E1-E4 and this study
E5). An emulator is a trained network that approximates a Boltzmann-code
output, here the matter power spectra. The study replaces CAMB's matter
power spectra by emulator predictions at 50 broad and 25 focused saved
cosmologies (tests/fisher_reference/w0wa/), keeps CAMB for distances,
growth and the other background inputs, and scores each prediction
difference with the joint data covariance:
E = (d_emul - d_CAMB)^T C^-1 (d_emul - d_CAMB).

The sweep runs compare_emulator_camb.py in a separate Python process, so
the compiled likelihood state of this pytest process is never touched. A
saved Fisher reference can add the 68% and 95% contours to its plot.

Pass and fail: missing emulator files skip the test. A missing CAMB
prediction, or a run with no valid comparison, fails it through the
driver's exit status. Large errors at broad-prior points are advisory,
because the emulator is an approximation whose error the study reports
rather than cuts. After a failure, look first in the output folder the
test prints, under chains/hybrid_emulator_tests/.
"""

import os
import sys
import unittest

os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))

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
        from datetime import datetime, timezone
        from pathlib import Path
        import subprocess

        project = Path(__file__).resolve().parents[2]
        root = project.parents[1]
        code = Path(os.environ.get(
            "EMULATOR_CODE_DIR", root / "external_modules/code/emulators/emultrf",
        ))
        data = Path(os.environ.get(
            "EMULATOR_DATA_DIR", root / "external_modules/data/emultrf",
        ))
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
            self.skipTest("Matter emulator inputs are not installed: " + ", ".join(missing))

        # Each invocation gets its own output folder. Earlier scientific
        # results are retained, including failed draws and their provenance.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / (stamp + "_" + str(os.getpid()))
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        print("E5 matter-spectrum emulator accuracy:", output, flush=True)
        frozen = project / "tests/fisher_reference/w0wa"
        prior = frozen / "prior_50.txt"
        focused = frozen / "focused_25.txt"
        # A missing row changes the denominator even when CAMB itself succeeds.
        # rows = the non-empty lines of the table that are not "#" comments.
        for path, count in ((prior, 50), (focused, 25)):
            rows = [s for s in path.read_text().splitlines() if s.strip() and not s.startswith("#")]
            self.assertEqual(len(rows), count, str(path))
        result = subprocess.run(
            [sys.executable, str(project / "tests/compare_emulator_camb.py"),
             "--points", str(prior), "--local-points", str(focused),
             "--advisory", "--output", str(output)],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


class TestJointMetric(unittest.TestCase):
    """A change of xi/Map3 units must not spoil the inverse covariance."""

    def test_equilibrated_precision(self):
        """Check the driver's inverse covariance on entries of very different size.

        The xi rows and the Map3 rows of the joint covariance differ by many
        orders of magnitude. get_precision in compare_emulator_camb.py
        divides out the diagonal scales, inverts the resulting correlation
        matrix through its Cholesky factor L (R = L L^T) and restores the
        scales. The toy covariance here has scales 1e-12, 1e-6 and 1, and
        its correlation part is known exactly, so three properties can be
        checked against direct linear algebra:
          - the returned precision is exactly symmetric;
          - in the rescaled (unit-diagonal) variables, R times the
            precision is the identity to 2e-15, a few double-precision
            roundings for entries of order one;
          - a quadratic form v^T P v equals the sum of squares of L^-1 v.
        Finally an asymmetric covariance must still be refused by the
        symmetry check. A failure points to the rescaling in get_precision.
        patch.object temporarily replaces ci.get_joint_covariance with a
        function returning the toy matrix, and restores it at the end of
        the with block.
        """
        from pathlib import Path
        import runpy
        from unittest.mock import patch
        import numpy as np

        project = Path(__file__).resolve().parents[2]
        driver = runpy.run_path(str(project / "tests/compare_emulator_camb.py"))
        factor = np.array([[1., 0., 0.], [.7, 1., 0.], [.4, -.3, 1.]])
        scale = np.array([1e-12, 1e-6, 1.])
        covariance = (factor @ factor.T) * np.outer(scale, scale)
        with patch.object(driver["ci"], "get_joint_covariance", return_value=covariance):
            precision = driver["get_precision"]()
        np.testing.assert_array_equal(precision, precision.T)
        whitened_metric = precision * np.outer(scale, scale)
        np.testing.assert_allclose((factor @ factor.T) @ whitened_metric,
                                   np.eye(3), atol=2e-15)
        vector = np.array([.2, -.4, .8])
        expected = np.sum(np.linalg.solve(factor, vector)**2)
        actual = (vector * scale) @ precision @ (vector * scale)
        self.assertAlmostEqual(actual, expected, places=14)

        # A genuinely asymmetric covariance still fails the normal check.
        covariance[0, 1] *= 1.1
        with patch.object(driver["ci"], "get_joint_covariance", return_value=covariance):
            with self.assertRaisesRegex(ValueError, "asymmetric"):
                driver["get_precision"]()


if __name__ == "__main__":
    unittest.main(verbosity=2)
