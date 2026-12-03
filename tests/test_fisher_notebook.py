"""Check the numbered examples' datasets and the native IA response they use.

Two groups of checks, neither running a forecast:

  - The synthetic examples 3 (NLA) and 4 (TATT) must declare no mask and
    no compression, their geometry keys must give the released row layout
    (200 xi+, 200 xi-, 80 Map3), and their ASCII covariance must keep the
    xi-Map3 cross block nonzero.
  - The native projection on tiny supplied tables must respond to the
    quadratic-IA power prescription (power_mode) and the IA signs, and
    revisiting the first prescription must reproduce its result bit for
    bit, so no state survives from the other mode.

Passing means both the published row bookkeeping and the IA state
handling of the compiled model hold; no tolerance beyond bitwise and
exact comparisons is involved.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_fisher_notebook.py
"""

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest
from getdist import IniFile
from cobaya.yaml import yaml_load_file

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

PROJECT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("number", [3, 4])
def test_numbered_covariance_keeps_all_rows_and_the_cross_block(number):
    """Read the numbered YAML and its ASCII dataset, without initializing theory.

    Cases 3 and 4 (the synthetic NLA and TATT vectors) keep every row and
    the full joint covariance, including its xi-Map3 cross block.
    """
    from cobaya.likelihoods.des_3pcf.survey import (
        ARCMIN_TO_RADIAN, read_covariance, survey_rows)

    # Step 1: the dataset named by the example yaml.
    info = yaml_load_file(str(PROJECT / f"EXAMPLE_EVALUATE{number}.yaml"))
    dataset = info["likelihood"]["des_3pcf.joint_shear"]["data_file"]
    inputs = IniFile(str(PROJECT / "data" / dataset))
    assert "" == inputs.string("mask_file")
    assert "" == inputs.string("compression_file")

    # Step 2: the rows its geometry keys define: 200 xi+, 200 xi-, 80 Map3.
    radii = [float(value) for value in inputs.string("map3_radii_arcmin").split()]
    rows = survey_rows(
        nbin=inputs.int("source_ntomo"),
        aperture_radii=np.asarray(radii) * ARCMIN_TO_RADIAN,
        xi_edges=np.geomspace(
            inputs.float("theta_min_arcmin"),
            inputs.float("theta_max_arcmin"),
            inputs.int("n_theta") + 1,
        ) * ARCMIN_TO_RADIAN,
    )
    counts = []
    for kind in (
        "xip",
        "xim",
        "map3",
    ):
        counts.append(int(np.sum(rows.kind == kind)))
    assert counts == [
        200,
        200,
        80,
    ], f"xip, xim, map3 row counts are {counts}"

    # Step 3: the ASCII covariance covers all 480 rows, cross block included.
    covariance = read_covariance(path=inputs.relativeFileName("cov_file"), size=480)
    assert np.any(0.0 != covariance[:400, 400:]), "the xi-Map3 cross block is zero"
    # These Gaussian widths are read by the numbered likelihood; their
    # truncation bounds are not extra Gaussian Fisher information.
    assert 0.011 == info["params"]["DES_DZ_S3"]["prior"]["scale"]


def test_native_ia_signs_power_choices_and_restoration(compiled):
    """Check C projections on tiny supplied tables, without a forecast driver.

    The analytic bispectrum input of the harness (baseline_input) avoids a
    BiHalofit computation. Its power table does not evolve as the growth
    factor squared, D(z)^2, so changing the quadratic-IA power prescription
    produces a detectable physical change.

    The loop runs power_mode 2, then 0, then 2 again. Without IA (the
    first parameter set) the two modes must agree exactly; with IA they
    must differ, opposite IA signs must differ, and the final run must
    reproduce the first bit for bit (no state kept from mode 0).
    """
    from theory.bihalofit.variance import reference_physics_model

    model = reference_physics_model(
        factory=compiled.production.PhysicsModelWithBispectrum,
        **u.supplied_inputs(),
        baseline=u.baseline_input(),
    )
    ell = np.geomspace(
        30.0,
        3000.0,
        12,
    )
    sides = np.ascontiguousarray(np.repeat(
        ell[:, None],
        3,
        axis=1,
    ))
    triplets = np.array([[
        0,
        0,
        0,
    ], [
        1,
        1,
        1,
    ]], dtype=np.int32)
    results = []
    for mode in (
        2,
        0,
        2,
    ):
        signals = np.empty((
            3,
            2,
            12,
        ))
        for case, (
            a1,
            a2,
            bta,
        ) in enumerate(
            (
                (
                    0.0,
                    0.0,
                    0.0,
                ),
                (
                    -0.2,
                    0.4,
                    0.91,
                ),
                (
                    0.2,
                    -0.4,
                    0.91,
                ),
            ),
        ):
            for index, bins in enumerate(triplets):
                signals[case, index] = model.projected(
                    sides=sides,
                    bins=bins,
                    parameters={
                        "a1": a1,
                        "a2": a2,
                        "bta": bta,
                        "ct": 0.0,
                        "power_mode": mode,
                    },
                )
        results.append(signals)
    (
        nonlinear,
        linear,
        restored,
    ) = results
    assert np.all(np.isfinite(nonlinear))
    assert not np.array_equal(nonlinear[1], nonlinear[2])
    assert not np.array_equal(nonlinear[1:], linear[1:])
    np.testing.assert_array_equal(nonlinear[0], linear[0])
    np.testing.assert_array_equal(nonlinear, restored)
