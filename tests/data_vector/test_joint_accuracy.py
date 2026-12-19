"""Fast checks for joint draws, retained-mode distances and MPI row order.

Run with python -m pytest projects/des_3pcf/tests/data_vector/test_joint_accuracy.py
from the activated Cocoa directory. These tests do not evaluate CAMB.
"""

from argparse import Namespace
import hashlib

import numpy as np
import pytest

import check_accuracy as scan


@pytest.mark.parametrize("case", range(1, 7))
def test_point_coordinates(case):
    """Case number selects a different set of active nuisance coordinates.

    Fisher conditioning should keep all sampled parameters and introduce
    no extra dark energy samples in the five ΛCDM configurations.
    """
    source, proposal, trials = scan.read_case(case)
    options = {
        "info": proposal,
        "reference_dir": scan.REFERENCE,
        "bounded": True,
    }
    near, wide = scan.survey_points.draw_points(**options)
    assert len(near) == len(wide) == 25
    assert len(trials) == 13
    expected = set()
    for name, spec in source["params"].items():
        if isinstance(spec, dict) and "prior" in spec:
            expected.add(name)
    for point in near + wide:
        assert set(point) == expected
        assert point["omegab"] * (point["H0"] / 100)**2 < 0.035
        if case == 6:
            assert point["w"] >= -1.35
            assert point["w0pwa"] <= -0.7
        else:
            assert "w0pwa" not in point

    metadata = scan.survey_points.point_source(**options)
    missing = set(metadata["prior_only_parameters"])
    if case in (4, 5):
        assert missing == {"DES_A2_1", "DES_A2_2", "DES_BTA_1"}
    else:
        assert not missing


def test_control_isolation():
    """An isolated refinement must leave the other native factors alone."""
    trials = scan.settings(baseline={"accuracy_boost": 1.1})
    base = trials["ordinary"]
    # The native resolver owns these controls. Bispectrum refinement and
    # fit-redshift sampling belong to the Python theory, so neither
    # bispectrum_boost nor fit_z_boost is a native control.
    expected_controls = {
        "accuracy_boost", "integration_accuracy_boost",
        "chi_boost", "kernel_boost", "source_boost",
        "power_table_boost", "feedback_table_boost",
        "feedback_z_boost", "feedback_k_boost",
        "feedback_u_boost", "feedback_v_boost",
        "variance_mass_boost", "variance_a_boost",
        "variance_radius_boost", "variance_inverse_boost",
        "triangle_boost", "multipole_boost", "angular_boost",
        "fft_boost", "profile_boost", "profile_upsample_boost",
        "aperture_ell_boost", "aperture_phi_boost",
        "xi_ell_boost", "xi_theta_boost",
        "covariance_ell_boost", "covariance_window_boost",
        "covariance_phi_boost", "covariance_radius_boost",
        "covariance_k_boost", "covariance_mass_boost",
    }
    expected_refinements = {
        "xi_ell_boost", "xi_theta_boost", "chi_boost",
        "kernel_boost", "source_boost", "power_table_boost",
        "triangle_boost", "multipole_boost", "angular_boost",
        "fft_boost",
    }
    assert set(base) == expected_controls
    assert set(scan.FACTORS) == expected_refinements
    for key in scan.FACTORS:
        assert trials[key][key] == trials["reference"][key]
        assert base[key] < trials[key][key] < trials["finer"][key]
        for other in base:
            if key != other:
                assert trials[key][other] == base[other]


def test_projection_keeps_cross_term():
    """A toy compression mixes shear and Map3 into both retained modes.

    Directly solve with the retained covariance. Dropping its off-diagonal
    elements or ignoring the signed cross term gives a different result.
    """
    matrix = np.array([[1, 0, 1], [0, 1, -1]], dtype=float)
    covariance = matrix @ np.diag([1.0, 2.0, 0.5]) @ matrix.T
    precision = scan.u.joint_precision(covariance=covariance)
    shear = matrix @ np.array([1.0, 3.0, 0.0])
    aperture = matrix @ np.array([0.0, 0.0, 3.0])
    total = shear + aperture
    candidate = np.array([[total, shear]])
    target = np.zeros_like(candidate)
    scores = scan.distances(
        candidate=candidate,
        target=target,
        precision=precision,
    )
    expected = total @ np.linalg.solve(covariance, total)
    assert scores[0, 0] == pytest.approx(expected)
    assert scores[0, 3] != 0
    assert np.sum(scores[0, 1:]) == pytest.approx(expected)
    candidate[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        scan.distances(
            candidate=candidate,
            target=target,
            precision=precision,
        )


def test_rank_order():
    """Use the actual gather rule with serial, two-rank and Puma partitions."""
    rows = list(range(25))
    for ranks in (1, 2, 18):
        parts = []
        for rank in range(ranks):
            parts.append(list(enumerate(rows))[rank::ranks])
        assert scan.ordered(parts=parts, count=25) == rows
    with pytest.raises(ValueError, match="Missing"):
        scan.ordered(parts=[[(0, 1)]], count=2)
    with pytest.raises(ValueError, match="repeated"):
        scan.ordered(parts=[[(0, 1)], [(0, 2)]], count=2)


def test_focused_and_broad_limits(tmp_path):
    """Broad ordinary misses are advisory; a focused miss fails.

    tmp_path is a pytest directory for the scores of this toy experiment.
    Exact equality with the strict limit fails, as does a drifting reference.
    """
    scores = np.zeros((75, 4))
    stability = scores.copy()
    scores[70, 0] = 0.5
    records = {
        "ordinary": scores,
        "ordinary_vs_finer": scores.copy(),
        "reference_vs_finer": stability,
    }
    assert scan.report(
        records=records,
        folder=tmp_path,
        stage="nmodels",
    )
    scores[24, 0] = 0.2
    assert not scan.report(
        records=records,
        folder=tmp_path,
        stage="nmodels",
    )
    scores[24, 0] = 0.19
    stability[74, 0] = 0.2
    assert not scan.report(
        records=records,
        folder=tmp_path,
        stage="nmodels",
    )
    stability[74, 0] = 0.0
    records["ordinary_vs_finer"][0, 0] = 0.2
    assert not scan.report(
        records=records,
        folder=tmp_path,
        stage="nmodels",
    )
    summary = (tmp_path / "nmodels.tsv").read_text()
    assert "ordinary_vs_finer\tfocused\t25" in summary
    assert "\trequired\tfail" in summary
    assert "ordinary\tbroad\t50" in summary
    assert "\tadvisory\tadvisory" in summary


def test_collinear_refinements_can_cancel_the_ordinary_gate(tmp_path):
    """Two small aligned shifts can make the ordinary-to-finer error large.

    Each adjacent scalar distance is 0.19, but the sum of their residuals
    has distance 0.76. The report must test that direct comparison.
    """
    ordinary = np.zeros((1, 2, 1))
    reference = ordinary.copy()
    finer = ordinary.copy()
    reference[0, 0, 0] = np.sqrt(0.19)
    finer[0, 0, 0] = 2.0 * np.sqrt(0.19)
    precision = np.eye(1)
    ordinary_scores = scan.distances(
        candidate=ordinary,
        target=reference,
        precision=precision,
    )
    stability_scores = scan.distances(
        candidate=reference,
        target=finer,
        precision=precision,
    )
    direct_scores = scan.distances(
        candidate=ordinary,
        target=finer,
        precision=precision,
    )
    assert ordinary_scores[0, 0] == pytest.approx(0.19)
    assert stability_scores[0, 0] == pytest.approx(0.19)
    assert direct_scores[0, 0] == pytest.approx(0.76)

    records = {
        "ordinary": np.repeat(ordinary_scores, 50, axis=0),
        "ordinary_vs_finer": np.repeat(direct_scores, 50, axis=0),
        "reference_vs_finer": np.repeat(stability_scores, 50, axis=0),
    }
    assert not scan.report(records=records, folder=tmp_path, stage="scan")


def test_report_refuses_nonfinite_saved_scores(tmp_path):
    """A nonfinite score cannot be written as an apparent survey result."""
    zeros = np.zeros((50, 4))
    records = {
        "ordinary": zeros.copy(),
        "ordinary_vs_finer": zeros.copy(),
        "reference_vs_finer": zeros.copy(),
    }
    records["ordinary"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        scan.report(records=records, folder=tmp_path, stage="scan")
    assert not (tmp_path / "scan.tsv").exists()


def test_nmodels_refuses_stale_scan_before_predictions(tmp_path):
    """The held rows cannot join a scan from other inputs or point bytes.

    The archive has valid shapes, so only the saved source fingerprint
    and exact point-file hash can stop an invalid combination.
    """
    point_file = tmp_path / "points.npz"
    point_file.write_bytes(b"first set of points")
    point_id = hashlib.sha256(point_file.read_bytes()).hexdigest()
    prefix = np.zeros((50, 2, 1))
    np.savez(
        tmp_path / "scan_predictions.npz",
        point_id=point_id,
        stamp="old inputs",
        covariance=np.eye(1),
        ordinary=prefix,
        reference=prefix,
        finer=prefix,
    )
    args = Namespace(output=tmp_path, stage="nmodels")
    trials = {
        "ordinary": {},
        "reference": {},
        "finer": {},
    }
    points = [{} for index in range(75)]
    with pytest.raises(ValueError, match="changed inputs"):
        scan.measure(
            source={},
            trials=trials,
            points=points,
            args=args,
            comm=None,
            stamp="new inputs",
        )

    point_file.write_bytes(b"points with newly appended rows")
    with pytest.raises(ValueError, match="different draws"):
        scan.measure(
            source={},
            trials=trials,
            points=points,
            args=args,
            comm=None,
            stamp="old inputs",
        )
