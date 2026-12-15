"""Check triangle geometry and angular-order truncation in the survey estimator.

Only FFT/aperture geometry is prepared here; no physical model is run.
The mask comparison contracts a supplied complex correlation array, so
the expected answer is an explicit retained-triangle sum independent of
the transform. This catches flattened-axis and cut-placement mistakes.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_estimator_geometry.py
"""

from pathlib import Path
import numpy as np
import pytest
from cosmolike_des_3pcf_interface.production import TransformPlan
from cobaya.likelihoods.des_3pcf.survey import survey_rows
PROJECT = Path(__file__).resolve().parents[1]
COCOA = PROJECT.parents[1]


def engine(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    side_keep=None,  # selection mask for the radial side bins
    rule="geometric",  # rule selecting a representative separation within each radial bin
    offset=0.0,  # fractional displacement for the radial-bin representative
):
    """Prepare three radial bins and one aperture at inexpensive angular order."""
    rows = survey_rows(
        nbin=1,
        aperture_radii=[0.003],
        xi_edges=None,
    )
    return TransformPlan.for_aperture(
        bins=np.ascontiguousarray(rows.bins, dtype=np.int32),
        filters=np.ascontiguousarray(rows.angles),
        theta_lower=0.001 * np.exp(0.3 * np.arange(3)),
        phi=(np.arange(4) + 0.5) * np.pi / 4,
        dlnt=0.3,
        dphi=np.pi / 4,
        ell_min=20.0,
        ell_max=3000.0,
        minimum_size=64,
        lmax=0,
        mmax=0,
        nmu=4,
        side_keep=side_keep,
        representative_rule=rule,
        representative_offset=offset,
        transform_options={"npsi": 20},
    )


def test_side_cut_keeps_original_transform_and_contracts_only_retained_bins(compiled):
    """A noncontiguous side selection retains both side axes in their FFT bank."""
    complete = engine(compiled=compiled)
    keep = np.array([
        True,
        False,
        True,
    ])
    selected = engine(compiled=compiled, side_keep=keep)
    np.testing.assert_array_equal(x=complete.ell, y=selected.ell)
    random = np.random.default_rng(seed=27)
    gamma_real = random.normal(size=(
        4,
        3,
        3,
        4,
    ))
    gamma_imag = random.normal(size=gamma_real.shape)
    real = complete.weights_real.reshape(
        1,
        4,
        3,
        3,
        4,
    )
    imag = complete.weights_imag.reshape(
        1,
        4,
        3,
        3,
        4,
    )
    expected = 0.0
    for first in (0, 2):
        for second in (0, 2):
            expected += np.sum(real[0, :, first, second] * gamma_real[:, first, second])
            expected -= np.sum(imag[0, :, first, second] * gamma_imag[:, first, second])
    actual = compiled.production.aperture_apply(
        wr=selected.weights_real,
        wi=selected.weights_imag,
        gr=gamma_real.reshape(
            1,
            4,
            -1,
        ),
        gi=gamma_imag.reshape(
            1,
            4,
            -1,
        ),
    )[0, 0]
    np.testing.assert_allclose(
        actual=actual,
        desired=expected,
        rtol=2.0e-14,
    )
    keep[:] = False
    np.testing.assert_array_equal(x=selected.side_keep, y=[
        True,
        False,
        True,
    ])
    restored = engine(compiled=compiled)
    np.testing.assert_array_equal(x=complete.weights_real, y=restored.weights_real)


@pytest.mark.parametrize("offset", [0.0, -0.015226])
def test_area_representative_uses_radial_area_measure(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    offset,  # fractional displacement for the radial-bin representative
):
    """The analytic representative equals integral(t^2 dt)/integral(t dt)."""
    selected = engine(
        compiled=compiled,
        rule="area_weighted",
        offset=offset,
    )
    lower = 0.001 * np.exp(0.3 * np.arange(3))
    upper = lower * np.exp(0.3)
    expected = (2.0 / 3.0) * (upper**3 - lower**3) / (upper**2 - lower**2)
    expected += lower * offset
    np.testing.assert_allclose(
        actual=selected.representative_sides,
        desired=expected,
        rtol=3.0e-15,
    )
    geometric = engine(compiled=compiled)
    assert 0.0 < np.max(np.abs(selected.weights_real - geometric.weights_real))


@pytest.mark.parametrize("mask", [
    [
        1,
        0,
        1,
    ],
    [True, False],
    [
        False,
        False,
        False,
    ],
])
def test_invalid_side_masks_fail_before_fft_setup(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    mask,  # invalid radial-side selection submitted to the transform setup
):
    """Integer, mismatched and empty selections cannot define triangle cuts."""
    with pytest.raises(ValueError, match="side_keep"):
        engine(compiled=compiled, side_keep=mask)


def test_archived_lower_edge_selection():
    """The yaml's 8-arcmin cut keeps bins 11-19 of the archived 0.5-80 bank."""
    # Cobaya's reader resolves the yaml's !defaults tag.
    from cobaya.yaml import yaml_load_file

    settings = yaml_load_file(
        str(Path(__file__).resolve().parents[1] / "likelihood/joint_shear.yaml"),
    )
    edges = np.geomspace(
        settings["sas_theta_min_arcmin"],
        settings["sas_theta_max_arcmin"],
        settings["sas_ntheta"] + 1,
    )
    kept = np.flatnonzero(edges[:-1] >= settings["sas_theta_lower_cut_arcmin"])
    np.testing.assert_array_equal(
        x=kept,
        y=np.arange(11, 20),
        err_msg="likelihood/joint_shear.yaml no longer keeps side bins 11-19 of the "
                "archived bank; the saved Map3 rows assume exactly those bins.",
    )


def test_representative_outside_its_bin_is_refused(compiled):
    """An area-weighted side shifted below its bin's lower edge is refused."""
    with pytest.raises(ValueError, match="outside its bin"):
        engine(
            compiled=compiled,
            rule="area_weighted",
            offset=-0.5,
        )


# Check the opening-angle multipole cutoff of the Map3 aperture plan.
#
# Terms used in this file:
#   multipole cutoff = the shear three-point function is expanded as a
#       Fourier series in the opening angle between two triangle sides;
#       the cutoff is the largest series order n kept.
#   map_mmax = the likelihood key holding that cutoff for the Map3
#       aperture transform (likelihood/joint_shear.yaml).
#   map_lmax = the Legendre cutoff of the bispectrum's angular expansion
#       in the same transform, a separate truncation (the published
#       theory configuration used Lmax = 50).
#
# The published DES Y3 measurement and its theory kept multipoles up to
# n = 100; the likelihood default is map_mmax = 20. This test runs
# EXAMPLE_EVALUATE3 (CAMB, the bispectrum block and the joint xi + Map3
# likelihood) at its fiducial point once per cutoff and bounds the
# difference two ways: the largest relative change of a Map3 row, and the
# covariance-weighted distance d^T C^-1 d of the full-vector change d
# with the joint covariance C. The distance is the quadratic form of the
# difference between the two computations, so it measures their
# disagreement directly; the loaded data vector never enters it. A
# second test does the same for map_lmax = 20 against 50, the truncation
# that dominates the angular error. Neither establishes convergence of
# Fisher derivatives, only of the mean at the fiducial.
# Every evaluation passes cached=False: Cobaya otherwise serves a
# revisited point from its state cache without calling logp, and
# last_datavector would still hold the previous point's vector.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/test_estimator_geometry.py

# Bounds on the map_mmax = 20 vs 100 difference at the fiducial. The
# measured values are about 2e-10 (relative Map3 change) and 6e-18
# (covariance-weighted distance); the bounds leave two and six orders of
# magnitude of room while staying far below any analysis-relevant size
# (the project's accuracy comfort target is a distance below 0.2).
RELATIVE_BOUND = 1.0e-8
DISTANCE_BOUND = 1.0e-12

# Bounds on the map_lmax = 20 vs 50 difference. The measured values are
# about 2.6e-3 (relative Map3 change) and 1.2e-3 (distance): adequate for
# the mean, well inside the 0.2 accuracy target, and kept here so a
# change of either default shows up.
LMAX_RELATIVE_BOUND = 5.0e-3
LMAX_DISTANCE_BOUND = 1.0e-2


def evaluate_with_cutoff(
    mmax,  # largest opening-angle multipole passed to the likelihood
    lmax=None,  # optional Legendre cutoff map_lmax; None keeps the default
):
    """Evaluate EXAMPLE_EVALUATE3 at its fiducial with one map_mmax.

    Arguments:
      mmax = the opening-angle multipole cutoff handed to the likelihood as
             map_mmax; the aperture plan is rebuilt for each value, so every
             cutoff needs its own model.
      lmax = optional Legendre cutoff map_lmax; None keeps the default.
    Returns:
      (vector, map_indices, covariance) = the full data vector, the
      positions of its Map3 rows, and the joint covariance the
      likelihood installed (identical for every cutoff: the covariance
      is read from the released file, not computed).
    """
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    import cosmolike_des_3pcf_interface as ci

    info = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE3.yaml"))
    point = dict(info["sampler"]["evaluate"]["override"])
    info.pop("sampler")
    info.pop("output")
    info["theory"]["camb"]["path"] = str(COCOA / "external_modules/code/CAMB")
    info["likelihood"]["des_3pcf.joint_shear"]["map_mmax"] = mmax
    if lmax is not None:
        # The projection settings carry their own lmax, which must equal
        # map_lmax; copy the whole default block with lmax changed.
        defaults = yaml_load_file(str(PROJECT / "likelihood/joint_shear.yaml"))
        projection = dict(defaults["projection_settings"], lmax=lmax)
        info["likelihood"]["des_3pcf.joint_shear"]["map_lmax"] = lmax
        info["likelihood"]["des_3pcf.joint_shear"]["projection_settings"] = projection

    with get_model(info_or_yaml_or_file=info) as model:
        likelihood = model.likelihood["des_3pcf.joint_shear"]
        model.logposterior(params_values=point, cached=False)
        vector = np.array(likelihood.last_datavector, copy=True)
        map_indices = np.array(likelihood.map_indices, copy=True)
        covariance = np.array(ci.get_joint_covariance(), copy=True)
    return (
        vector,
        map_indices,
        covariance,
    )


def test_default_cutoff_matches_the_measurement_cutoff():
    """map_mmax = 20 must reproduce the n = 100 vector within the bounds."""
    (
        default,
        map_indices,
        covariance,
    ) = evaluate_with_cutoff(mmax=20)
    (
        reference,
        _,
        _,
    ) = evaluate_with_cutoff(mmax=100)

    # Both probes are present and every row is computed.
    assert 0 < map_indices.size and map_indices.size < default.size
    assert np.all(np.isfinite(default)) and np.all(np.isfinite(reference))
    assert np.any(0.0 != reference[map_indices])

    # The largest relative change of a Map3 row; the xi rows do not
    # depend on the aperture cutoff, so only the Map3 rows are compared
    # row by row.
    change = default - reference
    relative = np.max(np.abs(change[map_indices] / reference[map_indices]))

    # d^T C^-1 d of the full-vector change: one scalar that weights
    # every row by the measurement errors and their correlations.
    distance = change @ np.linalg.solve(covariance, change)

    print(
        f"map_mmax 20 vs 100: max |dMap3/Map3| = {relative:.3e}, "
        f"d^T C^-1 d = {distance:.3e}",
    )
    assert relative < RELATIVE_BOUND
    assert distance < DISTANCE_BOUND


def test_default_legendre_cutoff_against_the_published_lmax():
    """map_lmax = 20 must stay within the bounds of map_lmax = 50."""
    (
        default,
        map_indices,
        covariance,
    ) = evaluate_with_cutoff(mmax=20)
    (
        reference,
        _,
        _,
    ) = evaluate_with_cutoff(mmax=20, lmax=50)
    change = default - reference
    relative = np.max(np.abs(change[map_indices] / reference[map_indices]))
    distance = change @ np.linalg.solve(covariance, change)
    print(
        f"map_lmax 20 vs 50: max |dMap3/Map3| = {relative:.3e}, "
        f"d^T C^-1 d = {distance:.3e}",
    )
    assert relative < LMAX_RELATIVE_BOUND
    assert distance < LMAX_DISTANCE_BOUND
