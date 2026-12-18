"""Check count refinement separately from the physical convergence tests.

These checks establish what a control changes. They do not claim that a
larger count has converged a survey calculation. Input table resolution,
integration limits, estimator bins and angular truncations remain separate
physical/numerical choices and must never be changed by an implicit boost.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_accuracy_controls.py
"""

import numpy as np
import pytest

from cosmolike_des_3pcf_interface import covariance_inputs
from cobaya.likelihoods.des_3pcf.survey import survey_rows
import cosmolike_des_3pcf_interface as ci


def test_los_order_refinement_does_not_compound():
    """Refining twice from one baseline order must give the same order.

    The line of sight is a Gauss-Legendre rule, so a boost scales its
    order: ceil(4 * 1.1 * 1.5) = ceil(6.6) = 7. A second resolution from
    the same baseline repeats that answer instead of refining 7 again.
    """
    controls = dict(accuracy_boost=1.1, chi_boost=1.5)
    first = ci.accuracy_los_count(accuracy=controls, count=4)
    second = ci.accuracy_los_count(accuracy=controls, count=4)
    assert first == second, f"orders {first} and {second} from one baseline"
    assert 7 == first, f"order {first} after refining 4"
    unrefined = ci.accuracy_los_count(accuracy=dict(), count=4)
    assert 4 == unrefined, f"order {unrefined} without a boost"


@pytest.mark.parametrize(
    "name",
    [
        "chi_boost",
        "kernel_boost",
        "source_boost",
        "power_table_boost",
        "triangle_boost",
        "multipole_boost",
        "angular_boost",
        "fft_boost",
        "profile_boost",
        "profile_upsample_boost",
        "aperture_ell_boost",
        "aperture_phi_boost",
        "xi_ell_boost",
        "xi_theta_boost",
        "covariance_ell_boost",
        "covariance_window_boost",
        "covariance_phi_boost",
        "covariance_radius_boost",
        "covariance_k_boost",
        "covariance_mass_boost",
    ],
)
def test_individual_controls_do_not_change_unrelated_counts(name):
    """Every stage-only knob must leave all other stage multipliers at one."""
    controls = ci.init_3pcf_accuracy(value={name: 2.0})
    for other, value in controls.items():
        if other == name:
            assert 2.0 == value, f"{name} = {value}"
        else:
            assert 1.0 == value, f"{name} changed {other} to {value}"
    # Doubling 9 endpoint nodes keeps both ends: 2*(9-1)+1 = 17.
    # A fixed integration rule has no shared nodes and doubles to 18.
    endpoint_count = ci.accuracy_count(
        accuracy=controls,
        baseline=9,
        stage=name,
        endpoints=True,
    )
    assert 17 == endpoint_count, f"{name}: endpoint doubling gave {endpoint_count}"
    integration_count = ci.accuracy_count(
        accuracy=controls,
        baseline=9,
        stage=name,
        integration=True,
    )
    assert 18 == integration_count, f"{name}: rule doubling gave {integration_count}"


def test_global_integration_and_sampling_have_distinct_effects():
    """Separate interpolation density from fixed-rule node counts."""
    sampling = dict(accuracy_boost=2.0)
    integration = dict(integration_accuracy_boost=3.0)
    # (controls, stage, counted as endpoint grid, expected count from 9).
    cases = (
        (
            sampling,
            "triangle_boost",
            True,
            17,
        ),
        (
            sampling,
            "angular_boost",
            False,
            9,
        ),
        (
            integration,
            "triangle_boost",
            True,
            9,
        ),
        (
            integration,
            "angular_boost",
            False,
            27,
        ),
    )
    for (
        controls,
        stage,
        endpoints,
        expected,
    ) in cases:
        if endpoints:
            count = ci.accuracy_count(
                accuracy=controls,
                baseline=9,
                stage=stage,
                endpoints=True,
            )
        else:
            count = ci.accuracy_count(
                accuracy=controls,
                baseline=9,
                stage=stage,
                integration=True,
            )
        assert count == expected, f"{controls}, {stage}: {count} != {expected}"
    baseline = {
        "lmax": 3,
        "ell_min": 20.0,
        "ell_max": 3000.0,
    }
    resolved = ci.accuracy_projection_settings(accuracy=integration, baseline=baseline)
    assert 3 == resolved["lmax"]
    assert 20.0 == resolved["ell_min"]
    assert 3000.0 == resolved["ell_max"]
    assert 90 == resolved["nmu_log"]
    assert baseline == {
        "lmax": 3,
        "ell_min": 20.0,
        "ell_max": 3000.0,
    }


@pytest.mark.parametrize("value", [
    0.0,
    -1.0,
    np.inf,
    np.nan,
    True,
])
def test_bad_boost_refused_before_preparation(value):
    """Count controls have a named failure before any C allocation can occur."""
    with pytest.raises(ValueError, match="accuracy_boost"):
        ci.init_3pcf_accuracy(value={"accuracy_boost": value})
    with pytest.raises(ValueError, match="Unknown accuracy"):
        ci.init_3pcf_accuracy(value={"chi_bost": 2.0})


@pytest.mark.parametrize("name", ["bispectrum_boost", "fit_z_boost"])
def test_projection_refuses_theory_controls(name):
    """Projection of a supplied bispectrum cannot refine its original fit."""
    with pytest.raises(ValueError, match="Unknown accuracy"):
        ci.init_3pcf_accuracy(value={name: 2.0})


def test_covariance_controls_refine_only_declared_integrals():
    """Mass-only refinement must not alter ell nodes, source labels or bin edges."""
    rows = survey_rows(
        nbin=2,
        aperture_radii=[0.003],
        xi_edges=[0.001, 0.002],
    )
    grids = {}
    for name in (
        "ell",
        "window_ell",
        "phi",
        "radius",
        "k",
        "mass",
    ):
        grids[name] = {
            "lower": 0.1,
            "upper": 2.0,
            "count": 3,
        }
    grids["profile_radius"] = np.array([
        0.0,
        0.01,
        0.03,
        0.1,
    ])
    arguments = {
        "kind": rows.kind.tolist(),
        "bins": rows.bins,
        "angles": rows.angles,
        "noise": np.eye(2),
        "grids": grids,
        "physical": {"large_area": 1, "noise_mode": 1},
        "theta_count": 3,
        "pair_weight": "uniform_area",
    }
    baseline = covariance_inputs(**arguments)
    refined = covariance_inputs(**arguments, accuracy={"covariance_mass_boost": 2.0})
    assert 3 == baseline["mass"].size
    assert 6 == refined["mass"].size
    for name in (
        "ell",
        "dell",
        "theta_edges",
        "row_fields",
        "field_source",
    ):
        np.testing.assert_array_equal(refined[name], baseline[name])
    assert 3 == grids["mass"]["count"]
    # Returned preparation arrays must not borrow a writable caller buffer.
    arguments["noise"][:] = 0.0
    grids["profile_radius"][:] = 4.0
    np.testing.assert_array_equal(baseline["noise"], np.eye(2))
    np.testing.assert_array_equal(baseline["profile_radius"], [
        0.0,
        0.01,
        0.03,
        0.1,
    ])


def test_measured_pair_weights_cannot_be_silently_resampled():
    """A numerical boost cannot invent catalogue pair weights at new angles."""
    rows = survey_rows(
        nbin=2,
        aperture_radii=[],
        xi_edges=[0.001, 0.002],
    )
    grids = {}
    for name in (
        "ell",
        "window_ell",
        "phi",
        "radius",
        "k",
        "mass",
    ):
        grids[name] = {
            "lower": 0.1,
            "upper": 2.0,
            "count": 3,
        }
    grids["profile_radius"] = np.array([
        0.0,
        0.01,
        0.03,
        0.1,
    ])
    with pytest.raises(ValueError, match="new measured pair weights"):
        covariance_inputs(
            kind=rows.kind.tolist(),
            bins=rows.bins,
            angles=rows.angles,
            noise=np.eye(2),
            grids=grids,
            physical={},
            theta_count=3,
            pair_weight=np.ones((rows.values.size, 3)),
            accuracy={"xi_theta_boost": 2.0},
        )
