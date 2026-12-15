"""Check three-leg smoothing, input ownership and its sharp angular support.

The direct multipole reference uses an independently written Legendre
sum with one interpolated W for each side (W = the supplied pixel
window, tabulated at integer ell). Constant-window tests cover
prepared tables, both IA components and both array adapters. Raw matter
and projected-bispectrum queries remain unsmoothed building blocks.
A failure means a window factor reached the wrong leg, was applied
twice, or survived into an unsmoothed model.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_pixel_window.py
"""

import gc
import importlib.util
import os
from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest
from scipy.special import eval_legendre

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


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_constant_window_owned_and_grid_survives_model(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Three legs give W cubed; deleting the model cannot invalidate its grid."""
    inputs = u.physical_inputs()
    factory = getattr(compiled, adapter).PhysicsModel
    original = reference_physics_model(factory=factory, **inputs)
    window = np.full(300001, 0.8)
    supplied = window
    if "notebook" == adapter:
        storage = np.full(600002, 0.8)
        supplied = storage[::2]
    smoothed = reference_physics_model(
        factory=factory,
        **inputs,
        pixel_window=supplied,
    )
    supplied[:] = 0.2
    settings = u.compact_grid_settings(reference_mode=0)
    settings.update(signed_baseline=1)
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.5,
        "a2": 0.8,
        "bta": 0.7,
    }
    baseline = original.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    grid = smoothed.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    ell = np.array([
        100.0,
        220.0,
        350.0,
    ])
    before = grid.multipoles(ell=ell)
    del smoothed
    gc.collect()
    np.testing.assert_array_equal(x=before, y=grid.multipoles(ell=ell))
    for component in (
        0,
        1,
        2,
    ):
        expected = 0.8**3 * baseline.multipoles(ell=ell, component=component)
        actual = grid.multipoles(ell=ell, component=component)
        np.testing.assert_allclose(
            actual=actual,
            desired=expected,
            rtol=3.0e-13,
            atol=1.0e-32,
        )
    restored = reference_physics_model(factory=factory, **inputs)
    restored_grid = restored.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    np.testing.assert_array_equal(
        x=baseline.multipoles(ell=ell),
        y=restored_grid.multipoles(ell=ell),
    )


def test_direct_multipoles_use_window_on_all_three_legs(compiled):
    """The closure leg's angle-dependent window belongs inside the mu integral.

    The reference multiplies an unsmoothed B by one interpolated window
    factor per leg and integrates against each Legendre polynomial with
    24-point Gauss quadrature. The first two legs' factors are constant
    over mu, but the closure leg's length varies with mu, so its factor
    must sit inside the angular integral.
    """
    window = np.exp(-np.arange(1201) / 400.0)
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(
        factory=factory,
        **u.physical_inputs(),
        pixel_window=window,
    )
    raw = reference_physics_model(factory=factory, **u.physical_inputs())
    ell = np.array([
        100.0,
        330.0,
        600.0,
    ])
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.4,
        "a2": 0.6,
        "bta": 0.3,
    }
    nodes, weights = np.polynomial.legendre.leggauss(deg=24)
    polynomials = np.polynomial.legendre.legvander(x=nodes, deg=3)
    expected = np.empty((
        4,
        3,
        3,
    ))
    for first in range(3):
        for second in range(3):
            third = np.sqrt(
                (ell[first] - ell[second])**2
                            + 2 * ell[first] * ell[second] * (1.0 - nodes),
            )
            sides = np.column_stack(
                (
                    np.full(24, ell[first]),
                    np.full(24, ell[second]),
                    third,
                ),
            )
            signal = raw.projected(
                sides=sides,
                bins=bins,
                parameters=parameters,
            )
            np.testing.assert_array_equal(
                x=signal,
                y=model.projected(
                    sides=sides,
                    bins=bins,
                    parameters=parameters,
                ),
            )
            factor = np.prod(
                np.interp(
                    sides,
                    np.arange(window.size),
                    window,
                    left=1.0,
                    right=0.0,
                ),
                axis=1,
            )
            for order in range(4):
                expected[order, first, second] = (order + 0.5) * np.sum(
                    weights * polynomials[:, order] * signal * factor,
                )
    actual = model.multipoles(
        ell=ell,
        bins=bins,
        parameters=parameters,
        lmax=3,
        nmu=24,
    )
    np.testing.assert_allclose(
        actual=actual,
        desired=expected,
        rtol=4.0e-12,
        atol=1.0e-32,
    )


def test_retained_transform_reads_replaced_window_and_restores(compiled):
    """A plan may reuse geometry across windows but must refill physical values."""
    (
        plan,
        arguments,
        weights,
    ) = u.plan_and_weights(compiled=compiled, workers=1)
    settings = u.compact_grid_settings(reference_mode=0)
    settings["lmax"] = arguments["lmax"]
    values = []
    for amplitude in (
        1.0,
        0.7,
        1.0,
    ):
        model = reference_physics_model(
            factory=compiled.production.PhysicsModel,
            **u.physical_inputs(),
            pixel_window=np.full(300001, amplitude),
        )
        grid = model.projection_grid(
            bins=np.array([
                0,
                1,
                0,
            ], dtype=np.int32),
            parameters={},
            settings=settings,
        )
        actual = plan.aperture_from_grid(
            grid=grid,
            weights_real=weights[0],
            weights_imag=weights[1],
        )
        (
            reference_plan,
            _,
            _,
        ) = u.plan_and_weights(compiled=compiled, workers=1)
        expected = reference_plan.aperture_from_multipoles(
            b_l=grid.multipoles(ell=arguments["ell"]),
            weights_real=weights[0],
            weights_imag=weights[1],
        )
        np.testing.assert_array_equal(x=actual, y=expected)
        values.append(actual)
    np.testing.assert_allclose(
        actual=values[1],
        desired=0.7**3 * values[0],
        rtol=3.0e-12,
    )
    np.testing.assert_array_equal(x=values[0], y=values[2])


def test_full_filter_direct_and_prepared_windows(compiled):
    """The full-filter callbacks apply the same three factors exactly once."""
    factory = compiled.production.PhysicsModel
    baseline = reference_physics_model(factory=factory, **u.physical_inputs())
    model = reference_physics_model(
        factory=factory,
        **u.physical_inputs(),
        pixel_window=np.full(300001, 0.8),
    )
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.5,
        "a2": 0.4,
        "bta": 0.7,
    }
    arguments = {
        "ell": np.array([
            100.0,
            220.0,
            400.0,
        ]),
        "dell": np.array([
            80.0,
            160.0,
            200.0,
        ]),
        "phi": (np.arange(4) + 0.5) * np.pi / 2.0,
        "dphi": np.full(4, np.pi / 2.0),
        "filters": np.array([[
            0.001,
            0.002,
            0.003,
        ]]),
    }
    direct = model.aperture_full(
        **arguments,
        bins=bins,
        parameters=parameters,
    )
    expected = baseline.aperture_full(
        **arguments,
        bins=bins,
        parameters=parameters,
    )
    np.testing.assert_allclose(
        actual=direct,
        desired=0.8**3 * expected,
        rtol=3.0e-14,
    )
    settings = u.compact_grid_settings(reference_mode=0)
    settings["prepare_multipoles"] = 0
    grid = model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    baseline_grid = baseline.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    np.testing.assert_allclose(
        actual=grid.aperture_full(**arguments),
        desired=0.8**3 * baseline_grid.aperture_full(**arguments),
        rtol=3.0e-14,
    )


def test_prepared_query_does_not_interpolate_across_first_two_leg_cutoffs(compiled):
    """A discontinuous supplied upper extension must give exact zero outside it."""
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(
        factory=factory,
        **u.physical_inputs(),
        pixel_window=np.ones(301),
    )
    settings = u.compact_grid_settings(reference_mode=0)
    grid = model.projection_grid(
        bins=np.array([
            0,
            1,
            0,
        ], dtype=np.int32),
        parameters={},
        settings=settings,
    )
    ell = np.array([
        100.0,
        300.0,
        np.nextafter(300.0, np.inf),
        400.0,
    ])
    values = grid.multipoles(ell=ell)
    assert np.any(0.0 != values[:, :2, :2])
    np.testing.assert_array_equal(x=values[:, 2:, :], y=0.0)
    np.testing.assert_array_equal(x=values[:, :, 2:], y=0.0)


def test_prepared_nonconstant_window_angular_integral(compiled):
    """Integrate the sampled W3*B linear segments independently at table nodes.

    Between mu nodes the prepared table is linear, so five-point Gauss
    quadrature on each segment integrates its product with every
    Legendre polynomial used here exactly; the two prepared legs'
    window factors multiply the result outside the integral.
    """
    window = np.exp(-np.arange(5001) / 400.0)
    factory = compiled.production.PhysicsModel
    model = reference_physics_model(
        factory=factory,
        **u.physical_inputs(),
        pixel_window=window,
    )
    settings = u.compact_grid_settings(reference_mode=1)
    grid = model.projection_grid(
        bins=np.array([
            0,
            1,
            0,
        ], dtype=np.int32),
        parameters={
            "a1": 0.5,
            "a2": 0.8,
            "bta": 0.7,
        },
        settings=settings,
    )
    axes = grid.axes()
    magnitude = np.exp(axes["log_ell"][3])
    psi = np.exp(axes["log_psi"][-3])
    ell = np.array([magnitude * np.cos(psi), magnitude * np.sin(psi)])
    actual = grid.multipoles(ell=ell)
    nodes, weights = np.polynomial.legendre.leggauss(deg=5)
    mu = axes["mu"]
    for first, second in ((0, 1), (1, 0)):
        third = np.sqrt(
            (ell[first] - ell[second])**2
                        + 2.0 * ell[first] * ell[second] * (1.0 - mu),
        )
        sides = np.column_stack(
            (
                np.full(mu.size, ell[first]),
                np.full(mu.size, ell[second]),
                third,
            ),
        )
        sampled = grid.projected(sides=sides)
        sampled *= np.interp(
            third,
            np.arange(window.size),
            window,
            right=0.0,
        )
        expected = np.zeros(settings["lmax"] + 1)
        for interval in range(mu.size - 1):
            lower, upper = mu[interval:interval + 2]
            coordinate = 0.5 * (lower + upper + (upper - lower) * nodes)
            fraction = (coordinate - lower) / (upper - lower)
            value = sampled[interval] + fraction * (sampled[interval + 1]
                                                    - sampled[interval])
            for order in range(settings["lmax"] + 1):
                expected[order] += (order + 0.5) * 0.5 * (upper - lower) * np.sum(
                    weights * value * eval_legendre(order, coordinate),
                )
        expected *= np.prod(np.interp(
            ell,
            np.arange(window.size),
            window,
            right=0.0,
        ))
        np.testing.assert_allclose(
            actual=actual[:, first, second],
            desired=expected,
            rtol=2.0e-10,
            atol=1.0e-28,
        )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_unmatched_analytic_covariance_is_refused(adapter):
    """A smoothed mean cannot silently inherit the unsmoothed analytic covariance."""
    worker = Path(__file__).resolve().parents[1] / "refusal_worker.py"
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            str(worker),
            "pixel_covariance",
            adapter,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    output = result.stdout + result.stderr
    assert 1 == result.returncode, output
    assert "pixel-smoothed means require a separately matched covariance" in output
    assert "Traceback" not in output
    assert "runtime error:" not in output
