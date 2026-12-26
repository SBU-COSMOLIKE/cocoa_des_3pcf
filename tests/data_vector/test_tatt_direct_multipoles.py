"""Regression contracts for the aperture-only direct TATT multipole route.

These small controlled physical inputs check algebra and routing, not DES
survey convergence. The separate Xeon validation scores all 480 DES rows
at the fiducial and 25 focused points and probes the private C kernel
against the exact seven-term line-of-sight sum.
"""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from theory.bihalofit.variance import reference_physics_model


HARNESS = "des_3pcf_cocoa_test_utils"
if HARNESS not in sys.modules:
    specification = importlib.util.spec_from_file_location(
        HARNESS, Path(__file__).resolve().parents[1] / "cocoa_test_utils.py"
    )
    module = importlib.util.module_from_spec(specification)
    sys.modules[HARNESS] = module
    try:
        specification.loader.exec_module(module)
    except BaseException:
        del sys.modules[HARNESS]
        raise
u = sys.modules[HARNESS]


BINS = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1], [0, 0, 1]], dtype=np.int32)
FILTERS = np.array([[0.003, 0.003, 0.003], [0.003, 0.004, 0.005],
                    [0.003, 0.003, 0.003], [0.004, 0.005, 0.006]])
FULL_IA = {"a1": 0.4, "a2": 0.5, "bta": 0.6, "ct": 0.1, "ct_mode": 1}


def aperture_plan(compiled, residual_multipoles, ell_max=3000.0,
                  theta_start=0.001):
    """A prepared aperture plan with an explicit residual-route selector."""
    return compiled.production.TransformPlan.for_aperture(
        bins=BINS,
        filters=FILTERS,
        theta_lower=theta_start*np.exp(0.3*np.arange(3)),
        phi=(np.arange(4)+0.5)*np.pi/4,
        dlnt=0.3,
        dphi=np.pi/4,
        ell_min=20.0,
        ell_max=ell_max,
        minimum_size=64,
        lmax=2,
        mmax=2,
        nmu=8,
        transform_options={"npsi": 20, "aperture_method": "fft"},
        projection_mode="prepared",
        projection_settings={
            "nr": 8, "nu": 8, "nv": 8, "np": 8, "nshape": 8,
            "ell_min": 0.001, "ell_max": 300000.0,
            "signed_baseline": 1, "psi_scale": 0.02,
            "prepare_multipoles": 1,
            "residual_multipoles": residual_multipoles,
        },
    )


def bits(actual, expected):
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint64), np.asarray(expected).view(np.uint64)
    )


def test_auto_direct_and_explicit_puv_scope(compiled, physical_model):
    """Only aperture plans route directly; ordinary ProjectionGrid stays PUV."""
    compiled.set_omp_threads(nthreads=1)
    plans = {route: aperture_plan(compiled, route) for route in (-1, 0, 1)}
    direct = plans[1].aperture_vector(model=physical_model, ia=FULL_IA)
    bits(direct, plans[-1].aperture_vector(model=physical_model, ia=FULL_IA))
    puv = plans[0].aperture_vector(model=physical_model, ia=FULL_IA)
    assert not np.array_equal(direct, puv)
    bits(direct[0], direct[2])  # repeated triplet and filter, different rows

    nla = {"a1": 0.4, "a2": 0.0, "bta": 0.0, "ct": 0.0}
    bits(plans[1].aperture_vector(model=physical_model, ia=nla),
         plans[0].aperture_vector(model=physical_model, ia=nla))

    bins = np.array([0, 1, 0], dtype=np.int32)
    triangles = np.array([[100.0, 120.0, 190.0],
                          [200.0, 180.0, 250.0]])
    ell = np.array([100.0, 220.0, 350.0])
    for reference_mode in (0, 1):
        settings = u.compact_grid_settings(reference_mode=reference_mode)
        settings.update(signed_baseline=1, prepare_multipoles=1)
        grids = {}
        for route in (0, 1):
            grids[route] = physical_model.projection_grid(
                bins=bins, parameters=FULL_IA,
                settings=dict(settings, residual_multipoles=route),
            )
        bits(grids[1].projected(sides=triangles, component=2),
             grids[0].projected(sides=triangles, component=2))
        bits(grids[1].multipoles(ell=ell), grids[0].multipoles(ell=ell))


@pytest.mark.parametrize("power_mode", [0, 1, 2])
def test_direct_components_and_zero_operator_cases(compiled, physical_model,
                                                   power_mode):
    """Seven-term diagnostics and nop=0 retain closure for every power mode."""
    compiled.set_omp_threads(nthreads=1)
    plan = aperture_plan(compiled, 1)
    ia = dict(FULL_IA, power_mode=power_mode)
    total = plan.aperture_vector(model=physical_model, ia=ia)
    baseline = plan.aperture_vector(
        model=physical_model, ia=ia, component=1
    )
    residual = plan.aperture_vector(
        model=physical_model, ia=ia, component=2
    )
    np.testing.assert_allclose(total, baseline + residual,
                               rtol=2.0e-11, atol=1.0e-28)
    if power_mode == 0:
        # Diagnostic operator 1 already includes GGG and linear IA;
        # operators 2-4 add density, tidal and velocity exactly once.
        operators = [plan.aperture_vector(
            model=physical_model, ia=dict(ia, operator_component=operator)
        ) for operator in (1, 2, 3, 4)]
        np.testing.assert_allclose(total, np.sum(operators, axis=0),
                                   rtol=2.0e-11, atol=1.0e-28)
    if power_mode == 2:
        calibration = np.array([0.02, -0.01])
        pieces = plan.aperture_components(
            model=physical_model, ia=ia, calibration=calibration
        )
        expected = total * np.prod(1.0 + calibration[BINS], axis=1)
        np.testing.assert_allclose(pieces["total"], expected, rtol=3.0e-15)
        np.testing.assert_allclose(
            np.sum(pieces["values"], axis=(0, 1)), expected,
            rtol=2.0e-11, atol=1.0e-28,
        )

    gravity = {"a1": 0.0, "a2": 0.0, "bta": 0.0, "ct": 0.0,
               "power_mode": power_mode}
    expected = plan.aperture_vector(model=physical_model, ia=gravity)
    for empty in ({"a1": 0.0, "a2": 0.0, "bta": 0.6, "ct": 0.0},
                  {"a1": 0.0, "a2": 0.0, "bta": 0.0, "ct": 0.5,
                   "ct_mode": 0}):
        bits(plan.aperture_vector(model=physical_model,
                                  ia=dict(empty, power_mode=power_mode)), expected)


def test_direct_pixel_windows_unity_constant_and_truncated(compiled):
    """W3 alone changes a narrow plan whose two prepared legs stay in support."""
    compiled.set_omp_threads(nthreads=1)
    # theta_start=0.005 bounds the ACTUAL aligned FFT grid below ell=300.
    # ell3 can still exceed 300 at mu=-1. A cutoff effect therefore
    # comes from W3, not the first two pixel-window factors.
    plan = aperture_plan(compiled, 1, ell_max=250.0, theta_start=0.005)
    assert plan.ell[-1] <= 300.0
    assert 2.0*plan.ell[-1] > 300.0
    assert np.sqrt(2.0)*plan.ell[-1] > 300.0
    inputs = u.physical_inputs()
    raw = reference_physics_model(factory=compiled.production.PhysicsModel,
                                  **inputs)
    unity = reference_physics_model(
        factory=compiled.production.PhysicsModel, **inputs,
        pixel_window=np.ones(700001),
    )
    constant = reference_physics_model(
        factory=compiled.production.PhysicsModel, **inputs,
        pixel_window=np.full(700001, 0.8),
    )
    truncated = reference_physics_model(
        factory=compiled.production.PhysicsModel, **inputs,
        pixel_window=np.ones(301),
    )
    truncated_scaled = reference_physics_model(
        factory=compiled.production.PhysicsModel, **inputs,
        pixel_window=np.full(301, 0.8),
    )
    for component in (0, 1, 2):
        reference = plan.aperture_vector(model=raw, ia=FULL_IA,
                                         component=component)
        np.testing.assert_allclose(
            plan.aperture_vector(model=unity, ia=FULL_IA, component=component),
            reference,
            rtol=3.0e-13, atol=1.0e-30,
        )
        np.testing.assert_allclose(
            plan.aperture_vector(model=constant, ia=FULL_IA, component=component),
            0.8**3 * reference, rtol=3.0e-13, atol=1.0e-30,
        )
        cutoff = plan.aperture_vector(model=truncated, ia=FULL_IA,
                                      component=component)
        assert np.isfinite(cutoff).all()
        assert np.any(cutoff != 0.0)
        assert not np.array_equal(cutoff, reference)
        np.testing.assert_allclose(
            plan.aperture_vector(model=truncated_scaled, ia=FULL_IA,
                                 component=component),
            0.8**3 * cutoff, rtol=3.0e-13, atol=1.0e-30,
        )


def test_direct_thread_replay_and_restoration(compiled, physical_model):
    """The microkernel and aperture owner retain bits at 1/2/4/8 threads."""
    changed = dict(FULL_IA, a2=0.8)
    try:
        compiled.set_omp_threads(nthreads=1)
        plan = aperture_plan(compiled, 1)
        expected = plan.aperture_vector(model=physical_model, ia=FULL_IA)
        different = plan.aperture_vector(model=physical_model, ia=changed)
        assert not np.array_equal(different, expected)
        for threads in (1, 2, 4, 8):
            compiled.set_omp_threads(nthreads=threads)
            # Make a new owner for each count; an unchanged IA on a reused
            # owner could otherwise return its cached uncalibrated total.
            plan = aperture_plan(compiled, 1)
            bits(plan.aperture_vector(model=physical_model, ia=FULL_IA), expected)
            plan.aperture_vector(model=physical_model, ia=changed)
            bits(plan.aperture_vector(model=physical_model, ia=FULL_IA), expected)
    finally:
        compiled.set_omp_threads(nthreads=1)
