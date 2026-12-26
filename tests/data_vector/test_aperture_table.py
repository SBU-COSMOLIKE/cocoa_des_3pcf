"""Exercise the fixed-table aperture route on small physical grids.

The original FFT route is selected explicitly for the two-step reference.
These tests do not replace the full survey comparison in
test_aperture_table_focused.py.
"""

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest

CORE = Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))
from theory.bihalofit.variance import reference_physics_model  # noqa: E402

HARNESS = "des_3pcf_cocoa_test_utils"
if HARNESS not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        HARNESS, Path(__file__).resolve().parents[1] / "cocoa_test_utils.py"
    )
    sys.modules[HARNESS] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[HARNESS])
u = sys.modules[HARNESS]


def small_grid(compiled, a2, bta, window=1.0):
    model = reference_physics_model(
        factory=compiled.production.PhysicsModel,
        **u.physical_inputs(),
        pixel_window=np.full(300001, window),
    )
    settings = u.compact_grid_settings(reference_mode=0)
    settings["lmax"] = 3
    return model.projection_grid(
        bins=np.asarray([0, 1, 0], dtype=np.int32),
        parameters={"a1": 0.4, "a2": a2, "bta": bta, "ct": 0.0},
        settings=settings,
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_method_validation_and_default(compiled, adapter):
    """Check the shared survey plan through both aperture adapters."""
    _, arguments, _ = u.plan_and_weights(
        compiled=compiled, workers=1, aperture_method="table"
    )
    arguments.pop("aperture_method")
    # The survey exports one constructor. Its notebook adapter accepts
    # that same plan and strided weights. The wheel has its own constructor.
    factory = compiled.production.TransformPlan
    default = factory(**arguments)
    explicit = factory(**dict(arguments, aperture_method="table"))
    grid = small_grid(compiled, a2=0.0, bta=0.0)
    settings, _ = u.configuration(case="baseline")
    weights = compiled.production.aperture_weights(
        **u.aperture_arguments(plan=default, settings=settings)
    )
    def evaluate(plan):
        return u.retained_route(
            compiled=compiled, adapter=adapter, plan=plan, grid=grid, weights=weights,
        ).view(np.uint64)

    np.testing.assert_array_equal(evaluate(default), evaluate(explicit))
    with pytest.raises(ValueError, match="aperture_method"):
        factory(**dict(arguments, aperture_method="tabel"))


def test_narrow_tatt_grid_covers_the_largest_perimeter(compiled):
    model = reference_physics_model(
        factory=compiled.production.PhysicsModel,
        **u.physical_inputs(),
    )
    settings = dict(u.compact_grid_settings(reference_mode=0),
                    ell_min=20.0, ell_max=40.0)
    grid = model.projection_grid(
        bins=np.array([0, 1, 0], dtype=np.int32),
        parameters={"a1": 0.4, "a2": 0.6, "bta": 0.5},
        settings=settings,
    )
    axes = grid.axes()
    np.testing.assert_allclose(
        axes["log_p"][-1], np.log(4.0*settings["ell_max"]), rtol=1e-15,
    )
    multipoles = grid.multipoles(ell=np.array([20.0, 30.0, 40.0]), component=0)
    assert np.isfinite(multipoles).all() and np.any(multipoles != 0.0)


@pytest.mark.parametrize("a2,bta", [(0.0, 0.0), (0.8, 0.5)])
def test_table_cache_transitions(compiled, a2, bta):
    """NLA/TATT, windows, weights and A/B/A give fresh table results."""
    compiled.set_omp_threads(nthreads=1)
    table, _, weights = u.plan_and_weights(
        compiled=compiled, workers=1, aperture_method="table"
    )
    fft, arguments, _ = u.plan_and_weights(
        compiled=compiled, workers=1, aperture_method="fft"
    )
    grids = [
        small_grid(compiled, a2=a2, bta=bta, window=value)
        for value in (1.0, 0.7, 1.0)
    ]
    values = []
    try:
        for grid in grids:
            current = table.aperture_from_grid(
                grid=grid, weights_real=weights[0], weights_imag=weights[1]
            )
            fresh, _, _ = u.plan_and_weights(
                compiled=compiled, workers=1, aperture_method="table"
            )
            expected = fresh.aperture_from_grid(
                grid=grid, weights_real=weights[0], weights_imag=weights[1]
            )
            np.testing.assert_array_equal(current.view(np.uint64), expected.view(np.uint64))
            direct = fft.aperture_from_grid(
                grid=grid, weights_real=weights[0], weights_imag=weights[1]
            )
            np.testing.assert_allclose(current, direct, rtol=2.e-10, atol=1.e-30)
            values.append(current)
        np.testing.assert_array_equal(values[0].view(np.uint64), values[2].view(np.uint64))
        # Switch between the one-plane NLA grid and the three-plane TATT
        # grid without rebuilding the plan, then return to the first grid.
        other = small_grid(
            compiled,
            a2=0.8 if a2 == 0.0 else 0.0,
            bta=0.5 if bta == 0.0 else 0.0,
        )
        table.aperture_from_grid(
            grid=other, weights_real=weights[0], weights_imag=weights[1]
        )
        restored = table.aperture_from_grid(
            grid=grids[0], weights_real=weights[0], weights_imag=weights[1]
        )
        np.testing.assert_array_equal(restored.view(np.uint64), values[0].view(np.uint64))
        for count in (1, 2, 3, 4, 5, 8):
            selected = tuple(np.resize(w, (count, *w.shape[1:])) for w in weights)
            actual = table.aperture_from_grid(
                grid=grids[0], weights_real=selected[0], weights_imag=selected[1]
            )
            fresh, _, _ = u.plan_and_weights(
                compiled=compiled, workers=1, aperture_method="table"
            )
            expected = fresh.aperture_from_grid(
                grid=grids[0], weights_real=selected[0], weights_imag=selected[1]
            )
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            reference = fft.aperture_from_grid(
                grid=grids[0], weights_real=selected[0], weights_imag=selected[1]
            )
            np.testing.assert_allclose(actual, reference, rtol=2e-10, atol=1e-30)
        weights[0][:] *= 1.1
        changed = table.aperture_from_grid(
            grid=grids[0], weights_real=weights[0], weights_imag=weights[1]
        )
        fresh, _, _ = u.plan_and_weights(
            compiled=compiled, workers=1, aperture_method="table"
        )
        expected = fresh.aperture_from_grid(
            grid=grids[0], weights_real=weights[0], weights_imag=weights[1]
        )
        np.testing.assert_array_equal(changed.view(np.uint64), expected.view(np.uint64))
        assert not np.array_equal(changed, values[0])
        old = fft.aperture_from_grid(
            grid=grids[0], weights_real=weights[0], weights_imag=weights[1]
        )
        reference = fft.aperture_from_multipoles(
            b_l=grids[0].multipoles(ell=arguments["ell"]),
            weights_real=weights[0], weights_imag=weights[1],
        )
        np.testing.assert_array_equal(old.view(np.uint64), reference.view(np.uint64))
    finally:
        compiled.set_omp_threads(nthreads=1)


@pytest.mark.parametrize("a2,bta", [(0., 0.), (.6, .7)])
@pytest.mark.parametrize("window", [False, True])
def test_paired_contractions_on_shared_grids(compiled, a2, bta, window):
    model = reference_physics_model(
        factory=compiled.production.PhysicsModel, **u.physical_inputs(),
    )
    triplets = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.int32)
    radii = np.arange(3., 8.)*0.001
    filters = np.repeat(radii[:, None], 3, axis=1)
    kwargs = dict(
        bins=np.repeat(triplets, len(filters), axis=0),
        filters=np.tile(filters, (len(triplets), 1)),
        theta_lower=.001*np.exp(.3*np.arange(3)),
        phi=(np.arange(4)+.5)*np.pi/4, dlnt=.3, dphi=np.pi/4,
        ell_min=20., ell_max=3000., minimum_size=64, lmax=2, mmax=2, nmu=8,
        transform_options=dict(npsi=20, window=window, padding=2),
        projection_mode="prepared", projection_batch_size=2,
        projection_settings=dict(nr=8, nu=8, nv=8, np=8, nshape=8,
                                 ell_min=.001, ell_max=300000., signed_baseline=1),
    )
    factory = compiled.production.TransformPlan.for_aperture
    plan = factory(**kwargs)
    args = dict(model=model, ia=dict(a1=.4, a2=a2, bta=bta, ct=.1),
                calibration=np.array([.02, -.01]))
    table, reference, wt, wf = plan.aperture_vector_pair(**args, timing=True)
    assert wt >= 0 and wf >= 0
    assert table.shape == (10,)
    np.testing.assert_array_equal(reference, factory(
        **kwargs, aperture_method="fft").aperture_vector(**args))
    np.testing.assert_array_equal(table, factory(
        **kwargs, aperture_method="table").aperture_vector(**args))
    np.testing.assert_allclose(table, reference, rtol=2.e-10, atol=1.e-30)


@pytest.mark.parametrize("a2,bta", [(0., 0.), (.65, .91)], ids=["NLA", "TATT"])
def test_compact_joint_aperture_distance(compiled, a2, bta):
    """Use a small synthetic sky and the full DES covariance as a metric."""
    from itertools import combinations_with_replacement
    from shared_test_units.threepcf_comparison import compare_routes

    inputs = u.physical_inputs()
    z = inputs["z"]
    inputs["sources"] = np.asarray([
        z**2*np.exp(-(z/scale)**1.5) for scale in (.4, .6, .8, .95)
    ])
    model = reference_physics_model(factory=compiled.production.PhysicsModel,
                                    **inputs)
    triples = np.array(list(combinations_with_replacement(range(4), 3)),
                       dtype=np.int32)
    radians = np.pi/10800.
    radii = np.array([7., 14., 25., 40.])*radians
    filters = np.repeat(radii[:, None], 3, axis=1)
    plan = compiled.production.TransformPlan.for_aperture(
        bins=np.repeat(triples, 4, axis=0), filters=np.tile(filters, (20, 1)),
        theta_lower=8*radians*np.exp(.3*np.arange(4)),
        phi=(np.arange(4)+.5)*np.pi/4, dlnt=.3, dphi=np.pi/4,
        ell_min=20., ell_max=3000., minimum_size=64, lmax=3, mmax=3, nmu=8,
        transform_options=dict(npsi=20, window=False),
        projection_mode="prepared", projection_batch_size=7,
        projection_settings=dict(nr=8, nu=8, nv=8, np=8, nshape=8,
                                 ell_min=.001, ell_max=300000., signed_baseline=1),
    )
    table, fft = plan.aperture_vector_pair(
        model=model, ia=dict(a1=-.33, a2=a2, bta=bta, ct=0.),
        calibration=np.array([-.0063, -.0198, -.0241, -.0369]),
    )
    assert table.shape == fft.shape == (80,)
    assert np.any(fft != 0)
    path = Path(__file__).resolve().parents[2]/"data"/"des_y3_joint.cov"
    i, j, values = np.loadtxt(path, unpack=True)
    covariance = np.full((480, 480), np.nan)
    i, j = i.astype(int), j.astype(int)
    covariance[i, j] = covariance[j, i] = values
    # xi is unchanged by aperture projection, hence its residual is zero.
    distance, relative = compare_routes(
        np.r_[np.zeros(400), table], np.r_[np.zeros(400), fft],
        covariance, np.arange(400, 480),
    )
    print(f"compact A2={a2}: delta chi2={distance:.8g}, max relative={relative:.8g}")


@pytest.mark.parametrize("a2,bta", [(0., 0.), (.8, .5)])
def test_table_worker_invariance(compiled, a2, bta):
    if int(os.environ.get("OMP_THREAD_LIMIT", "8")) < 8:
        pytest.skip("Requires an OpenMP thread limit of at least eight")
    compiled.set_omp_threads(nthreads=1)
    grid = small_grid(compiled, a2=a2, bta=bta)
    outputs = []
    try:
        for workers in (1, 8):
            plan, _, weights = u.plan_and_weights(
                compiled=compiled, workers=workers, aperture_method="table"
            )
            inputs = [np.concatenate([v, v[:1]]) for v in weights]
            outputs.append(plan.aperture_from_grid(
                grid=grid, weights_real=inputs[0], weights_imag=inputs[1],
            ))
        u.assert_bits(outputs[0], outputs[1], "1 vs 8 aperture workers")
    finally:
        compiled.set_omp_threads(nthreads=1)


def test_unordered_table_request_uses_original_fft(compiled):
    _, args, weights = u.plan_and_weights(compiled, workers=1)
    args["ordered_legs"] = False
    grid = small_grid(compiled, a2=0., bta=0.)
    inputs = dict(grid=grid, weights_real=weights[0], weights_imag=weights[1])
    factory = compiled.production.TransformPlan
    old = factory(**args).aperture_from_grid(**inputs)
    args["aperture_method"] = "table"
    actual = factory(**args).aperture_from_grid(**inputs)
    u.assert_bits(actual, old, "unordered leg fallback")
