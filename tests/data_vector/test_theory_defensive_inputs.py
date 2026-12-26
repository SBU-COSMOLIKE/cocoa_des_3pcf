"""Exercise theory input validation without installed weights or a native model."""

from types import SimpleNamespace

import numpy as np
import pytest

from theory.bacco_bispectrum import bacco_bispectrum as bacco_module
from theory.bacco_bispectrum import response
from theory.bacco_bispectrum.emulator import BaccoColdResponses
from theory.bihalofit.bihalofit import bihalofit
from theory.bihalofit.model import (
    BiHalofit,
    _Curve,
    reference_smoothed_variance,
    uniform_segments,
)
from theory.bihalofit.variance import SharedVariance


@pytest.mark.parametrize("bad", [True, np.bool_(True), "4"])
def test_bacco_requires_numeric_grid_counts(bad):
    with pytest.raises(ValueError, match="background_nz"):
        bacco_module.bacco_bispectrum(info={"background_nz": bad})


def test_bacco_accepts_integral_counts_and_non_cpl_background(monkeypatch):
    recorded = {}

    def prepare(parameters, tables, metadata):
        recorded.update(parameters)
        return SimpleNamespace(native={}, record=lambda: {})

    def power(z, k):
        return np.ones((len(z), len(k)))

    monkeypatch.setattr(
        bacco_module, "BaccoFeedback",
        lambda settings: SimpleNamespace(prepare=prepare),
    )
    theory = bacco_module.bacco_bispectrum(
        info={"background_nz": 4.0, "power_nk": 4.0},
    )
    transfer = SimpleNamespace(PK_redshifts=[])
    camb = SimpleNamespace(
        Params=SimpleNamespace(
            Transfer=transfer,
            InitPower=SimpleNamespace(ns=0.965),
            DarkEnergy=SimpleNamespace(),
        ),
        get_sigmaR=lambda **kwargs: [0.8],
        get_sigma8_0=lambda: 0.8,
    )
    theory.initialize_with_provider(provider=SimpleNamespace(
        get_CAMBdata=lambda: camb,
        get_Hubble=lambda **kwargs: [70.0],
        get_Omega_b=lambda **kwargs: [0.05],
        get_Omega_cdm=lambda **kwargs: [0.25],
        get_Omega_nu_massive=lambda **kwargs: [0.0],
        get_Pk_interpolator=lambda **kwargs: SimpleNamespace(P=power),
    ))
    with pytest.raises(ValueError, match="transfer functions at z=0"):
        theory.calculate(state={})
    transfer.PK_redshifts = [0.0]
    assert theory.calculate(
        state={}, **dict.fromkeys(response.BACCO_PARAMETERS, 0.0),
    )
    assert len(theory.z) == len(theory.k) == 4
    assert (recorded["w0"], recorded["wa"]) == (-1.0, 0.0)


@pytest.mark.parametrize("accuracy, match", [
    (True, "mapping"),
    ({"feedback_k_bost": 2}, "feedback_k_bost"),
    ({"feedback_k_boost": np.bool_(True)}, "feedback_k_boost"),
    ({"accuracy_boost": "2"}, "accuracy_boost"),
])
def test_bacco_refuses_invalid_accuracy_before_reading_tables(monkeypatch, accuracy, match):
    monkeypatch.setattr(response, "installed_bacco_weights", lambda: {})
    producer = response.BaccoFeedback({})
    with pytest.raises(ValueError, match=match):
        producer.prepare(parameters={}, tables={}, metadata={}, accuracy=accuracy)


@pytest.mark.parametrize("problem, match", [
    ("missing", "explicit p_nonlinear"),
    ("masked", "masked array"),
    ("hubble", "finite real number"),
    ("sigma", "sigma8_cb"),
])
def test_bacco_checks_cosmology_and_tables_before_emulating(monkeypatch, problem, match):
    monkeypatch.setattr(response, "installed_bacco_weights", lambda: {})
    producer = response.BaccoFeedback({})
    parameters = dict(
        omega_m=0.3, omega_b=0.05, h=0.7, sigma8=0.8, ns=0.965,
        w0=-1.0, wa=0.0, **dict.fromkeys(response.BACCO_PARAMETERS, 0.0),
    )
    tables = dict(k=np.geomspace(0.01, 1.0, 4), z=np.linspace(0, 1, 4))
    metadata = dict(parameters=dict(parameters), omega_nu_h2=0.0, sigma8_cb=0.8)
    if problem == "masked":
        tables["p_nonlinear"] = np.ma.array(np.ones((4, 4)), mask=True)
    elif problem == "hubble":
        parameters["h"] = True
    elif problem == "sigma":
        metadata["sigma8_cb"] = "0.8"
    with pytest.raises(ValueError, match=match):
        producer.prepare(parameters=parameters, tables=tables, metadata=metadata)


def test_bacco_validates_feedback_shapes_and_masks():
    with pytest.raises(ValueError, match="positive finite"):
        response.continued_triangles(np.empty((0, 3)), response.BaccoSettings())
    with pytest.raises(ValueError, match="masked array"):
        response.total_power_response(
            np.ma.array([1.0], mask=True), [1.0], "cold_on_total",
        )
    with pytest.raises(ValueError, match="finite"):
        response.feedback_power_tables(None, {}, True)
    with pytest.raises(ValueError, match="p_nonlinear"):
        response.feedback_power_tables(
            None, dict(k=[1.0], z=[0.0, 1.0], p_nonlinear=np.ones((1, 2))), 1.0,
        )
    with pytest.raises(ValueError, match="redshift"):
        BaccoColdResponses.evaluate(None, z="0", k=None, sides=None)


@pytest.mark.parametrize("name,value", [
    ("use_emulator", np.bool_(False)),
    ("growth_k", "0.05"),
    ("kmax_boltzmann", True),
    ("baseline_nz", "4"),
    ("baseline_nk", 3),
    ("baseline_nu", np.bool_(True)),
    ("baseline_nv", 4.5),
    ("baseline_zmax", -1.0),
    ("baseline_logk_min", np.inf),
    ("baseline_logk_max", -23.0),
    ("baseline_logu_min", 0.0),
])
def test_bihalofit_rejects_bad_sampling_options(name, value):
    with pytest.raises(ValueError, match=name.split("_min")[0].split("_max")[0]):
        bihalofit(info={name: value})


@pytest.mark.parametrize("growth_k", [0.01, 6.0])
def test_bihalofit_checks_growth_k_against_the_requested_provider_range(growth_k):
    theory = bihalofit(info={"power_k": [0.1, 0.2, 0.3, 0.4], "growth_k": growth_k})
    theory.initialize_with_provider(provider=SimpleNamespace(
        get_Hubble=lambda **kwargs: [70.0],
    ))
    with pytest.raises(ValueError, match="growth_k"):
        theory.calculate(state={})


@pytest.mark.parametrize("name,value", [
    ("omegam", -0.3), ("omegab", True), ("mnu", float("nan")),
])
def test_bihalofit_refuses_invalid_emulator_densities(name, value):
    def power(z, k):
        return np.ones_like(k)

    theory = bihalofit(info={"use_emulator": 2})
    parameters = dict(H0=70.0, omegam=0.3, omegab=0.05, mnu=0.06)
    parameters[name] = value
    theory.initialize_with_provider(provider=SimpleNamespace(
        get_Hubble=lambda z, units: np.full_like(z, 70.0),
        get_param=parameters.__getitem__,
        get_sigma8_z=lambda z: [0.8],
        get_Pk_interpolator=lambda **kwargs: SimpleNamespace(P=power),
    ))
    with pytest.raises(ValueError, match=name):
        theory.calculate(state={})


@pytest.mark.parametrize("window", [1, 2])
def test_steep_bihalofit_tail_can_underflow_without_poisoning_variance(window):
    def log_power(x, endpoint_power):
        return -83.0 * np.maximum(0.0, x)

    arguments = dict(
        linear=SimpleNamespace(read=log_power),
        radius=np.array([8.0e3, 1.0e4]),
        growth_squared=1.0,
        window=window,
        logk_min=np.log(1.0e-6),
        count=80,
    )
    with np.errstate(over="raise", invalid="raise"):
        actual = reference_smoothed_variance(**arguments, tail=True)
    expected = reference_smoothed_variance(**arguments, tail=False)
    assert np.all(expected > 0.0)
    np.testing.assert_array_equal(actual, expected)


def test_bihalofit_rejects_overflowing_invalid_triangle_and_masked_axis():
    model = object.__new__(BiHalofit)
    model.z = np.array([0.0, 1.0])
    with np.errstate(over="raise"), pytest.raises(ValueError, match="triangle"):
        model.evaluate(k1=1e307, k2=2e307, k3=1.75e308, z=0.0)
    with pytest.raises(ValueError, match="masked array"):
        uniform_segments(np.ma.array([1.0, 2.0, 3.0], mask=True), name="k")


def test_shift_also_works_after_dense_curve_preparation():
    x = np.linspace(0.0, 3.0, 4)
    curve = _Curve(x=x, y=x**2, natural=True)
    curve.prepare_uniform(boost=4)
    before = curve.read(x)
    curve.shift(offset=0.5)
    np.testing.assert_allclose(curve.read(x), before + 0.5, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("problem, match", [
    ("bad_wave", "finite k"), ("mask", "masked array"), ("bool", "reference_rho"),
    ("string", "reference_rho"), ("massive_no_metadata", "omega_nu_h2"),
    ("unset_mass", None),
])
def test_shared_variance_preflight_without_native_calls(problem, match):
    def snapshot(**kwargs):
        return {"z": kwargs["z"]}

    compiled = SimpleNamespace(
        core=SimpleNamespace(
            default_variance_sampling=lambda: {},
            variance_sampling=lambda: {},
            set_cosmological_parameters=lambda **kwargs: None,
            set_linear_power_spectrum=lambda **kwargs: None,
            variance_snapshot=snapshot,
        ),
        init_3pcf_accuracy=lambda value: {},
        accuracy_variance_settings=lambda **kwargs: {},
    )
    engine = SharedVariance(compiled=compiled, reset_core=False)
    wave = np.geomspace(0.1, 1.0, 4)
    redshift = np.linspace(0.0, 1.0, 4)
    tables = dict(k=wave, z=redshift, p_linear0=np.ones(4), growth=np.ones(4), omega_m=0.3)
    parameters = dict(h=0.7, omega_b=0.05, mnu=None)
    kwargs = dict(tables=tables, parameters=parameters, metadata={}, z=redshift)
    if problem == "bad_wave":
        wave[-1] = np.inf
    elif problem == "mask":
        tables["growth"] = np.ma.array(tables["growth"], mask=True)
    elif problem == "bool":
        kwargs["reference_rho"] = True
    elif problem == "string":
        kwargs["reference_rho"] = "0"
    elif problem == "massive_no_metadata":
        parameters["mnu"] = 0.06
    if match is None:
        result, _ = engine.prepare(**kwargs)
        np.testing.assert_array_equal(result["z"], redshift)
    else:
        with pytest.raises(ValueError, match=match):
            engine.prepare(**kwargs)
