"""Small Python checks for OpenMP input parsing and Map3 cache eligibility."""

import numpy as np
import pytest

from cobaya.likelihoods.des_3pcf.joint_shear import joint_shear
from cobaya.likelihoods.des_3pcf._cosmolike_prototype_base import (
    _map3_model_inputs,
    _resolve_omp_threads,
    _validate_ia_code,
)


@pytest.mark.parametrize(
    "configured, environment, expected",
    [
        (None, None, 1),
        (None, "", 1),
        (None, "  \t", 1),
        (None, " 8, 4 ", 8),
        (3, "12,2", 3),
    ],
)
def test_openmp_count_resolves_before_native_call(configured, environment, expected):
    assert _resolve_omp_threads(configured, environment) == expected


@pytest.mark.parametrize(
    "configured, environment",
    [
        (False, None),
        (0, None),
        (-1, None),
        (1.0, None),
        ("2", None),
        (None, "8,"),
        (None, "8,-1"),
        (None, "not-a-count"),
        (None, "2147483648"),
    ],
)
def test_openmp_count_rejects_invalid_values(configured, environment):
    with pytest.raises(ValueError, match="positive integer"):
        _resolve_omp_threads(configured, environment)


@pytest.mark.parametrize("value", [0, 1, -1, -2**31, 2**31 - 1, np.int64(0)])
def test_ia_code_yaml_value_requires_an_integer(value):
    _validate_ia_code(value)


@pytest.mark.parametrize("value", [0.5, 1.5, "0", True, None, -2**31 - 1, 2**31, 2**32])
def test_ia_code_yaml_value_is_validated_before_native_setup(compiled, value):
    """An invalid option must leave the previous model's grids intact."""
    compiled.initial_setup()
    try:
        sampling = compiled.core.variance_sampling()
        sampling["gaussian_radius_nodes"] += 1
        compiled.core.set_variance_sampling(**sampling)
        with pytest.raises(ValueError, match="IA_code must"):
            joint_shear(info={"IA_code": value, "omp_threads": 1})
        assert compiled.core.variance_sampling() == sampling
    finally:
        compiled.initial_setup()


@pytest.mark.parametrize("external_baryon_response", [False, True])
@pytest.mark.parametrize("keys", [
    ("feedback_z_boost",),
    ("feedback_k_boost",),
    ("feedback_u_boost",),
    ("feedback_v_boost",),
    ("feedback_z_boost", "feedback_k_boost", "feedback_u_boost", "feedback_v_boost"),
])
def test_coarse_feedback_boosts_rejected_before_native_setup(
    compiled, keys, external_baryon_response,
):
    compiled.initial_setup()
    try:
        sampling = compiled.core.variance_sampling()
        sampling["gaussian_radius_nodes"] += 1
        compiled.core.set_variance_sampling(**sampling)
        compiled.init_joint_data(
            data=np.array([1.0, 2.0]),
            covariance=np.eye(2),
            indices=np.array([0, 1], dtype=np.int32),
            compression=np.empty((0, 0)),
            mock_count=0,
            parameter_count=0,
        )
        prediction = np.array([3.0, 4.0])
        chi2 = compiled.compute_joint_chi2(prediction=prediction)
        with pytest.raises(
            ValueError,
            match=r"theory\.bacco_bispectrum\.response_settings",
        ) as error:
            joint_shear(info={
                "threepcf_accuracy": {key: 2.0 for key in keys},
                "external_baryon_response": external_baryon_response,
                "omp_threads": 1,
            })
        for key in keys:
            assert key in str(error.value)
        assert compiled.core.variance_sampling() == sampling
        assert compiled.compute_joint_chi2(prediction=prediction) == chi2
    finally:
        compiled.initial_setup()


@pytest.mark.parametrize("controls", [
    {},
    {"feedback_table_boost": 2.0},
    {"accuracy_boost": 1.1},
    {"feedback_table_boost": 2.0, "accuracy_boost": 1.1},
])
def test_cobaya_accepts_full_accuracy_dictionary(compiled, controls):
    accuracy = compiled.init_3pcf_accuracy(value=controls)
    assert len(accuracy) == 31
    try:
        likelihood = joint_shear(info={
            "threepcf_accuracy": accuracy,
            "external_baryon_response": True,
            "omp_threads": 1,
        })
        try:
            assert likelihood.accuracy == accuracy
        finally:
            likelihood.close()
    finally:
        compiled.initial_setup()


def test_joint_shear_yaml_selects_supported_ia_backend():
    # Cobaya resolves the !defaults includes in joint_shear.yaml.
    assert joint_shear.get_defaults()["IA_code"] == 0


def test_map3_cache_refuses_changed_array_layout_and_malformed_baseline():
    """Equal bytes cannot let an invalid C layout skip constructor checks."""
    values = np.arange(8.0)
    baseline = {
        "z": np.arange(4.0),
        "logk": np.arange(4.0),
        "logu": np.arange(4.0),
        "v": np.arange(4.0),
        "log_bispectrum": values.copy(),
        "boost": 1,
        "clamp": 0,
    }
    inputs = {"baseline": baseline, "feedback": {}, "k": values.copy()}
    assert _map3_model_inputs(inputs) is not None

    inputs["k"] = np.repeat(values, 2)[::2]
    np.testing.assert_array_equal(inputs["k"], values)
    assert _map3_model_inputs(inputs) is None

    storage = bytearray(values.nbytes + 1)
    misaligned = np.frombuffer(storage, dtype=np.float64, count=8, offset=1)
    misaligned[:] = values
    assert not misaligned.flags.aligned
    inputs["k"] = misaligned
    assert _map3_model_inputs(inputs) is None

    inputs["k"] = values.copy()
    del baseline["log_bispectrum"]
    assert _map3_model_inputs(inputs) is None
    inputs["baseline"] = None
    assert _map3_model_inputs(inputs) is None


def test_map3_cache_value_hashes_fit_curves():
    """Fit arrays enter the signature by value, including their layout."""
    axis = np.linspace(start=0.0, stop=1.0, num=4)
    baseline = {
        "mode": "fit",
        "z": axis.copy(),
        "logk": axis.copy(),
        "logu": axis.copy(),
        "v": axis.copy(),
        "boost": 1,
        "clamp": 0,
        "fit_z": axis.copy(),
        "growth_z": axis.copy(),
        "growth": axis.copy(),
        "radius": axis.copy(),
        "neff": axis.copy(),
        "sigma8": axis.copy(),
        "omega_m": axis.copy(),
        "linear_logk": axis.copy(),
        "linear_logp": axis.copy(),
        "low_slope": 1.0,
        "high_slope": 2.0,
        "ns": 0.965,
    }
    inputs = {"baseline": baseline, "feedback": {}, "k": axis.copy()}
    original = _map3_model_inputs(inputs)
    assert original is not None
    copied = dict(baseline)
    copied["radius"] = baseline["radius"].copy()
    inputs["baseline"] = copied
    assert _map3_model_inputs(inputs) == original
    copied["radius"][1] += 0.01
    assert _map3_model_inputs(inputs) != original
    copied["radius"] = np.repeat(axis, 2)[::2]
    assert _map3_model_inputs(inputs) is None
    copied["radius"] = axis.astype(np.float32)
    assert _map3_model_inputs(inputs) is None
    copied["radius"] = axis.copy()
    del copied["linear_logp"]
    assert _map3_model_inputs(inputs) is None
    inputs["baseline"] = baseline
    inputs["feedback"] = {"z": axis.copy()}
    assert _map3_model_inputs(inputs) is None

    inputs["feedback"] = {
        "z": axis.copy(), "logk": axis.copy(), "logu": axis.copy(),
        "v": axis.copy(), "log_power": np.zeros(16),
        "log_bispectrum": np.zeros(256), "boost": 2, "clamp": 1,
    }
    paired = _map3_model_inputs(inputs)
    assert paired is not None and paired != original
    for field in ("log_power", "log_bispectrum"):
        inputs["feedback"][field][1] = 0.01
        assert _map3_model_inputs(inputs) != paired
        inputs["feedback"][field][1] = 0.0
        assert _map3_model_inputs(inputs) == paired
    inputs["feedback"]["log_power"] = np.arange(32.)[::2]
    assert _map3_model_inputs(inputs) is None
