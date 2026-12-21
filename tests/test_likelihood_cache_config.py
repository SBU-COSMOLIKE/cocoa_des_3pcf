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
