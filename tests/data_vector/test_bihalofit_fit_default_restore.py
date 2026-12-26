"""Keep the default direct-fit BiHalofit owner bitwise stable across A/B/A.

This uses the small physical inputs of the DES 3PCF comparison harness.
It calls the Python producer directly, without Cobaya or a supplied
variance snapshot, so the fit and its normalization are rebuilt at A,
at changed sigma8 B, and again at A.
"""

import importlib.util
from pathlib import Path
import struct

import numpy as np

from theory.bihalofit.model import BiHalofitProducer


def _comparison_inputs():
    """Load this project's standard-library harness without importing tests."""
    path = Path(__file__).resolve().parents[1] / "cocoa_test_utils.py"
    spec = importlib.util.spec_from_file_location(
        "des_3pcf_fit_restore_inputs", path)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    unused, supplied = harness.comparison_inputs()
    return supplied


def _native_snapshot(result):
    """Keep owned native values before changing the producer's cache."""
    return {
        name: value.copy() if type(value) is np.ndarray else value
        for name, value in result["native"].items()
    }


def _assert_native_bits(actual, saved):
    assert set(actual) == set(saved)
    for name, expected in saved.items():
        value = actual[name]
        assert type(value) is type(expected), name
        if type(value) is np.ndarray:
            assert value.shape == expected.shape, name
            assert value.dtype == expected.dtype, name
            assert value.tobytes() == expected.tobytes(), name
        elif type(value) is float:
            assert struct.pack("!d", value) == struct.pack("!d", expected), name
        else:
            assert value == expected, name


def test_default_direct_fit_restores_exact_native_owner():
    """A/B/A rebuilds owners yet recovers the original fit curves exactly."""
    supplied = _comparison_inputs()
    producer = BiHalofitProducer(
        z=np.linspace(start=0.0, stop=2.0, num=4),
        logk=np.linspace(start=-4.0, stop=2.0, num=5),
        logu=np.linspace(start=-5.0, stop=0.0, num=4),
        v=np.linspace(start=0.0, stop=1.0, num=4),
        boost=2,
        use_native_table=False,
    )
    # baseline_mode is intentionally omitted: this checks the new default.
    assert producer.baseline_mode == "fit"
    controls = dict(fit_nz=9, table_boost=2, variance_nodes=64, slope_nodes=64)
    first = producer.prepare(tables=supplied, **controls)
    saved = _native_snapshot(first)
    saved_background = (first["background_z"].copy(),
                        first["background_omega_m_z"].copy())
    assert producer.prepare(tables=supplied, **controls) is first

    changed_input = dict(supplied, sigma8=0.82)
    changed = producer.prepare(tables=changed_input, **controls)
    assert changed is not first
    assert changed["native"] is not first["native"]
    assert not np.array_equal(changed["native"]["linear_logp"],
                              first["native"]["linear_logp"])

    restored = producer.prepare(tables=supplied, **controls)
    assert restored is not first and restored is not changed
    assert restored["native"] is not first["native"]
    assert producer.prepare(tables=supplied, **controls) is restored

    for result in (first, changed, restored):
        metadata = result["metadata"]
        assert metadata["baseline_mode_requested"] == "fit"
        assert metadata["baseline_mode"] == "fit"
        assert metadata["table_builder"] == "fit"
        assert "baseline_mode_fallback_reason" not in metadata
        assert result["native"]["mode"] == "fit"
        assert "log_bispectrum" not in result["native"]
        assert "native_input_sha256" in metadata

    for key in ("input_sha256", "native_input_sha256"):
        assert first["metadata"][key] != changed["metadata"][key]
        assert restored["metadata"][key] == first["metadata"][key]
    _assert_native_bits(restored["native"], saved)
    _assert_native_bits(first["native"], saved)
    for index, name in enumerate(("background_z", "background_omega_m_z")):
        assert restored[name].tobytes() == saved_background[index].tobytes()
        assert first[name].tobytes() == saved_background[index].tobytes()
