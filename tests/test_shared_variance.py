"""Check shared smoothing through the real project adapter.

These tests use a controlled spectrum, not survey data. They establish
state ownership, physical input selection and numerical control wiring.
Full joint means and Fisher derivatives require separate survey checks.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_shared_variance.py
"""

import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from shared_test_units.worker_process import run_worker
from theory.bihalofit.variance import (
    SharedVariance, ReferenceVariance, reference_bihalofit,
)
from toy_inputs import toy_tables
import cosmolike_des_3pcf_interface as ci

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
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


def request(
    engine,  # shared variance implementation called with the supplied inputs
    tables,  # input power, background and source tables for the model
    parameters,  # physical parameters supplied to the projected model
    **settings,  # numerical settings used to prepare this calculation
):
    """Read three fit redshifts with an explicitly massless input model."""
    return engine.prepare(
        tables=tables,
        parameters=parameters,
        metadata={},
        z=np.array([
            0.0,
            0.5,
            1.0,
        ]),
        **settings,
    )


@pytest.mark.parametrize("fit_nz,table_boost", [(17, 4), (33, 8)])
@pytest.mark.parametrize("source_readers", [False, True])
def test_python_reference_can_supply_the_native_fit(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    fit_nz,  # number of redshift nodes for the BiHalofit fit
    table_boost,  # refinement factor for the uniformly sampled interpolation table
    source_readers,  # upstream spline readers used for the independent comparison
):
    """Check the Python fit against archived independent matter bispectra."""
    from theory.bihalofit.model import input_hashes

    generated, unused = toy_tables()
    tables = u.archived_legacy_variance_tables(generated)
    # The reference values come from a separate native integrator that the
    # project does not ship; reference_legacy_variance.json is their only
    # record, pinned by the SHA-256 hashes of its inputs. Comparing two
    # current factories would compare the same Python fit preparation with
    # itself and lose the independent check.
    archive = json.loads(
        Path(__file__).with_name(
        "reference_legacy_variance.json").read_text(),
    )
    legacy_inputs = dict(tables)
    legacy_inputs.pop("omega_m_z", None)
    # The line of sight does not enter the matter variance. Neither the
    # archived los_z node array nor the current line-of-sight scalars
    # los_zmin and nlos take part in the comparison.
    legacy_inputs.pop("los_zmin")
    legacy_inputs.pop("nlos")
    pinned_hashes = dict(archive["input_sha256"])
    pinned_hashes.pop("los_z")
    assert input_hashes(arrays=legacy_inputs, settings={}) == pinned_hashes
    reference = None
    for case in archive["cases"]:
        if (case["fit_nz"] == fit_nz and case["table_boost"] == table_boost
                and case["source_readers"] == source_readers):
            reference = case["matter"]
    assert reference is not None
    engine = ReferenceVariance()
    (
        fit,
        multiplier,
        record,
    ) = engine.prepare(
        tables=tables,
        fit_nz=fit_nz,
        table_boost=table_boost,
        source_readers=source_readers,
    )
    normalized = dict(tables)
    normalized["p_linear0"] = tables["p_linear0"] * multiplier
    normalized.pop("omega_m_z", None)
    normalized.update(
        fit_nz=fit_nz,
        table_boost=table_boost,
        variance=fit,
        source_readers=source_readers,
    )
    candidate = reference_bihalofit(inputs=normalized)
    sides = np.array([
        [
            0.03,
            0.04,
            0.05,
        ],
        [
            0.1,
            0.2,
            0.25,
        ],
        [
            0.5,
            0.7,
            1.0,
        ],
    ])
    redshift = np.array([
        0.0,
        0.4,
        1.8,
    ])
    for component in range(4):
        expected = np.asarray(reference[component])
        actual = candidate.evaluate(
            k1=sides[:, 0],
            k2=sides[:, 1],
            k3=sides[:, 2],
            z=redshift,
            component=component,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-11,
            atol=0.0,
        )
    assert record["power_normalization"] == multiplier


def test_reference_variance_retains_inputs_outputs_and_exact_keys():
    """A/B/A restores fit arrays and a caller cannot alter retained results."""
    tables, unused = toy_tables()
    engine = ReferenceVariance()
    (
        original,
        multiplier,
        record,
    ) = engine.prepare(tables=tables)
    saved = original["rnl"].copy()
    original["rnl"][0] = 0.0
    record["sampling"]["variance_nodes"] = 0
    (
        same,
        same_multiplier,
        clean,
    ) = engine.prepare(tables=tables)
    np.testing.assert_array_equal(same["rnl"], saved)
    assert same_multiplier == multiplier
    assert 1000 == clean["sampling"]["variance_nodes"]
    changed = dict(tables)
    changed["sigma8"] += 0.02
    (
        displaced,
        unused_multiplier,
        unused_record,
    ) = engine.prepare(tables=changed)
    assert not np.array_equal(displaced["rnl"], saved)
    (
        restored,
        restored_multiplier,
        unused_record,
    ) = engine.prepare(tables=tables)
    np.testing.assert_array_equal(restored["rnl"], saved)
    assert restored_multiplier == multiplier
    assert 0.0 == original["rnl"][0]


def test_native_model_preserves_supplied_power_amplitude(compiled):
    """Compatibility inputs must leave supplied power and bispectra alone."""
    tables, parameters = toy_tables()
    snapshot, unused = SharedVariance(compiled=compiled).prepare(
        tables=tables,
        parameters=parameters,
        metadata={},
        z=np.linspace(
            start=0.0,
            stop=tables["z"][-1],
            num=33,
        ),
    )
    fit = {}
    for name in (
        "z",
        "rnl",
        "neff",
        "sigma8",
    ):
        fit[name] = snapshot[name]
    baseline = u.baseline_input()
    original = compiled.production.PhysicsModel(**tables, baseline=baseline)
    changed = dict(tables)
    changed["sigma8"] = 1.2
    other = compiled.notebook.PhysicsModel(**changed, baseline=baseline)
    wave = tables["k"].copy()
    redshift = np.zeros_like(wave)
    actual = original.power(
        k=wave,
        z=redshift,
        mode=0,
    )
    # One exact endpoint isolates an overall normalization from the tiny
    # dense-reader coordinate errors at other supplied sample positions.
    np.testing.assert_allclose(
        actual[0],
        tables["p_linear0"][0],
        rtol=1.0e-13,
    )
    sides = np.array([[0.1, 0.2, 0.25]])
    at = np.array([0.4])
    matter = original.matter(sides=sides, redshifts=at)

    # Compare the scalar change separately from supplying a real snapshot.
    # B is already fixed here. Only the Python theory producer fits it.
    for model in (
        other,
        compiled.production.PhysicsModel(**tables, baseline=baseline, variance=fit),
        compiled.notebook.PhysicsModel(**tables, baseline=baseline, variance=fit),
    ):
        np.testing.assert_array_equal(
            model.power(k=wave, z=redshift, mode=0),
            actual,
        )
        np.testing.assert_array_equal(
            model.matter(sides=sides, redshifts=at),
            matter,
        )

    # Even though the projection does not use the anchors, reject a
    # misspelled key instead of silently overlooking the caller's error.
    misspelled = dict(fit)
    misspelled["n_eff"] = misspelled.pop("neff")
    for adapter in (compiled.production, compiled.notebook):
        with pytest.raises(ValueError, match="variance"):
            adapter.PhysicsModel(**tables, baseline=baseline, variance=misspelled)

    uneven = dict(fit, sigma8=fit["sigma8"][:-1])
    with pytest.raises(ValueError, match="variance array lengths disagree"):
        compiled.production.PhysicsModel(**tables, baseline=baseline, variance=uneven)


def test_reference_variance_controls_change_record_and_fit():
    """The local engine forwards its declared numerical controls."""
    tables, unused = toy_tables()
    reference = ReferenceVariance()
    controls = {
        "tables": tables,
        "fit_nz": 4,
        "table_boost": 1,
        "variance_nodes": 16,
        "slope_nodes": 16,
        "radius_rtol": 0.01,
    }
    first, multiplier, record = reference.prepare(**controls)
    assert np.isfinite(multiplier)
    assert record["sampling"]["variance_nodes"] == 16
    assert record["sampling"]["slope_nodes"] == 16
    assert record["sampling"]["radius_rtol"] == 0.01
    controls["variance_nodes"] = 24
    controls["slope_nodes"] = 24
    second, unused, changed = reference.prepare(**controls)
    assert changed["input_sha256"] != record["input_sha256"]
    assert not np.array_equal(second["rnl"], first["rnl"])


def test_reference_variance_normalizes_controls():
    tables, unused = toy_tables()
    engine = ReferenceVariance()
    controls = {
        "fit_nz": 4,
        "table_boost": 1,
        "source_readers": False,
        "variance_nodes": 16,
        "slope_nodes": 16,
        "radius_rtol": 0.015625,
    }
    original, multiplier, record = engine.prepare(tables=tables, **controls)
    retained = engine._latest
    equivalents = [
        {
            "fit_nz": 4.0,
            "table_boost": 1.0,
            "source_readers": False,
            "variance_nodes": 16.0,
            "slope_nodes": 16.0,
            "radius_rtol": 0.015625,
        },
        {
            "fit_nz": np.int64(4),
            "table_boost": np.int32(1),
            "source_readers": np.bool_(False),
            "variance_nodes": np.int64(16),
            "slope_nodes": np.float64(16),
            "radius_rtol": np.float32(0.015625),
        },
    ]
    for settings in equivalents:
        fit, same_multiplier, same_record = engine.prepare(
            tables=tables,
            **settings,
        )
        assert engine._latest is retained
        assert same_record == record
        assert same_multiplier == multiplier
        for name in original:
            np.testing.assert_array_equal(fit[name], original[name])
        for name, value in controls.items():
            assert type(same_record["sampling"][name]) is type(value)


@pytest.mark.parametrize("name,value", [
    ("fit_nz", 3),
    ("table_boost", 0),
    ("variance_nodes", 16.5),
    ("slope_nodes", True),
    ("slope_nodes", np.int64(2**31)),
    ("source_readers", 1),
    ("radius_rtol", 0.0),
    ("radius_rtol", 1.0),
    ("radius_rtol", np.nan),
    ("radius_rtol", np.array([0.01])),
    ("radius_rtol", np.complex128(0.01 + 0.01j)),
])
def test_reference_variance_rejects_invalid_controls(
    name,  # numerical control being validated
    value,  # value outside the control's supported domain
):
    tables, unused = toy_tables()
    with pytest.raises(ValueError, match=name):
        ReferenceVariance().prepare(tables=tables, **{name: value})


def test_shared_variance_noreset_on_cold_core(compiled):
    """Compare a first call in a new process with a fully initialized fit."""
    program = """
import shared_test_units.worker_process
import numpy as np
import cosmolike_des_3pcf_interface as compiled
from theory.bihalofit.variance import SharedVariance
from toy_inputs import toy_tables

core = compiled.core
cold = core.variance_sampling()
assert all(0 == count for count in cold.values())
engine = SharedVariance(compiled=compiled, reset_core=False)
assert core.variance_sampling() == cold
tables, parameters = toy_tables()
redshifts = np.array([0.0, 0.5, 1.0])
inputs = dict(
    tables=tables,
    parameters=parameters,
    metadata={},
    z=redshifts,
    mass=np.geomspace(1.e11, 1.e15, 5),
)
snapshot, record = engine.prepare(**inputs)
assert core.variance_sampling() == record["sampling"] == engine.baseline
np.testing.assert_array_equal(snapshot["z"], redshifts)
assert np.all(np.isfinite(snapshot["neff"]))
assert np.all(0.0 < snapshot["rnl"])
assert np.all(0.0 < snapshot["sigma8"])

# A new owner with the usual setup recomputes the fit and the halo rows.
ready = SharedVariance(compiled=compiled, reset_core=True)
expected, settings = ready.prepare(**inputs)
assert settings == record
assert expected.keys() == snapshot.keys()
for name, values in expected.items():
    np.testing.assert_array_equal(snapshot[name], values, err_msg=name)
"""
    environment = dict(os.environ)
    paths = [
        str(Path(compiled.__file__).parent),
        str(Path(__file__).parent),
        environment.get("PYTHONPATH", ""),
    ]
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    environment["OMP_NUM_THREADS"] = "1"
    result = run_worker(
        args=[
            sys.executable,
            "-B",
            "-c",
            program,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert 0 == result.returncode, result.stdout + result.stderr


def test_shared_variance_noreset_uses_defaults_without_changing_core(compiled):
    """A theory owner can read reset counts while a likelihood stays set."""
    core = compiled.core
    core.initial_setup()
    defaults = core.variance_sampling()
    assert core.default_variance_sampling() == defaults
    active = dict(defaults, mass_nodes=2*defaults["mass_nodes"])
    core.set_variance_sampling(**active)
    try:
        engine = SharedVariance(compiled=compiled, reset_core=False)
        assert engine.baseline == defaults
        assert core.variance_sampling() == active
        tables, parameters = toy_tables()
        snapshot, record = request(
            engine=engine,
            tables=tables,
            parameters=parameters,
        )
        assert record["sampling"] == defaults
        assert np.all(0.0 < snapshot["rnl"])
        assert core.variance_sampling() == active
    finally:
        core.set_variance_sampling(**defaults)


def test_snapshot_ownership_and_interleaved_owners(compiled):
    """A second owner or a changed spectrum cannot alter an earlier result."""
    tables, parameters = toy_tables()
    first = SharedVariance(compiled=compiled)
    original, record = request(
        engine=first,
        tables=tables,
        parameters=parameters,
    )
    saved = original["rnl"].copy()
    original["rnl"][0] = 0.0
    record["sampling"]["mass_nodes"] = 2
    second = SharedVariance(compiled=compiled)
    changed = dict(tables)
    changed["p_linear0"] = 1.1 * tables["p_linear0"]
    displaced, unused = request(
        engine=second,
        tables=changed,
        parameters=parameters,
    )
    assert not np.array_equal(displaced["rnl"], saved)
    restored, clean_record = request(
        engine=first,
        tables=tables,
        parameters=parameters,
    )
    assert restored is not original
    assert 2 != clean_record["sampling"]["mass_nodes"]
    np.testing.assert_array_equal(restored["rnl"], saved)
    request(
        engine=first,
        tables=changed,
        parameters=parameters,
    )
    again, unused = request(
        engine=first,
        tables=tables,
        parameters=parameters,
    )
    np.testing.assert_array_equal(again["rnl"], saved)


@pytest.mark.parametrize(
    "boost,fields",
    [
        ("variance_mass_boost", ["mass_nodes"]),
        ("variance_a_boost", ["scale_factor_nodes", "gaussian_scale_factor_nodes"]),
        ("variance_radius_boost", ["gaussian_radius_nodes"]),
        ("variance_inverse_boost", ["gaussian_inverse_nodes"]),
    ],
)
def test_individual_sampling_roundtrip(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    boost,  # refinement multiplier for the interpolation tables
    fields,  # sampling settings changed together before restoration
):
    """Change only the requested grids and restore the original snapshot."""
    tables, parameters = toy_tables()
    engine = SharedVariance(compiled=compiled)
    original, baseline = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
    )
    accuracy = dict(**{boost: 2.0})
    refined, record = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
        accuracy=accuracy,
    )
    for name, count in baseline["sampling"].items():
        expected = count
        if name in fields:
            expected = 2 * (count - 1) + 1
        assert record["sampling"][name] == expected
    repeated, unused = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
        accuracy=accuracy,
    )
    np.testing.assert_array_equal(repeated["rnl"], refined["rnl"])
    restored, unused = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
    )
    for name in (
        "rnl",
        "neff",
        "sigma8",
    ):
        np.testing.assert_array_equal(restored[name], original[name])


def test_power_amplitude_and_growth_are_explicit(compiled):
    """Trust the power amplitude; full evolving power is a separate choice."""
    tables, parameters = toy_tables()
    engine = SharedVariance(compiled=compiled)
    original, unused = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
    )
    changed = dict(tables)
    changed["sigma8"] = 4.0
    same, unused = request(
        engine=engine,
        tables=changed,
        parameters=parameters,
    )
    np.testing.assert_array_equal(same["rnl"], original["rnl"])
    changed["p_linear0"] = 1.21 * tables["p_linear0"]
    amplified, unused = request(
        engine=engine,
        tables=changed,
        parameters=parameters,
    )
    np.testing.assert_allclose(
        amplified["sigma8"],
        1.1 * original["sigma8"],
        rtol=1.0e-12,
    )
    tables["p_linear"] = tables["growth"][:, None]**2 * tables["p_linear0"][None, :]
    evolving, unused = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
        growth_mode="evolving",
    )
    np.testing.assert_array_equal(evolving["rnl"], original["rnl"])
    tables["p_linear"] *= 1.0 + 0.1 * tables["z"][:, None]
    different, record = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
        growth_mode="evolving",
    )
    assert "evolving" == record["growth_mode"]
    assert different["rnl"][-1] != evolving["rnl"][-1]


def test_invalid_request_preserves_sampling_and_snapshot(compiled):
    """Refuse missing neutrino density before installing new accuracy counts."""
    tables, parameters = toy_tables()
    engine = SharedVariance(compiled=compiled)
    original, record = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
    )
    parameters["mnu"] = 0.06
    with pytest.raises(ValueError, match="omega_nu_h2"):
        request(
            engine=engine,
            tables=tables,
            parameters=parameters,
            accuracy=dict(variance_a_boost=2.0),
        )
    assert compiled.core.variance_sampling() == record["sampling"]
    parameters["mnu"] = 0.0
    restored, unused = request(
        engine=engine,
        tables=tables,
        parameters=parameters,
    )
    np.testing.assert_array_equal(restored["rnl"], original["rnl"])


def test_integration_boost_does_not_refine_analytic_smoothing(compiled):
    """The FFTLog smoothing counts are independent of fixed quadrature counts."""
    engine = SharedVariance(compiled=compiled)
    original = ci.accuracy_variance_settings(accuracy=dict(), baseline=engine.baseline)
    refined = ci.accuracy_variance_settings(
        accuracy=dict(integration_accuracy_boost=2.0),
        baseline=engine.baseline,
    )
    assert original == refined


