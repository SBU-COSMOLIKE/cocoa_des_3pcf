"""Exercise supplied absolute matter B separately from a feedback response.

The analytic B tables (u.baseline_input of the harness) are numerical
probes, not cosmological fits. Their logarithms are multilinear in the
four stored coordinates, so the expected off-grid answer is known
without invoking BiHalofit. Other checks retain P and IA while replacing
B, test ownership after input mutation, and follow the core bridge
through replacement, clearing and resetting; A/B/A there means install
state A, then a changed state B, then A again, and the final A must
reproduce the first exactly. The deliberate refusals run through
tests/refusal_worker.py in child processes, because a native refusal
ends its process.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_supplied_baseline.py
"""

import gc
import importlib.util
import os
from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest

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


def analytic_bispectrum(
    *,
    sides,  # positive triangle magnitudes [n,3], in h/Mpc, any side order
    redshifts,  # one redshift per triangle [n]
    amplitude,  # B normalization in (Mpc/h)^6
):
    """Evaluate the known multilinear ln B function at physical triangles.

    Arguments:
        sides     = positive triangle magnitudes [n,3], in h/Mpc, any side order.
        redshifts = one redshift per triangle [n].
        amplitude = B normalization in (Mpc/h)^6.

    Returns:
        Absolute B values [n], independent of native interpolation code.
    """
    sorted_sides = np.sort(a=sides, axis=1)
    logk = np.log(sorted_sides[:, 1])
    logu = np.log(sorted_sides[:, 0] / sorted_sides[:, 1])
    shape = (sorted_sides[:, 2] - sorted_sides[:, 1]) / sorted_sides[:, 0]
    logarithm = np.log(amplitude) + 0.03 * redshifts + 0.02 * logk
    logarithm += 0.01 * logu + 0.04 * shape
    logarithm += 0.005 * redshifts * logk + 0.003 * logu * shape
    return np.exp(logarithm)


def fit_baseline_input():
    """Build controlled direct-fit curves independently of the Python producer.

    The curves share the bridge's deterministic power and background. Fixed
    smoothing snapshots isolate the native ownership and state changes
    from the separate variance solver.

    Returns:
        Complete native fit dictionary with owned float64 arrays.
    """
    physical = u.physical_inputs()
    domain = u.baseline_input(varying=False)
    fit_z = np.linspace(start=0.0, stop=2.0, num=5)
    linear_logk = np.log(physical["k"])
    linear_logp = np.log(physical["p_linear0"])
    low_slope = (linear_logp[1] - linear_logp[0]) / (
        linear_logk[1] - linear_logk[0]
    )
    high_slope = (linear_logp[-1] - linear_logp[-2]) / (
        linear_logk[-1] - linear_logk[-2]
    )
    return {
        "mode": "fit",
        "z": domain["z"],
        "logk": domain["logk"],
        "logu": domain["logu"],
        "v": domain["v"],
        "boost": domain["boost"],
        "clamp": domain["clamp"],
        "fit_z": fit_z,
        "growth_z": physical["z"],
        "growth": physical["growth"],
        "radius": np.full(shape=fit_z.shape, fill_value=3.0),
        "neff": np.full(shape=fit_z.shape, fill_value=-2.0),
        "sigma8": 0.8 / (1.0 + fit_z),
        "omega_m": np.full(shape=fit_z.shape, fill_value=0.3),
        "linear_logk": linear_logk,
        "linear_logp": linear_logp,
        "low_slope": float(low_slope),
        "high_slope": float(high_slope),
        "ns": physical["ns"],
    }


def install_fit_bridge(
    *,
    compiled,  # DES extension exposing the core bridge
    inputs,  # deterministic physical tables and line-of-sight settings
):
    """Install the shared physical tables with uniform direct-fit readers.

    The generic bridge harness uses source readers for table comparisons.
    Direct fit explicitly uses its uniformly refined one-dimensional curves.

    Arguments:
        compiled = DES extension exposing the core bridge.
        inputs   = deterministic physical tables and line-of-sight settings.

    Returns:
        Core bridge with no supplied baseline yet.
    """
    u.install_bridge(
        compiled=compiled,
        inputs=inputs,
        install_scalars=False,
    )
    core = compiled.core
    core.set_resolution(
        kernel_nz=101,
        source_readers=0,
        table_boost=8,
    )
    return core


@pytest.mark.parametrize("adapter", ["production", "notebook"])
@pytest.mark.parametrize("boost", [1, 3])
def test_off_grid_baseline_and_input_ownership(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
    boost,  # refinement multiplier for the interpolation tables
):
    """Off-grid values, side permutations and copied storage share one answer."""
    baseline = u.baseline_input(boost=boost)
    inputs = u.supplied_inputs()
    factory = getattr(compiled, adapter).PhysicsModelWithBispectrum
    model = reference_physics_model(
        factory=factory,
        **inputs,
        baseline=baseline,
    )
    baseline["log_bispectrum"][:] = 100.0
    inputs["omega_m_z"][:] = 0.9
    sides = np.array([
        [
            0.3,
            0.4,
            0.5,
        ],
        [
            1.2,
            0.8,
            1.0,
        ],
        [
            1.0e-12,
            1.0,
            1.0 + 5.0e-13,
        ],
    ])
    redshifts = np.array([
        0.25,
        1.4,
        0.7,
    ])
    expected = analytic_bispectrum(
        sides=sides,
        redshifts=redshifts,
        amplitude=7.0,
    )
    fractions = model.background_matter_fraction(redshifts=redshifts)
    np.testing.assert_allclose(
        actual=fractions,
        desired=0.3,
        rtol=4.0e-15,
    )
    actual = model.matter(sides=sides, redshifts=redshifts)
    copied = model.matter_notebook(sides=sides[:, ::-1], redshifts=redshifts)
    np.testing.assert_allclose(
        actual=actual,
        desired=expected,
        rtol=2.0e-14,
    )
    np.testing.assert_allclose(
        actual=copied,
        desired=expected,
        rtol=2.0e-14,
    )


@pytest.mark.parametrize("source_readers", [False, True])
def test_tree_power_and_raw_alignment_unchanged(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    source_readers,  # upstream spline readers used for the independent comparison
):
    """Replacing full B leaves tree, P and every raw IA component unchanged."""
    ordinary_inputs = u.physical_inputs()
    ordinary_inputs["source_readers"] = source_readers
    supplied = u.supplied_inputs()
    supplied["source_readers"] = source_readers
    original = reference_physics_model(factory=compiled.PhysicsModel, **ordinary_inputs)
    factory = compiled.production.PhysicsModelWithBispectrum
    replacement = reference_physics_model(
        factory=factory,
        **supplied,
        baseline=u.baseline_input(),
    )
    sides = np.array([[
        0.03,
        0.04,
        0.05,
    ], [
        0.2,
        0.3,
        0.4,
    ]])
    redshifts = np.array([0.2, 1.3])
    np.testing.assert_array_equal(
        x=replacement.matter(
            sides=sides,
            redshifts=redshifts,
            component=1,
        ),
        y=original.matter(
            sides=sides,
            redshifts=redshifts,
            component=1,
        ),
    )
    parameters = {
        "a1": 0.4,
        "a2": 0.7,
        "bta": 0.9,
        "ct": 0.2,
    }
    for mode in range(3):
        parameters["power_mode"] = mode
        np.testing.assert_array_equal(
            x=replacement.ia(
                sides=sides,
                redshifts=redshifts,
                parameters=parameters,
            ),
            y=original.ia(
                sides=sides,
                redshifts=redshifts,
                parameters=parameters,
            ),
        )
        np.testing.assert_array_equal(
            x=replacement.power(
                k=sides[:, 0].copy(),
                z=redshifts,
                mode=mode,
            ),
            y=original.power(
                k=sides[:, 0].copy(),
                z=redshifts,
                mode=mode,
            ),
        )


def test_constant_baseline_projection_and_retained_grid(compiled):
    """A constant B gives its exact radial-weight sum and survives model deletion."""
    factory = compiled.production.PhysicsModelWithBispectrum
    model = reference_physics_model(
        factory=factory,
        **u.supplied_inputs(),
        baseline=u.baseline_input(varying=False),
    )
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    sides = np.array([[
        120.0,
        180.0,
        250.0,
    ], [
        200.0,
        270.0,
        340.0,
    ]])
    radial = model.radial()
    kernel_product = radial["lens"][0] * radial["lens"][1] * radial["lens"][0]
    # radial.lens stores W/[chi(1+z)], the same finite kernel used by GGG.
    measure = radial["dchi"] * (1.0 + radial["z"])**3 / radial["chi"]
    expected = 7.0 * np.sum(measure * kernel_product)
    actual = model.projected(
        sides=sides,
        bins=bins,
        parameters={"a1": 0.0},
    )
    np.testing.assert_allclose(
        actual=actual,
        desired=expected,
        rtol=4.0e-14,
    )
    settings = u.compact_grid_settings(reference_mode=0)
    grid = model.projection_grid(
        bins=bins,
        parameters={"a1": 0.0},
        settings=settings,
    )
    before = grid.projected(sides=sides)
    del model
    gc.collect()
    np.testing.assert_array_equal(x=grid.projected(sides=sides), y=before)


def test_supplied_baseline_and_feedback_remain_distinct(compiled):
    """R_B multiplies the selected B baseline while quadratic IA stays fixed."""
    baseline = u.baseline_input(varying=False)
    response = {}
    for name in (
        "z",
        "logk",
        "logu",
        "v",
    ):
        response[name] = baseline[name].copy()
    response["log_power"] = np.full(
        shape=response["z"].size * response["logk"].size,
        fill_value=np.log(0.8),
    )
    response["log_bispectrum"] = np.full(
        shape=baseline["log_bispectrum"].size,
        fill_value=np.log(0.6),
    )
    response["boost"] = 2
    response["clamp"] = 0
    factory = compiled.production.PhysicsModelWithBispectrum
    model = reference_physics_model(
        factory=factory,
        **u.supplied_inputs(),
        baseline=baseline,
        feedback=response,
    )
    parameters = {
        "a1": 0.4,
        "a2": 0.7,
        "bta": 0.9,
        "ct": 0.2,
    }
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    sides = np.array([[
        120.0,
        180.0,
        250.0,
    ], [
        200.0,
        270.0,
        340.0,
    ]])
    reference_baseline = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
        component=1,
    )
    reference_residual = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
        component=2,
    )
    parameters["feedback_amplitude"] = 1.0
    changed_baseline = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
        component=1,
    )
    changed_residual = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
        component=2,
    )
    np.testing.assert_allclose(
        actual=changed_baseline,
        desired=0.6 * reference_baseline,
        rtol=4.0e-14,
    )
    np.testing.assert_array_equal(x=changed_residual, y=reference_residual)


def test_covariance_uses_supplied_b_in_each_b_family(compiled):
    """Doubling B doubles the cubic mean/PB and quadruples BB, with fixed P."""
    inputs = u.supplied_inputs()
    inputs["los_zmin"] = 0.15
    inputs["nlos"] = 4
    factory = compiled.production.PhysicsModelWithBispectrum
    first_baseline = u.baseline_input(amplitude=7.0, varying=False)
    second_baseline = u.baseline_input(amplitude=14.0, varying=False)
    first = reference_physics_model(
        factory=factory,
        **inputs,
        baseline=first_baseline,
    )
    second = reference_physics_model(
        factory=factory,
        **inputs,
        baseline=second_baseline,
    )
    request = u.covariance_arguments()
    mean_first, terms_first = compiled.production.physical_covariance(
        model=first,
        inputs=request,
    )
    mean_second, terms_second = compiled.production.physical_covariance(
        model=second,
        inputs=request,
    )
    cubic = 1 == request["row_kind"]
    np.testing.assert_allclose(
        actual=mean_second[cubic],
        desired=2.0 * mean_first[cubic],
        rtol=4.0e-14,
    )
    np.testing.assert_array_equal(x=mean_second[~cubic], y=mean_first[~cubic])
    # The six families are Gaussian, BB, P*T, P*B, connected, and SSC.
    # Only BB and P*B contain the selected matter bispectrum. Other halo
    # moments keep their separate model; no fitted one-halo B is requested.
    for term in (
        0,
        2,
        4,
        5,
    ):
        np.testing.assert_array_equal(x=terms_second[term], y=terms_first[term])
    assert np.any(0.0 != terms_first[1])
    assert np.any(0.0 != terms_first[3])
    np.testing.assert_allclose(
        actual=terms_second[1],
        desired=4.0 * terms_first[1],
        rtol=8.0e-14,
    )
    np.testing.assert_allclose(
        actual=terms_second[3],
        desired=2.0 * terms_first[3],
        rtol=8.0e-14,
    )


def test_bridge_replacement_clear_and_owned_lifetime(compiled):
    """A/B/A rebuilds, identical resends reuse, and clearing restores the fit."""
    inputs = u.physical_inputs()
    u.install_bridge(
        compiled=compiled,
        inputs=inputs,
        install_scalars=False,
    )
    core = compiled.core
    matter_fraction = np.full(shape=inputs["z"].shape, fill_value=0.3)
    first_table = u.baseline_input(varying=False)
    core.set_baseline_bispectrum(
        baseline=first_table,
        omega_m_z=matter_fraction,
        sigma8=0.8,
    )
    first = core.model_from_core()
    core.set_baseline_bispectrum(
        baseline=first_table,
        omega_m_z=matter_fraction,
        sigma8=0.8,
    )
    assert core.model_from_core() is first
    sides = np.array([[
        0.3,
        0.4,
        0.5,
    ]])
    redshifts = np.array([0.4])
    expected = first.matter(sides=sides, redshifts=redshifts)
    second_table = u.baseline_input(
        amplitude=13.0,
        varying=False,
        boost=3,
    )
    core.set_baseline_bispectrum(
        baseline=second_table,
        omega_m_z=matter_fraction,
        sigma8=0.8,
    )
    second = core.model_from_core()
    assert second is not first
    second_table["log_bispectrum"][:] = 100.0
    np.testing.assert_allclose(
        actual=second.matter(sides=sides, redshifts=redshifts),
        desired=13.0,
    )
    np.testing.assert_array_equal(
        x=first.matter(sides=sides, redshifts=redshifts),
        y=expected,
    )
    core.set_baseline_bispectrum(
        baseline=first_table,
        omega_m_z=matter_fraction,
        sigma8=0.8,
    )
    restored = core.model_from_core()
    np.testing.assert_array_equal(
        x=restored.matter(sides=sides, redshifts=redshifts),
        y=expected,
    )
    core.set_baseline_bispectrum(baseline=None)
    # Clearing removes the input; it never chooses a second matter model.
    # Refusal is tested in a child below because native errors are fatal.
    core.initial_setup()
    np.testing.assert_array_equal(
        x=restored.matter(sides=sides, redshifts=redshifts),
        y=expected,
    )
    u.install_bridge(
        compiled=compiled,
        inputs=inputs,
        install_scalars=True,
    )
    core.set_baseline_bispectrum(
        baseline=first_table,
        omega_m_z=matter_fraction,
        sigma8=0.8,
    )
    fresh = core.model_from_core()
    np.testing.assert_array_equal(
        x=fresh.matter(sides=sides, redshifts=redshifts),
        y=expected,
    )
    core.initial_setup()


def test_bridge_fit_table_fit_replacement_and_owned_lifetime(compiled):
    """A fit/table/fit sequence preserves copied curves and reuses exact resends.

    The input power change must rebuild only after it is resupplied. The
    previous model and a later return to the original curves must agree.

    Arguments:
        compiled = DES extension exposing the core bridge.

    Returns:
        Nothing; assertions compare owners and matter bispectra.
    """
    inputs = u.physical_inputs()
    inputs["nlos"] = 4
    core = install_fit_bridge(compiled=compiled, inputs=inputs)
    matter_fraction = np.full(shape=inputs["z"].shape, fill_value=0.3)
    fit = fit_baseline_input()
    original_fit = dict(fit)
    original_fit["linear_logp"] = fit["linear_logp"].copy()
    sides = np.array([
        [0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4],
    ])
    redshifts = np.array([0.4, 1.1])
    try:
        core.set_baseline_bispectrum(
            baseline=fit,
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        first = core.model_from_core()
        expected_fit = first.matter(sides=sides, redshifts=redshifts)
        assert np.all(np.isfinite(expected_fit))
        assert np.all(expected_fit > 0.0)
        core.set_baseline_bispectrum(
            baseline=fit,
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        assert core.model_from_core() is first

        fit["linear_logp"] += 0.1
        np.testing.assert_array_equal(
            first.matter(sides=sides, redshifts=redshifts),
            expected_fit,
        )
        core.set_baseline_bispectrum(
            baseline=fit,
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        changed = core.model_from_core()
        assert changed is not first
        changed_fit = changed.matter(sides=sides, redshifts=redshifts)
        assert np.any(changed_fit != expected_fit)
        table = u.baseline_input(varying=False)
        core.set_baseline_bispectrum(
            baseline=table,
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        selected_table = core.model_from_core()
        assert selected_table is not first
        np.testing.assert_allclose(
            selected_table.matter(sides=sides, redshifts=redshifts),
            7.0,
            rtol=2.0e-14,
        )
        core.set_baseline_bispectrum(
            baseline=original_fit,
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        restored = core.model_from_core()
        assert restored is not selected_table
        np.testing.assert_array_equal(
            restored.matter(sides=sides, redshifts=redshifts),
            expected_fit,
        )
        core.set_baseline_bispectrum(
            baseline=original_fit,
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        assert core.model_from_core() is restored
    finally:
        core.initial_setup()


@pytest.mark.parametrize(
    "case",
    [
        "missing_curve",
        "short_curve",
        "nonmonotonic_fit_z",
        "out_of_domain_axis",
        "masked_curve",
        "extra_table",
        "wrong_mode",
    ],
)
def test_bridge_rejects_malformed_fit_without_replacing_model(
    compiled,  # DES extension exposing the core bridge
    case,  # malformed field or contract error to refuse before C creation
):
    """A malformed fit raises ValueError and leaves the installed owner valid.

    Arguments:
        compiled = DES extension exposing the core bridge.
        case     = one malformed fit field or dictionary contract error.

    Returns:
        Nothing; assertions check refusal and unchanged native state.
    """
    inputs = u.physical_inputs()
    inputs["nlos"] = 4
    core = install_fit_bridge(compiled=compiled, inputs=inputs)
    matter_fraction = np.full(shape=inputs["z"].shape, fill_value=0.3)
    valid = fit_baseline_input()
    sides = np.array([[0.3, 0.4, 0.5]])
    redshifts = np.array([0.4])
    try:
        core.set_baseline_bispectrum(
            baseline=valid,
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        owner = core.model_from_core()
        expected = owner.matter(sides=sides, redshifts=redshifts)
        malformed = dict(valid)
        if "missing_curve" == case:
            del malformed["radius"]
        elif "short_curve" == case:
            malformed["radius"] = malformed["radius"][:-1].copy()
        elif "nonmonotonic_fit_z" == case:
            malformed["fit_z"] = malformed["fit_z"][::-1].copy()
        elif "out_of_domain_axis" == case:
            malformed["v"] = np.linspace(start=0.0, stop=1.1, num=4)
        elif "masked_curve" == case:
            malformed["radius"] = np.ma.array(malformed["radius"], mask=True)
        elif "extra_table" == case:
            malformed["log_bispectrum"] = u.baseline_input()["log_bispectrum"]
        else:
            malformed["mode"] = "table"
        with pytest.raises(ValueError):
            core.set_baseline_bispectrum(
                baseline=malformed,
                omega_m_z=matter_fraction,
                sigma8=0.8,
            )
        assert core.model_from_core() is owner
        np.testing.assert_array_equal(
            owner.matter(sides=sides, redshifts=redshifts),
            expected,
        )
    finally:
        core.initial_setup()


@pytest.mark.parametrize(
    "log_power, radius, error",
    [
        (-1000.0, 1.0e100, "non-positive projected baseline"),
        (1000.0, 3.0, "is not representable"),
    ],
    ids=["zero-bispectrum", "nonfinite-bispectrum"],
)
def test_survey_aperture_reports_invalid_fit_as_value_error(
    compiled, log_power, radius, error,
):
    """A rejected sample must leave the survey's prepared aperture callable."""
    inputs = u.supplied_inputs()
    inputs.update(nlos=4, source_readers=False)
    baseline = fit_baseline_input()
    bad = dict(
        baseline,
        linear_logp=np.full_like(baseline["linear_logp"], log_power),
        radius=np.full_like(baseline["radius"], radius),
        low_slope=0.0,
        high_slope=0.0,
    )
    make_model = compiled.production.PhysicsModelWithBispectrum
    bins = np.array([[0, 0, 0]], dtype=np.int32)
    plan = compiled.production.TransformPlan.for_aperture(
        bins=bins,
        filters=np.full((1, 3), 0.004),
        theta_lower=0.001*np.exp(0.3*np.arange(3)),
        phi=(np.arange(4)+0.5)*np.pi/4,
        dlnt=0.3,
        dphi=np.pi/4,
        ell_min=20.0,
        ell_max=3000.0,
        minimum_size=64,
        lmax=2,
        mmax=2,
        nmu=8,
        transform_options=dict(npsi=20, window=False),
        projection_mode="prepared",
        projection_settings=dict(nr=5, nu=5, nv=5, np=5, nshape=8, epmu=0.005,
                                 signed_baseline=1),
    )
    arguments = dict(ia={"a1": 0.4}, calibration=np.zeros(2))
    with pytest.raises(ValueError, match=error) as caught:
        plan.aperture_vector(model=make_model(**inputs, baseline=bad), **arguments)
    assert "signed_baseline=1" not in str(caught.value)
    values = plan.aperture_vector(
        model=make_model(**inputs, baseline=baseline), **arguments,
    )
    assert np.isfinite(values).all() and np.any(values != 0.0)


@pytest.mark.parametrize("notebook", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_signed_hint_applies_only_to_the_projected_baseline(compiled, notebook, batch):
    """A signed NLA projection is allowed when its gravity denominator is positive."""
    adapter = compiled.notebook if notebook else compiled.production
    inputs = u.supplied_inputs()
    inputs.update(nlos=8, source_readers=False)
    model = adapter.PhysicsModelWithBispectrum(
        **inputs, baseline=u.baseline_input(varying=False, clamp=1),
    )
    bins = np.zeros((2, 3) if batch else (3,), dtype=np.int32)
    if notebook:
        build = model.projection_grids_notebook if batch else model.projection_grid_notebook
    else:
        build = model.projection_grids if batch else model.projection_grid
    settings = dict(u.compact_grid_settings(reference_mode=0),
                    ell_max=100.0, signed_baseline=0)
    parameters = {"a1": 100.0}
    with pytest.raises(ValueError, match="signed_baseline=1"):
        build(bins=bins, parameters=parameters, settings=settings)
    restored = build(
        bins=bins, parameters=parameters, settings={**settings, "signed_baseline": 1},
    )
    assert len(restored) == 2 if batch else restored is not None


def test_fit_model_signature_ignores_dictionary_order():
    from cobaya.likelihoods.des_3pcf._cosmolike_prototype_base import _map3_model_inputs

    inputs = dict(
        baseline=fit_baseline_input(),
        feedback={},
        z=np.linspace(0.0, 2.0, num=5),
        sigma8=0.8,
    )
    signature = _map3_model_inputs(inputs)
    assert signature is not None
    reordered = dict(reversed(list(inputs.items())))
    reordered["baseline"] = dict(reversed(list(inputs["baseline"].items())))
    assert _map3_model_inputs(reordered) == signature
    reordered["baseline"]["radius"] = inputs["baseline"]["radius"] + 0.1
    assert _map3_model_inputs(reordered) != signature


def test_bridge_fit_covariance_reads_arbitrary_redshift(compiled):
    """The fit-backed physical covariance returns finite B-dependent terms.

    The covariance queries matter B beyond the projection's prepared LOS
    redshifts, so this checks the fit's independent redshift reader.

    Arguments:
        compiled = DES extension exposing the core bridge.

    Returns:
        Nothing; assertions inspect the returned covariance families.
    """
    inputs = u.physical_inputs()
    inputs["nlos"] = 4
    core = install_fit_bridge(compiled=compiled, inputs=inputs)
    matter_fraction = np.full(shape=inputs["z"].shape, fill_value=0.3)
    try:
        core.set_baseline_bispectrum(
            baseline=fit_baseline_input(),
            omega_m_z=matter_fraction,
            sigma8=0.8,
        )
        model = core.model_from_core()
        mean, terms = compiled.production.physical_covariance(
            model=model,
            inputs=u.covariance_arguments(),
        )
        assert np.all(np.isfinite(mean))
        for term in terms:
            assert np.all(np.isfinite(term))
        assert np.any(0.0 != terms[1])
        assert np.any(0.0 != terms[3])
    finally:
        core.initial_setup()


def test_bridge_variance_certification_and_unrelated_sampling(compiled):
    """Recertification is required only for grids the supplied B may use."""
    inputs = u.physical_inputs()
    core = u.install_state(compiled=compiled, supplied=True)
    first = core.model_from_core()
    sides = np.array([[0.3, 0.4, 0.5]])
    redshifts = np.array([0.4])
    expected = first.matter(sides=sides, redshifts=redshifts)
    sampling = core.variance_sampling()

    # A two-point-only setting may invalidate the bridge's assembly, but
    # must leave the installed absolute matter bispectrum certified.
    compiled.init_ntable_ell_internal(nell_internal=40)
    np.testing.assert_array_equal(
        core.model_from_core().matter(sides=sides, redshifts=redshifts),
        expected,
    )
    refined = dict(sampling, gaussian_radius_nodes=sampling["gaussian_radius_nodes"] + 1)
    # SharedVariance temporarily changes the shared grids, then restores
    # them. Returning to the certified counts must also retain the B.
    core.set_variance_sampling(**refined)
    core.set_variance_sampling(**sampling)
    np.testing.assert_array_equal(
        core.model_from_core().matter(sides=sides, redshifts=redshifts),
        expected,
    )
    # This analytic B is independent of variance sampling, so identical
    # values can be certified against the new grids and remain unchanged.
    core.set_variance_sampling(**refined)
    core.set_baseline_bispectrum(
        baseline=u.baseline_input(varying=False),
        omega_m_z=np.full(inputs["z"].shape, 0.3),
        sigma8=0.8,
    )
    current = core.model_from_core()
    np.testing.assert_array_equal(
        current.matter(sides=sides, redshifts=redshifts),
        expected,
    )
    assert core.model_from_core() is current
    np.testing.assert_array_equal(
        first.matter(sides=sides, redshifts=redshifts),
        expected,
    )
    core.initial_setup()


@pytest.mark.parametrize(
    "field",
    [
        "z",
        "logk",
        "logu",
        "v",
        "log_bispectrum",
        "boost",
        "clamp",
        "omega_m_z",
        "sigma8",
        "signed_zero",
        "z_count",
        "k_count",
        "u_count",
        "v_count",
    ],
)
def test_every_supplied_bridge_value_invalidates(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    field,  # supplied model input changed to test invalidation
):
    """A same-size value change builds once; its identical resend reuses."""
    inputs = u.physical_inputs()
    u.install_bridge(
        compiled=compiled,
        inputs=inputs,
        install_scalars=False,
    )
    baseline = u.baseline_input(varying=False)
    if "signed_zero" == field:
        baseline["log_bispectrum"][0] = 0.0
    matter_fraction = np.full(shape=inputs["z"].shape, fill_value=0.3)
    sigma8 = 0.8
    core = compiled.core
    core.set_baseline_bispectrum(
        baseline=baseline,
        omega_m_z=matter_fraction,
        sigma8=sigma8,
    )
    original = core.model_from_core()
    if "z" == field:
        baseline["z"] *= 1.01
    elif "logk" == field:
        baseline["logk"] += 0.01
    elif "logu" == field:
        baseline["logu"] *= 1.01
    elif "v" == field:
        baseline["v"] *= 0.99
    elif "log_bispectrum" == field:
        baseline["log_bispectrum"][0] += 0.01
    elif "boost" == field:
        baseline["boost"] = 3
    elif "clamp" == field:
        baseline["clamp"] = 1
    elif "omega_m_z" == field:
        matter_fraction[3] += 0.01
    elif "sigma8" == field:
        sigma8 = 0.81
    elif "signed_zero" == field:
        baseline["log_bispectrum"][0] = -0.0
    else:
        resized_axis = {
            "z_count": "z",
            "k_count": "logk",
            "u_count": "logu",
            "v_count": "v",
        }[field]
        original_axis = baseline[resized_axis]
        baseline[resized_axis] = np.linspace(
            start=original_axis[0],
            stop=original_axis[-1],
            num=original_axis.size + 1,
        )
        size = 1
        for name in (
            "z",
            "logk",
            "logu",
            "v",
        ):
            size *= baseline[name].size
        baseline["log_bispectrum"] = np.full(shape=size, fill_value=np.log(7.0))
    core.set_baseline_bispectrum(
        baseline=baseline,
        omega_m_z=matter_fraction,
        sigma8=sigma8,
    )
    changed = core.model_from_core()
    assert changed is not original
    core.set_baseline_bispectrum(
        baseline=baseline,
        omega_m_z=matter_fraction,
        sigma8=sigma8,
    )
    assert core.model_from_core() is changed
    core.initial_setup()


@pytest.mark.parametrize(
    "case",
    [
        "one_halo",
        "three_halo",
        "missing_baseline",
        "cleared_baseline",
        "out_of_date_baseline",
        "variance_sampling_mass_nodes",
        "variance_sampling_scale_factor_nodes",
        "variance_sampling_gaussian_radius_nodes",
        "variance_sampling_gaussian_scale_factor_nodes",
        "variance_sampling_gaussian_inverse_nodes",
        "domain",
        "nonfinite",
        "background_size",
    ],
)
def test_supplied_refusals_in_fresh_process(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    case,  # named input configuration selected for this comparison
):
    """Unsupported pieces and out-of-domain/nonfinite tables exit explicitly."""
    environment = dict(os.environ)
    environment["OMP_NUM_THREADS"] = "1"
    u.serial_blas(environment)
    environment["THREEPCF_TEST_INTERFACE"] = str(Path(compiled.__file__).parent)
    run = run_worker(
        args=[
            sys.executable,
            str(u.TESTS_DIR / "refusal_worker.py"),
            "supplied",
            case,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert 1 == run.returncode, run.stdout + run.stderr
    expected = {
        "missing_baseline": "theory-supplied matter bispectrum",
        "cleared_baseline": "theory-supplied matter bispectrum",
        "out_of_date_baseline": "supplied matter bispectrum is out of date",
        "variance_sampling_mass_nodes": "supplied matter bispectrum is out of date",
        "variance_sampling_scale_factor_nodes": "supplied matter bispectrum is out of date",
        "variance_sampling_gaussian_radius_nodes": "supplied matter bispectrum is out of date",
        "variance_sampling_gaussian_scale_factor_nodes": "supplied matter bispectrum is out of date",
        "variance_sampling_gaussian_inverse_nodes": "supplied matter bispectrum is out of date",
        # Matter operation accepts supplied B (0) and tree (1) only.
        # The interface rejects the unsupported components before lookup.
        "one_halo": "Invalid 3pcf operation component.",
        "three_halo": "Invalid 3pcf operation component.",
        "domain": "exceeds its declared table domain",
        "nonfinite": "nonfinite",
        "background_size": "Omega_m(z) must match its redshift axis",
    }
    assert expected[case] in run.stdout + run.stderr, run.stdout + run.stderr
