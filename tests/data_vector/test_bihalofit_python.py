"""Check the Python and native BiHalofit equations and squeezed-triangle conditioning.

The C comparison uses a saved copy of every input array and scalar. The
background-density samples in that comparison deliberately reproduce the
legacy C formula; a separate test varies the supplied background. Thus a
provider-background change cannot be mistaken for a port error. No survey
data vector, covariance or mask is read by these equation-level tests.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_bihalofit_python.py
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import mpmath
import numpy as np
import pytest
from scipy.integrate import quad, simpson
from scipy.optimize import brentq
from native_inputs import check_bispectrum
from shared_test_units.worker_process import run_worker
from theory.bihalofit.bihalofit import bihalofit
from theory.bihalofit.model import (
    BiHalofit,
    BiHalofitProducer,
    _Curve,
    _simpson_uniform,
    _upper_gamma,
    bispectrum_axes,
    fit_redshifts,
    input_hashes,
    reference_smoothed_variance,
)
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
from decimal import Decimal, localcontext
from theory.bihalofit.model import BiHalofit
from theory.bihalofit.variance import reference_physics_model


def make_producer(
    block_size=65536,  # maximum number of entries evaluated together
    boost=2,  # refinement multiplier for the interpolation tables
):
    """Use small explicit axes for ownership tests, not survey accuracy."""
    return BiHalofitProducer(
        z=np.linspace(
            start=0.0,
            stop=2.0,
            num=4,
        ),
        logk=np.linspace(
            start=-4.0,
            stop=2.0,
            num=5,
        ),
        logu=np.linspace(
            start=-5.0,
            stop=0.0,
            num=4,
        ),
        v=np.linspace(
            start=0.0,
            stop=1.0,
            num=4,
        ),
        block_size=block_size,
        boost=boost,
        baseline_mode="table",
    )


def archived_equation_native_inputs(generated):
    """Read the original Mac float64 inputs already pinned by another test.

    The four-row reference_bihalofit fixture saved the same physical_inputs
    arrays used by the retired-C equation cases. Its own manifest authenticates
    the NPZ. Comparing current generators numerically keeps their coverage;
    the equation calculation receives the byte-pinned original inputs.
    """
    directory = Path(__file__).with_name("reference_bihalofit")
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / "frozen_inputs.npz"
    record = manifest["files"][path.name]
    assert path.stat().st_size == record["size_bytes"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    with np.load(file=path, allow_pickle=False) as saved:
        archived_names = {name.removeprefix("native__") for name in saved.files
                          if name.startswith("native__")}
        assert archived_names == set(generated)
        pinned = {}
        for name, current in generated.items():
            value = saved["native__" + name]
            if np.isscalar(current):
                assert value.ndim == 0, name
                pinned[name] = value.item()
                if name not in ("source_readers", "fit_nz", "table_boost",
                                "los_zmin", "nlos"):
                    assert current == pinned[name], name
            else:
                assert isinstance(current, np.ndarray)
                assert value.shape == current.shape and value.dtype == current.dtype, name
                pinned[name] = value.copy()
                # The new generator still has to reproduce the same physical
                # inputs to tight floating-point accuracy on every platform.
                # Exact archived bytes, not this tolerance, feed the equation.
                np.testing.assert_allclose(current, pinned[name],
                                           rtol=5.0e-14, atol=0.0,
                                           err_msg=f"generated {name}")
    return pinned


@pytest.mark.parametrize("source_readers", [False, True])
@pytest.mark.parametrize("fit_nz,table_boost", [
    (17, 4),
    (33, 8),
    (65, 16),
])
def test_native_equation_with_pinned_inputs(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    tmp_path,  # temporary directory owned by this test
    source_readers,  # upstream spline readers used for the independent comparison
    fit_nz,  # number of redshift nodes for the BiHalofit fit
    table_boost,  # refinement factor for the uniformly sampled interpolation table
):
    """Compare all four diagnostics at three coefficient/read resolutions.

    The 2e-11 allowance is for library arithmetic, not interpolation error
    between baseline nodes. The comparison preserves the same quadrature,
    root tolerance and preparation controls in both languages. Measured
    errors and all input hashes are retained beside each private test result.
    """
    generated, supplied = u.comparison_inputs(source_readers=source_readers,
                                               fit_nz=fit_nz)
    native = archived_equation_native_inputs(generated)
    # These control and LOS fields differ by case or by the four-row
    # fixture's line of sight. LOS does not enter the equation and is
    # excluded from the historical hash exactly as before.
    for name in ("source_readers", "fit_nz", "los_zmin", "nlos"):
        native[name] = generated[name]
    native["table_boost"] = table_boost
    for name in ("k", "p_linear0", "z", "growth", "ns", "sigma8"):
        supplied[name] = native[name]
    archive = json.loads(
        Path(__file__).with_name(
        "reference_retired_c_bihalofit.json").read_text(),
    )
    key = f"equation_{int(source_readers)}_{fit_nz}_{table_boost}"
    # The line of sight does not enter the bispectrum equation. Neither the
    # archived los_z node array nor the current line-of-sight scalars
    # los_zmin and nlos take part in the comparison.
    hashed_inputs = dict(native)
    hashed_inputs.pop("los_zmin")
    hashed_inputs.pop("nlos")
    pinned_hashes = dict(archive["cases"][key]["inputs"])
    pinned_hashes.pop("los_z")
    assert input_hashes(arrays=hashed_inputs, settings={}) == pinned_hashes
    sides, redshift = u.query_triangles()
    arrays = dict(native)
    arrays.update(supplied)
    arrays["query_sides"] = sides
    arrays["query_redshift"] = redshift
    input_path = tmp_path / "equation_inputs.npz"
    np.savez(file=input_path, **arrays)
    # Reload the actual bytes used by this calculation before either route
    # starts. A later reference regeneration elsewhere cannot alter them.
    with np.load(file=input_path, allow_pickle=False) as saved:
        for name in list(native):
            if isinstance(native[name], np.ndarray):
                native[name] = saved[name].copy()
        for name in list(supplied):
            if isinstance(supplied[name], np.ndarray):
                supplied[name] = saved[name].copy()
        sides = saved["query_sides"].copy()
        redshift = saved["query_redshift"].copy()
    model = BiHalofit(
        **supplied,
        fit_nz=fit_nz,
        table_boost=table_boost,
        source_readers=source_readers,
    )
    report = {
        "inputs_npz_sha256": hashlib.sha256(
            input_path.read_bytes()).hexdigest(),
        "native_extension_sha256": hashlib.sha256(
            Path(compiled.__file__).read_bytes()).hexdigest(),
        "survey_data_covariance_mask": "not read by this equation test",
        "relative_errors": {},
    }
    for component in range(4):
        actual = u.evaluate_triangles(
            model=model,
            sides=sides,
            redshift=redshift,
            component=component,
        )
        expected = u.retired_matter(
            case=f"equation_{int(source_readers)}_{fit_nz}_{table_boost}",
            component=component,
        )
        relative = float(np.max(np.abs(actual / expected - 1.0)))
        report["relative_errors"][str(component)] = relative
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-11,
            atol=0.0,
        )
    (tmp_path / "comparison.json").write_text(json.dumps(report, indent=2))


def test_scalar_permutations_and_component_sum():
    """The full fit sums its pieces and is invariant under side relabeling."""
    unused, supplied = u.comparison_inputs()
    model = BiHalofit(**supplied)
    sides, redshift = u.query_triangles()
    full = u.evaluate_triangles(
        model=model,
        sides=sides,
        redshift=redshift,
    )
    one = u.evaluate_triangles(
        model=model,
        sides=sides,
        redshift=redshift,
        component=2,
    )
    three = u.evaluate_triangles(
        model=model,
        sides=sides,
        redshift=redshift,
        component=3,
    )
    np.testing.assert_array_equal(full, one + three)
    for permutation in (
        (
            1,
            2,
            0,
        ),
        (
            2,
            0,
            1,
        ),
        (
            2,
            1,
            0,
        ),
    ):
        permuted = u.evaluate_triangles(
            model=model,
            sides=sides[:, permutation],
            redshift=redshift,
        )
        np.testing.assert_array_equal(permuted, full)

    scalar = model.evaluate(
        k1=0.8,
        k2=1.3,
        k3=1.8,
        z=0.4,
    )
    np.testing.assert_allclose(
        scalar,
        full[2],
        rtol=0.0,
        atol=0.0,
    )
    equilateral = model.evaluate(
        k1=0.1,
        k2=0.1,
        k3=0.1,
        z=0.0,
        component=1,
    )
    # model._linear is the private linear-power reader; reading it pins
    # the exact power the equation consumed.
    power = np.exp(model._linear.read(coordinates=np.log(0.1),
                                      endpoint_power=True))
    np.testing.assert_allclose(
        equilateral,
        (12.0 / 7.0) * power**2,
        rtol=2.0e-15,
    )


@pytest.mark.parametrize("source_readers", [False, True])
def test_shared_variance_python_and_c_equations(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    source_readers,  # upstream spline readers used for the independent comparison
):
    """Compare the Python fit with archived results of the C equations.

    The live C core supplies the smoothing anchors to Python. A change
    in either those anchors or the bispectrum equations can affect B.
    """
    from theory.bihalofit.variance import SharedVariance

    native, supplied = u.comparison_inputs(source_readers=source_readers)
    engine = SharedVariance(compiled=compiled)
    tables = dict(native)
    parameters = {"omega_b": 0.05, "h": 0.7}
    anchors = fit_redshifts(
        zmax=native["z"][-1],
        fit_nz=native["fit_nz"],
        source_readers=source_readers,
    )
    snapshot, unused = engine.prepare(
        tables=tables,
        parameters=parameters,
        metadata={},
        z=anchors,
    )
    variance = {}
    for name in (
        "z",
        "rnl",
        "neff",
        "sigma8",
    ):
        variance[name] = snapshot[name]
    model = BiHalofit(
        **supplied,
        variance=variance,
        source_readers=source_readers,
    )
    sides, redshift = u.query_triangles()
    for component in range(4):
        actual = u.evaluate_triangles(
            model=model,
            sides=sides,
            redshift=redshift,
            component=component,
        )
        expected = u.retired_matter(
            case=f"shared_{int(source_readers)}",
            component=component,
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2.0e-11,
            atol=0.0,
        )


@pytest.mark.parametrize("count", [
    7,
    8,
    1000,
    2000,
])
def test_simpson_matches_independent_scipy(count):
    """The even-node closing interval must not be replaced by a trapezoid."""
    coordinates = np.linspace(
        start=-2.0,
        stop=3.0,
        num=count,
    )
    values = np.stack((np.exp(0.3 * coordinates), coordinates**3), axis=0)
    spacing = (coordinates[-1] - coordinates[0]) / (count - 1)
    actual = _simpson_uniform(values=values, spacing=spacing)
    expected = simpson(
        y=values,
        dx=spacing,
        axis=-1,
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=2.0e-15,
        atol=2.0e-15,
    )


@pytest.mark.parametrize("shape", [
    -1.2,
    -1.0,
    -0.1,
    0.0,
    0.3,
    1.5,
])
def test_gaussian_tail_without_positive_shape_assumption(shape):
    """Check upper gamma against its independently integrated definition."""
    lower = np.asarray([
        0.02,
        0.5,
        3.0,
    ])
    actual = _upper_gamma(shape=shape, lower=lower)
    expected = []
    for boundary in lower:
        def integrand(value):
            return value**(shape - 1.0) * np.exp(-value)
        value, error = quad(
            func=integrand,
            a=boundary,
            b=np.inf,
            epsabs=2.0e-12,
            epsrel=2.0e-12,
        )
        expected.append(value)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=2.0e-11,
        atol=2.0e-12,
    )


@pytest.mark.parametrize("slope", [-3.0, -2.0, 0.0, 0.3])
def test_slope_window_tail_integral(slope):
    """Compare the window-2 tail of a power law with direct quadrature."""
    end = np.log(100.0)
    count = 9
    nodes = np.linspace(start=end - 4.0, stop=end, num=count)
    linear = _Curve(x=nodes, y=(slope - 3.0) * (nodes - end) - 3.0 * end)
    radii = np.asarray([0.005, 0.01, 0.02])
    growth_squared = np.asarray([1.0, 0.4, 0.1])
    options = dict(
        linear=linear,
        radius=radii,
        growth_squared=growth_squared,
        window=2,
        logk_min=nodes[0],
        count=count,
    )
    full = reference_smoothed_variance(**options, tail=True)
    finite = reference_smoothed_variance(**options, tail=False)
    expected = []
    for radius, growth in zip(radii, growth_squared):
        def integrand(logk):
            kr = radius * np.exp(logk)
            return (growth * np.exp(slope * (logk - end) - kr**2)
                    * kr**2 / (2.0 * np.pi**2))

        value, _ = quad(
            func=integrand,
            a=end,
            b=np.log(30.0 / radius),
            epsabs=1.0e-14,
            epsrel=2.0e-12,
        )
        expected.append(value)
    np.testing.assert_allclose(full - finite, expected, rtol=2.0e-11, atol=0.0)


@pytest.mark.parametrize("window,tail", [
    (-1, False),
    (3, False),
    (-1, True),
    (3, True),
    (0, True),
])
def test_invalid_smoothing_window(window, tail):
    nodes = np.linspace(start=-4.0, stop=5.0, num=10)
    linear = _Curve(x=nodes, y=-2.5 * nodes)
    with pytest.raises(ValueError, match="window"):
        reference_smoothed_variance(
            linear=linear,
            radius=0.02,
            growth_squared=1.0,
            window=window,
            logk_min=nodes[0],
            count=1000,
            tail=tail,
        )


@pytest.mark.parametrize("window", [1, 2])
@pytest.mark.parametrize("radius", [0.0, -0.02, np.asarray([0.02, -0.01])])
def test_gaussian_tail_requires_positive_radius(window, radius):
    nodes = np.linspace(start=-4.0, stop=5.0, num=10)
    linear = _Curve(x=nodes, y=-2.5 * nodes)
    with pytest.raises(ValueError, match="radius"):
        reference_smoothed_variance(
            linear=linear,
            radius=radius,
            growth_squared=1.0,
            window=window,
            logk_min=nodes[0],
            count=1000,
            tail=True,
        )


@pytest.mark.parametrize("sigma8", [0.3, 0.4])
@pytest.mark.parametrize("source_readers", [False, True])
def test_weak_structure_slope_and_bispectrum(sigma8, source_readers):
    """Compare the fit at its last redshift anchor with adaptive integration."""
    _, supplied = u.comparison_inputs(source_readers=source_readers)
    supplied["sigma8"] = sigma8
    model = BiHalofit(**supplied, source_readers=source_readers)
    redshift = supplied["z"][-1]
    growth_squared = supplied["growth"][-1]**2

    def gaussian(radius, window):
        # Integrate the analytic toy spectrum of physical_inputs directly.
        def integrand(logk):
            k = np.exp(logk)
            power = 2.0e4 * k / (1.0 + (k / 0.15)**2)**1.8
            kr = k * radius
            return (model.power_normalization * growth_squared * k**3 * power
                    * np.exp(-kr**2) * kr**(2 * (window - 1))
                    / (2.0 * np.pi**2))

        value, _ = quad(
            func=integrand,
            a=np.log(1.0e-4),
            b=np.log(30.0 / radius),
            epsabs=1.0e-12,
            epsrel=1.0e-10,
        )
        return value

    radius = np.exp(brentq(
        f=lambda log_radius: gaussian(np.exp(log_radius), 1) - 1.0,
        a=np.log(1.0e-3),
        b=np.log(50.0),
        xtol=1.0e-12,
    ))
    neff = -3.0 + 2.0 * gaussian(radius, 2)
    assert radius < 0.025
    np.testing.assert_allclose(model.radius_anchors[-1], radius, rtol=1.0e-5)
    np.testing.assert_allclose(model.neff_anchors[-1], neff, rtol=0.0, atol=5.0e-5)

    variance = dict(
        z=model.fit_anchors,
        rnl=model.radius_anchors.copy(),
        neff=model.neff_anchors.copy(),
        sigma8=model.sigma8_anchors,
    )
    variance["rnl"][-1] = radius
    variance["neff"][-1] = neff
    supplied["p_linear0"] = supplied["p_linear0"] * model.power_normalization
    exact = BiHalofit(**supplied, source_readers=source_readers, variance=variance)
    for k in (1.0, 3.0):
        actual = model.evaluate(k1=k, k2=k, k3=k, z=redshift)
        expected = exact.evaluate(k1=k, k2=k, k3=k, z=redshift)
        np.testing.assert_allclose(actual, expected, rtol=2.0e-4, atol=0.0)


@pytest.mark.parametrize(
    "shape",
    [
        -1.000000000001,
        -1.0,
        -0.00100001,
        -0.001,
        -0.00099999,
        -1.0e-8,
        -1.0e-12,
        0.0,
        1.0e-12,
        1.0e-8,
        0.00099999,
        0.001,
        0.00100001,
    ],
)
def test_gaussian_tail_at_near_zero_shape(shape):
    """Compare special-function boundaries with an 80-digit independent value.

    The old recurrence loses significant digits when it divides a small
    subtraction by a shape near zero. These nodes cover both sides of the
    zero, the algorithm's shape boundary, a negative-integer recurrence
    crossing, the x=1 split, and the large-x underflow limit.
    """
    lower = np.asarray(
        [
            1.0e-300,
            1.0e-12,
            1.0e-6,
            0.02,
            0.5,
            1.0,
            1.0 + 1.0e-12,
            3.0,
            10.0,
            100.0,
            700.0,
            1000.0,
        ],
    )
    actual = _upper_gamma(shape=shape, lower=lower)
    expected = []
    with mpmath.workdps(80):
        for boundary in lower:
            value = mpmath.gammainc(
                mpmath.mpf(shape),
                mpmath.mpf(float(boundary)),
                mpmath.inf,
            )
            expected.append(float(value))
    expected = np.asarray(expected)
    positive = 0.0 < expected
    np.testing.assert_allclose(
        actual[positive],
        expected[positive],
        rtol=2.0e-12,
        atol=0.0,
    )
    np.testing.assert_array_equal(actual[~positive], expected[~positive])


def test_background_is_an_explicit_input():
    """Changing Omega_m changes d_n without reconstructing a w0-wa universe."""
    unused, supplied = u.comparison_inputs()
    original = BiHalofit(**supplied)
    supplied["omega_m_z"] = supplied["omega_m_z"] + 0.1
    changed = BiHalofit(**supplied)
    redshift = np.asarray([
        0.0,
        0.5,
        1.3,
        2.0,
    ])
    old = original._coefficients(redshift=redshift)
    new = changed._coefficients(redshift=redshift)
    np.testing.assert_allclose(
        new["d"] / old["d"],
        10.0**(-0.086 * 0.1),
        rtol=3.0e-15,
    )
    for name in (
        "radius",
        "loga",
        "b",
        "mu",
        "alpha_shape",
    ):
        np.testing.assert_array_equal(new[name], old[name])


def test_table_matches_direct_nodes_and_block_sizes():
    """Bounded blocks retain every node and its C-order coordinate mapping."""
    unused, supplied = u.comparison_inputs()
    small_blocks = make_producer(block_size=7)
    one_block = make_producer(block_size=10000)
    first = small_blocks.prepare(tables=supplied)
    second = one_block.prepare(tables=supplied)
    np.testing.assert_array_equal(
        first["native"]["log_bispectrum"],
        second["native"]["log_bispectrum"],
    )
    shape = (
        small_blocks.z.size,
        small_blocks.logk.size,
        small_blocks.logu.size,
        small_blocks.v.size,
    )
    model = BiHalofit(**supplied)
    logarithm = first["native"]["log_bispectrum"].reshape(shape)
    for (
        iz,
        ik,
        iu,
        iv,
    ) in (
        (
            0,
            0,
            0,
            0,
        ),
        (
            1,
            2,
            3,
            1,
        ),
        (
            3,
            4,
            2,
            3,
        ),
    ):
        middle = np.exp(small_blocks.logk[ik])
        short = middle * np.exp(small_blocks.logu[iu])
        long = middle + small_blocks.v[iv] * short
        value = model.evaluate(
            k1=short,
            k2=middle,
            k3=long,
            z=small_blocks.z[iz],
        )
        np.testing.assert_allclose(
            logarithm[iz, ik, iu, iv],
            np.log(value),
            rtol=0.0,
            atol=0.0,
        )
    assert set(first["native"]) == {
        "z",
        "logk",
        "logu",
        "v",
        "log_bispectrum",
        "boost",
        "clamp",
    }
    assert 0 == first["native"]["clamp"]


def test_fit_export_owns_prepared_curves_and_preserves_table_mode():
    """The fit product carries the refined readers without a four-dimensional table."""
    unused, supplied = u.comparison_inputs()
    fit_z = np.linspace(start=0.0, stop=2.0, num=5)
    variance = {
        "z": fit_z,
        "rnl": np.full(shape=fit_z.shape, fill_value=3.0),
        "neff": np.full(shape=fit_z.shape, fill_value=-2.0),
        "sigma8": 0.8 / (1.0 + fit_z),
    }
    producer = make_producer(boost=1)
    producer.baseline_mode = "fit"
    fit = producer.prepare(
        tables=supplied,
        variance=variance,
        fit_nz=5,
        table_boost=2,
    )
    native = fit["native"]
    assert set(native) == {
        "mode", "z", "logk", "logu", "v", "boost", "clamp",
        "fit_z", "growth_z", "growth", "radius", "neff", "sigma8",
        "omega_m", "linear_logk", "linear_logp", "low_slope",
        "high_slope", "ns",
    }
    assert native["mode"] == "fit"
    assert fit["metadata"]["baseline_mode"] == "fit"
    assert fit["metadata"]["table_builder"] == "fit"
    model = BiHalofit(
        **supplied,
        variance=variance,
        fit_nz=5,
        table_boost=2,
    )
    for name, curve in (
        ("growth", model._growth),
        ("radius", model._radius),
        ("neff", model._neff),
        ("sigma8", model._sigma8z),
        ("omega_m", model._omega),
        ("linear_logp", model._linear),
    ):
        np.testing.assert_array_equal(native[name], curve.y)
        assert native[name].dtype == np.float64
        assert native[name].flags.c_contiguous
        assert not np.shares_memory(native[name], curve.y)
    np.testing.assert_array_equal(native["fit_z"], model._radius.x)
    np.testing.assert_array_equal(native["growth_z"], model._growth.x)
    np.testing.assert_array_equal(native["linear_logk"], model._linear.x)
    assert native["low_slope"] == model._linear.low_slope
    assert native["high_slope"] == model._linear.high_slope
    assert native["ns"] == model.ns
    assert producer.prepare(
        tables=supplied,
        variance=variance,
        fit_nz=5,
        table_boost=2,
    ) is fit
    producer.baseline_mode = "table"
    table = producer.prepare(
        tables=supplied,
        variance=variance,
        fit_nz=5,
        table_boost=2,
    )
    assert set(table["native"]) == {
        "z", "logk", "logu", "v", "log_bispectrum", "boost", "clamp",
    }
    assert table is not fit
    assert table["metadata"]["input_sha256"] == fit["metadata"]["input_sha256"]


@pytest.mark.parametrize("fallback", ["source_readers", "piecewise"])
def test_fit_export_explicit_table_fallback(fallback):
    """Unsupported spline boundaries and segmented fit axes retain table output."""
    unused, supplied = u.comparison_inputs()
    fit_z = np.linspace(start=0.0, stop=2.0, num=5)
    variance = {
        "z": fit_z,
        "rnl": np.full(shape=fit_z.shape, fill_value=3.0),
        "neff": np.full(shape=fit_z.shape, fill_value=-2.0),
        "sigma8": 0.8 / (1.0 + fit_z),
    }
    controls = {"source_readers": False}
    if "source_readers" == fallback:
        controls["source_readers"] = True
    else:
        variance["z"] = np.array([0.0, 0.5, 1.2, 1.6, 2.0])
    producer = make_producer(boost=1)
    producer.baseline_mode = "fit"
    result = producer.prepare(
        tables=supplied,
        variance=variance,
        fit_nz=5,
        table_boost=2,
        **controls,
    )
    assert result["metadata"]["baseline_mode_requested"] == "fit"
    assert result["metadata"]["baseline_mode"] == "table"
    assert fallback in result["metadata"]["baseline_mode_fallback_reason"]
    assert "log_bispectrum" in result["native"]
    assert "mode" not in result["native"]


@pytest.mark.parametrize("order", [("theory", "cobaya.theories"),
                                    ("cobaya.theories", "theory")])
def test_native_table_imports_and_exits_cleanly(order):
    """Both import paths must work in one interpreter through finalization."""
    # The fault occurred after all in-process assertions passed. Run both
    # imports in a child and check its exit status after Python cleanup.
    code = """
from importlib import import_module
from pathlib import Path
import sys
import cobaya.theories
import theory.bihalofit

# Use the very same library even when testing a separate build directory.
package = Path(theory.bihalofit.__file__).resolve().parents[1]
cobaya.theories.__path__.insert(0, str(package))
a, b = [import_module(prefix + ".bihalofit._native") for prefix in sys.argv[1:]]
assert Path(a.__file__).samefile(b.__file__)
for module in (a, b):
    assert callable(module.bihalofit_fill_baseline_table)
print("loaded both names", flush=True)
"""
    child = run_worker(
        args=[sys.executable, "-B", "-c", code, *order],
        text=True, capture_output=True, timeout=60, check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert "loaded both names" in child.stdout


def test_small_native_table_matches_python_and_hash_modes():
    """Keep squeezed corners, the odd-v tail and cache ownership in both routes."""
    unused, supplied = u.comparison_inputs()
    axes = bispectrum_axes(zmax=2.0, counts=(4, 5, 5, 5))
    assert (axes["logk"][0], axes["logk"][-1]) == (-18.0, 12.0)
    assert (axes["logu"][0], axes["logu"][-1]) == (-24.0, 0.0)
    assert (axes["v"][0], axes["v"][-1]) == (0.0, 1.0)
    controls = dict(fit_nz=9, table_boost=2, variance_nodes=64, slope_nodes=64)
    python = BiHalofitProducer(**axes, use_native_table=False, baseline_mode="table").prepare(
        tables=supplied, native_input_hash=False, **controls,
    )
    producer = BiHalofitProducer(**axes, use_native_table=True, baseline_mode="table")
    native = producer.prepare(tables=supplied, native_input_hash=False, **controls)
    assert python["metadata"]["table_builder"] == "python"
    assert native["metadata"]["table_builder"] == "native"
    assert "native_input_sha256" not in native["metadata"]
    assert native["metadata"]["input_sha256"] == python["metadata"]["input_sha256"]
    reference = python["native"]["log_bispectrum"].reshape(4, 5, 5, 5)
    measured = native["native"]["log_bispectrum"].reshape(reference.shape)
    assert np.isfinite(measured).all()
    assert np.max(np.abs(measured-reference)) < 1.e-12
    for point in ((0, 0, 0, 0), (0, 4, 0, 4), (3, 4, 0, 4), (3, 4, 4, 4)):
        assert abs(measured[point]-reference[point]) < 1.e-12
    assert producer.prepare(tables=supplied, native_input_hash=False,
                            **controls) is native

    native["native"]["log_bispectrum"][0] = -123.0
    hashed = producer.prepare(tables=supplied, native_input_hash=True, **controls)
    assert hashed is not native
    assert hashed["metadata"]["table_builder"] == "native"
    assert "native_input_sha256" in hashed["metadata"]
    assert hashed["metadata"]["input_sha256"] == python["metadata"]["input_sha256"]
    np.testing.assert_allclose(hashed["native"]["log_bispectrum"],
                               reference.ravel(), rtol=0.0, atol=1.e-12)

    # Switching to the reference must bypass the cached native table.
    # Record the output of this producer's actual Python builder: two
    # independent exp/log evaluations need not agree bit for bit.
    python_builder = producer._python_table
    built_tables = []

    def record_python_table(model):
        result = python_builder(model)
        built_tables.append(result.copy())
        return result

    producer._python_table = record_python_table
    producer.use_native_table = False
    fallback = producer.prepare(tables=supplied, native_input_hash=True, **controls)
    assert fallback is not hashed
    assert fallback["metadata"]["table_builder"] == "python"
    assert fallback["metadata"]["input_sha256"] == python["metadata"]["input_sha256"]
    assert len(built_tables) == 1
    np.testing.assert_allclose(
        fallback["native"]["log_bispectrum"], reference.ravel(),
        rtol=0.0, atol=1.e-12,
    )
    np.testing.assert_array_equal(fallback["native"]["log_bispectrum"],
                                  built_tables[0].ravel())
    assert producer.prepare(tables=supplied, native_input_hash=True,
                            **controls) is fallback
    assert len(built_tables) == 1


@pytest.mark.parametrize("nv", [4, 6, 7, 8, 9])
def test_native_shape_groups_and_reused_grid(nv):
    """Test all four tail lengths and new coordinates on the same producer."""
    _, tables = u.comparison_inputs()
    axes = bispectrum_axes(zmax=2.0, counts=(4, 5, 6, nv))
    settings = dict(fit_nz=9, table_boost=2, variance_nodes=64, slope_nodes=64)
    producer = BiHalofitProducer(**axes, use_native_table=True, baseline_mode="table")
    for start in (0.0, 0.1, 0.0):
        # A nonzero first v makes all three legs distinct. It must not
        # take the shortcut that reuses P(k) for the last leg at v=0.
        producer.v[:] = np.linspace(start, 1.0, nv)
        expected = BiHalofitProducer(**dict(axes, v=producer.v), baseline_mode="table").prepare(
            tables=tables, **settings,
        )
        actual = producer.prepare(tables=tables, **settings)
        assert actual["metadata"]["table_builder"] == "native"
        np.testing.assert_allclose(
            actual["native"]["log_bispectrum"],
            expected["native"]["log_bispectrum"], atol=1.e-12, rtol=0.0,
        )


@pytest.mark.parametrize("native", [False, True])
def test_producer_rechecks_edited_axes(native):
    """An invalid edit cannot publish a table or erase the last valid one."""
    _, tables = u.comparison_inputs()
    producer = make_producer()
    producer.use_native_table = native
    settings = dict(variance_nodes=64, slope_nodes=64, table_boost=2)
    saved = producer.prepare(tables=tables, **settings)
    for axis, shift in (
        (producer.z, -0.1), (producer.logu, 0.1),
        (producer.v, -0.1), (producer.v, 0.1),
    ):
        original = axis.copy()
        axis += shift
        with pytest.raises(ValueError, match="Baseline"):
            producer.prepare(tables=tables, **settings)
        axis[:] = original

    logk = producer.logk.copy()
    producer.logk[1] += 0.01
    with pytest.raises(ValueError, match="uniform"):
        producer.prepare(tables=tables, **settings)
    producer.logk = logk[:3]
    with pytest.raises(ValueError, match="four nodes"):
        producer.prepare(tables=tables, **settings)
    producer.logk = logk
    assert producer.prepare(tables=tables, **settings) is saved


@pytest.mark.parametrize("native", [False, True])
def test_producer_normalizes_replaced_axes_and_boost(native):
    """Own edited axes and validate controls before returning cached results."""
    _, tables = u.comparison_inputs()
    producer = make_producer(boost=1)
    producer.use_native_table = native
    settings = dict(fit_nz=9, variance_nodes=64, slope_nodes=64, table_boost=2)
    saved = producer.prepare(tables=tables, **settings)
    for boost in (True, np.bool_(True), 0, -1, 1.5, np.nan, np.inf, 2**31):
        producer.boost = boost
        with pytest.raises(ValueError, match="baseline boost"):
            producer.prepare(tables=tables, **settings)
    producer.boost = 2**30
    with pytest.raises(ValueError, match="Dense baseline axis"):
        producer.prepare(tables=tables, **settings)
    for boost in (1.0, np.int32(1)):
        producer.boost = boost
        assert producer.prepare(tables=tables, **settings) is saved
        assert type(producer.boost) is int

    for name in ("z", "logk", "logu", "v"):
        original = getattr(producer, name)
        replacement = np.empty(original.size * 2)[::2]
        replacement[:] = original
        setattr(producer, name, replacement)
        assert producer.prepare(tables=tables, **settings) is saved
        owned = getattr(producer, name)
        assert owned.dtype == np.float64 and owned.flags.c_contiguous
        assert not np.shares_memory(owned, replacement)
        assert not np.shares_memory(owned, saved["native"][name])
        replacement[:] = np.nan
        assert producer.prepare(tables=tables, **settings) is saved
        assert getattr(producer, name) is owned

    # Exactly representable uniform coordinates in the lower precision.
    producer.z = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float32)
    replacement = producer.z
    changed = producer.prepare(tables=tables, **settings)
    assert changed is not saved
    assert producer.z.dtype == changed["native"]["z"].dtype == np.float64
    assert not np.shares_memory(producer.z, replacement)
    np.testing.assert_array_equal(producer.z, replacement)
    assert not np.shares_memory(producer.z, changed["native"]["z"])
    producer.boost = 2
    refined = producer.prepare(tables=tables, **settings)
    assert refined is not changed
    assert refined["native"]["boost"] == 2
    np.testing.assert_array_equal(refined["native"]["log_bispectrum"],
                                  changed["native"]["log_bispectrum"])


def test_native_leg_interpolation_tracks_grid_and_power():
    """The cell positions depend on k, while the slopes depend on P(k)."""
    _, tables = u.comparison_inputs()
    producer = make_producer()
    # Include nodes beyond both ends of the supplied spectrum.
    producer.logk[:] = np.linspace(-18.0, 12.0, producer.logk.size)
    sides = producer._triangle_grid()[0]
    for scale, tilt, boost in (
        (1.0, 0.0, 2), (1.0, 0.1, 2), (1.05, 0.0, 2), (1.05, 0.0, 4),
    ):
        # Tilt the power to change both end slopes after normalization.
        changed = dict(tables, k=scale*tables["k"],
                       p_linear0=tables["p_linear0"]*tables["k"]**tilt)
        linear = BiHalofit(**changed, table_boost=boost)._linear
        actual = producer._leg_tables(sides, linear)
        for (wave, logwave), pair in zip(sides, actual):
            direct = linear.read(logwave, endpoint_power=True)
            np.testing.assert_array_equal(pair[0], wave)
            np.testing.assert_array_equal(pair[1], np.exp(direct))


def test_native_table_binding_rejects_shape_and_dtype():
    """The borrowed C-order float64 contract rejects invalid inputs before C."""
    from theory.bihalofit._native import bihalofit_fill_baseline_table as fill
    inputs = dict(
        middle=np.ones((2, 5)), small=np.ones((2, 5, 5)),
        large=np.ones((2, 5, 5, 5)), shape=np.ones((3, 4, 5, 5)),
        coefficients=np.ones((4, 14)),
    )
    # A MaskedArray can have a valid dtype and strides. Its hidden
    # entries must never become unmasked physical inputs at the C boundary.
    for name, values in inputs.items():
        masked = np.ma.array(values, mask=False)
        masked.mask.flat[0] = True
        with pytest.raises(ValueError, match="masked"):
            fill(**{**inputs, name: masked})

    # Test a coefficient that enters a reciprocal and all factored powers.
    # A scalar fallback must not silently conceal malformed extra planes.
    for column, value in ((3, 0.0), (3, np.inf), (12, np.inf)):
        coefficients = inputs["coefficients"].copy()
        coefficients[0, column] = value
        with pytest.raises(ValueError, match="invalid"):
            fill(**{**inputs, "coefficients": coefficients})
    for plane, value in enumerate((0.0, np.nan, np.inf, 1.e-310), start=3):
        factors = np.ones((7, 4, 5, 5))
        factors[plane, 0, 0, 0] = value
        with pytest.raises(ValueError, match="invalid"):
            fill(**{**inputs, "shape": factors})

    # Check the original three shape planes remain accepted. A negative
    # length is invalid even when a negative radius makes their product
    # positive. Each input below is independent of the valid example.
    legacy = fill(**inputs)
    assert legacy.shape == (4, 5, 5, 5) and np.isfinite(legacy).all()
    for planes in (3, 7):
        for plane in range(3):
            for value in (np.inf, -np.inf, np.nan):
                shape = np.ones((planes, 4, 5, 5))
                shape[plane, 0, 0, 0] = value
                with pytest.raises(ValueError, match="invalid"):
                    fill(**{**inputs, "shape": shape})
    for key in ("middle", "small", "large", "coefficients"):
        invalid = inputs[key].copy()
        invalid.flat[1] = -1.0
        with pytest.raises(ValueError, match="invalid"):
            fill(**{**inputs, key: invalid})
    with pytest.raises(ValueError, match="invalid"):
        fill(**{key: -v if key != "shape" else v for key, v in inputs.items()})
    with pytest.raises(ValueError, match="dimensions disagree"):
        fill(**{**inputs, "large": inputs["large"][..., :-1].copy()})
    with pytest.raises(TypeError):
        fill(**{**inputs, "middle": inputs["middle"].astype(np.float32)})
    with pytest.raises(TypeError):
        fill(**{**inputs, "small": inputs["small"][:, :, ::-1]})
    misaligned = np.ndarray((2, 5), dtype=np.float64,
                            buffer=bytearray(81), offset=1)
    with pytest.raises(ValueError, match="aligned"):
        fill(**{**inputs, "middle": misaligned})
    bad = inputs["coefficients"].copy()
    bad[1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        fill(**{**inputs, "coefficients": bad})


@pytest.mark.parametrize(
    "changed",
    [
        "k",
        "z",
        "omega_m_redshift",
        "p_linear0",
        "growth",
        "omega_m_z",
        "ns",
        "sigma8",
        "fit_nz",
        "table_boost",
        "source_readers",
        "variance_nodes",
        "slope_nodes",
        "radius_rtol",
    ],
)
def test_cache_keys_and_retained_old_outputs(changed):
    """Every consumed quantity rebuilds; A/B/A remains deterministic."""
    unused, supplied = u.comparison_inputs()
    producer = make_producer()
    original = producer.prepare(tables=supplied)
    saved = original["native"]["log_bispectrum"].copy()
    assert producer.prepare(tables=supplied) is original
    replacement = dict(supplied)
    controls = {}
    if "k" == changed:
        replacement[changed] = supplied[changed] * 1.01
    elif "z" == changed:
        replacement[changed] = supplied[changed].copy()
        replacement[changed][1:-1] += 0.001
    elif "omega_m_redshift" == changed:
        replacement[changed] = supplied[changed].copy()
        replacement[changed][1:-1] += 0.001
    elif "p_linear0" == changed:
        replacement[changed] = supplied[changed] * (supplied["k"] / 0.1)**0.01
    elif "growth" == changed:
        replacement[changed] = supplied[changed] * np.exp(-0.01 * supplied["z"])
    elif "omega_m_z" == changed:
        replacement[changed] = supplied[changed] + 0.02
    elif "ns" == changed:
        replacement[changed] = 0.99
    elif "sigma8" == changed:
        replacement[changed] = 0.82
    else:
        choices = {
            "fit_nz": 17,
            "table_boost": 4,
            "source_readers": True,
            "variance_nodes": 1001,
            "slope_nodes": 2001,
            "radius_rtol": 1.0e-6,
        }
        controls[changed] = choices[changed]
    updated = producer.prepare(tables=replacement, **controls)
    assert updated is not original
    assert updated["metadata"]["input_sha256"] != original["metadata"]["input_sha256"]
    restored = producer.prepare(tables=supplied)
    np.testing.assert_array_equal(restored["native"]["log_bispectrum"], saved)
    np.testing.assert_array_equal(original["native"]["log_bispectrum"], saved)


def test_failure_preserves_last_valid_cache():
    """An invalid replacement cannot become the cache's claimed input state."""
    unused, supplied = u.comparison_inputs()
    producer = make_producer()
    original = producer.prepare(tables=supplied)
    bad = dict(supplied)
    bad["p_linear0"] = -supplied["p_linear0"]
    with pytest.raises(ValueError, match="positive"):
        producer.prepare(tables=bad)
    assert producer.prepare(tables=supplied) is original


def test_matching_background_preserves_supplied_bytes():
    """The default provider's model/background grids require no resampling."""
    unused, supplied = u.comparison_inputs()
    supplied["omega_m_redshift"] = supplied["z"].copy()
    supplied["omega_m_z"] = 0.3 + 0.1 * supplied["z"]
    baseline = make_producer().prepare(tables=supplied)
    assert baseline["background_omega_m_z"].tobytes() == (
        supplied["omega_m_z"].tobytes())
    saved = baseline["background_omega_m_z"].copy()
    supplied["omega_m_z"][:] = 0.8
    np.testing.assert_array_equal(baseline["background_omega_m_z"], saved)


def test_reference_variance_separate_matter_grid():
    """Keep the density-fraction axis in reference preparation and its key."""
    from theory.bihalofit.model import prepare_reference_bispectrum
    from theory.bihalofit.variance import ReferenceVariance

    unused, tables = u.comparison_inputs()
    assert tables["omega_m_redshift"].size != tables["z"].size
    engine = ReferenceVariance()
    fit, multiplier, record = engine.prepare(tables=tables)
    model = BiHalofit(**tables)
    for name, anchors in (
        ("z", model.fit_anchors),
        ("rnl", model.radius_anchors),
        ("neff", model.neff_anchors),
        ("sigma8", model.sigma8_anchors),
    ):
        np.testing.assert_array_equal(fit[name], anchors)
    assert multiplier == model.power_normalization
    producer = make_producer()
    axes = {name: getattr(producer, name) for name in ("z", "logk", "logu", "v")}
    prepared, result = prepare_reference_bispectrum(tables=tables, axes=axes)
    np.testing.assert_array_equal(
        prepared["p_linear0"], tables["p_linear0"] * multiplier,
    )
    np.testing.assert_array_equal(
        result["background_omega_m_z"], model.background_omega_m_z,
    )
    direct = producer.prepare(tables=tables)
    np.testing.assert_allclose(
        result["native"]["log_bispectrum"],
        direct["native"]["log_bispectrum"],
        atol=2.0e-13,
        rtol=2.0e-13,
    )
    changed = dict(tables)
    changed["omega_m_redshift"] = tables["omega_m_redshift"].copy()
    changed["omega_m_redshift"][1:-1] += 0.001
    unused, unused, different = engine.prepare(tables=changed)
    assert different["input_sha256"] != record["input_sha256"]


def test_shared_producer_never_pairs_one_key_with_another_result():
    """Independent Python callers may prepare together without mixed state."""
    unused, supplied = u.comparison_inputs()
    producer = make_producer()
    inputs = []
    expected = []
    for amplitude in (0.79, 0.83):
        tables = dict(supplied)
        tables["sigma8"] = amplitude
        inputs.append(tables)
        expected.append(producer.prepare(tables=tables))
    for repeat in range(3):
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = []
            for tables in inputs:
                futures.append(workers.submit(producer.prepare, tables=tables))
            for index, future in enumerate(futures):
                actual = future.result()
                np.testing.assert_array_equal(
                    actual["native"]["log_bispectrum"],
                    expected[index]["native"]["log_bispectrum"],
                )
        for index, tables in enumerate(inputs):
            actual = producer.prepare(tables=tables)
            np.testing.assert_array_equal(
                actual["native"]["log_bispectrum"],
                expected[index]["native"]["log_bispectrum"],
            )


@pytest.mark.parametrize("bad", [
    "shape",
    "irregular",
    "nonfinite",
])
def test_invalid_baseline_is_rejected_before_native_construction(bad):
    """A finite uniform logarithmic table is part of the native contract."""
    axis = np.linspace(
        start=0.0,
        stop=1.0,
        num=4,
    )
    values = np.zeros(shape=(
        4,
        4,
        4,
        4,
    ))
    redshift = axis.copy()
    if "shape" == bad:
        values = values[:, :, :, :3]
    elif "irregular" == bad:
        redshift[1] += 0.01
    else:
        values[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        check_bispectrum(
            baseline={"native": {
                "z": redshift,
                "logk": axis,
                "logu": axis - 1.0,
                "v": axis,
                "log_bispectrum": values.ravel(),
                "boost": 2,
                "clamp": 0,
            }},
        )


def test_invalid_physical_queries_are_explicit():
    """The direct equation does not hide invalid triangles or extrapolate z."""
    unused, supplied = u.comparison_inputs()
    model = BiHalofit(**supplied)
    for sides in (
        (
            0.0,
            1.0,
            1.0,
        ),
        (
            0.1,
            0.2,
            1.0,
        ),
        (
            np.nan,
            1.0,
            1.0,
        ),
    ):
        with pytest.raises(ValueError):
            model.evaluate(
                k1=sides[0],
                k2=sides[1],
                k3=sides[2],
                z=0.2,
            )
    with pytest.raises(ValueError, match="outside"):
        model.evaluate(
            k1=1.0,
            k2=1.0,
            k3=1.0,
            z=2.1,
        )
    with pytest.raises(ValueError, match="component"):
        model.evaluate(
            k1=1.0,
            k2=1.0,
            k3=1.0,
            z=0.2,
            component=4,
        )


class ArrayPower:
    """Provide an analytic P in physical Mpc units for adapter unit checks."""

    def __init__(self, little_h):
        self.little_h = little_h

    def P(
        self,
        z,  # redshift values at which the field is requested
        k,  # wavenumbers at which the power is requested
    ):
        wave = np.asarray(k) / self.little_h
        power_h = 2.0e4 * wave / (1.0 + (wave / 0.15)**2)**1.8
        if 1 == np.ndim(z):
            return power_h[None, :] / (1.0 + np.asarray(z)[:, None])**2 / self.little_h**3
        return power_h / self.little_h**3


class ArrayProvider:
    """An explicitly supplied provider; no imported behavior is replaced."""

    def __init__(self):
        self.little_h = 0.7
        self.ns = 0.965
        self.sigma8 = 0.8
        self.pk_requests = []

    def get_Hubble(
        self,
        z,  # redshift values at which the field is requested
        units,  # unit convention requested for the Hubble rate
    ):
        assert "km/s/Mpc" == units
        return np.full(np.asarray(z).shape, 100.0 * self.little_h)

    def get_sigma8_z(self, z):
        return self.sigma8 / (1.0 + np.asarray(z))

    def get_Omega_b(self, z):
        return 0.05 + 0.01 * np.asarray(z)

    def get_Omega_cdm(self, z):
        return 0.25 + 0.02 * np.asarray(z)

    def get_Omega_nu_massive(self, z):
        return 0.01 + 0.003 * np.asarray(z)

    def get_param(self, name):
        assert "ns" == name
        return self.ns

    def get_Pk_interpolator(self, **arguments):
        self.pk_requests.append(arguments)
        return ArrayPower(little_h=self.little_h)


@pytest.mark.parametrize("name,value", [
    ("growth_k", 0.0),
    ("growth_k", np.nan),
    ("power_nk", 3),
    ("power_nk", 4.5),
    ("background_nz", 3),
    ("background_nz", 4.5),
])
def test_theory_invalid_sampling(name, value):
    with pytest.raises(ValueError, match=name):
        bihalofit(info={name: value})


@pytest.mark.parametrize("hubble0", [0.0, -1.0, np.nan, np.inf])
def test_theory_invalid_emulator_hubble0(hubble0):
    class EmulatorProvider(ArrayProvider):
        def get_param(self, name):
            assert name == "H0"
            return hubble0

    theory = bihalofit(info={"use_emulator": 2})
    provider = EmulatorProvider()
    theory.initialize_with_provider(provider=provider)
    with pytest.raises(ValueError, match="positive H0"):
        theory.calculate(state={})
    assert provider.pk_requests == []


@pytest.mark.parametrize("bad_power", [0.0, -1.0, np.nan, np.inf])
def test_theory_invalid_growth_power(bad_power):
    class InvalidGrowthPower(ArrayPower):
        def P(self, z, k):
            result = super().P(z=z, k=k)
            if np.ndim(z) == 1:
                result[-1, 0] = bad_power
            return result

    class InvalidGrowthProvider(ArrayProvider):
        def get_Pk_interpolator(self, **arguments):
            return InvalidGrowthPower(little_h=self.little_h)

    theory = bihalofit(info={})
    theory.initialize_with_provider(provider=InvalidGrowthProvider())
    with pytest.raises(ValueError, match="positive finite growth power"):
        theory.calculate(state={})


@pytest.mark.parametrize("omega_nu", [0.1, 0.11])
def test_shared_variance_requires_positive_cdm(compiled, omega_nu):
    from theory.bihalofit.variance import SharedVariance

    tables, unused = u.comparison_inputs()
    tables["omega_m"] = 0.3
    engine = SharedVariance(compiled=compiled)
    parameters = {"omega_b": 0.2, "h": 1.0}
    with pytest.raises(ValueError, match="positive CDM density"):
        engine.prepare(
            tables=tables,
            parameters=parameters,
            metadata={"omega_nu_h2": omega_nu},
            z=tables["z"],
        )


@pytest.mark.parametrize(
    "variance_source,variance_growth",
    [
        ("local", "factorized"),
        ("shared", "factorized"),
        ("shared", "evolving"),
    ],
)
@pytest.mark.parametrize("baseline_mode", ["table", "fit"])
def test_actual_theory_base_and_provider_contract(
    variance_source,  # choice between local variance and the shared native implementation
    variance_growth,  # choice of growth prescription used for the variance
    baseline_mode,  # table or prepared-fit native representation
):
    """Exercise Cobaya's real Theory state management with explicit arrays."""
    background = np.linspace(
        start=0.0,
        stop=2.0,
        num=5,
    )
    theory = bihalofit(
        info={
            "baseline_z": np.linspace(
                start=0.0,
                stop=2.0,
                num=4,
            ).tolist(),
            "baseline_logk": np.linspace(
                start=-4.0,
                stop=2.0,
                num=4,
            ).tolist(),
            "baseline_logu": np.linspace(
                start=-5.0,
                stop=0.0,
                num=4,
            ).tolist(),
            "baseline_v": np.linspace(
                start=0.0,
                stop=1.0,
                num=4,
            ).tolist(),
            "background_z": background.tolist(),
            "power_k": np.geomspace(
                start=1.0e-5,
                stop=1.0e3,
                num=96,
            ).tolist(),
            "stop_at_error": True,
            "variance_source": variance_source,
            "variance_module": "cosmolike_des_3pcf_interface",
            "variance_growth": variance_growth,
            "baseline_mode": baseline_mode,
        },
    )
    provider = ArrayProvider()
    theory.initialize_with_provider(provider=provider)
    requirements = theory.get_requirements()
    assert 5.0 == requirements["Pk_interpolator"]["k_max"]
    assert requirements["Pk_interpolator"]["nonlinear"] is False
    assert "Omega_nu_massive" in requirements
    assert theory.check_cache_and_compute(
        params_values_dict={},
        dependency_params=[provider.sigma8],
    )
    baseline = theory.get_matter_bispectrum()
    assert baseline["metadata"]["baseline_mode_requested"] == baseline_mode
    assert baseline["metadata"]["baseline_mode"] == baseline_mode
    if "fit" == baseline_mode:
        assert baseline["native"]["mode"] == "fit"
        assert "log_bispectrum" not in baseline["native"]
    else:
        assert "mode" not in baseline["native"]
        assert "log_bispectrum" in baseline["native"]
    cached_variance = theory._variance_engine._latest
    # A direct repeat that bypasses Cobaya's state cache still reuses the
    # variance inputs and the producer's large table, with its own metadata.
    repeated = {}
    theory.calculate(state=repeated)
    second = repeated["matter_bispectrum"]
    assert theory._variance_engine._latest is cached_variance
    assert second is not baseline
    assert second["native"] is baseline["native"]
    assert second["metadata"] is not baseline["metadata"]
    assert second["metadata"] == baseline["metadata"]
    producer_result = theory._producer._latest_cache[1]
    assert "linear_power_normalization" not in producer_result["metadata"]
    sampled = theory.get_matter_bispectrum_background()
    expected = (provider.get_Omega_b(z=background)
                + provider.get_Omega_cdm(z=background)
                + provider.get_Omega_nu_massive(z=background))
    np.testing.assert_allclose(
        sampled["omega_m_z"],
        expected,
        rtol=2.0e-15,
    )
    assert theory.check_cache_and_compute(
        params_values_dict={},
        dependency_params=[provider.sigma8],
    )
    assert theory.get_matter_bispectrum() is baseline
    provider.sigma8 = 0.82
    assert theory.check_cache_and_compute(
        params_values_dict={},
        dependency_params=[provider.sigma8],
    )
    changed = theory.get_matter_bispectrum()
    assert changed is not baseline
    if "shared" == variance_source:
        # This explicit provider changes only its sigma8 scalar. Its P and
        # normalized growth stay fixed, so shared smoothing keeps B fixed.
        for name, value in baseline["native"].items():
            if type(value) is np.ndarray:
                np.testing.assert_array_equal(changed["native"][name], value)
        record = theory.current_state["bihalofit_variance_record"]
        assert record["growth_mode"] == variance_growth
    assert 700.0 < provider.pk_requests[0]["extrap_kmax"]
    assert provider.pk_requests[0]["var_pair"] == ("delta_tot", "delta_tot")
    # Check the raw input hash as well: sigma8 renormalization could hide a
    # missing h^3 amplitude factor in a comparison of final bispectra alone.
    # theory._power_k, theory._omega_z, theory._fit_z, theory._producer
    # and theory._variance_engine are private attributes; the test reads
    # them on purpose to rebuild the same inputs outside the Theory
    # class and pin its internals.
    raw_power = provider.get_Pk_interpolator(
        nonlinear=False).P(z=0.0, k=provider.little_h * theory._power_k)
    raw_power *= provider.little_h**3
    normalization = changed["metadata"]["linear_power_normalization"]
    raw_hash = input_hashes(
        arrays={"p_linear0": raw_power * normalization}, settings={},
    )
    actual_hash = changed["metadata"]["input_sha256"]["p_linear0"]
    assert actual_hash == raw_hash["p_linear0"]
    table = {
        "k": theory._power_k,
        # Use the independently requested provider power in the same units
        # and operation order as calculate; the analytic h=1 shortcut has a
        # different k/h and h^3 rounding path at individual grid nodes.
        "p_linear0": raw_power.copy(),
        "z": background,
        "growth": 1.0 / (1.0 + background),
        "omega_m_z": provider.get_Omega_b(z=theory._omega_z)
                       + provider.get_Omega_cdm(z=theory._omega_z)
                       + provider.get_Omega_nu_massive(z=theory._omega_z),
        "omega_m_redshift": theory._omega_z,
        "ns": provider.ns,
        "sigma8": provider.sigma8,
    }
    variance = None
    if "local" == variance_source:
        from theory.bihalofit.variance import ReferenceVariance
        (
            variance,
            independent_normalization,
            unused,
        ) = ReferenceVariance().prepare(
            tables=table,
            fit_nz=theory.fit_nz,
            table_boost=theory.table_boost,
            source_readers=theory.source_readers,
        )
        assert independent_normalization == normalization
        table["p_linear0"] = table["p_linear0"] * normalization
    if "shared" == variance_source:
        table["omega_m"] = float(table["omega_m_z"][0])
        table["p_linear"] = table["growth"][:, None]**2 * table["p_linear0"][None, :]
        snapshot, unused = theory._variance_engine.prepare(
            tables=table,
            parameters={"omega_b": 0.05, "h": provider.little_h},
            metadata={"omega_nu_h2": 0.01 * provider.little_h**2},
            z=theory._fit_z,
            growth_mode=variance_growth,
        )
        variance = {}
        for name in (
            "z",
            "rnl",
            "neff",
            "sigma8",
        ):
            variance[name] = snapshot[name]
    expected_owner = theory._producer.prepare(tables=table, variance=variance)
    for name, value in expected_owner["native"].items():
        if type(value) is np.ndarray:
            np.testing.assert_allclose(
                changed["native"][name],
                value,
                rtol=2.0e-14,
                atol=2.0e-14,
            )


# Resolve floating-point conditioning in very squeezed nonzero-gap triangles.
#
# For a short/long ratio u, individual tree terms contain factors of 1/u.
# Their sum is finite, but rounding differences in nearly equal long-leg
# powers are amplified. A universal relative tolerance near machine epsilon
# therefore does not describe this test. Instead, reconstruct F2 independently
# with 80 decimal digits from each route's actual power values and propagate
# the measured power difference through that same physical equation.
#
# To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
# sourced):
#
#     python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_bihalofit_python.py

def squeezed_queries():
    """Include soft, nonlinear and large k with resolved nonzero side gaps."""
    sides = []
    coordinates = []
    for middle in (
        1.0e-6,
        0.1,
        1.0e4,
    ):
        for ratio in (1.0e-10, 1.0e-11):
            for gap in (
                0.3,
                0.7,
                1.0,
            ):
                short = middle * ratio
                sides.append([
                    short,
                    middle,
                    middle + short * gap,
                ])
                coordinates.append([
                    middle,
                    ratio,
                    gap,
                ])
    return np.asarray(sides), np.asarray(coordinates)


def decimal_tree(
    sides,  # side lengths of the triangles to evaluate
    powers,  # power spectrum evaluated on the three sides of the triangle
):
    """Return an independent F2 sum and the absolute sizes of its terms.

    Decimal.from_float preserves the actual supplied binary input values.
    High precision here belongs only to the test, not to the production
    numerical method. The ordinary law of cosines is safe at 80 digits for
    these finite triangles, so no production cancellation formula is copied.
    """
    with localcontext() as context:
        context.prec = 80
        lengths = []
        amplitudes = []
        for value in sides:
            lengths.append(Decimal.from_float(float(value)))
        for value in powers:
            amplitudes.append(Decimal.from_float(float(value)))
        total = Decimal(0)
        size = Decimal(0)
        kernels = []
        for (
            first,
            second,
            opposite,
        ) in (
            (
                0,
                1,
                2,
            ),
            (
                1,
                2,
                0,
            ),
            (
                2,
                0,
                1,
            ),
        ):
            a = lengths[first]
            b = lengths[second]
            c = lengths[opposite]
            cosine = (c*c - a*a - b*b) / (2*a*b)
            kernel = (Decimal(5) / 7 + cosine * (a/b + b/a) / 2
                      + Decimal(2) * cosine*cosine / 7)
            term = 2 * kernel * amplitudes[first] * amplitudes[second]
            total += term
            size += abs(term)
            kernels.append(kernel)
        return (
            float(total),
            float(size),
            kernels,
        )


def propagated_power_error(
    kernels,  # second-order density kernels multiplying the powers in the cyclic sum
    actual,  # power spectrum values under test on the triangle sides
    reference,  # reference powers on the same triangle sides
):
    """Bound |2 F2 (Pa Pb-Qa Qb)| without subtracting near-equal products."""
    with localcontext() as context:
        context.prec = 80
        first_power = []
        second_power = []
        for value in actual:
            first_power.append(Decimal.from_float(float(value)))
        for value in reference:
            second_power.append(Decimal.from_float(float(value)))
        bound = Decimal(0)
        for kernel, pair in zip(kernels, (
            (0, 1),
            (1, 2),
            (2, 0),
        )):
            first, second = pair
            first_error = abs(first_power[first] - second_power[first])
            second_error = abs(first_power[second] - second_power[second])
            product_error = first_error * abs(second_power[second])
            product_error += second_error * abs(second_power[first])
            product_error += first_error * second_error
            bound += 2 * abs(kernel) * product_error
        return float(bound)


@pytest.mark.parametrize("source_readers", [False, True])
def test_nonzero_gap_squeezed_conditioning(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    tmp_path,  # temporary directory owned by this test
    source_readers,  # upstream spline readers used for the independent comparison
):
    """Keep the tight ordinary gate; explain this conditioned stress case."""
    native, supplied = u.comparison_inputs(source_readers=source_readers)
    sides, coordinates = squeezed_queries()
    redshift = np.full(shape=sides.shape[0], fill_value=0.7)
    dictionaries = {
        "native": native,
        "supplied": supplied,
        "query": {
            "sides": sides,
            "z": redshift,
            "coordinates": coordinates,
        },
    }
    path = tmp_path / "frozen_inputs.npz"
    loaded = u.pin_inputs(
        path=path,
        dictionaries=dictionaries,
        numpy=np,
    )
    native = loaded["native"]
    supplied = loaded["supplied"]
    sides = loaded["query"]["sides"]
    redshift = loaded["query"]["z"]
    python = BiHalofit(**supplied, source_readers=source_readers)
    reference = reference_physics_model(factory=compiled.PhysicsModel, **native)
    # python._linear and python._growth are the model's private readers.
    # Reading them pins the exact interpolated powers this route
    # consumed, which the error propagation below needs.
    actual_power = np.exp(
        python._linear.read(
            coordinates=np.log(sides),
            endpoint_power=True,
        ),
    )
    growth = python._growth.read(coordinates=redshift)
    actual_power *= growth[:, None] * growth[:, None]
    native_power = reference.power(
        k=sides.ravel(),
        z=np.repeat(redshift, repeats=3),
        mode=0,
    )
    native_power = native_power.reshape(sides.shape)
    report = {
        "inputs_npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "native_extension_sha256": hashlib.sha256(
            Path(compiled.__file__).read_bytes()).hexdigest(),
        "survey_data_covariance_mask": "not read by this equation test",
        "python_power": actual_power.tolist(),
        "native_power": native_power.tolist(),
        "relative_errors": {},
        "tree_roundoff_bounds": [],
    }
    for component in range(4):
        actual = python.evaluate(
            k1=sides[:, 0],
            k2=sides[:, 1],
            k3=sides[:, 2],
            z=redshift,
            component=component,
        )
        expected = u.retired_matter(
            case=f"squeezed_{int(source_readers)}",
            component=component,
        )
        assert np.all(np.isfinite(actual))
        assert np.all(np.isfinite(expected))
        if 0 == component:
            assert np.all(0.0 < actual)
            assert np.all(0.0 < expected)
        if 2 == component:
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=2.0e-11,
                atol=0.0,
            )
        report["relative_errors"][str(component)] = (
            actual / expected - 1.0).tolist()
        if 1 != component:
            continue
        for row in range(sides.shape[0]):
            (
                high_actual,
                size_actual,
                kernels,
            ) = decimal_tree(
                sides=sides[row],
                powers=actual_power[row],
            )
            (
                high_native,
                size_native,
                unused,
            ) = decimal_tree(
                sides=sides[row],
                powers=native_power[row],
            )
            # Sixty-four epsilon covers the short floating sequence of
            # products, ratios and additions for three terms. Its scale is
            # the unsubtracted terms, not their much smaller final sum.
            arithmetic = 64.0 * np.finfo(float).eps
            bound_actual = arithmetic * size_actual
            bound_native = arithmetic * size_native
            assert abs(actual[row] - high_actual) <= bound_actual
            assert abs(expected[row] - high_native) <= bound_native
            power_error = propagated_power_error(
                kernels=kernels,
                actual=actual_power[row],
                reference=native_power[row],
            )
            bound = power_error + bound_actual + bound_native
            assert abs(actual[row] - expected[row]) <= bound
            report["tree_roundoff_bounds"].append(bound)
    (tmp_path / "comparison.json").write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ) + "\n",
    )
