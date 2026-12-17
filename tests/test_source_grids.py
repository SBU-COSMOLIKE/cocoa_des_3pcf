"""Separate source reconstruction, source sampling and power-table sampling.

The curves are controlled positive densities, not a DES calibration. Tests
check the actual C adapters and ordinary-core bridge where available. A
smooth source reconstruction is an explicit model choice; its successful
preparation does not certify the later IA-kernel interpolation or a forecast.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_source_grids.py
"""

import importlib
from pathlib import Path
import sys

import numpy as np
import pytest

from theory.bihalofit.variance import reference_physics_model
from cobaya.likelihoods.des_3pcf.survey import reconstructed_sources
from theory_inputs import prepared_physics_model as physics_model
from toy_inputs import toy_tables
import cosmolike_des_3pcf_interface as ci


# The physics-model constructor arguments that are arrays, then scalars.
ARRAY_NAMES = (
    "k",
    "p_linear0",
    "z",
    "p_nonlinear",
    "chi",
    "dz_dchi",
    "growth",
    "sources",
)
SCALAR_NAMES = (
    "omega_m",
    "omega_de",
    "w0",
    "wa",
    "ns",
    "sigma8",
    "los_zmin",
    "nlos",
)
PADDING = "zero_at_observer_and_background_edge"


def source_tables(count=65):
    """Keep the same power grid while preparing a separate source curve."""
    tables, parameters = toy_tables()
    native_z = np.linspace(
        start=0.05,
        stop=1.95,
        num=39,
    )
    native = np.empty(shape=(2, native_z.size))
    native[0] = native_z**2 * np.exp(-(native_z / 0.6)**1.5)
    native[1] = native_z**2 * np.exp(-(native_z / 0.95)**1.5)
    source_z = np.linspace(
        start=0.0,
        stop=2.0,
        num=count,
    )
    values, metadata = reconstructed_sources(
        native_z=native_z,
        native_sources=native,
        source_z=source_z,
        shifts=np.zeros(2),
        reconstruction="pchip_midpoint",
        padding=PADDING,
    )
    tables["source_z"] = source_z
    tables["sources"] = values
    tables["source_native_z"] = native_z
    tables["source_native"] = native
    return (
        tables,
        parameters,
        metadata,
    )


def assert_bits(
    first,  # first numerical result in the bitwise comparison
    second,  # second numerical result in the bitwise comparison
):
    """Require identical float64 values, including signed zeros."""
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    np.testing.assert_array_equal(x=left.view(np.uint64), y=right.view(np.uint64))


def test_pchip_removes_the_linear_knot_cusp_without_clipping():
    """At a midpoint knot, symmetric changes scale quadratically for C1 PCHIP.

    The same linear midpoint curve instead leaves an absolute-shift term.
    Zero plateaus at both support edges remove a separate normalization
    cusp: PCHIP followed by zero extension is only C0 at an endpoint with
    nonzero slope. This test isolates the interior-knot mechanism; it does
    not assert that every padded source curve is globally differentiable.
    """
    native_z = np.array([
        0.0,
        0.2,
        0.5,
        1.0,
        1.5,
        1.8,
        2.0,
    ])
    native = np.array([[
        0.0,
        0.0,
        0.2,
        1.0,
        0.3,
        0.0,
        0.0,
    ]])
    nodes = np.linspace(
        start=0.0,
        stop=2.0,
        num=101,
    )
    ratios = {}
    for mode, padding in (
        ("linear_midpoint", "zero_outside_native"),
        ("pchip_midpoint", PADDING),
    ):
        center, _ = reconstructed_sources(
            native_z,
            native,
            nodes,
            [0.0],
            reconstruction=mode,
            padding=padding,
        )
        residuals = []
        for step in (0.001, 0.0005):
            minus, _ = reconstructed_sources(
                native_z,
                native,
                nodes,
                [-step],
                reconstruction=mode,
                padding=padding,
            )
            plus, _ = reconstructed_sources(
                native_z,
                native,
                nodes,
                [step],
                reconstruction=mode,
                padding=padding,
            )
            assert np.all(0.0 <= minus) and np.all(0.0 <= plus)
            residuals.append(plus[0, 50] + minus[0, 50] - 2.0 * center[0, 50])
        ratios[mode] = residuals[1] / residuals[0]
    assert 0.48 < ratios["linear_midpoint"] < 0.52
    assert 0.23 < ratios["pchip_midpoint"] < 0.27


def test_source_shift_sign_area_support_and_owned_originals():
    """Positive shifts increase the mean; every returned density has unit area."""
    native_z = np.linspace(
        start=0.0,
        stop=2.0,
        num=201,
    )
    density = np.exp(-0.5 * ((native_z - 0.8) / 0.08)**2)[None, :]
    density[:, (0, -1)] = 0.0
    original = density.copy()
    nodes = np.linspace(
        start=0.0,
        stop=2.0,
        num=801,
    )
    shifted, record = reconstructed_sources(
        native_z,
        density,
        nodes,
        [0.1],
        reconstruction="pchip_midpoint",
        padding=PADDING,
    )
    np.testing.assert_allclose(
        np.trapz(
            shifted,
            x=nodes,
            axis=1,
        ),
        [1.0],
        atol=2.0e-15,
    )
    np.testing.assert_allclose(
        np.trapz(shifted[0] * nodes, x=nodes),
        0.9,
        atol=2.0e-6,
    )
    assert 0.0 == shifted[0, 0]
    assert record["source_shifts"] == [0.1]
    assert record["source_padding"] == PADDING
    np.testing.assert_array_equal(x=density, y=original)
    with pytest.raises(ValueError, match="removes sources"):
        reconstructed_sources(
            native_z,
            density,
            nodes,
            [3.0],
            reconstruction="pchip_midpoint",
            padding=PADDING,
        )


@pytest.mark.parametrize("problem", (
    "padding",
    "negative",
    "upper",
    "irregular",
))
def test_reconstruction_refuses_undeclared_or_invalid_source_changes(problem):
    """Do not hide density clipping, lost positive support or a moved read grid."""
    native_z = np.array([
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
    ])
    density = np.array([[
        0.0,
        0.2,
        1.0,
        0.3,
        0.0,
    ]])
    nodes = np.linspace(
        start=0.0,
        stop=2.0,
        num=33,
    )
    padding = PADDING
    if "padding" == problem:
        padding = "zero_outside_native"
    elif "negative" == problem:
        density[0, 1] = -0.001
    elif "upper" == problem:
        density[0, -1] = 0.1
    else:
        nodes[3] += 0.001
    with pytest.raises(ValueError):
        reconstructed_sources(
            native_z,
            density,
            nodes,
            [0.0],
            reconstruction="pchip_midpoint",
            padding=padding,
        )


@pytest.mark.parametrize("adapter", ("production", "notebook"))
def test_explicit_legacy_source_axis_is_bitwise_identical(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """The default constructor and an explicit copy of z give identical bits.

    Without source_z the model samples the sources on the power-table
    redshifts z. Passing source_z equal to a copy of z must take the same
    arithmetic path, so the two models must agree bit for bit.
    """
    tables, _ = toy_tables()
    original = physics_model(
        compiled=compiled,
        tables=tables,
        kernel_nz=9,
        table_boost=1,
        fit_nz=5,
        adapter=adapter,
    )
    explicit = dict(tables)
    explicit["source_z"] = tables["z"].copy()
    other = physics_model(
        compiled=compiled,
        tables=explicit,
        kernel_nz=9,
        table_boost=1,
        fit_nz=5,
        adapter=adapter,
    )
    for name, values in original.radial().items():
        assert_bits(values, other.radial()[name])


@pytest.mark.parametrize("adapter", ("production", "notebook"))
def test_source_models_own_axes_and_keep_power_unchanged(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """Grow, shrink and restore source tables while retaining older C owners."""
    (
        first,
        _,
        _,
    ) = source_tables(count=33)
    base = physics_model(
        compiled=compiled,
        tables=first,
        kernel_nz=9,
        table_boost=1,
        fit_nz=5,
        adapter=adapter,
    )
    reference = base.radial()
    wave = np.array([
        0.01,
        0.3,
        2.0,
    ])
    redshift = np.array([
        0.0,
        0.5,
        1.5,
    ])
    power = base.power(
        k=wave,
        z=redshift,
        mode=2,
    )
    for count in (
        65,
        17,
        33,
    ):
        (
            tables,
            _,
            _,
        ) = source_tables(count=count)
        model = physics_model(
            compiled=compiled,
            tables=tables,
            kernel_nz=9,
            table_boost=1,
            fit_nz=5,
            adapter=adapter,
        )
        assert_bits(power, model.power(
            k=wave,
            z=redshift,
            mode=2,
        ))
        if 33 == count:
            for name, values in reference.items():
                assert_bits(values, model.radial()[name])
        else:
            assert not np.array_equal(model.radial()["shape"], reference["shape"])
    first["source_z"][:] *= 0.9
    first["sources"][:] *= 2.0
    for name, values in reference.items():
        assert_bits(values, base.radial()[name])
    changed_output = base.radial()
    changed_output["shape"][:] = -9.0
    assert_bits(reference["shape"], base.radial()["shape"])


def test_independent_source_lensing_measure_has_an_analytic_answer(compiled):
    """For chi proportional to z and n(z)=z/2 on [0,2], g is quadratic.

    Its normalized efficiency is (1-z/2)^2. Source and background grids
    have different lengths; accidentally indexing background arrays with
    source indices changes this answer. The kernel grid (8 nodes from
    los_zmin = 0.25 to 2) falls on source nodes, so the trapezoid of each
    linear source integrand is exact there. The Gauss-Legendre LOS nodes
    fall between kernel nodes; the source-reader mode reads the kernel
    with a not-a-knot cubic spline, which reproduces a quadratic exactly,
    so the answer stays exact at every LOS node.
    """
    tables, _ = toy_tables()
    tables["chi"] = 3000.0 * tables["z"]
    tables["dz_dchi"] = np.full(shape=tables["z"].size, fill_value=1.0 / 3000.0)
    tables["source_z"] = np.linspace(
        start=0.0,
        stop=2.0,
        num=17,
    )
    tables["sources"] = np.repeat(
        tables["source_z"][None, :] / 2.0,
        2,
        axis=0,
    )
    tables["los_zmin"] = 0.25
    tables["nlos"] = 5
    model = physics_model(
        compiled=compiled,
        tables=tables,
        kernel_nz=8,
        table_boost=1,
        fit_nz=5,
        source_readers=True,
    )
    prefactor = 1.5 * (100.0 / 299792.458)**2 * tables["omega_m"]
    expected = prefactor * (1.0 - model.radial()["z"] / 2.0)**2
    np.testing.assert_allclose(
        model.radial()["lens"][0],
        expected,
        rtol=3.0e-13,
    )


def test_notebook_constructor_copies_strided_readonly_source_arrays(compiled):
    """The notebook boundary owns both independent axes and density values."""
    (
        tables,
        _,
        _,
    ) = source_tables(count=33)
    reference = physics_model(
        compiled=compiled,
        tables=tables,
        kernel_nz=9,
        table_boost=1,
        fit_nz=5,
    )
    arguments = {}
    for name in ARRAY_NAMES + SCALAR_NAMES:
        arguments[name] = tables[name]
    axes = np.repeat(tables["source_z"], 2)[::2]
    samples = np.repeat(
        tables["sources"],
        2,
        axis=1,
    )[:, ::2]
    axes.setflags(write=False)
    samples.setflags(write=False)
    arguments["source_z"] = axes
    arguments["sources"] = samples
    arguments["kernel_nz"] = 9
    arguments["table_boost"] = 1
    arguments["fit_nz"] = 5
    copied = reference_physics_model(factory=compiled.notebook.PhysicsModel, **arguments)
    for name, values in reference.radial().items():
        assert_bits(values, copied.radial()[name])


def test_two_point_bridge_accepts_source_resolution_independent_of_power():
    """The actual ordinary core receives both independent grids without rebinning."""
    from native_inputs import two_point_spectra

    directory = Path(__file__).resolve().parents[2] / "des_y3/interface"
    if not (directory / "cosmolike_des_y3_interface.so").is_file():
        pytest.skip("Existing DES Y3 extension is required for the joint-source check.")
    sys.path.insert(0, str(directory))
    core = importlib.import_module("cosmolike_des_y3_interface")
    adapter = dict(
        core=core,
        nbin=2,
        threads=1,
    )
    outputs = []
    for count in (
        33,
        65,
        33,
    ):
        (
            tables,
            parameters,
            metadata,
        ) = source_tables(count=count)
        tables["p_linear"] = tables["p_nonlinear"].copy()
        outputs.append(
            two_point_spectra(
                **adapter,
                parameters=parameters,
                tables=tables,
                metadata=metadata,
                ia={"a1": 0.3, "a2": 0.0},
                ell=np.array([100.0, 300.0]),
                bins=np.array([[0, 0], [0, 1]], dtype=np.int32),
            ),
        )
    for index in range(2):
        assert_bits(outputs[0][index], outputs[2][index])
    assert not np.array_equal(outputs[0][0], outputs[1][0])


def test_measured_edge_padding_keeps_an_endpoint_spike_inside_its_support():
    """A last midpoint spike must not create a tail to the power-table boundary.

    The two policies intentionally produce different source reconstructions.
    This check establishes support and ownership, not histogram mass fidelity.
    """
    native_z = np.array([
        0.0,
        0.1,
        0.4,
        0.8,
        1.0,
    ])
    native = np.array([[
        0.0,
        0.2,
        0.8,
        0.1,
        1.0,
    ]])
    low = np.array([
        -0.05,
        0.05,
        0.25,
        0.6,
        0.9,
    ])
    high = np.array([
        0.05,
        0.25,
        0.6,
        0.9,
        1.1,
    ])
    nodes = np.linspace(
        start=0.0,
        stop=1.5,
        num=301,
    )
    padded, record = reconstructed_sources(
        native_z,
        native,
        nodes,
        [0.0],
        reconstruction="pchip_midpoint",
        padding="zero_at_measured_edges",
        native_low=low,
        native_high=high,
    )
    extended, _ = reconstructed_sources(
        native_z,
        native,
        nodes,
        [0.0],
        reconstruction="pchip_midpoint",
        padding=PADDING,
    )
    assert record["source_unshifted_support"] == [0.0, 1.1]
    np.testing.assert_array_equal(x=padded[:, 1.1 <= nodes], y=0.0)
    assert np.any(0.0 < extended[:, 1.1 < nodes])
    np.testing.assert_allclose(
        np.trapz(
            padded,
            x=nodes,
            axis=1,
        ),
        [1.0],
        atol=2.0e-15,
    )
    shifted, _ = reconstructed_sources(
        native_z,
        native,
        nodes,
        [0.02],
        reconstruction="pchip_midpoint",
        padding="zero_at_measured_edges",
        native_low=low,
        native_high=high,
    )
    np.testing.assert_array_equal(x=shifted[:, 1.12 < nodes], y=0.0)
    with pytest.raises(ValueError, match="edges"):
        reconstructed_sources(
            native_z,
            native,
            nodes,
            [0.0],
            reconstruction="pchip_midpoint",
            padding="zero_at_measured_edges",
        )


def test_native_edges_survive_the_source_reader(tmp_path):
    """Keep the supplied cells, including the zero observer cell.

    The ASCII n(z) file holds "z n1 n2" per line; each line is a cell of
    width nz_source_bin_width centred on z, so its edges are z -+ width/2.
    """
    from cobaya.likelihoods.des_3pcf.survey import read_sources

    (
        tables,
        _,
        metadata,
    ) = source_tables(count=65)
    native_z = np.concatenate((np.zeros(1), tables["source_native_z"]))
    tables["source_native_z"] = native_z
    tables["source_native"] = np.column_stack((np.zeros(2), tables["source_native"]))
    low = native_z - 0.025
    high = native_z + 0.025
    path = tmp_path / "sources.nz"
    lines = []
    for index in range(native_z.size):
        row = (native_z[index], *tables["source_native"][:, index])
        lines.append(" ".join(repr(float(value)) for value in row) + "\n")
    path.write_text("".join(lines))
    (
        z,
        native,
        supplied_low,
        supplied_high,
    ) = read_sources(
        path=path,
        nbin=2,
        bin_width=0.05,
    )
    assert_bits(z, native_z)
    assert_bits(native, tables["source_native"])
    assert_bits(supplied_low, low)
    assert_bits(supplied_high, high)
