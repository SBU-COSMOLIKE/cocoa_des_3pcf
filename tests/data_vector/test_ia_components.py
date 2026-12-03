"""Check physical IA operators independently and through the aperture integral.

The equilateral identity tests the physical torque-to-tensor conversion.
The closure tests compare with the pre-existing total calculation, including
the finite source-kernel splines and signed interpolation. Small grids test
algebra and state ownership; they are not survey accuracy settings.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_ia_components.py
"""

import importlib.util
import os
import sys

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


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_equilateral_operators(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    adapter,  # public interface to exercise (production or notebook)
):
    """The equilateral limit of the TATT density-density-E bispectrum.

    For an equilateral triangle the B_ddE expression of the
    TATT/velocity-shear paper (eq. 51 of arXiv:2601.09133, the relation
    fastnc implements) reduces to B_ddE / P^2 = -C_2/6 - C_1delta/2.
    Selecting one operator component at a time isolates each term:
    operator 2 must give the C_1delta part and operator 3 the C_2 part.
    """
    factory = getattr(compiled, adapter).PhysicsModel
    model = reference_physics_model(factory=factory, **u.physical_inputs())
    sides = np.array([[
        0.2,
        0.2,
        0.2,
    ]], dtype=np.float64)
    redshift = np.array([0.0])
    parameters = {
        "a1": 0.7,
        "a2": 0.8,
        "bta": 0.4,
        "zpivot": 0.0,
    }
    power = model.power(
        k=np.array([0.2]),
        z=redshift,
        mode=1,
    )[0]
    # C_1 = -a1 (C_1 rho_crit) Omega_m and C_2 = a2 * 5 (C_1 rho_crit)
    # Omega_m at z = 0 with zpivot = 0. No c1rho is passed, so the
    # interface default C_1 rho_crit = 0.01389 applies (CosmoLike's
    # structs.c; physics_3pcf.c for the 3PCF module); 0.3 is the toy
    # inputs' Omega_m, and 5 is the TATT C_2 normalization.
    c1 = -0.7 * 0.01389 * 0.3
    c2 = 0.8 * 5.0 * 0.01389 * 0.3
    expected = {2: -0.4 * c1 / 2.0, 3: -c2 / 6.0}
    evaluate = model.ia
    if "notebook" == adapter:
        evaluate = model.ia_notebook
    for operator in (2, 3):
        selected = dict(parameters, operator_component=operator)
        result = evaluate(
            sides=sides,
            redshifts=redshift,
            parameters=selected,
            remove_alignment=True,
        )
        np.testing.assert_allclose(
            result[0, 0],
            expected[operator] * power**2,
            rtol=2.0e-13,
        )
    torque = evaluate(
        sides=sides,
        redshifts=redshift,
        parameters=dict(
            parameters,
            a1=0.0,
            operator_component=3,
        ),
        remove_alignment=True,
    )
    assert 0.0 != torque[0, 0]
    np.testing.assert_array_equal(torque[0, 3:7], 0.0)


@pytest.mark.parametrize("scaled", [0, 1])
def test_components_close_after_interpolation_transform_and_aperture(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    scaled,  # whether to use the scaled residual representation
):
    """A reused transform must recover the total from signed pieces at 1/4 threads."""
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())
    case = u.base_case()
    parameters = dict(case["ia"])
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    settings = dict(
        case["grid"],
        signed_baseline=1,
        residual_scaling=scaled,
    )
    transform, unused = u.configuration(case="baseline")
    plan, arguments = u.make_plan(compiled=compiled, settings=transform)
    ell = arguments["ell"]
    geometry = u.aperture_arguments(plan=plan, settings=transform)
    real, imag = compiled.production.aperture_weights(**geometry)
    weights = {"weights_real": real, "weights_imag": imag}
    grid = model.projection_grid(
        bins=bins,
        parameters=parameters,
        settings=settings,
    )
    total = grid.multipoles(ell=ell)
    recovered = np.zeros_like(total)
    recovered_aperture = np.zeros(shape=transform["nfilter"])
    sides = np.array([[
        100.0,
        150.0,
        200.0,
    ], [
        40.0,
        60.0,
        50.0,
    ]])
    direct = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
    )
    recovered_direct = np.zeros_like(direct)
    masks = (
        0,
        4,
        2,
        1,
        6,
        3,
        5,
        7,
    )
    for operator in (
        1,
        2,
        3,
        4,
    ):
        for mask in masks:
            if 1 != operator and 0 == mask:
                continue
            selected = dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=mask,
            )
            part = model.projection_grid(
                bins=bins,
                parameters=selected,
                settings=settings,
            )
            multipoles = part.multipoles(ell=ell)
            recovered += multipoles
            recovered_aperture += plan.aperture_from_multipoles(
                b_l=multipoles,
                **weights,
            )
            recovered_direct += model.projected(
                sides=sides,
                bins=bins,
                parameters=selected,
            )
    scale = np.max(np.abs(total))
    np.testing.assert_allclose(
        recovered,
        total,
        rtol=3.0e-11,
        atol=scale * 3.0e-14,
    )
    np.testing.assert_allclose(
        recovered_direct,
        direct,
        rtol=3.0e-13,
    )
    # The transform is linear even when different signed components
    # overwrite its scratch buffers; the physical grid is never cached.
    total_aperture = plan.aperture_from_multipoles(b_l=total, **weights)
    np.testing.assert_allclose(
        recovered_aperture,
        total_aperture,
        rtol=5.0e-11,
    )
    compiled.set_omp_threads(nthreads=4)
    try:
        repeated = model.projection_grid(
            bins=bins,
            parameters=parameters,
            settings=settings,
        ).multipoles(ell=ell)
    finally:
        compiled.set_omp_threads(nthreads=1)
    np.testing.assert_array_equal(repeated, total)


def test_ordered_legs_and_nla_limits(compiled):
    """Move source labels and triangle legs together, then restore the initial state."""
    inputs = u.physical_inputs()
    sources = inputs["sources"]
    inputs["sources"] = np.vstack((sources, 0.3 * sources[0] + sources[1]))
    model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
    sides = np.array([[
        120.0,
        210.0,
        260.0,
    ]])
    bins = np.array([
        0,
        1,
        2,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.8,
        "a2": 0.6,
        "bta": 0.4,
    }
    original = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
    )
    # Swapping physical legs 0 and 2 changes GGI (bit 2) to IGG (bit 0).
    for operator in (
        1,
        2,
        3,
    ):
        first = model.projected(
            sides=sides,
            bins=bins,
            parameters=dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=4,
            ),
        )
        exchanged = model.projected(
            sides=np.ascontiguousarray(sides[:, [
                2,
                1,
                0,
            ]]),
            bins=np.array([
                2,
                1,
                0,
            ], dtype=np.int32),
            parameters=dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=1,
            ),
        )
        np.testing.assert_allclose(
            exchanged,
            first,
            rtol=3.0e-13,
        )
    nla = dict(
        parameters,
        a2=0.0,
        bta=0.0,
    )
    for operator in (
        2,
        3,
        4,
    ):
        zero = model.projected(
            sides=sides,
            bins=bins,
            parameters=dict(nla, operator_component=operator),
        )
        np.testing.assert_array_equal(zero, 0.0)
    negative_a1 = dict(parameters, a1=-parameters["a1"])
    for operator, parity in ((2, -1), (3, 1)):
        positive = model.projected(
            sides=sides,
            bins=bins,
            component=2,
            parameters=dict(
                parameters,
                operator_component=operator,
                intrinsic_legs=4,
            ),
        )
        negative = model.projected(
            sides=sides,
            bins=bins,
            component=2,
            parameters=dict(
                negative_a1,
                operator_component=operator,
                intrinsic_legs=4,
            ),
        )
        np.testing.assert_allclose(
            negative,
            parity * positive,
            rtol=3.0e-13,
        )
    repeated = model.projected(
        sides=sides,
        bins=bins,
        parameters=parameters,
    )
    np.testing.assert_array_equal(repeated, original)


@pytest.mark.parametrize("mode", ["direct", "prepared"])
def test_native_aperture_decomposition_closure_and_restoration(
    compiled,  # imported DES 3PCF extension exposing the native calculations
    mode,  # projection mode passed to the native aperture plan
):
    """Native row grouping preserves signed terms, calibration and A/B/A state.

    Two radii share a source triplet. Summing the independently selected
    operators must recover each ordinary aperture prediction, including
    the repeated-bin shear calibration. Small grids test this algebra;
    they do not measure survey integration accuracy.
    """
    model = reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())
    bins = np.array([[
        0,
        1,
        0,
    ], [
        0,
        1,
        0,
    ]], dtype=np.int32)
    plan = compiled.production.TransformPlan.for_aperture(
        bins=bins,
        filters=np.array([[
            0.003,
            0.003,
            0.003,
        ], [
            0.003,
            0.004,
            0.005,
        ]]),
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
        transform_options={"npsi": 20},
        projection_mode=mode,
        projection_settings={
            "nr": 8,
            "nu": 8,
            "nv": 8,
            "np": 8,
            "nshape": 8,
            # Include the auxiliary squeezed-triangle preparation nodes.
            "ell_min": 0.001,
            "ell_max": 300000.0,
            "signed_baseline": 1,
        },
    )
    ia = {
        "a1": 0.4,
        "a2": 0.5,
        "bta": 0.6,
        "ct": 0.1,
    }
    calibration = np.array([0.02, -0.01])
    total = plan.aperture_vector(model=model, ia=ia)
    result = plan.aperture_components(
        model=model,
        ia=ia,
        calibration=calibration,
    )
    # Calibration multiplies each shear leg by (1 + m_i) for its source
    # bin: the triplet (0, 1, 0) with m = (+0.02, -0.01) gives
    # 1.02 * 0.99 * 1.02.
    expected = total*(1.02**2)*0.99
    np.testing.assert_allclose(
        result["total"],
        expected,
        rtol=3.0e-15,
    )
    np.testing.assert_allclose(
        np.sum(result["values"], axis=(0, 1)),
        expected,
        rtol=2.0e-11,
        atol=1.0e-28,
    )
    changed = plan.aperture_vector(model=model, ia=dict(ia, a2=0.8))
    assert not np.array_equal(changed, total)
    np.testing.assert_array_equal(plan.aperture_vector(model=model, ia=ia), total)
    with pytest.raises(ValueError, match="full IA"):
        plan.aperture_components(model=model, ia=dict(ia, operator_component=2))
