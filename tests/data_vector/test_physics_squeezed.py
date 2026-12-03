"""Check squeezed geometry against 80-digit, unrearranged equations.

The reference deliberately uses the ordinary squared-side cosine and
cyclic F2 sums with Decimal arithmetic. It does not reproduce the C
factorizations. Extra precision retains the small differences that double
arithmetic loses for a triangle with one side a billion times shorter.
All inputs to the reference are the exact binary doubles supplied to C.

A failure localizes to the unit-vector geometry, one of the 19 E/B
outputs, or the linear-alignment subtraction named by the assertion.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_physics_squeezed.py
"""

from decimal import Decimal, localcontext
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from theory.bihalofit.variance import reference_physics_model, reference_bihalofit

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


def decimal_triangle(
    sides,  # side lengths of the triangles to evaluate
    power,  # power spectrum samples at the three triangle side lengths
):
    """Return direct F2 kernels and their weighted cyclic sum.

    The caller supplies a Decimal context with enough precision. Powers
    come from the model's reader so this comparison isolates the geometry
    and contraction, rather than the separate interpolation calculation.
    """
    lengths = []
    spectra = []
    for value in sides:
        lengths.append(Decimal.from_float(float(value)))
    for value in power:
        spectra.append(Decimal.from_float(float(value)))
    kernels = []
    terms = []
    for cyclic in range(3):
        first = lengths[cyclic]
        second = lengths[(cyclic + 1) % 3]
        closing = lengths[(cyclic + 2) % 3]
        cosine = (closing**2 - first**2 - second**2) / (2 * first * second)
        kernel = Decimal(5) / 7
        kernel += cosine * (first / second + second / first) / 2
        kernel += Decimal(2) * cosine**2 / 7
        kernels.append(kernel)
        terms.append(2 * kernel * spectra[cyclic] * spectra[(cyclic + 1) % 3])
    return (
        lengths,
        spectra,
        kernels,
        terms,
    )


def decimal_alignment(
    sides,  # side lengths of the triangles to evaluate
    power,  # power spectrum samples at the three triangle side lengths
    c1,  # linear alignment coefficient
    c2,  # quadratic alignment coefficient
    ct,  # coefficient of the tidal-evolution alignment term
    bta,  # coefficient modulating alignment by the density field
    remove_alignment,  # whether to subtract the linear-alignment contribution
):
    """Evaluate the original helicity contractions with 80-digit geometry.

    A cyclic ordering puts its closing wavevector on the positive x axis.
    The two incoming unit vectors follow from the cosine law and vector
    closure. These are the unrearranged source equations; using them at
    high precision provides a separate check of the stable C evaluation.

    The helpers tensor002, tensor022 and tensor222 name the spins of
    the three correlated fields: 0 is a density and 2 an intrinsic
    shape, so 002 holds one shape field, 022 two and 222 three. The
    index passed for a shape vertex selects one of the three quadratic
    unit-vector combinations prepared in `vertices` below.
    """
    with localcontext() as context:
        context.prec = 80
        (
            lengths,
            spectra,
            kernels,
            tree,
        ) = decimal_triangle(sides=sides, power=power)
        alignment = Decimal.from_float(float(c1))
        quadratic = Decimal.from_float(float(c2))
        velocity = -2 * Decimal.from_float(float(ct)) / 5
        density = Decimal.from_float(float(bta)) * alignment
        density -= 2 * quadratic / 3
        linear = 2 * alignment
        root_two_thirds = (Decimal(2) / 3).sqrt()
        root_three_halves = (Decimal(3) / 2).sqrt()
        vertices = []
        for cyclic in range(3):
            first = lengths[cyclic]
            second = lengths[(cyclic + 1) % 3]
            closing = lengths[(cyclic + 2) % 3]
            cosine = (first**2 + closing**2 - second**2)
            cosine /= 2 * first * closing
            first_x = -cosine
            first_y = -(1 - cosine**2).sqrt()
            second_x = (-closing - first * first_x) / second
            second_y = -first * first_y / second
            dot = first_x * second_x + first_y * second_y
            pair = spectra[cyclic] * spectra[(cyclic + 1) % 3]
            shape0 = linear * kernels[cyclic]
            shape0 += quadratic * (
                (first_x**2 - first_y**2 + second_x**2 - second_y**2) / 4
                + dot * first_x * second_x / 2
            )
            shape0 += density * (
                2 * first_x**2 - first_y**2 + 2 * second_x**2 - second_y**2
            ) / 4
            shape0 += velocity * Decimal(5) * (1 - dot**2) / 7
            shape0 *= 2 * root_two_thirds * pair
            shape1 = -pair * (quadratic + density)
            shape1 *= first_x * first_y + second_x * second_y
            shape2 = quadratic * dot * first_y * second_y / 2
            shape2 += density * (first_y**2 + second_y**2) / 4
            shape2 *= 2 * pair
            vertices.append((
                shape0,
                shape1,
                shape2,
            ))

        def tensor002(
            cyclic,  # triangle leg chosen first in the cyclic permutation
            helicity,  # helicity of the selected shape leg
        ):
            value = vertices[cyclic][helicity]
            if 0 == helicity:
                value += root_two_thirds * linear * (
                    tree[(cyclic + 1) % 3] + tree[(cyclic + 2) % 3]
                )
            return value

        def tensor022(
            cyclic,  # triangle leg chosen first in the cyclic permutation
            second_helicity,  # helicity of the second shape leg
            third_helicity,  # helicity of the third shape leg
        ):
            second = Decimal(0)
            third = Decimal(0)
            if 0 == second_helicity:
                second = root_two_thirds
            if 0 == third_helicity:
                third = root_two_thirds
            value = second * linear * vertices[cyclic][third_helicity]
            value += second * third * linear**2 * tree[(cyclic + 1) % 3]
            value += third * linear * vertices[
                (cyclic + 2) % 3
            ][second_helicity]
            return value

        def tensor222(
            cyclic,  # triangle leg chosen first in the cyclic permutation
            first_helicity,  # helicity of the first shape leg
            second_helicity,  # helicity of the second shape leg
            third_helicity,  # helicity of the third shape leg
        ):
            factors = []
            for helicity in (
                first_helicity,
                second_helicity,
                third_helicity,
            ):
                if 0 == helicity:
                    factors.append(root_two_thirds)
                else:
                    factors.append(Decimal(0))
            value = factors[0] * factors[1] * vertices[cyclic][third_helicity]
            value += factors[1] * factors[2] * vertices[
                (cyclic + 1) % 3
            ][first_helicity]
            value += factors[2] * factors[0] * vertices[
                (cyclic + 2) % 3
            ][second_helicity]
            return linear**2 * value

        # The 19 outputs are ordered: 0-2 one shape, E part (ddE), one
        # slot per cyclic vertex; 3-5 two shapes, EE (dEE); 6 EEE;
        # 7-9 one shape, B part (ddB); 10-15 the EB and BE orderings
        # of the two-shape terms; 16-18 the EEB placements of the
        # three-shape term. Each tuple maps the cyclic vertex (0, 1, 2)
        # to its output slot; the permutations differ because the
        # output convention fixes which leg carries each shape.
        result = [Decimal(0)] * 19
        single_e = (
            0,
            2,
            1,
        )
        double_e = (
            3,
            5,
            4,
        )
        single_b = (
            7,
            9,
            8,
        )
        mixed_eb = (
            10,
            14,
            12,
        )
        mixed_be = (
            11,
            15,
            13,
        )
        double_e_b = (
            16,
            18,
            17,
        )
        for cyclic in range(3):
            result[single_e[cyclic]] = (
                root_three_halves * tensor002(cyclic, 0) - tensor002(cyclic, 2)
            ) / 2
            result[double_e[cyclic]] = root_three_halves * (
                root_three_halves * tensor022(
                    cyclic,
                    0,
                    0,
                )
                - tensor022(
                    cyclic,
                    0,
                    2,
                )
                - tensor022(
                    cyclic,
                    2,
                    0,
                )
            ) / 4
            result[single_b[cyclic]] = -tensor002(cyclic, 1)
            result[mixed_eb[cyclic]] = -(Decimal(3) / 8).sqrt()
            result[mixed_eb[cyclic]] *= tensor022(
                cyclic,
                0,
                1,
            )
            result[mixed_be[cyclic]] = -(Decimal(3) / 8).sqrt()
            result[mixed_be[cyclic]] *= tensor022(
                cyclic,
                1,
                0,
            )
            result[double_e_b[cyclic]] = -Decimal(3)
            result[double_e_b[cyclic]] *= tensor222(
                cyclic,
                0,
                0,
                1,
            ) / 8
        # EEE contains each placement of helicity two exactly once.
        result[6] = Decimal(3) * (
            root_three_halves * tensor222(
                0,
                0,
                0,
                0,
            )
            - tensor222(
                0,
                0,
                0,
                2,
            )
            - tensor222(
                0,
                2,
                0,
                0,
            )
            - tensor222(
                0,
                0,
                2,
                0,
            )
        ) / 16
        if remove_alignment:
            total_tree = sum(tree)
            for index in range(3):
                result[index] -= alignment * total_tree
                result[index + 3] -= alignment**2 * total_tree
            result[6] -= alignment**3 * total_tree
        return np.asarray(result, dtype=np.float64)


@pytest.fixture(scope="module")
def squeezed_model(compiled):
    """Use the same smooth physical tables as the source comparison."""
    return reference_physics_model(factory=compiled.PhysicsModel, **u.physical_inputs())


def squeezed_triangles():
    """Include unequal long sides, cyclic label orders and common scales."""
    triangles = []
    for ratio in (
        1.0e-5,
        1.0e-9,
        1.0e-12,
    ):
        for opening in (
            0.0,
            0.25,
            0.875,
        ):
            base = np.asarray([
                ratio,
                1.0,
                1.0 + opening * ratio,
            ])
            for cyclic in range(3):
                for scale in (
                    1.0 / 32.0,
                    1.0,
                    16.0,
                ):
                    triangles.append(np.roll(base, shift=cyclic) * scale)
    return np.asarray(triangles, dtype=np.float64)


def test_squeezed_tree_against_decimal(squeezed_model):
    """Cancel cyclic terms in high precision after reading the same powers."""
    sides = squeezed_triangles()
    redshifts = np.zeros(shape=sides.shape[0], dtype=np.float64)
    powers = squeezed_model.power(
        k=sides.reshape(-1).copy(),
        z=np.zeros(shape=sides.size, dtype=np.float64),
        mode=0,
    ).reshape(sides.shape)
    expected = []
    with localcontext() as context:
        context.prec = 80
        for triangle, power in zip(sides, powers):
            (
                _,
                _,
                _,
                terms,
            ) = decimal_triangle(sides=triangle, power=power)
            expected.append(float(sum(terms)))
    actual = squeezed_model.matter(
        sides=sides,
        redshifts=redshifts,
        component=1,
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=3.0e-13,
        atol=0.0,
    )


def test_squeezed_bihalofit_effective_power_sum(squeezed_model):
    """Use source fitted powers with high-precision kernels and cyclic sum.

    The 2e-4 tolerance is the same independently established allowance for
    the source's nonlinear-radius root, used in the ordinary matter test.
    It is not widened for the squeezed geometry. The saved ordinary source
    output also confirms that these cases reach its cancellation error.
    """
    reference_file = Path(__file__).with_name(
        "reference_squeezed_bihalofit.json"
    )
    record = json.loads(reference_file.read_text())
    sides = np.asarray(record["sides"], dtype=np.float64)
    redshift = np.asarray(record["redshifts"], dtype=np.float64)
    expected = np.asarray(record["high_precision_bh3"], dtype=np.float64)
    ordinary = np.asarray(record["ordinary_source_bh3"], dtype=np.float64)
    assert 0.1 < np.max(np.abs(ordinary / expected - 1.0))
    theory = reference_bihalofit(inputs=u.physical_inputs())
    actual = theory.evaluate(
        k1=sides[:, 0],
        k2=sides[:, 1],
        k3=sides[:, 2],
        z=redshift,
        component=3,
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=2.0e-4,
        atol=0.0,
    )


@pytest.mark.parametrize("remove_alignment", [False, True])
def test_squeezed_all_shape_components(
    squeezed_model,  # physical model with inputs for the squeezed-triangle comparison
    remove_alignment,  # whether to subtract the linear-alignment contribution
):
    """Check unit-vector geometry, all E/B outputs and linear subtraction."""
    sides = squeezed_triangles()
    redshifts = np.zeros(shape=sides.shape[0], dtype=np.float64)
    parameters = {
        "c1rho": 0.0134,  # This independent formula uses the upstream convention.
        "a1": 0.8,
        "a2": -1.1,
        "bta": 0.9,
        "ct": 0.25,
        "ct_mode": 1,
        "power_mode": 1,
    }
    powers = squeezed_model.power(
        k=sides.reshape(-1).copy(),
        z=np.zeros(shape=sides.size, dtype=np.float64),
        mode=1,
    ).reshape(sides.shape)
    # C_1 and C_2 at z = 0: c1rho = 0.0134 reproduces fastnc's
    # hard-coded C_1 rho_crit (ia_bispectra.py; the interface default
    # is 0.01389), 0.3 is the toy inputs' Omega_m, and 5 is the TATT
    # C_2 normalization.
    c1 = -parameters["a1"] * 0.0134 * 0.3
    c2 = parameters["a2"] * 5.0 * 0.0134 * 0.3
    expected = []
    for triangle, power in zip(sides, powers):
        expected.append(
            decimal_alignment(
                sides=triangle,
                power=power,
                c1=c1,
                c2=c2,
                ct=parameters["ct"],
                bta=parameters["bta"],
                remove_alignment=remove_alignment,
            ),
        )
    expected = np.asarray(expected, dtype=np.float64)
    actual = squeezed_model.ia(
        sides=sides,
        redshifts=redshifts,
        parameters=parameters,
        remove_alignment=remove_alignment,
    )
    # A zero component can have roundoff from subtracting angular terms.
    # Scale that floor to the reference amplitude of its own triangle;
    # every nonzero resolved component also has a relative error bound.
    scales = np.max(np.abs(expected), axis=1)[:, None]
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(
        actual / scales,
        expected / scales,
        rtol=2.0e-12,
        atol=2.0e-15,
    )
