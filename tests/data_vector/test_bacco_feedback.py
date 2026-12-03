"""Check the declared neutrino closure, continuation and dynamic response cache.

Closure here is the declared composition rule: the total-matter
response is assembled from the cold-matter response and the linear
neutrino part, weighted by the cold fraction (total_power_response
and total_bispectrum_response). The analytic component sums below
test that rule independently of the neural network.

Continuation is the triangle mapping of continued_triangles: a valid
triangle outside the emulator's supported range is moved into range,
and far outside it the feedback is tapered smoothly away (the
response approaches unity); it is never silently dropped.

The dynamic response cache is BaccoFeedback.prepare: it returns the
same prepared object while the parameter point, tables and metadata
are unchanged, and rebuilds when any of them changes. The small
installed-network check verifies actual API ordering and native table
ownership; its coarse grids are not a survey accuracy certificate.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -s ./projects/des_3pcf/tests/data_vector/test_bacco_feedback.py
"""


from itertools import permutations, product

import numpy as np
import pytest

from theory.bacco_bispectrum.response import (
    BaccoFeedback, BaccoSettings, continued_triangles, smooth_turn_on,
    total_bispectrum_response, total_power_response,
)
from toy_inputs import toy_tables


def response_inputs():
    """Use a small, positive toy neutrino spectrum with a known cold fraction."""
    tables, parameters = toy_tables()
    parameters.update(
        M_c_baccoemu=14.0,
        eta_baccoemu=-0.3,
        beta_baccoemu=-0.22,
        M1_z0_cen_baccoemu=10.5,
        theta_inn_baccoemu=-0.86,
    )
    tables["p_linear_nu"] = tables["p_nonlinear"] * 0.25
    metadata = {
        "omega_nu_h2": 0.00065,
        "sigma8_cb": 0.802,
        "parameters": dict(parameters),
    }
    return (
        tables,
        parameters,
        metadata,
    )


def test_power_is_the_sum_of_coherent_components():
    """Changing cold auto-power changes the cross-power by its square root."""
    response = np.array([
        0.3,
        0.7,
        1.2,
    ])
    cold = np.array([
        0.5,
        0.9,
        0.995,
    ])
    nu = 1.0 - cold
    expected = cold**2 * response + 2.0 * cold * nu * np.sqrt(response) + nu**2
    actual = total_power_response(
        response,
        cold,
        "coherent_linear_neutrinos",
    )
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1.0e-15,
    )
    # Each field covariance is positive semidefinite, including suppression.
    for r, a in zip(response, cold):
        matrix = np.array(
            [
                [a*a*r, a*(1.0-a)*np.sqrt(r)],
                [a*(1.0-a)*np.sqrt(r), (1.0-a)**2],
            ],
        )
        assert np.linalg.eigvalsh(matrix).min() >= -1.0e-16


@pytest.mark.parametrize("weight", [
    0.0,
    0.997,
    1.0,
])
def test_unity_and_massless_limits(weight):
    """No feedback leaves unity; zero neutrino amplitude recovers cold ratios."""
    ones = np.ones((2, 3))
    mode = "coherent_linear_neutrinos"
    np.testing.assert_allclose(total_power_response(
        ones,
        weight,
        mode,
    ), ones)
    np.testing.assert_allclose(
        total_bispectrum_response(
            np.ones(2),
            ones,
            ones*weight,
            mode,
        ),
        1.0,
        rtol=3.0e-16,
    )
    if weight == 1.0:
        np.testing.assert_array_equal(total_power_response(
            0.7,
            weight,
            mode,
        ), 0.7)
        np.testing.assert_array_equal(
            total_bispectrum_response(
                np.array([0.3, 1.4]),
                ones*0.7,
                ones,
                mode,
            ),
            [0.3, 1.4],
        )


def test_bispectrum_all_eight_assignments_and_permutations():
    """Sum labeled component placements, including the independently supplied B_cb."""
    ratios = np.array([[
        0.6,
        0.8,
        1.1,
    ]])
    weights = np.array([[
        0.4,
        0.7,
        0.99,
    ]])
    cold_b = np.array([0.4])
    expected = 0.0
    for assignment in product((0, 1), repeat=3):
        if all(assignment):
            expected += np.prod(weights) * cold_b[0]
        else:
            factors = []
            for j, bit in enumerate(assignment):
                if bit:
                    factors.append(weights[0, j]*np.sqrt(ratios[0, j]))
                else:
                    factors.append(1.0-weights[0, j])
            expected += np.prod(factors)
    for order in permutations(range(3)):
        actual = total_bispectrum_response(
            cold_b,
            ratios[:, order],
            weights[:, order],
            "coherent_linear_neutrinos",
        )
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=4.0e-16,
        )
    np.testing.assert_array_equal(
        total_bispectrum_response(
            cold_b,
            ratios,
            weights,
            "cold_on_total",
        ),
        cold_b,
    )


@pytest.mark.parametrize("mode", ["shape_preserving", "side_clamp"])
def test_continuation_keeps_squeezed_feedback_and_triangle_rows(mode):
    """One soft side retains feedback; an all-soft triangle approaches unity."""
    settings = BaccoSettings(high_k_mode=mode)
    triangles = np.array(
        [
            [
                1.0e-8,
                2.0,
                2.0,
            ],
            [
                0.001,
                0.001,
                0.001,
            ],
            [
                20.0,
                30.0,
                40.0,
            ],
            [
                1.0,
                2.0,
                3.0,
            ],
        ],
    )
    mapped, taper = continued_triangles(triangles, settings)
    assert mapped.shape == triangles.shape
    assert np.all(mapped[:, 0] + mapped[:, 1] > mapped[:, 2])
    np.testing.assert_array_equal(taper[[
        0,
        2,
        3,
    ]], 1.0)
    assert 0.0 < taper[1] < 0.01
    if mode == "shape_preserving":
        np.testing.assert_allclose(mapped[2], [
            5.0,
            7.5,
            10.0,
        ])
    else:
        np.testing.assert_array_equal(mapped[2], [
            10.0,
            10.0,
            10.0,
        ])


@pytest.mark.parametrize(
    "sides",
    [
        [[
            1.0,
            1.0,
            3.0,
        ]],
        [[
            0.0,
            1.0,
            1.0,
        ]],
        [[
            1.0,
            np.nan,
            1.0,
        ]],
    ],
)
def test_bad_triangles_are_not_repaired(sides):
    """Extrapolation must never turn an invalid physical request into a valid one."""
    with pytest.raises(ValueError):
        continued_triangles(sides, BaccoSettings())


def test_smooth_taper_endpoints():
    """The low-k and high-z joins retain positivity through log responses."""
    np.testing.assert_array_equal(
        smooth_turn_on([
            -10.0,
            0.0,
            0.5,
            1.0,
            10.0,
        ]),
        [
            0.0,
            0.0,
            0.5,
            1.0,
            1.0,
        ],
    )


def test_actual_bacco_native_and_cache_sequences(compiled):
    """Change physics, source spectra and sampling, then restore the old native model.

    The neural networks and C constructor are real. No CAMB solve is needed:
    toy tables give a controlled positive neutrino amplitude. Restoring the
    parameter point must recover the same table without mutating an older
    model still held by a notebook variable.
    """
    from theory_inputs import prepared_physics_model as physics_model

    (
        tables,
        point,
        metadata,
    ) = response_inputs()
    producer = BaccoFeedback(BaccoSettings(
        nz=4,
        nk=9,
        nu=5,
        nv=4,
        boost=1,
    ))
    first = producer.prepare(
        point,
        tables,
        metadata,
    )
    assert producer.prepare(
        point,
        tables,
        metadata,
    ) is first
    original = first.native["log_bispectrum"].copy()
    native = physics_model(
        compiled=compiled,
        tables=tables,
        feedback=first,
    )
    sides = np.array([[
        0.1,
        0.2,
        0.25,
    ], [
        1.0,
        2.0,
        2.5,
    ]])
    z = np.array([0.4, 1.2])
    old_response = native.bispectrum_response(
        sides=sides,
        redshifts=z,
        amplitude=1.0,
    )
    moved = dict(point, M_c_baccoemu=14.2)
    second = producer.prepare(
        moved,
        tables,
        metadata,
    )
    assert np.max(np.abs(second.native["log_bispectrum"] - original)) > 1.0e-4
    third = producer.prepare(
        point,
        tables,
        metadata,
    )
    np.testing.assert_array_equal(third.native["log_bispectrum"], original)
    np.testing.assert_array_equal(
        native.bispectrum_response(
            sides=sides,
            redshifts=z,
            amplitude=1.0,
        ),
        old_response,
    )
    tables["p_linear_nu"] *= 2.0
    changed = producer.prepare(
        point,
        tables,
        metadata,
    )
    assert np.max(np.abs(changed.native["log_power"]-third.native["log_power"])) > 0.0
    refined = producer.prepare(
        point,
        tables,
        metadata,
        dict(feedback_k_boost=2.0),
    )
    assert refined.native["logk"].size == 17
    record = refined.record()
    record["coordinates"]["M_c"] = 99.0
    assert refined.record()["coordinates"]["M_c"] == 14.0


@pytest.mark.parametrize(
    "case, message",
    [
        ("changed_sigma8", "changing sigma8"),
        ("incomplete_provenance", "complete CAMB provenance"),
        ("missing_neutrino_power", "p_linear_nu"),
    ],
)
def test_bacco_inputs_inconsistent_with_camb_are_refused(
    case,  # named input configuration selected for this comparison
    message,  # expected diagnostic fragment for the rejected input
):
    """prepare refuses a point or tables that do not match the CAMB record."""
    (
        tables,
        point,
        metadata,
    ) = response_inputs()
    producer = BaccoFeedback(BaccoSettings(
        nz=4,
        nk=9,
        nu=5,
        nv=4,
        boost=1,
    ))
    if case == "changed_sigma8":
        point = dict(point, sigma8=0.81)
    elif case == "incomplete_provenance":
        metadata = dict(metadata)
        metadata["parameters"] = dict(metadata["parameters"])
        del metadata["parameters"]["sigma8"]
    else:
        tables = dict(tables)
        tables.pop("p_linear_nu")
    with pytest.raises(ValueError, match=message):
        producer.prepare(
            parameters=point,
            tables=tables,
            metadata=metadata,
        )


