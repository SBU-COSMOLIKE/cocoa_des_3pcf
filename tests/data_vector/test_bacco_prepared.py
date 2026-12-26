"""Compare prepared BACCO tables with the installed cold-network oracle."""

import io
import pickle

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline

from theory.bacco_bispectrum.emulator import BaccoColdResponses
from theory.bacco_bispectrum.prepared import _PlainWeightsUnpickler, _require_plain_weights
from theory.bacco_bispectrum.response import (
    BaccoFeedback,
    BaccoSettings,
    continued_triangles,
    smooth_turn_on,
    total_bispectrum_response,
    total_power_response,
)
from toy_inputs import toy_tables


def response_inputs(neutrino_density):
    """Make positive toy spectra whose neutrino fraction is controlled explicitly.

    Arguments:
      neutrino_density = CAMB Omega_nu h^2, including exactly zero.
    Returns:
      tables, parameters and matching CAMB-style metadata.
    """
    tables, parameters = toy_tables()
    source_z = np.linspace(0.0, 4.0, 17)
    tables["z"] = source_z
    tables["p_nonlinear"] = tables["p_linear0"][None, :] / (1.0 + source_z[:, None])**2
    parameters.update({
        "M_c_baccoemu": 14.0,
        "eta_baccoemu": -0.3,
        "beta_baccoemu": -0.22,
        "M1_z0_cen_baccoemu": 10.5,
        "theta_inn_baccoemu": -0.86,
        "mnu": 0.0 if 0.0 == neutrino_density else 0.06,
    })
    if 0.0 < neutrino_density:
        tables["p_linear_nu"] = 0.25 * tables["p_nonlinear"]
    metadata = {
        "omega_nu_h2": neutrino_density,
        "sigma8_cb": 0.802,
        "parameters": dict(parameters),
    }
    return tables, parameters, metadata


def oracle_tables(settings, tables, parameters, metadata, prepared):
    """Evaluate the installed cold networks and the original cubic surface rule.

    Arguments:
      settings   = response-grid and continuation choices.
      tables     = source power spectra on increasing z and k axes.
      parameters = cold cosmology and five feedback coordinates.
      metadata   = matching neutrino density and cold sigma8.
      prepared   = response pair whose axes define the reference queries.
    Returns:
      independent log power and bispectrum response arrays.
    """
    fraction = metadata["omega_nu_h2"] / parameters["h"]**2 / parameters["omega_m"]
    coordinates = {
        "omega_cold": parameters["omega_m"] - metadata["omega_nu_h2"] / parameters["h"]**2,
        "omega_baryon": parameters["omega_b"],
        "sigma8_cold": metadata["sigma8_cb"],
        "M_c": parameters["M_c_baccoemu"],
        "eta": parameters["eta_baccoemu"],
        "beta": parameters["beta_baccoemu"],
        "M1_z0_cen": parameters["M1_z0_cen_baccoemu"],
        "theta_inn": parameters["theta_inn_baccoemu"],
    }
    emulator = BaccoColdResponses(coordinates=coordinates)
    z = prepared.native["z"]
    logk = prepared.native["logk"]
    logu = prepared.native["logu"]
    v = prepared.native["v"]
    middle, ratio, opening = np.meshgrid(
        np.exp(logk),
        np.exp(logu),
        v,
        indexing="ij",
    )
    shortest = middle * ratio
    sides = np.column_stack((
        shortest.ravel(),
        middle.ravel(),
        (middle + shortest * opening).ravel(),
    ))
    mapped, taper_b = continued_triangles(sides=sides, settings=settings)
    physical_k = np.exp(logk)
    mapped_k = np.clip(physical_k, settings.low_k_anchor, settings.high_k_anchor)
    source_logk = np.log(tables["k"])
    if 0.0 < fraction:
        nonlinear = RectBivariateSpline(
            tables["z"], source_logk, np.log(tables["p_nonlinear"]),
        )
        neutrino = RectBivariateSpline(
            tables["z"], source_logk, np.log(tables["p_linear_nu"]),
        )
    power = np.empty((z.size, logk.size))
    bispectrum = np.empty((z.size, logk.size, logu.size, v.size))
    for index, redshift in enumerate(z):
        evaluated_z = min(float(redshift), 3.0)
        fade = 1.0
        if "fade_to_unity" == settings.high_z_mode:
            fade -= smooth_turn_on((redshift - 3.0) / settings.high_z_width)
        if 0.0 == fade:
            cold_p = np.ones(logk.size)
            cold_b = np.ones(sides.shape[0])
        else:
            cold_p, cold_b = emulator.evaluate(
                z=evaluated_z,
                k=mapped_k,
                sides=mapped,
            )
            cold_p = np.exp(np.log(cold_p) * smooth_turn_on(
                physical_k / settings.low_k_anchor,
            ) * fade)
            cold_b = np.exp(np.log(cold_b) * taper_b * fade)
        if 0.0 == fraction or "cold_on_total" == settings.neutrino_model:
            power[index] = np.log(cold_p)
            bispectrum[index] = np.log(cold_b).reshape(bispectrum.shape[1:])
            continue
        unique_k, inverse = np.unique(
            np.clip(sides.ravel(), settings.low_k_anchor, settings.high_k_anchor),
            return_inverse=True,
        )
        _, leg_response = emulator.power.get_baryonic_boost(
            k=unique_k,
            **dict(coordinates, expfactor=1.0 / (1.0 + evaluated_z)),
        )
        leg_response = np.asarray(leg_response)[inverse].reshape(sides.shape)
        leg_response = np.exp(np.log(leg_response) * smooth_turn_on(
            sides / settings.low_k_anchor,
        ) * fade)

        def cold_weight(query):
            """Read the exact separable cubic source surface at one redshift.

            Arguments:
              query = physical wavenumbers in h/Mpc, with arbitrary shape.
            Returns:
              cold amplitude weights with the same shape as query.
            """
            log_query = np.clip(np.log(query.ravel()), source_logk[0], source_logk[-1])
            queried_z = np.full(log_query.size, redshift)
            log_ratio = neutrino.ev(queried_z, log_query) - nonlinear.ev(queried_z, log_query)
            return (1.0 - fraction * np.exp(0.5 * log_ratio)).reshape(query.shape)

        power[index] = np.log(total_power_response(
            cold_response=cold_p,
            cold_weight=cold_weight(physical_k),
            mode=settings.neutrino_model,
        ))
        total_b = total_bispectrum_response(
            cold_response=cold_b,
            leg_power=leg_response,
            cold_weight=cold_weight(sides),
            mode=settings.neutrino_model,
        )
        bispectrum[index] = np.log(total_b).reshape(bispectrum.shape[1:])
    return power, bispectrum


@pytest.mark.parametrize("neutrino_density", [0.0, 1.0e-8, 0.00065])
@pytest.mark.parametrize("neutrino_model", ["coherent_linear_neutrinos", "cold_on_total"])
@pytest.mark.parametrize("high_k_mode", ["shape_preserving", "side_clamp"])
@pytest.mark.parametrize("high_z_mode", ["hold", "fade_to_unity"])
def test_prepared_matches_installed_oracle(
    neutrino_density,
    neutrino_model,
    high_k_mode,
    high_z_mode,
):
    """All declared continuation and neutrino choices match the installed oracle."""
    tables, parameters, metadata = response_inputs(neutrino_density)
    settings = BaccoSettings(
        neutrino_model=neutrino_model,
        high_k_mode=high_k_mode,
        high_z_mode=high_z_mode,
        nz=9,
        nk=7,
        nu=4,
        nv=4,
        boost=1,
    )
    prepared = BaccoFeedback(settings=settings).prepare(
        parameters=parameters,
        tables=tables,
        metadata=metadata,
    )
    reference_p, reference_b = oracle_tables(
        settings=settings,
        tables=tables,
        parameters=parameters,
        metadata=metadata,
        prepared=prepared,
    )
    np.testing.assert_allclose(
        prepared.native["log_power"].reshape(reference_p.shape),
        reference_p,
        rtol=0.0,
        atol=2.0e-6,
    )
    np.testing.assert_allclose(
        prepared.native["log_bispectrum"].reshape(reference_b.shape),
        reference_b,
        rtol=0.0,
        atol=2.0e-6,
    )


def test_grid_and_source_changes_rebuild_on_one_producer():
    """Changing counts or source arrays invalidates the corresponding prepared data."""
    tables, parameters, metadata = response_inputs(0.00065)
    tables["p_linear_nu"] *= (
        np.exp(0.8 * np.sin(2.0 * tables["z"][:, None]))
        / (1.0 + (tables["k"][None, :] / 0.1)**2)
    )
    producer = BaccoFeedback(BaccoSettings(nz=4, nk=9, nu=4, nv=4, boost=1))
    first = producer.prepare(parameters, tables, metadata)
    refined = producer.prepare(
        parameters, tables, metadata, accuracy={"feedback_k_boost": 2.0},
    )
    assert 17 == refined.native["logk"].size
    restored = producer.prepare(parameters, tables, metadata)
    np.testing.assert_array_equal(restored.native["log_bispectrum"], first.native["log_bispectrum"])
    tables["p_linear_nu"] *= 1.01
    changed_nu = producer.prepare(parameters, tables, metadata)
    assert not np.array_equal(changed_nu.native["log_power"], first.native["log_power"])
    tables["p_nonlinear"] *= 1.01
    changed_total = producer.prepare(parameters, tables, metadata)
    assert not np.array_equal(changed_total.native["log_power"], changed_nu.native["log_power"])
    probe_z = restored.native["z"][1]
    source_z_index = int(np.searchsorted(tables["z"], probe_z))
    assert 1 < source_z_index < tables["z"].size - 1
    tables["z"][source_z_index] += 0.05
    changed_z = producer.prepare(parameters, tables, metadata)
    assert 1.0e-9 < np.max(np.abs(
        changed_z.native["log_power"] - changed_total.native["log_power"],
    ))
    reference_z, _ = oracle_tables(
        settings=producer.settings,
        tables=tables,
        parameters=parameters,
        metadata=metadata,
        prepared=changed_z,
    )
    np.testing.assert_allclose(
        changed_z.native["log_power"].reshape(reference_z.shape),
        reference_z,
        rtol=0.0,
        atol=2.0e-6,
    )
    # Choose a source knot inside the cubic support of an actual output
    # query; a fixed source index can be invisible on a coarse response grid.
    probe_k = np.exp(restored.native["logk"][4])
    source_index = int(np.searchsorted(tables["k"], probe_k))
    assert 1 < source_index < tables["k"].size - 1
    tables["k"][source_index] *= 1.01
    changed_k = producer.prepare(parameters, tables, metadata)
    assert 1.0e-9 < np.max(np.abs(
        changed_k.native["log_power"] - changed_z.native["log_power"],
    ))
    reference_k, _ = oracle_tables(
        settings=producer.settings,
        tables=tables,
        parameters=parameters,
        metadata=metadata,
        prepared=changed_k,
    )
    np.testing.assert_allclose(
        changed_k.native["log_power"].reshape(reference_k.shape),
        reference_k,
        rtol=0.0,
        atol=2.0e-6,
    )


def test_weights_reject_object_construction_and_other_types():
    """The direct weight loader accepts data values without object constructors."""
    object_pickle = io.BytesIO(pickle.dumps(len))
    with pytest.raises(pickle.UnpicklingError, match="cannot load a Python object"):
        _PlainWeightsUnpickler(object_pickle).load()
    with pytest.raises(ValueError, match="plain Python values"):
        _require_plain_weights({"invalid": (1.0,)})


def test_invalid_boxes_and_neutrino_weight_are_refused():
    """The prepared route rejects trained-box and cold-amplitude violations."""
    tables, parameters, metadata = response_inputs(0.00065)
    producer = BaccoFeedback(BaccoSettings(nz=4, nk=7, nu=4, nv=4, boost=1))
    invalid = dict(parameters, M_c_baccoemu=30.0)
    with pytest.raises(ValueError, match="outside"):
        producer.prepare(invalid, tables, metadata)
    tables["p_linear_nu"] = tables["p_nonlinear"] * 1.0e8
    with pytest.raises(ValueError, match="nonnegative cold amplitude"):
        producer.prepare(parameters, tables, metadata)
