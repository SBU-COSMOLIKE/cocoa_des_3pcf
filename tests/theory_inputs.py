"""Explicit small theory tables for projection integration tests.

Counts here exercise ownership and projection, not DES sampling accuracy.
The equation tests separately compare BiHalofit with frozen native and
upstream results. This helper never replaces a compiled function.
"""

import numpy as np

from theory.bihalofit.model import bispectrum_axes, prepare_reference_bispectrum
from theory.bihalofit.variance import reference_matter_fraction


def owned_tables(tables):
    """Copy a theory-table dictionary before handing it to C.

    Arrays become C-contiguous float64 copies and numbers become floats,
    so a test that edits its own tables afterwards cannot reach the
    arrays a model received. Shapes and domains are not checked here:
    the C++ constructor checks them.

    Arguments:
      tables = dictionary of power, background and source arrays.
    Returns:
      a new dictionary with the same keys.
    """
    result = {}
    for name, value in tables.items():
        if isinstance(value, np.ndarray):
            result[name] = np.array(
                value,
                dtype=np.float64,
                order="C",
                copy=True,
            )
        elif isinstance(value, (
            int,
            float,
            np.integer,
            np.floating,
        )):
            result[name] = float(value)
        else:
            result[name] = value
    return result


def prepared_physics_model(
    compiled,  # this project's imported extension module
    tables,  # input power, background and source tables for the model
    **settings,  # numerical settings used to prepare this calculation
):
    """Prepare theory inputs explicitly before invoking the native factory.

    The steps are the ones a theory producer performs before the C model
    is built: resolve the accuracy controls (global and per-stage
    multipliers) into node counts, copy the tables, add the matter
    fraction Omega_m(z) when it is missing, prepare a small reference
    bispectrum on (4, 6, 5, 4) axes, and pass everything to physics_model.

    Arguments:
      compiled = this project's imported extension module.
      tables   = power, background and source arrays in h-based units, for example
                 toy_inputs.toy_tables()[0].
      settings = fit_nz sets the Python fit grid. The remaining keywords
                 configure physics_model (accuracy, kernel_nz, table_boost, ...).
    Returns:
      the constructed physics model, as physics_model returns it.
    """
    controls = compiled.init_3pcf_accuracy(value=settings.get("accuracy"))
    # The toy fit uses a closed redshift grid. The global sampling
    # factor scales its intervals, independently of native projection.
    fit_nz = settings.pop("fit_nz", 33)
    if int(fit_nz) != fit_nz or 4 > fit_nz:
        raise ValueError("fit_nz must be an integer of at least four.")
    fit_nz = int(np.ceil((fit_nz - 1) * controls["accuracy_boost"] + 1))
    resolved = compiled.accuracy_model_settings(
        accuracy=controls,
        kernel_nz=settings.get("kernel_nz", 101),
        table_boost=settings.get("table_boost", 8),
    )
    tables = owned_tables(tables=tables)
    if "omega_m_z" not in tables:
        tables["omega_m_z"] = reference_matter_fraction(
            tables=tables,
            redshift=tables["z"],
        )
    axes = bispectrum_axes(zmax=tables["z"][-1], counts=(
        4,
        6,
        5,
        4,
    ))
    prepared, baseline = prepare_reference_bispectrum(
        tables=tables,
        axes=axes,
        fit_nz=fit_nz,
        table_boost=resolved["table_boost"],
        source_readers=settings.get("source_readers", False),
    )
    return physics_model(
        compiled=compiled,
        tables=prepared,
        baseline=baseline["native"],
        **settings,
    )


def physics_model(
    compiled,  # this project's imported extension module
    tables,  # power, background and source arrays in h-based units
    kernel_nz=101,  # source-window interpolation node count used by fastnc's baseline
    source_readers=False,  # explicit upstream spline readers for reference comparisons
    table_boost=8,  # dense uniform-table refinement for production linear readers
    accuracy=None,  # dictionary of global and stage-specific multipliers
    adapter="production",  # production or notebook; both own the resolved input copies
    feedback=None,  # paired total-matter feedback responses, when supplied
    pixel_window=None,  # optional W(ell) at consecutive integers starting at zero
    baseline=None,  # bispectrum arrays and interpolation settings for the baseline
    variance=None,  # accepted for caller compatibility and unused by this constructor
):
    """Construct the owned C model after validating its physical input arrays.

    Arguments:
      compiled       = this project's imported extension module.
      tables         = power, background and source arrays in h-based units.
      feedback       = optional immutable FeedbackPair with paired total-matter
                       responses; the IA dictionary selects its common amplitude.
      pixel_window   = optional W(ell) at consecutive integers starting at zero.
                       Three-point angular observables use one W per leg. Raw
                       projected bispectra and ordinary xi retain their declared
                       unsmoothed convention.
      baseline       = required dictionary of bispectrum arrays and interpolation
                       settings. It also needs tables['omega_m_z'] from the same
                       background provider. This factory does not regenerate B when C
                       sampling changes; use the theory producer to refine theory and
                       projection together.
      variance       = accepted and unused; smoothing inputs belong to the theory
                       producer and are not passed into the projection model.

      kernel_nz      = source-window interpolation node count used by fastnc's
                       baseline.
      source_readers = explicit upstream spline readers for reference comparisons.
      table_boost    = dense uniform-table refinement for production linear readers.
      accuracy       = dictionary of global and stage-specific multipliers.
      adapter        = production or notebook; both own the resolved input copies.
    Returns:
      production.PhysicsModel, owning copies of its prepared physical state.
    Raises:
      ValueError for invalid physical table shapes or domains.
    """
    checked = owned_tables(tables=tables)
    if 4 > checked["k"].size or 4 > checked["z"].size:
        raise ValueError(
            "Physical-model spline preparation requires at least four k/z nodes.",
        )
    if 4 > checked.get("source_z", checked["z"]).size:
        raise ValueError(
            "Physical-model source preparation requires at least four nodes.",
        )
    if int(kernel_nz) != kernel_nz or 4 > kernel_nz:
        raise ValueError("kernel_nz must be an integer of at least four.")
    if 1.0e-8 < abs(checked["omega_m"] + checked["omega_de"] - 1.0):
        raise ValueError(
            "The projected physical model requires a spatially flat background.",
        )
    controls = compiled.init_3pcf_accuracy(value=accuracy)
    settings = compiled.accuracy_model_settings(
        accuracy=controls,
        kernel_nz=kernel_nz,
        table_boost=table_boost,
    )
    if adapter not in ("production", "notebook"):
        raise ValueError("Physical adapter must be production or notebook.")
    if baseline is None:
        raise ValueError(
            "A theory-supplied baseline bispectrum is required. Prepare it with "
            "a matter-bispectrum theory producer before constructing the C model.",
        )
    response = {}
    if feedback is not None:
        response = dict(feedback.native)
        response["boost"] = compiled.accuracy_count(
            accuracy=controls,
            baseline=feedback.native["boost"],
            stage="feedback_table_boost",
        )
    if pixel_window is not None:
        pixel_window = np.array(
            pixel_window,
            dtype=np.float64,
            order="C",
            copy=True,
        )
    binding = getattr(compiled, adapter)
    return binding.PhysicsModelWithBispectrum(
        k=checked["k"],
        p_linear0=checked["p_linear0"],
        z=checked["z"],
        p_nonlinear=checked["p_nonlinear"],
        chi=checked["chi"],
        dz_dchi=checked["dz_dchi"],
        growth=checked["growth"],
        sources=checked["sources"],
        los_zmin=checked["los_zmin"],
        nlos=compiled.accuracy_los_count(
            accuracy=controls,
            count=checked["nlos"],
        ),
        omega_m=checked["omega_m"],
        sigma8=checked["sigma8"],
        source_z=checked.get("source_z"),
        omega_m_z=checked["omega_m_z"],
        baseline=baseline,
        kernel_nz=settings["kernel_nz"],
        table_boost=settings["table_boost"],
        source_readers=source_readers,
        feedback=response,
        pixel_window=pixel_window,
    )
