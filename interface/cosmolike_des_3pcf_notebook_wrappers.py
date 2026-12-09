"""Notebook wrappers for the des_3pcf Cosmolike interface.

The observables of this project are the shear two-point correlation
functions xi_+ and xi_-, the third-order aperture-mass statistic Map3,
the joint data vector that holds both, and its chi2. This module computes
them at any parameter point, so a notebook imports them instead of
redefining them (EXAMPLE_IA_COMPONENTS does):

    import cosmolike_des_3pcf_notebook_wrappers as nw
    nw.configure()                      # EXAMPLE_EVALUATE3.yaml, one thread
    theta, xi_plus, xi_minus = nw.xi()  # at the project fiducial
    radii, triplets, map3 = nw.map3(As_1e9=2.0)
    nw.get_chi2(omegam=0.31)

Every value comes from the project's Cobaya likelihood: configure() builds
the Cobaya model of a numbered EXAMPLE yaml once (CAMB, the BiHalofit
matter bispectrum, the joint likelihood des_3pcf.joint_shear), and every
call evaluates that model at the requested point. Nothing here computes
physics on its own; to change the theory (for example to add baryonic
feedback), call configure() with the changed yaml blocks.

Use these functions wherever a notebook needs the observables at a few
parameter points: plotting a prediction against the measurement, accuracy
and component checks, or the model evaluations behind Fisher derivatives.
A sampling run does not come through here; it runs the same yaml with
cobaya-run.

Three facts about the module state and its defaults:

- The Cobaya model lives in this module (one at a time). configure()
  replaces it; every observable function evaluates it from scratch at
  its point (Cobaya's cache is bypassed), so no call depends on which
  function ran before it.
- A parameter left out of a call takes the value of the configured
  yaml's own fiducial point (its sampler.evaluate.override), read by
  configure() each time it builds a model. So nw.configure(yaml=
  "EXAMPLE_EVALUATE4.yaml") followed by nw.map3() evaluates the TATT
  fiducial, not the NLA one, and an edited yaml takes effect at the next
  configure(), without restarting the kernel.
- The constants below (omegam, As_1e9, A1_FID, M_FID, ...) hold the
  project fiducial point of EXAMPLE_EVALUATE3.yaml (case 3), for notebooks
  that quote it; the functions do not read them.

Parameter names follow the lsst_y1 wrappers: omegam, omegab, H0, ns and
As_1e9 = 10^9 A_s (sigma8 is derived); A1 = [a1, eta1] and A2 = [a2,
eta2] are the tidal-alignment and tidal-torquing amplitudes and redshift
slopes of the TATT intrinsic-alignment model, BTA its density weighting
(the optional velocity-shear amplitude has no argument of its own: a yaml
that samples DES_CT_1 takes it as the keyword DES_CT_1=...);
M = [m_1..m_4] the multiplicative shear calibrations and
shear_photoz_bias = [dz_1..dz_4] the source photo-z shifts. In the
yamls these are the DES_ nuisance parameters of the des_y3 project
(DES_A1_1, DES_A1_2, DES_A2_1, DES_A2_2, DES_BTA_1, DES_M<i>,
DES_DZ_S<i>).
"""

from pathlib import Path

import numpy as np
from cobaya.model import get_model
from cobaya.yaml import yaml_load_file


# ----------------------------------------------------------------------
# Paths and the compiled interface.
# ----------------------------------------------------------------------
# PROJECT = projects/des_3pcf; COCOA = the Cocoa root.
PROJECT = Path(__file__).resolve().parents[1]
COCOA = PROJECT.parents[1]

# ci = the compiled cosmolike library of this project; the notebook puts
# interface/ on sys.path before importing this file, and the likelihood
# imports the same module, so both share one extension and its state.
import cosmolike_des_3pcf_interface as ci

# Cobaya's name of the joint xi/Map3 likelihood in the example yamls.
LIKELIHOOD = "des_3pcf.joint_shear"

# Radians to arcminutes.
RADIAN_TO_ARCMIN = 180.0 * 60.0 / np.pi


# ----------------------------------------------------------------------
# The project fiducial point (EXAMPLE_EVALUATE3.yaml, sampler.evaluate).
# ----------------------------------------------------------------------
_FIDUCIAL = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE3.yaml"))
_OVERRIDE = _FIDUCIAL["sampler"]["evaluate"]["override"]

omegam = _OVERRIDE["omegam"]
omegab = _OVERRIDE["omegab"]
H0 = _OVERRIDE["H0"]
ns = _OVERRIDE["ns"]
As_1e9 = _OVERRIDE["As_1e9"]

# NLA at the fiducial: a2, eta2 and bta are fixed to zero in the yaml.
A1_FID = [_OVERRIDE["DES_A1_1"], _OVERRIDE["DES_A1_2"]]
A2_FID = [_FIDUCIAL["params"]["DES_A2_1"], _FIDUCIAL["params"]["DES_A2_2"]]
BTA_FID = _FIDUCIAL["params"]["DES_BTA_1"]
M_FID = [_OVERRIDE[f"DES_M{i}"] for i in range(1, 5)]
SHEAR_PHOTOZ_FID = [_OVERRIDE[f"DES_DZ_S{i}"] for i in range(1, 5)]


# ----------------------------------------------------------------------
# The configured Cobaya model (one at a time).
# ----------------------------------------------------------------------
_STATE = {"model": None, "yaml": None, "fiducial": {}}


def configure(
    yaml="EXAMPLE_EVALUATE3.yaml",  # numbered EXAMPLE yaml (3 = NLA, 4 = TATT)
    likelihood=None,                # keys replacing the yaml's joint_shear settings
    theory=None,                    # {name: options} theory blocks; None options removes
    params=None,                    # parameter entries to add or replace (yaml form)
    threads=1,                      # OpenMP workers of the compiled projection
):
    """Build the Cobaya model that every observable function evaluates.

    Call it once at the top of a notebook, and again whenever the theory
    or the dataset changes (it replaces the previous model).

    Arguments:
      yaml = a numbered example yaml of this project (EXAMPLE_EVALUATE3 is
        NLA, EXAMPLE_EVALUATE4 TATT; see the README for the others).
      likelihood = keys that replace the yaml's des_3pcf.joint_shear
        settings, for example {"data_file": "des_y3_xi3_sim.dataset",
        "external_baryon_suppression": True}.
      theory = theory blocks to add or replace, {name: options}; None as
        options removes a block (for example {"bfmt": {...}} for baryonic
        feedback on the two-point rows).
      params = parameter entries to add or replace, in yaml form (a fixed
        number, or a dict with a prior), for example the parameters of an
        added theory block.
      threads = OpenMP workers of the compiled projection (the
        likelihood's omp_threads yaml key); the BLAS worker count is
        separate and belongs to the notebook's setup cell.
    Side effects:
      closes the previous model and builds the new one (CAMB and the
      theory blocks initialize; no point is evaluated yet).
    """
    info = yaml_load_file(str(PROJECT / yaml))
    # The yaml's own fiducial point fills every parameter a call leaves
    # out (an MCMC yaml has no evaluate block: then every sampled
    # parameter must be passed).
    fiducial = dict(info.get("sampler", {}).get("evaluate", {}).get("override", {}))
    info.pop("sampler", None)
    info.pop("output", None)

    # The yaml's paths are relative to Cocoa/; give CAMB an absolute one
    # so the notebook may run from any working directory.
    if "camb" in info["theory"]:
        info["theory"]["camb"]["path"] = str(COCOA / "external_modules/code/CAMB")

    info["likelihood"][LIKELIHOOD].update(likelihood or {})
    info["likelihood"][LIKELIHOOD]["omp_threads"] = threads
    for name, options in (theory or {}).items():
        if options is None:
            info["theory"].pop(name, None)
        else:
            info["theory"][name] = options
    info["params"].update(params or {})

    if _STATE["model"] is not None:
        _STATE["model"].close()
    # Forget the previous model before building the next one. Cosmolike's
    # data, covariance and tables are process-global: a build that fails
    # part-way may already have replaced them, and the old Python model
    # would then no longer match the native state. After a failure every
    # observable call raises until configure() succeeds.
    _STATE.update(
        model=None,
        yaml=None,
        fiducial={},
    )
    _STATE["model"] = get_model(info_or_yaml_or_file=info)
    _STATE["yaml"] = yaml
    _STATE["fiducial"] = fiducial


def _point(
    omegam,             # total matter density today, Omega_m, or None
    omegab,             # baryon density today, Omega_b, or None
    H0,                 # Hubble constant today [km/s/Mpc], or None
    ns,                 # primordial spectral index, n_s, or None
    As_1e9,             # 10^9 A_s, primordial amplitude, or None
    A1,                 # TATT [a1, eta1]: amplitude, z slope, or None
    A2,                 # TATT [a2, eta2] (tidal torquing), or None
    BTA,                # TATT density weighting b_TA, or None
    shear_photoz_bias,  # source photo-z shifts [dz_1..dz_4], or None
    M,                  # shear calibrations [m_1..m_4], or None
    extra,              # {name: value} of added theory blocks' parameters
):
    """Translate the wrapper arguments into the Cobaya point of the model.

    A Cobaya point is the {sampled parameter name: value} dictionary that
    logposterior evaluates. Only the sampled parameters of the configured
    model enter the point.
    A parameter the yaml fixes must be requested at its fixed value: a
    different value raises, because the model could not honour it. An
    argument left as None takes the configured yaml's fiducial value.

    Arguments:
      the shared parameters of every observable function (the module
      docstring defines them), each a value or None, plus extra = the
      {name: value} keyword parameters of added theory blocks.
    Returns:
      dict {sampled parameter name: float}, ready for logposterior.
    Raises:
      ValueError before any evaluation: no configured model, an unknown
      extra name, a fixed parameter requested at another value, or a
      sampled parameter with neither a value nor a fiducial.
    """
    model = _STATE["model"]
    if model is None:
        raise ValueError("Call nw.configure() before computing an observable.")

    # The arguments the call gave; None means "the configured yaml's
    # fiducial value", filled in below for the sampled parameters.
    given = {
        "omegam": omegam,
        "omegab": omegab,
        "H0": H0,
        "ns": ns,
        "As_1e9": As_1e9,
        "DES_A1_1": None if A1 is None else A1[0],
        "DES_A1_2": None if A1 is None else A1[1],
        "DES_A2_1": None if A2 is None else A2[0],
        "DES_A2_2": None if A2 is None else A2[1],
        "DES_BTA_1": BTA,
    }
    for index in range(4):
        given[f"DES_M{index + 1}"] = None if M is None else M[index]
        given[f"DES_DZ_S{index + 1}"] = (
            None if shear_photoz_bias is None else shear_photoz_bias[index])
    # requested = the arguments the call actually gave: the dictionary
    # comprehension copies each (name, value) pair of given and its "if"
    # clause drops the None entries; extra then adds the keyword
    # parameters of added theory blocks.
    requested = {name: value for name, value in given.items() if value is not None}
    requested.update(extra)

    # Split the request along the model's own classification: a sampled
    # parameter is forwarded, a fixed one is accepted only at its yaml
    # value. A standard argument the yaml does not carry is dropped (it
    # keeps the same call working across the numbered yamls), but an extra
    # keyword the model does not know is a typo or a missing theory block,
    # so it raises instead of silently leaving the point unchanged.
    sampled = model.parameterization.sampled_params()
    fixed = model.parameterization.constant_params()
    unknown = [name for name in extra if name not in sampled and name not in fixed]
    if unknown:
        raise ValueError(
            f"{_STATE['yaml']} has no parameter {unknown}; check the name, "
            "or configure the theory block that defines it.",
        )
    point = {}
    for name, value in requested.items():
        if name in sampled:
            point[name] = float(value)
        elif name in fixed and float(value) != float(fixed[name]):
            raise ValueError(
                f"{name} = {value}, but {_STATE['yaml']} fixes it to "
                f"{fixed[name]}; configure a yaml that samples {name}.",
            )
    for name in sampled:
        if name not in point and name in _STATE["fiducial"]:
            point[name] = float(_STATE["fiducial"][name])
    missing = [name for name in sampled if name not in point]
    if missing:
        raise ValueError(
            f"No value for the sampled parameters {missing}; "
            "pass them as keyword arguments.",
        )
    return point


def _evaluate(point):
    """Evaluate the configured model at one point; return its likelihood.

    Every observable function funnels through here. cached=False forces
    Cobaya to call the likelihood even at a point it has already seen:
    served from Cobaya's state cache, logp would not run, and the
    likelihood's last_datavector would still hold the previous point's
    prediction.

    Returns:
      the des_3pcf.joint_shear likelihood component, whose rows and
      last_datavector attributes the caller reads.
    Raises:
      ValueError when the posterior is not finite (the theory or the
      likelihood rejected the point).
    """
    model = _STATE["model"]
    posterior = model.logposterior(params_values=point, cached=False)
    if not np.isfinite(posterior.logpost):
        raise ValueError(
            f"The model returned logpost = {posterior.logpost} "
            f"at {point}.",
        )
    return model.likelihood[LIKELIHOOD]


def datavector(
    omegam=None,             # total matter density today, Omega_m; None = fiducial
    omegab=None,             # baryon density today, Omega_b; None = fiducial
    H0=None,                 # Hubble constant today [km/s/Mpc]; None = fiducial
    ns=None,                 # primordial spectral index, n_s; None = fiducial
    As_1e9=None,             # 10^9 A_s, primordial amplitude; None = fiducial
    A1=None,                 # TATT [a1, eta1]: amplitude, z slope; None = fiducial
    A2=None,                 # TATT [a2, eta2] (tidal torquing); None = fiducial
    BTA=None,                # TATT density weighting b_TA; None = fiducial
    shear_photoz_bias=None,  # source photo-z shifts [dz_1..dz_4]; None = fiducial
    M=None,                  # shear calibrations [m_1..m_4]; None = fiducial
    **extra,                 # {name: value} of added theory blocks' parameters
):
    """Compute the joint xi_+, xi_- and Map3 data vector in measured order.

    This is the prediction the likelihood scores, one entry per dataset
    row, in the dataset's own row order (the xi_+ block, then xi_-, then
    Map3). Use it when the whole vector is needed at once, for example
    for Fisher derivatives or for residuals against the measured values;
    xi() and map3() return the same numbers arranged on their angular
    grids.

    Arguments:
      omegam, omegab, H0, ns, As_1e9 = cosmology (As_1e9 = 10^9 A_s); A1, A2, BTA = TATT
        amplitudes (module docstring); shear_photoz_bias, M = the four
        source photo-z shifts and shear calibrations; extra = parameters
        of added theory blocks (configure(params=...)).
    Returns:
      (labels, values): labels = [ndata] row names built by the survey
        reader from each row's identity: the kind (xip, xim or map3),
        the zero-based source bins (third entry -1 for a xi row, which
        has only a source pair) and the angles in radians written as
        exact hexadecimal floats, joined with colons. values = [ndata]
        dimensionless predictions in the same order. With
        external_baryon_suppression the Map3 entries are NaN (the
        likelihood refuses them for a power-only feedback model).
    """
    likelihood = _evaluate(
        _point(
            omegam,
            omegab,
            H0,
            ns,
            As_1e9,
            A1,
            A2,
            BTA,
            shear_photoz_bias,
            M,
            extra,
        ),
    )
    return (np.array(likelihood.rows.labels, copy=True),
            np.array(likelihood.last_datavector, copy=True))


def xi(
    omegam=None,             # total matter density today, Omega_m; None = fiducial
    omegab=None,             # baryon density today, Omega_b; None = fiducial
    H0=None,                 # Hubble constant today [km/s/Mpc]; None = fiducial
    ns=None,                 # primordial spectral index, n_s; None = fiducial
    As_1e9=None,             # 10^9 A_s, primordial amplitude; None = fiducial
    A1=None,                 # TATT [a1, eta1]: amplitude, z slope; None = fiducial
    A2=None,                 # TATT [a2, eta2] (tidal torquing); None = fiducial
    BTA=None,                # TATT density weighting b_TA; None = fiducial
    shear_photoz_bias=None,  # source photo-z shifts [dz_1..dz_4]; None = fiducial
    M=None,                  # shear calibrations [m_1..m_4]; None = fiducial
    **extra,                 # {name: value} of added theory blocks' parameters
):
    """Compute the binned shear correlation functions xi_+ and xi_-.

    Use it to plot or compare the two-point part of the prediction: the
    values are the xi entries of datavector() arranged on the dataset's
    angular grid, one [nsource, nsource] table of source-bin pairs per
    angular bin. The angular bins are the dataset's measured bins (their
    edges come from its two-point file), and each value is averaged over
    its bin as the measurement is.

    Arguments:
      as in datavector.
    Returns:
      (theta, xi_plus, xi_minus): theta = [ntheta] bin centres in arcmin;
        xi_plus, xi_minus = [ntheta, nsource, nsource], dimensionless,
        both bin orderings filled; NaN where the dataset has no row.
    """
    likelihood = _evaluate(
        _point(
            omegam,
            omegab,
            H0,
            ns,
            As_1e9,
            A1,
            A2,
            BTA,
            shear_photoz_bias,
            M,
            extra,
        ),
    )
    rows = likelihood.rows
    values = likelihood.last_datavector

    # The common angular grid: a xi row stores (lower edge, upper edge,
    # centre) in its angles columns, so column 2 of the non-Map3 rows
    # holds the bin centres, and np.unique sorts and deduplicates them.
    theta = np.unique(rows.angles["map3" != rows.kind, 2])

    nsource = likelihood.source_ntomo
    result = {}
    for kind in ("xip", "xim"):
        # One [ntheta, nsource, nsource] table per kind; NaN marks the
        # entries for which the dataset has no row.
        table = np.full((theta.size, nsource, nsource), np.nan)
        for row in np.flatnonzero(rows.kind == kind):
            # searchsorted locates the row's centre on the sorted grid;
            # the match is exact, because the grid was built from these
            # same values.
            itheta = np.searchsorted(theta, rows.angles[row, 2])
            i, j = rows.bins[row, 0], rows.bins[row, 1]
            # xi is symmetric in the source pair and the dataset stores
            # each pair once, so one row fills both orderings.
            table[itheta, i, j] = values[row]
            table[itheta, j, i] = values[row]
        result[kind] = table
    return theta * RADIAN_TO_ARCMIN, result["xip"], result["xim"]


def map3(
    omegam=None,             # total matter density today, Omega_m; None = fiducial
    omegab=None,             # baryon density today, Omega_b; None = fiducial
    H0=None,                 # Hubble constant today [km/s/Mpc]; None = fiducial
    ns=None,                 # primordial spectral index, n_s; None = fiducial
    As_1e9=None,             # 10^9 A_s, primordial amplitude; None = fiducial
    A1=None,                 # TATT [a1, eta1]: amplitude, z slope; None = fiducial
    A2=None,                 # TATT [a2, eta2] (tidal torquing); None = fiducial
    BTA=None,                # TATT density weighting b_TA; None = fiducial
    shear_photoz_bias=None,  # source photo-z shifts [dz_1..dz_4]; None = fiducial
    M=None,                  # shear calibrations [m_1..m_4]; None = fiducial
    **extra,                 # {name: value} of added theory blocks' parameters
):
    """Compute the third-order aperture-mass statistic Map3.

    Use it to plot or compare the three-point part of the prediction:
    the values are the Map3 entries of datavector() arranged on the
    dataset's grid of filter radii and source triplets.

    Map3 is the third moment of the aperture mass, the shear field
    filtered by a compensated filter of radius R; the dataset uses equal
    radii on the three legs. Like the measurement, it is built from the
    shear three-point function binned in side-angle-side (SAS) form: two
    triangle side lengths and the opening angle between them, each in a
    finite bin, so the prediction integrates over the same bins as the
    measurement (the finite-SAS estimator).

    Arguments:
      as in datavector.
    Returns:
      (radii, triplets, values): radii = [nradius] filter radii in arcmin;
        triplets = [ntriplet, 3] zero-based source bins, in dataset order;
        values = [nradius, ntriplet], dimensionless.
    Raises:
      ValueError if a Map3 row has unequal radii (use datavector).
    """
    likelihood = _evaluate(
        _point(
            omegam,
            omegab,
            H0,
            ns,
            As_1e9,
            A1,
            A2,
            BTA,
            shear_photoz_bias,
            M,
            extra,
        ),
    )
    rows = likelihood.rows
    selected = np.flatnonzero("map3" == rows.kind)
    angles = rows.angles[selected]

    # The [nradius, ntriplet] layout below assumes one radius per row; a
    # row whose three legs differ has no place on that grid, so it is
    # refused rather than silently dropped.
    if np.any(angles[:, 1] != angles[:, 0]) or np.any(angles[:, 2] != angles[:, 0]):
        raise ValueError(
            "Some Map3 rows have unequal radii; read them with "
            "nw.datavector().",
        )
    radii = np.unique(angles[:, 0])

    # Collect the source triplets in first-appearance (dataset) order;
    # np.unique would sort them and silently permute the value columns.
    triplets = []
    for row in selected:
        triplet = tuple(int(b) for b in rows.bins[row])
        if triplet not in triplets:
            triplets.append(triplet)

    # Fill the grid; searchsorted is an exact match, as in xi(), and NaN
    # marks a radius/triplet pair without a dataset row.
    values = np.full((radii.size, len(triplets)), np.nan)
    for row in selected:
        iradius = np.searchsorted(radii, rows.angles[row, 0])
        itriplet = triplets.index(tuple(int(b) for b in rows.bins[row]))
        values[iradius, itriplet] = likelihood.last_datavector[row]
    return radii * RADIAN_TO_ARCMIN, np.array(triplets, dtype=np.int32), values


def get_chi2(
    omegam=None,             # total matter density today, Omega_m; None = fiducial
    omegab=None,             # baryon density today, Omega_b; None = fiducial
    H0=None,                 # Hubble constant today [km/s/Mpc]; None = fiducial
    ns=None,                 # primordial spectral index, n_s; None = fiducial
    As_1e9=None,             # 10^9 A_s, primordial amplitude; None = fiducial
    A1=None,                 # TATT [a1, eta1]: amplitude, z slope; None = fiducial
    A2=None,                 # TATT [a2, eta2] (tidal torquing); None = fiducial
    BTA=None,                # TATT density weighting b_TA; None = fiducial
    shear_photoz_bias=None,  # source photo-z shifts [dz_1..dz_4]; None = fiducial
    M=None,                  # shear calibrations [m_1..m_4]; None = fiducial
    **extra,                 # {name: value} of added theory blocks' parameters
):
    """Compute chi2 of the configured dataset at one parameter point.

    chi2 = (d - t)^T C^-1 (d - t) over the rows the dataset's mask keeps,
    with d the measurement, t the prediction and C the dataset's
    covariance. The measurement, covariance and mask were loaded into
    the compiled interface when configure() built the likelihood, so the
    native call below only has to score the prediction against them.

    Arguments:
      as in datavector.
    Returns:
      chi2 as a float.
    """
    likelihood = _evaluate(
        _point(
            omegam,
            omegab,
            H0,
            ns,
            As_1e9,
            A1,
            A2,
            BTA,
            shear_photoz_bias,
            M,
            extra,
        ),
    )
    return float(ci.compute_joint_chi2(prediction=likelihood.last_datavector))


def map3_components(
    triplets,                # [ntriplet, 3] zero-based source bins
    velocity_shear=None,     # C_t in units of C_1; None = the model's DES_CT_1
    omegam=None,             # total matter density today, Omega_m; None = fiducial
    omegab=None,             # baryon density today, Omega_b; None = fiducial
    H0=None,                 # Hubble constant today [km/s/Mpc]; None = fiducial
    ns=None,                 # primordial spectral index, n_s; None = fiducial
    As_1e9=None,             # 10^9 A_s, primordial amplitude; None = fiducial
    A1=None,                 # TATT [a1, eta1]: amplitude, z slope; None = fiducial
    A2=None,                 # TATT [a2, eta2] (tidal torquing); None = fiducial
    BTA=None,                # TATT density weighting b_TA; None = fiducial
    shear_photoz_bias=None,  # source photo-z shifts [dz_1..dz_4]; None = fiducial
    M=None,                  # shear calibrations [m_1..m_4]; None = fiducial
    **extra,                 # {name: value} of added theory blocks' parameters
):
    """Split the Map3 rows of chosen source triplets into IA operators.

    Use it to see which intrinsic-alignment term drives a Map3 prediction
    or its change with a parameter. The Map3 of a source triplet is a sum
    of five operators (gravity-only lensing; the tidal-alignment, density-
    weighted and tidal-torquing IA terms; the velocity-shear term) times
    eight placements, which say which of the three legs carry an
    intrinsic shape (GGG = all three lensed, ..., III = all three
    intrinsic). Configure a TATT yaml (EXAMPLE_EVALUATE4) so every IA
    operator has a nonzero amplitude.

    The projection is repeated once per operator and placement, so this
    builds a second aperture plan restricted to the requested rows, with
    the same settings as the likelihood; each row keeps the value it has
    in the full plan, which "prediction" lets the caller check.

    Arguments:
      triplets = [ntriplet, 3] zero-based source bins; [0, 2, 3] is the
        triplet labelled 134.
      velocity_shear = the velocity-shear amplitude C_t in units of the
        linear tidal-alignment coefficient C_1, for this decomposition
        only; None takes the configured model's own DES_CT_1 (0 in the
        numbered examples as shipped); the rest as in datavector.
    Returns:
      dictionary with
        components = "operators" (5 names), "placements" (8 names),
          "values" [5, 8, nrow], "total" [nrow] (computed separately) and
          "closure" [nrow] (sum of values minus total);
        rows = the selected SurveyRows (labels, bins, radii in radians);
        indices = their positions in the joint data vector;
        prediction = the likelihood's own Map3 rows there (at the
          model's DES_CT_1, whatever velocity_shear is);
        ia = the IA record passed to the Map3 model (its a2, bta and
          ct are twice the sampled amplitudes; see set_source_related).
    Raises:
      ValueError for a triplet with no Map3 row or a non-finite
      velocity_shear.
    """
    likelihood = _evaluate(
        _point(
            omegam,
            omegab,
            H0,
            ns,
            As_1e9,
            A1,
            A2,
            BTA,
            shear_photoz_bias,
            M,
            extra,
        ),
    )
    requested = np.asarray(triplets)
    # dtype.kind is numpy's one-letter type-class code: "i" = signed and
    # "u" = unsigned integers. A float array is refused, because a
    # fractional source bin has no meaning and silent truncation could
    # select the wrong rows.
    if (2 != requested.ndim or 3 != requested.shape[1]
            or requested.dtype.kind not in "iu"):
        raise ValueError(
            f"triplets has shape {requested.shape} and dtype {requested.dtype}; "
            "supply an integer array of shape [ntriplet, 3].",
        )
    if velocity_shear is None:
        velocity_shear = likelihood.velocity_shear
    if not np.isfinite(velocity_shear):
        raise ValueError(f"velocity_shear = {velocity_shear}; supply a finite number.")

    # ------------------------------------------------------------------
    # The Map3 rows whose bin triplet matches a requested one, in the
    # likelihood's row order.
    # ------------------------------------------------------------------
    rows = likelihood.rows
    selected = np.zeros(shape=rows.values.size, dtype=bool)
    for triplet in requested:
        match = ("map3" == rows.kind) & np.all(rows.bins == triplet, axis=1)
        if not np.any(match):
            raise ValueError(
                f"No Map3 row has the source triplet {triplet}; the bins run "
                f"from 0 to {likelihood.source_ntomo - 1}.",
            )
        selected |= match
    indices = np.flatnonzero(selected)
    # rows is rebound to a new record holding only the selected rows, in
    # data-vector order; the likelihood's full table is left untouched.
    rows = rows.select(indices=indices)

    # ------------------------------------------------------------------
    # The aperture plan of those rows, with the likelihood's settings: the
    # side bins are the likelihood's own (the measurement's bins after its
    # scale cut, lower edges in radians, log width dlnt) and the opening
    # angle phi takes the centres of phi_bins equal cells of [0, pi].
    # ------------------------------------------------------------------
    dphi = np.pi / likelihood.phi_bins
    plan = ci.production.TransformPlan.for_aperture(
        bins=np.ascontiguousarray(a=rows.bins, dtype=np.int32),
        filters=np.ascontiguousarray(a=rows.angles),
        theta_lower=likelihood.theta_lower,
        phi=(np.arange(likelihood.phi_bins) + 0.5) * dphi,
        dlnt=likelihood.dlnt,
        dphi=dphi,
        ell_min=likelihood.map_ell_min,
        ell_max=likelihood.map_ell_max,
        minimum_size=likelihood.minimum_fft_size,
        lmax=likelihood.map_lmax,
        mmax=likelihood.map_mmax,
        nmu=likelihood.map_nmu,
        transform_options=likelihood.transform_options,
        projection_mode="prepared",
        projection_settings=likelihood.projection_settings,
        projection_batch_size=likelihood.projection_batch_size,
        accuracy=likelihood.accuracy,
    )

    # ------------------------------------------------------------------
    # The decomposition: a copy of the likelihood's IA record with the
    # requested velocity shear (ct_mode = 0 means C_t = C_1 * ct). The
    # record holds twice the amplitude, as the likelihood enters it (see
    # the IA record in set_source_related for the reason).
    # ------------------------------------------------------------------
    ia = dict(
        likelihood.ia,
        ct=2.0 * float(velocity_shear),
        ct_mode=0,
    )
    # This projection runs outside the likelihood's own evaluation path,
    # so the OpenMP worker count is set here to the likelihood's value.
    ci.set_omp_threads(n=likelihood.omp_threads)
    components = plan.aperture_components(
        model=likelihood.model,
        ia=ia,
        calibration=likelihood.calibration,
    )
    return {
        "components": components,
        "rows": rows,
        "indices": indices,
        "prediction": np.array(likelihood.last_datavector[indices], copy=True),
        "ia": ia,
    }
