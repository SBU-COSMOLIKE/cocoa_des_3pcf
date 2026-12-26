"""Defines the Cobaya likelihood base class of the joint DES shear statistics.

Cobaya, the sampler framework, builds one likelihood object for each entry of
the likelihood block of a yaml file (here des_3pcf.joint_shear) and calls its
logp method at every sampled point. The subclass only names the probe; this
base class does all the work. The physics runs in the compiled cosmolike
library, imported below as ci (cosmolike_des_3pcf_interface, built from
interface/interface.cpp), plus its Python production layer ci.production for
the third-order aperture statistic.

Terms used in this file:
  data vector  = the 1D array of every measured statistic, in the measured row
                 order: the shear two-point correlation functions xi_+ and
                 xi_- (one entry per source-source bin pair and angular bin)
                 and the third-order aperture-mass moment Map3 (one entry per
                 source bin triple and aperture filter scale).
  rows         = the labeled row table of the data vector (one label, row
                 kind "xip"/"xim"/"map3", bin indices and angle per entry),
                 rebuilt by survey_rows from the .dataset geometry keys.
  mask         = one 0/1 flag per data-vector entry; entries flagged 0 (scale
                 cuts) are excluded from the chi2.
  .dataset     = small text file with one "key = value" line per setting, as
                 in lsst_y1: the ASCII data vector, covariance, mask and n(z)
                 files of data/ and the row geometry (source_ntomo, n_theta,
                 theta_min_arcmin, theta_max_arcmin, map3_radii_arcmin).
  compression  = an optional fixed matrix T that multiplies data and theory
                 (and the covariance by T on the left and T transpose on the
                 right) so the chi2 runs over a few linear modes instead of
                 every row; likelihood/compression.py trains and saves it.
  nuisance parameters = survey systematics sampled together with cosmology,
                 read from Cobaya with the DES_ prefix of the des_y3
                 project: photo-z shifts DES_DZ_S1..DES_DZ_S4, shear
                 calibrations DES_M1..DES_M4, and the intrinsic-alignment
                 slots DES_A1_1, DES_A1_2 (tidal-alignment amplitude and its
                 redshift exponent), DES_A2_1, DES_A2_2 (tidal torquing),
                 DES_BTA_1 (density weighting) and DES_CT_1 (velocity shear,
                 in units of the tidal-alignment coefficient; fixed to 0
                 unless a yaml changes it); likelihood/params_source.yaml
                 gives their defaults.

What happens at one sampled point (logp):
  get_datavector
    -> set_cosmo_related : P(k, z), growth, distances and the matter
                           bispectrum table from the provider to cosmolike
    -> set_source_related: source n(z) and nuisance parameters to cosmolike,
                           plus the Python-side Map3 physics model
    -> ci.shear_power_rows (+ ci.velocity_shear_power_rows when DES_CT_1
       is nonzero) + ci.production.xi_from_power: the xi rows
    -> map_engine.aperture_vector: the Map3 rows
  compute_logp: the native joint log-density of the full vector (the
                Gaussian, or the Percival finite-simulation density when
                the .dataset sets mock_count > 0)

The yaml theory blocks supply distances, growth, power and the matter
bispectrum. This class neither starts CAMB nor selects a matter-bispectrum
fitting formula.
"""

import hashlib
import json
import numbers
import os
from pathlib import Path
import sys

import numpy as np
from cobaya.likelihoods.base_classes import DataSetLikelihood
from getdist import IniFile

# PROJECT = projects/des_3pcf; CORE = the cosmolike core checkout. The two
# sys.path entries make the compiled interface (interface/) and
# cosmolike_notebook_utils importable without an installation step.
PROJECT = Path(__file__).resolve().parents[1]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(PROJECT / "interface"))
sys.path.insert(0, str(CORE))

# ci = the compiled cosmolike library of this project
# (interface/cosmolike_des_3pcf_interface.so, built with pybind11); every
# ci.<name> call runs C/C++ code and changes or reads cosmolike's global
# state. ci.production is its Python production layer (the Map3 transform
# plan and physics model built on the same compiled kernels).
import cosmolike_des_3pcf_interface as ci
# labels_match compares the row labels stored with a compression with the
# rows of this likelihood (likelihood/compression.py).
from .compression import labels_match
# The row geometry and the readers of the ASCII data vector, covariance
# and source n(z) come from likelihood/survey.py, imported relative to
# this package. (The name survey below is unrelated: it holds the
# nuisance-parameter prefix.)
from .survey import (
    ARCMIN_TO_RADIAN,
    read_covariance,
    read_sources,
    read_vector,
    reconstructed_sources,
    survey_rows,
)

# Prefix of every nuisance-parameter name this likelihood reads from Cobaya,
# e.g. DES_DZ_S1 (photo-z shift of source bin 1) or DES_M1 (shear
# calibration of source bin 1), as in the des_y3 project. It must match the
# names in params_source.yaml.
survey = "DES"

# Refinement of z_interp_2D that gives the 1D grid z_interp_1D (initialize).
Z_1D_REFINE = 8

_UNSUPPORTED_COBAYA_FEEDBACK_STAGES = (
    "feedback_z_boost",
    "feedback_k_boost",
    "feedback_u_boost",
    "feedback_v_boost",
)


def _resolve_omp_threads(configured, environment):
    """Resolve one process-wide OpenMP count before calling the C interface.

    OpenMP accepts a comma-separated count for nested levels. This likelihood
    uses the first level; validate the whole list so a malformed environment
    value cannot pass silently. An empty environment value means one thread.
    """
    if configured is None:
        raw = (environment or "").strip()
        if not raw:
            return 1
        counts = []
        for token in raw.split(","):
            token = token.strip()
            if not token.isascii() or not token.isdigit():
                raise ValueError("OMP_NUM_THREADS needs positive integer counts.")
            count = int(token)
            if count < 1 or count > 2**31 - 1:
                raise ValueError("OMP_NUM_THREADS needs positive integer counts.")
            counts.append(count)
        return counts[0]
    if type(configured) is not int or configured < 1 or configured > 2**31 - 1:
        raise ValueError("omp_threads must be a positive integer.")
    return configured


def _validate_ia_code(value):
    """Validate the YAML type and native C int range before initialization."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError("IA_code must be an integer (0 = C-FAST-PT).")
    if not -2**31 <= int(value) < 2**31:
        raise ValueError("IA_code must fit in a signed 32-bit integer.")


def _map3_model_inputs(inputs):
    """Save the small model inputs by value, or return None to build afresh.

    Cobaya can change IA or shear calibration while retaining cosmology
    and source shifts. With boost one, the table model owns an exact copy
    of ln B, so C compares that large array without a second Python copy.
    Fit curves and other arrays are saved by shape, dtype, and bytes:
    layout checks prevent invalid views from bypassing native validation.
    Only fit mode can cache a paired feedback response. Its large arrays
    enter by content digest, so a modified response invalidates the model.
    """
    native = inputs.get("baseline")
    if not isinstance(native, dict):
        return None
    fit_mode = "fit" == native.get("mode")
    feedback = inputs["feedback"]
    if not isinstance(feedback, dict):
        return None
    if feedback:
        if not fit_mode or set(feedback) != {
            "z", "logk", "logu", "v", "log_power", "log_bispectrum", "boost", "clamp",
        }:
            return None
        for name in ("z", "logk", "logu", "v", "log_power", "log_bispectrum"):
            value = feedback[name]
            if (type(value) is not np.ndarray or value.ndim != 1
                    or value.dtype != np.float64 or not value.flags.c_contiguous
                    or not value.flags.aligned):
                return None
    if fit_mode:
        required = {
            "mode", "z", "logk", "logu", "v", "boost", "clamp",
            "fit_z", "growth_z", "growth", "radius", "neff",
            "sigma8", "omega_m", "linear_logk", "linear_logp",
            "low_slope", "high_slope", "ns",
        }
        if set(native) != required:
            return None
        for name in (
            "z", "logk", "logu", "v", "fit_z", "growth_z",
            "growth", "radius", "neff", "sigma8", "omega_m",
            "linear_logk", "linear_logp",
        ):
            value = native[name]
            if (type(value) is not np.ndarray or value.ndim != 1
                    or value.dtype != np.float64 or not value.flags.c_contiguous
                    or not value.flags.aligned):
                return None
    else:
        log_b = native.get("log_bispectrum")
        if (native.get("boost") != 1
                or type(log_b) is not np.ndarray or log_b.ndim != 1
                or log_b.dtype != np.float64 or not log_b.flags.c_contiguous
                or not log_b.flags.aligned):
            return None

    fields = []
    for section, block in enumerate((inputs, native, feedback)):
        for name, value in sorted(block.items()):
            if name in ("baseline", "feedback"):
                continue
            if block is native and name == "log_bispectrum":
                continue
            if type(value) is np.ndarray:
                if not value.flags.c_contiguous or not value.flags.aligned:
                    return None
                content = (hashlib.sha256(value).digest()
                           if block is feedback else value.tobytes())
                fields.append((section, name, value.shape, value.dtype.str, content))
            elif np.isscalar(value):
                fields.append((section, name, type(value), value))
            else:
                # Let the constructor validate unfamiliar array types.
                return None
    return tuple(fields)


class _cosmolike_prototype_base(DataSetLikelihood):
    """Evaluates the joint DES shear likelihood of one probe choice.

    The subclass names the probe and passes it to initialize. Cobaya then
    calls, once, get_requirements (the theory quantities to compute at every
    point) and, at every sampled point, logp(**params) with the
    nuisance-parameter values.

    Options come from the likelihood yaml (likelihood/joint_shear.yaml,
    overridden by the likelihood block of an example yaml); Cobaya stores
    each key as an attribute of self before initialize runs:
      path, data_file  = directory (default: the project's data/) and name
                         of the .dataset file
      omp_threads      = OpenMP thread count of cosmolike's parallel loops;
                         this sets the process-wide runtime shared with
                         bihalofit when both extensions use the same OpenMP
                         library (None reads the first OMP_NUM_THREADS level)
      accuracyboost    = multiplies cosmolike's internal sampling (1 = default)
      integration_accuracy = cosmolike's integration accuracy level (0 = default)
      fpt_internal_boost = sampling boost of the FAST-PT intrinsic-alignment
                         tables
      ell_internal     = internal multipole table size of the two-point core
      interpolation_type = n(z) interpolation convention of the photo-z code
      threepcf_accuracy = named accuracy preset of the three-point stages
                         (null = the default preset); init_3pcf_accuracy
                         resolves it into the stage boosts used below
      zmax             = largest redshift of every grid built here
      power_nz, power_nk = z and k node counts of the P(k, z) tables
      log10k_min, log10k_max = log10 k range [h/Mpc] of those tables
      kmax_boltzmann   = k_max [1/Mpc] requested from CAMB's interpolator
      source_nz        = node count of the common source n(z) grid
      kernel_nz        = node count of the Map3 lensing-kernel tables
      los_zmin, los_nz = lower redshift end and Gauss-Legendre order of the
                         Map3 line-of-sight integral, which ends at zmax
      table_boost      = Map3 physics-table refinement
      source_interpolation, source_padding = n(z) reconstruction method and
                         its behavior outside the measured redshift range
      sas_theta_min_arcmin, sas_theta_max_arcmin, sas_ntheta = the
                         log-spaced side bins of the side-angle-side (SAS)
                         three-point function behind the Map3 measurement
                         (DES Y3: 20 bins from 0.5 to 80 arcmin)
      sas_theta_lower_cut_arcmin = the measurement's scale cut: only side bins
                         whose lower edge is at least this value enter
                         the Map3 rows (DES Y3: 8 arcmin, 9 bins kept)
      phi_bins         = azimuthal node count of the aperture transform
      map_ell_min, map_ell_max = multipole range of the aperture transform
      minimum_fft_size = smallest FFT length the transform plan may choose
      map_lmax, map_mmax, map_nmu = multipole, azimuthal and angular node
                         caps of the bispectrum projection
      transform_options, projection_settings, projection_batch_size =
                         dictionaries and batch size passed through to the
                         aperture transform plan (meanings in the yaml)
      xi_ell           = lower/upper/count/logarithmic of the multipole
                         quadrature that turns C_ell into xi
      xi_theta_count   = angular nodes per bin of the xi bin average
      power_mode       = IA power-spectrum prescription selector of the
                         Map3 model (meanings in the yaml)
      IA_code          = IA loop backend; 0 selects the supported C-FAST-PT
                         implementation
      velocity_shear_nk, velocity_shear_nq, velocity_shear_nmu = node
                         counts of the one-loop velocity-shear spectra of
                         the xi rows (output wavenumbers, loop wavenumbers
                         and loop angles); checked in initialize, used
                         only when DES_CT_1 is nonzero
      external_baryon_response = False: gravity-only P and B; True: request
                         the paired baryonic responses R_P and R_B (the
                         ratios feedback/gravity-only of the power spectrum
                         and bispectrum) from a theory block
      external_baryon_suppression = False: gravity-only P; True: request the
                         power-only response R_P = P_feedback/P_DMO from the
                         bfmt theory block and apply it to the nonlinear
                         power of the xi rows. A power-only model supplies
                         no bispectrum response R_B, so the dataset mask
                         must cut every Map3 row; the two feedback keys
                         cannot be on together
      use_emulator     = 0: CAMB computes every theory input; 2: the EMUL2
                         route, trained emulators in place of CAMB
                         (emulbaosn: H(z) and the comoving distance;
                         emulmps: the linear matter power, the linear
                         cold (baryon + CDM) power through its
                         cold_power: eisenstein_hu conversion, sigma8(z)
                         and the nonlinear matter power from the mead2020
                         (HMcode) emulator, matched by a mead2020 CAMB
                         baseline in the examples); no CAMB product
                         is requested
      print_datavector = accepted so the shared EMUL2 sampling driver can
                         set it on every likelihood it configures; this
                         likelihood prints no data vector either way
      growth_k         = wavenumber [1/Mpc] at which the growth factor
                         D(z) = sqrt(P_lin(z, k)/P_lin(0, k)) is read;
                         joint_shear.yaml declares 0.05 (the lsst_y1
                         value). The bihalofit theory block reads the
                         same growth through its own growth_k option;
                         keep the two keys equal
    """

    def initialize(self, probe):
        """Read the fixed inputs and configure cosmolike, without a cosmology.

        Cobaya calls initialize once, when it builds the likelihood. In
        order: read the .dataset file and the measurement, covariance, mask
        and compression inputs; configure cosmolike and load the joint data;
        build the z and k grids of the tables sent to cosmolike at every
        point; read the source n(z); prepare the Map3 aperture engine and
        the xi quadrature. Cosmolike keeps its configuration in C global
        variables shared by every likelihood object of the Python process,
        so each option is set here explicitly, even at its default value.

        Arguments:
          probe = "xi_map3", the joint xi_+/xi_-/Map3 measurement

        Raises:
          ValueError when the mask or the compression labels do not match
          the selected data rows; file readers raise on malformed inputs.

        Side effects: changes cosmolike's global state (configuration, data,
        covariance, mask, compression); sets the grid, row-index and
        quadrature attributes used by every later method.
        """
        # ------------------------------------------------------------------
        # Fixed inputs. ini = the .dataset file parsed by getdist's IniFile;
        # relativeFileName returns the file named by a key, with a relative
        # name resolved against the directory of the .dataset file. A null
        # yaml path selects the project's own data/ directory.
        # ------------------------------------------------------------------
        directory = PROJECT / "data" if self.path is None else Path(self.path)
        ini = IniFile(str(directory / self.data_file))
        self.probe = probe
        self.source_ntomo = ini.int("source_ntomo")

        # Row geometry, as in lsst_y1: the xi rows are every source pair and
        # n_theta log bins between theta_min_arcmin and theta_max_arcmin;
        # the Map3 rows every source triplet and aperture radius.
        self.ntheta = ini.int("n_theta")
        self.theta_min_arcmin = ini.float("theta_min_arcmin")
        self.theta_max_arcmin = ini.float("theta_max_arcmin")
        self.map3_radii_arcmin = np.array(
            [float(value) for value in ini.string("map3_radii_arcmin").split()],
        )
        self.rows = survey_rows(
            nbin=self.source_ntomo,
            aperture_radii=self.map3_radii_arcmin * ARCMIN_TO_RADIAN,
            xi_edges=np.geomspace(
                self.theta_min_arcmin,
                self.theta_max_arcmin,
                self.ntheta + 1,
            ) * ARCMIN_TO_RADIAN,
        )
        size = self.rows.kind.size

        # The ASCII inputs of data/ (scripts/convert_desy3_fits.py writes
        # them from the released FITS files): the scored data vector and
        # the covariance.
        data = read_vector(path=ini.relativeFileName("data_file"), size=size)
        self.rows.values = data.copy()
        covariance = read_covariance(path=ini.relativeFileName("cov_file"), size=size)

        # Without a mask_file key every row enters the chi2; with one, the
        # rows flagged 1 are kept and the rows flagged 0 are cut.
        indices = np.arange(size, dtype=np.int64)
        if ini.string("mask_file", ""):
            mask = read_vector(path=ini.relativeFileName("mask_file"), size=size)
            if not np.all((0 == mask) | (1 == mask)):
                raise ValueError("The mask must have one 0/1 value per data row.")
            indices = np.flatnonzero(mask)

        # Optional fixed compression (the matrix T of the module docstring),
        # trained and saved by likelihood/compression.py. Only the row
        # labels are checked here, so a transform trained on different rows
        # is refused before any native state changes; the numerical matrix
        # checks and the application to data and covariance happen inside
        # ci.init_joint_data. An empty matrix means no compression.
        compression = np.empty((0, 0), dtype=np.float64)
        if ini.string("compression_file", ""):
            # The with-statement closes the npz archive when the block ends,
            # even on an exception.
            with np.load(
                file=ini.relativeFileName("compression_file"),
                allow_pickle=False,
            ) as saved:
                if not labels_match(
                    first=saved["input_labels"],
                    second=self.rows.labels[indices],
                ):
                    raise ValueError(
                        "Compression input labels differ from selected rows.",
                    )
                compression = saved["matrix"]

                # The finite-simulation likelihood (mock_count > 0) treats
                # T as fixed: transforming every mock by a fixed T gives a
                # sample covariance of the compressed vector. A T trained
                # on the same mocks is itself a random function of them,
                # and that argument fails (Percival et al. 2021,
                # arXiv:2108.10402, Appendix C). A file that records such
                # training is therefore refused.
                metadata = {}
                if "metadata" in saved.files:
                    metadata = json.loads(str(saved["metadata"].item()))
                if (0 < ini.int("mock_count", 0)
                        and metadata.get("covariance_training_independent") is False):
                    raise ValueError(
                        "The compression was trained on the simulations of the "
                        "finite-simulation covariance; train it on an "
                        "independent covariance.",
                    )

        # ------------------------------------------------------------------
        # Feedback options, checked before any native state changes. The
        # two keys describe different physics: external_baryon_response
        # applies a paired power/bispectrum response (R_P and R_B from one
        # model), external_baryon_suppression a power-only response R_P.
        # Applying both would multiply the power by two feedback models.
        # A power-only model says nothing about the bispectrum, and taking
        # R_B = 1 would silently drop feedback from the Map3 rows while
        # keeping it in the xi rows. With external_baryon_suppression no
        # Map3 row may therefore enter the chi2: the dataset mask must cut
        # all of them, and internal_get_datavector never computes them.
        # ------------------------------------------------------------------
        if self.external_baryon_response and self.external_baryon_suppression:
            raise ValueError(
                "external_baryon_response and external_baryon_suppression are "
                "both True. Choose one feedback model: the paired BACCO "
                "response (R_P and R_B) or the power-only bfmt response (R_P).",
            )
        # use_emulator: 0 = CAMB, 2 = emulators of P(k), H(z) and chi(z)
        # in place of CAMB (no CAMB anywhere in the model).
        if self.use_emulator not in (0, 2):
            raise ValueError(
                f"use_emulator = {self.use_emulator!r}; des_3pcf supports 0 "
                "(CAMB) and 2 (emulators, no CAMB).",
            )
        if 2 == self.use_emulator and self.external_baryon_response:
            raise ValueError(
                "external_baryon_response needs the bacco_bispectrum block, which "
                "reads CAMB's results; use_emulator = 2 runs without CAMB.",
            )
        if self.external_baryon_suppression:
            kept_map3 = int(np.count_nonzero("map3" == self.rows.kind[indices]))
            if 0 < kept_map3:
                raise ValueError(
                    "external_baryon_suppression supplies only the power "
                    "response R_P; it has no bispectrum response R_B for the "
                    f"Map3 rows, and {kept_map3} Map3 rows of {self.data_file} "
                    "enter the chi2. Cut every Map3 row with the dataset "
                    "mask_file, or use external_baryon_response with the "
                    "bacco_bispectrum theory block.",
                )

        # ------------------------------------------------------------------
        # Native configuration. Some imported libraries reset the
        # process-wide OpenMP thread count without saying so, hence the
        # explicit ci.set_omp_threads here and before every heavy native
        # call. initial_setup resets cosmolike's global configuration to its
        # defaults; every option below is then set from its yaml key.
        # ------------------------------------------------------------------
        # omp_set_num_threads changes the OpenMP runtime shared with other
        # extensions in this process, including bihalofit when linked to it.
        # Keep the existing YAML option and validate before the native call.
        self.omp_threads = _resolve_omp_threads(
            self.omp_threads, os.environ.get("OMP_NUM_THREADS"),
        )
        _validate_ia_code(self.IA_code)
        # self.accuracy = the resolved three-point accuracy preset; the
        # ci.accuracy_* helpers below turn it into node counts and
        # quadrature settings for each numerical stage.
        self.accuracy = ci.init_3pcf_accuracy(value=self.threepcf_accuracy)
        unsupported = [
            key for key in _UNSUPPORTED_COBAYA_FEEDBACK_STAGES
            if 1.0 != self.accuracy[key]
        ]
        if unsupported:
            raise ValueError(
                f"Cobaya does not support non-unity {', '.join(unsupported)}. "
                "Refine the coarse BACCO grid with "
                "theory.bacco_bispectrum.response_settings (nz, nk, nu, nv). "
                "feedback_table_boost and accuracy_boost still refine the dense C reader.",
            )
        ci.initial_setup()
        ci.set_omp_threads(n=self.omp_threads)
        ci.init_fpt_internal_boost(internal_boost=self.fpt_internal_boost)
        ci.init_ntable_ell_internal(nell_internal=self.ell_internal)
        ci.init_accuracy_boost(
            accuracy_boost=self.accuracyboost,
            integration_accuracy=self.integration_accuracy,
            integration_accuracy_ss=getattr(
                self,
                "integration_accuracy_ss",
                1.0,
            ),
        )
        ci.init_probes(possible_probes="xi")
        ci.init_cosmo_runmode(is_linear=False)
        ci.init_include_halo_IA(include_halo_IA=0)
        ci.init_photoz_histogram_akima(
            enabled=0,
            preparation_factor=3,
        )
        ci.init_photoz_conventions(
            interpolation_type=self.interpolation_type,
            zmid_convention=1,
        )
        ci.init_source_sample_size(Ntomo=self.source_ntomo)
        # Retain the existing one-bin lens layout. Shear never reads it.
        ci.init_lens_sample_size(Ntomo=1)
        # Bin pairs depend on the counts, independent of the photo-z shifts.
        # Recounting at each prediction would invalidate all sampled tables.
        ci.init_ntomo_powerspectra()
        # Intrinsic alignments: ia_model = 1 selects the TATT expansion
        # (tidal alignment and tidal torquing), ia_redshift_evolution = 3
        # the power-law A(z) = a * ((1 + z)/(1 + zpivot))^eta, and
        # IA_code = 0 selects the C FAST-PT implementation. The native
        # initializer rejects unsupported integer backend choices.
        ci.init_IA(
            ia_model=1,
            ia_redshift_evolution=3,
            ia_code=int(self.IA_code),
        )
        # Node counts of the velocity-shear loop spectra that
        # ci.velocity_shear_power_rows adds to the xi rows when DES_CT_1
        # is nonzero; no table is built here.
        ci.init_velocity_shear(
            nk=self.velocity_shear_nk,
            nq=self.velocity_shear_nq,
            nmu=self.velocity_shear_nmu,
        )
        ci.reset_bary_struct()
        # The native side owns the data, covariance, mask and compression
        # from here on; it validates the matrices and computes the joint
        # chi2. mock_count and parameter_count select the optional
        # finite-simulation (simulation-estimated covariance) likelihood;
        # both 0 keeps the plain Gaussian.
        ci.init_joint_data(
            data=data,
            covariance=covariance,
            indices=np.asarray(indices, dtype=np.int32),
            compression=compression,
            mock_count=ini.int("mock_count", 0),
            parameter_count=ini.int("parameter_count", 0),
        )

        # ------------------------------------------------------------------
        # Interpolation grids. z_interp_2D and log10k_interp_2D are the
        # nodes of the P(k, z) tables sent to cosmolike at every point;
        # source_z is the common grid of the reconstructed source n(z).
        # ------------------------------------------------------------------
        self.z_interp_2D = np.linspace(
            start=0.0,
            stop=self.zmax,
            num=self.power_nz,
        )
        self.log10k_interp_2D = np.linspace(
            start=self.log10k_min,
            stop=self.log10k_max,
            num=self.power_nk,
        )
        self.source_z = np.linspace(
            start=0.0,
            stop=self.zmax,
            num=ci.accuracy_count(
                accuracy=self.accuracy,
                baseline=self.source_nz,
                stage="source_boost",
                endpoints=True,
            ),
        )
        # z_interp_1D = the redshifts of the 1D tables sent to cosmolike,
        # chi(z) and the growth G(z): each z_interp_2D interval split in
        # Z_1D_REFINE (dz = 0.003 at the defaults, as lsst_y1's 1D grid).
        # Node Z_1D_REFINE * i is exactly z_interp_2D[i].
        fraction = np.arange(Z_1D_REFINE) / Z_1D_REFINE
        self.z_interp_1D = np.append(
            (self.z_interp_2D[:-1, None]
             + fraction[None, :] * np.diff(self.z_interp_2D)[:, None]).ravel(),
            self.z_interp_2D[-1],
        )
        # los_order = the Gauss-Legendre order of the Map3 line-of-sight
        # integral from los_zmin to zmax: los_nz times the chi and global
        # boosts, rounded up. The model places the nodes itself.
        self.los_order = ci.accuracy_los_count(
            accuracy=self.accuracy,
            count=self.los_nz,
        )
        # ------------------------------------------------------------------
        # Measured source distributions. The call returns a four-value
        # tuple, in this order: the measured redshift grid, the n(z) curve
        # of every bin [nbin, nz], and the lower and upper edges of the
        # measured redshift cells (z -+ nz_source_bin_width / 2).
        # set_source_related reconstructs shifted n(z) from these at every
        # sampled point.
        # ------------------------------------------------------------------
        (
            self.source_native_z,
            self.source_native,
            self.source_native_low,
            self.source_native_high,
        ) = read_sources(
            path=ini.relativeFileName("nz_source_file"),
            nbin=self.source_ntomo,
            bin_width=ini.float("nz_source_bin_width"),
        )

        # ------------------------------------------------------------------
        # The Map3 aperture engine: the fixed transform plan that turns the
        # physics model of set_source_related into the Map3 rows. It
        # integrates the shear three-point function over the same
        # side-angle-side (SAS) bins as the measurement: sas_ntheta log bins
        # between sas_theta_min and sas_theta_max, of which the scale cut
        # keeps those whose lower edge is at least sas_theta_lower_cut_arcmin. The
        # kept lower edges (radians, pi / (180 * 60) per arcmin) and the
        # common log width dlnt are stored for notebooks that rebuild the
        # plan on a subset of rows. The aperture filter radii come from the
        # measurement file (the Map3 rows' angles).
        # ------------------------------------------------------------------
        self.map_indices = np.flatnonzero("map3" == self.rows.kind)
        self.xi_indices = np.flatnonzero("map3" != self.rows.kind)
        # A bool is refused first (int(True) == True); 3.0 passes and is
        # stored as the integer np.geomspace needs.
        if (isinstance(self.sas_ntheta, bool)
                or int(self.sas_ntheta) != self.sas_ntheta or 1 > self.sas_ntheta):
            raise ValueError(
                f"sas_ntheta = {self.sas_ntheta} is not a positive integer; set at "
                "least 1 logarithmic side bin with the likelihood yaml key sas_ntheta.",
            )
        self.sas_ntheta = int(self.sas_ntheta)
        edges = np.geomspace(
            self.sas_theta_min_arcmin,
            self.sas_theta_max_arcmin,
            self.sas_ntheta + 1,
        )
        kept = edges[:-1][edges[:-1] >= self.sas_theta_lower_cut_arcmin]
        if 0 == kept.size:
            raise ValueError(
                f"No side bin has a lower edge >= sas_theta_lower_cut_arcmin = "
                f"{self.sas_theta_lower_cut_arcmin}; the largest lower edge is "
                f"{edges[-2]:.4g} arcmin. Lower the cut or raise sas_theta_max_arcmin.",
            )
        self.theta_lower = kept * np.pi / (180.0 * 60.0)
        self.dlnt = float(np.log(edges[1] / edges[0]))
        dphi = np.pi / self.phi_bins
        map_rows = self.rows.select(indices=self.map_indices)
        self.map_engine = ci.production.TransformPlan.for_aperture(
            bins=np.ascontiguousarray(
                a=map_rows.bins,
                dtype=np.int32,
            ),
            filters=np.ascontiguousarray(a=map_rows.angles),
            theta_lower=self.theta_lower,
            phi=(np.arange(self.phi_bins) + 0.5) * dphi,
            dlnt=self.dlnt,
            dphi=dphi,
            ell_min=self.map_ell_min,
            ell_max=self.map_ell_max,
            minimum_size=self.minimum_fft_size,
            lmax=self.map_lmax,
            mmax=self.map_mmax,
            nmu=self.map_nmu,
            transform_options=self.transform_options,
            projection_mode="prepared",
            projection_settings=self.projection_settings,
            projection_batch_size=self.projection_batch_size,
            accuracy=self.accuracy,
        )

        # ------------------------------------------------------------------
        # The xi quadrature: fixed multipole nodes and weights that turn the
        # shear power spectra C_ell into the binned xi_+ and xi_- rows, plus
        # the angular nodes of the bin average. xi_sign is +1 for xi_+ rows
        # and -1 for xi_- rows (they add and subtract the B-mode spectrum).
        # ------------------------------------------------------------------
        ell_settings = ci.accuracy_quadrature_settings(
            accuracy=self.accuracy,
            baseline=self.xi_ell,
            stage="xi_ell_boost",
        )
        ell, dell = ci.quadrature(
            lower=ell_settings["lower"],
            upper=ell_settings["upper"],
            count=ell_settings["count"],
            logarithmic=ell_settings.get("logarithmic", False),
        )
        self.xi_rows = self.rows.select(indices=self.xi_indices)
        self.xi_ell = np.array(ell, copy=True)
        self.xi_dell = np.array(dell, copy=True)
        self.xi_theta, self.xi_weight = ci.xi_bin_weights(
            kind=self.xi_rows.kind.tolist(),
            angles=self.xi_rows.angles,
            count=ci.accuracy_count(
                accuracy=self.accuracy,
                baseline=self.xi_theta_count,
                stage="xi_theta_boost",
                integration=True,
            ),
            pair_weight="uniform_area",
        )
        self.xi_sign = np.where(
            "xim" == self.xi_rows.kind,
            -1,
            1,
        ).astype(np.int32)

    def initialize_with_provider(self, provider):
        """Require flat geometry before CosmoLike evaluates the likelihood.

        Arguments:
            provider = Cobaya provider with the model parameters and theories.

        Returns:
            None. The base class stores the provider.

        Raises:
            ValueError when a curvature input can vary or a fixed value
            in the parameters or theory settings differs from zero.
        """
        super().initialize_with_provider(provider)
        parameters = provider.model.parameterization
        inputs = parameters.input_params()
        fixed = parameters.constant_params()
        for key in ("omk", "Omega_k", "omegak"):
            if key in inputs and fixed.get(key) != 0.0:
                raise ValueError(f"CosmoLike requires a flat cosmology. Fix {key} to zero.")
            for theory in provider.model.theory.values():
                options = getattr(theory, "extra_args", None) or {}
                if options.get(key, 0.0) != 0.0:
                    raise ValueError(f"CosmoLike requires a flat cosmology. Set {key} to zero.")

    def get_requirements(self):
        """Return the theory products Cobaya must compute at every point.

        Cobaya reads this dictionary once and routes each entry to the
        theory block that can supply it (CAMB or a custom block). Each key
        names a product; the value fixes the redshift grid and options:
        As, H0, omegam, omegab; sigma8_z at z = 0; Hubble on z_interp_2D and
        comoving_radial_distance on z_interp_1D; Pk_interpolator, the
        linear and nonlinear total-matter P(k, z); the linear cold
        (baryon + CDM, "delta_nonu") P(k, z) in both routes; with
        use_emulator = 0 also omnuh2 and the three Omega_X(z) density
        fractions on z_interp_2D; with use_emulator = 2 mnu instead;
        matter_bispectrum, the custom
        block's bispectrum table (set_cosmo_related documents its axes);
        when external_baryon_response is on, the paired baryonic
        responses R_P and R_B; and, when external_baryon_suppression is
        on, the bfmt block's baryon_suppression R_P on fixed z and k
        (1/Mpc) nodes.

        Returns:
          dictionary {product name: options or None}, in Cobaya's
          requirements format.
        """
        requirements = {
            "matter_bispectrum": None,
            "As": None,
            "H0": None,
            "omegam": None,
            "omegab": None,
            "sigma8_z": {"z": np.array([0.0])},
            "Hubble": {"z": self.z_interp_2D},
            "comoving_radial_distance": {"z": self.z_interp_1D},
            "Pk_interpolator": {
                "z": self.z_interp_2D,
                "k_max": self.kmax_boltzmann,
                "nonlinear": (False, True),
                "vars_pairs": [("delta_tot", "delta_tot")],
            },
        }
        # The linear cold power (delta_nonu) in both routes, as lsst_y1:
        # CAMB's own, or emulmps's with cold_power: eisenstein_hu.
        requirements["Pk_interpolator"]["vars_pairs"].append(
            ("delta_nonu", "delta_nonu"))
        if 2 == self.use_emulator:
            # As in des_y6: set_cosmo_related builds Omega_m(z) and
            # Omega_nu h^2 from H(z), omegam and mnu.
            requirements["mnu"] = None
        else:
            requirements["omnuh2"] = None
            requirements["Omega_b"] = {"z": self.z_interp_2D}
            requirements["Omega_cdm"] = {"z": self.z_interp_2D}
            requirements["Omega_nu_massive"] = {"z": self.z_interp_2D}
        if self.external_baryon_response:
            requirements["baryon_response"] = None

        # The bfmt block evaluates R_P at fixed wavenumbers in 1/Mpc, while
        # this likelihood's tables use h/Mpc and h changes from point to
        # point. The request therefore reuses the numbers of the table grid
        # read as 1/Mpc, a fixed grid over the same eight decades;
        # baryon_suppression_table moves R_P onto the h/Mpc nodes.
        if self.external_baryon_suppression:
            requirements["baryon_suppression"] = {
                "z": self.z_interp_2D,
                "k": 10.0**self.log10k_interp_2D,
            }
        return requirements

    def cold_power_interpolator(
        self,
        extrap_kmin,  # lower extrapolation limit for the provider power in inverse Mpc
        extrap_kmax,  # upper extrapolation limit for the provider power in inverse Mpc
    ):
        """Return the provider's linear power interpolator of the cold field.

        The cold field is Cobaya's delta_nonu: baryons plus cold dark
        matter, without massive neutrinos. cosmolike's massive-neutrino
        runs need its linear power beside the total-matter one, and
        set_cosmo_related reads it through this method at every sampled
        point.

        It is a separate method so a test can replace this one provider
        read by subclassing (tests/compare_cold_total_power.py measures
        the cold/total substitution this way) instead of monkey-patching
        the provider.

        Arguments:
          extrap_kmin, extrap_kmax = how far below and above CAMB's computed
                                     range the interpolator may extrapolate, in
                                     1/Mpc (passed through to
                                     get_Pk_interpolator).
        Returns:
          Cobaya's P(k, z) interpolator; its P(z, k) method evaluates
          the linear cold power in Mpc^3 at k in 1/Mpc.
        """
        return self.provider.get_Pk_interpolator(
            var_pair=("delta_nonu", "delta_nonu"),
            nonlinear=False,
            extrap_kmin=extrap_kmin,
            extrap_kmax=extrap_kmax,
        )

    def set_cosmo_related(self):
        """Pass the current provider arrays to the native cosmology setters.

        Hot path: Cobaya calls this at every sampled point, through
        internal_get_datavector. Cobaya uses k in 1/Mpc and P in Mpc^3.
        CosmoLike uses h/Mpc and (Mpc/h)^3, hence k_physical=h*k and
        P_h=h^3*P_physical. The requested CAMB transfer limit stays at
        kmax_boltzmann; its interpolator extends the supplied spectrum to
        the much larger projection-grid endpoint.

        Side effects: sets cosmolike's global cosmology (distances, growth
        and the ln P tables) and the attributes h, p_linear, p_nonlinear,
        chi, dz_dchi, sigma8, growth, omega_m_z, baseline and feedback that
        set_source_related reads at the same point. With
        external_baryon_suppression the native nonlinear power is
        P_DMO * R_P, while the attribute p_nonlinear stays P_DMO.

        Raises:
          ValueError when the bispectrum product lacks its native table,
          the baryon response does not cover the redshift range, or the
          bfmt R_P fails the checks of baryon_suppression_table.
        """
        ci.set_omp_threads(n=self.omp_threads)

        # ------------------------------------------------------------------
        # Provider reads: expansion and the three P(k, z) interpolators.
        # h converts the units below; k is the table grid in 1/Mpc. The
        # extrap_kmin/extrap_kmax bounds tell the interpolator how far it
        # may extrapolate beyond CAMB's computed range.
        # ------------------------------------------------------------------
        hubble = self.provider.get_Hubble(
            z=self.z_interp_2D,
            units="km/s/Mpc",
        )
        self.h = float(self.provider.get_param("H0")) / 100.0
        k = self.h * 10.0**self.log10k_interp_2D
        linear = self.provider.get_Pk_interpolator(
            var_pair=("delta_tot", "delta_tot"),
            nonlinear=False,
            extrap_kmin=float(k[0]),
            extrap_kmax=max(self.kmax_boltzmann, 1.01 * float(k[-1])),
        )
        nonlinear = self.provider.get_Pk_interpolator(
            var_pair=("delta_tot", "delta_tot"),
            nonlinear=True,
            extrap_kmin=float(k[0]),
            extrap_kmax=max(self.kmax_boltzmann, 1.01 * float(k[-1])),
        )
        # ------------------------------------------------------------------
        # Power tables [z, k] in (Mpc/h)^3 (hence the h^3) and distances in
        # Mpc/h (hence the h). chi is read on z_interp_1D for cosmolike;
        # the Map3 model reads it on z_interp_2D, every Z_1D_REFINE-th node.
        # ------------------------------------------------------------------
        self.p_linear = linear.P(
            z=self.z_interp_2D,
            k=k,
        ) * self.h**3
        self.p_nonlinear = nonlinear.P(
            z=self.z_interp_2D,
            k=k,
        ) * self.h**3
        chi_1D = self.provider.get_comoving_radial_distance(
            z=self.z_interp_1D,
        ) * self.h
        self.chi = chi_1D[::Z_1D_REFINE].copy()
        # dz/dchi = H(z)/c in h/Mpc (chi is in Mpc/h); 299792.458 km/s is
        # the speed of light, matching the km/s/Mpc unit of hubble above.
        self.dz_dchi = hubble / (299792.458 * self.h)
        # sigma8 at z = 0 (CAMB's or emulmps's sigma8_z, the value the
        # bihalofit block reads): a retained scalar of the Map3 model,
        # which never rescales the supplied power or bispectrum with it.
        self.sigma8 = float(self.provider.get_sigma8_z(z=np.array([0.0]))[0])

        # ------------------------------------------------------------------
        # Growth, as in lsst_y1. z_growth = the redshifts of the growth
        # table (z_interp_1D). growth_k = the wavenumber [1/Mpc] at which
        # D(z) is read (default 0.05/Mpc), a sub-horizon scale. G(z) =
        # D(z)(1+z), with D(z)/D(0) = sqrt(P(z, k)/P(0, k)) at k = growth_k,
        # normalized to 1 at z_norm = z_interp_2D[-1]; cosmolike's growfac
        # divides by G(0), so D(z = 0) = 1. The Map3 model and the
        # bihalofit block read the same D(z) on z_interp_2D, D(0) = 1.
        # ------------------------------------------------------------------
        z_growth = self.z_interp_1D[self.z_interp_1D <= self.z_interp_2D[-1]]
        growth_k = float(getattr(
            self,
            "growth_k",
            0.05,
        ))
        G_growth = np.sqrt(linear.P(z_growth,growth_k)/linear.P(0,growth_k))*(1+z_growth)
        z_norm = self.z_interp_2D[-1]
        G_growth /= np.sqrt(linear.P(z_norm,growth_k)/linear.P(0,growth_k))*(1+z_norm)
        power = linear.P(z=self.z_interp_2D, k=np.array([growth_k]))[:, 0]
        self.growth = np.sqrt(power / power[0])

        # ------------------------------------------------------------------
        # Densities today (omegam, omegab, omegan2 = Omega_nu h^2) for
        # cosmolike, as in lsst_y1, and Omega_m(z) for the Map3 model.
        # CAMB: omnuh2 and the three provider fractions.
        # Emulators: omegan2 from mnu (the neutrino density the yaml
        # subtracts in omegach2, N_eff = 3.046 as in the yamls);
        # Omega_m(z) = omegam (1+z)^3 (H(0)/H(z))^2, every matter component
        # diluting as (1+z)^3 (the 0.06 eV neutrinos change Omega_m(z) by at
        # most 3.3e-6 against CAMB up to z = 3.1).
        # ------------------------------------------------------------------
        omegam = float(self.provider.get_param("omegam"))
        omegab = float(self.provider.get_param("omegab"))
        if 2 == self.use_emulator:
            mnu = self.provider.get_param("mnu")
            omegan2 = mnu*(3.046/3.0)**0.75/94.0708
            self.omega_m_z = (omegam * (1.0 + self.z_interp_2D)**3
                              * (hubble[0] / hubble)**2)
        else:
            omegan2 = float(self.provider.get_param("omnuh2"))
            omega_b = self.provider.get_Omega_b(z=self.z_interp_2D)
            omega_c = self.provider.get_Omega_cdm(z=self.z_interp_2D)
            omega_nu = self.provider.get_Omega_nu_massive(z=self.z_interp_2D)
            self.omega_m_z = omega_b + omega_c + omega_nu
        # cold = the linear power of the cold field (baryons + CDM, no
        # massive neutrinos) from the provider in both routes, as lsst_y1
        # get_neutrino_inputs; cosmolike's massive-neutrino runs need it.
        cold = self.cold_power_interpolator(
            extrap_kmin=float(k[0]),
            extrap_kmax=max(self.kmax_boltzmann, 1.01 * float(k[-1])),
        )
        p_linear_cb = cold.P(
            z=self.z_interp_2D,
            k=k,
        ) * self.h**3

        # ------------------------------------------------------------------
        # The matter bispectrum B(k1, k2, k3; z) from the custom theory
        # block, as a table over four axes: redshift z, ln of the middle
        # side k, ln(short/middle), and v = (long-middle)/short. Stored
        # values are ln B, with B in (Mpc/h)^6. The native constructor
        # validates the axes and their sizes; here only the presence of the
        # native table is checked.
        # ------------------------------------------------------------------
        self.baseline = self.provider.get_result("matter_bispectrum")
        if "native" not in self.baseline:
            raise ValueError("matter_bispectrum must supply its native B table.")

        # ------------------------------------------------------------------
        # Optional baryonic feedback: the paired responses
        # R_P = P_feedback/P_gravity-only and R_B (the same ratio for the
        # bispectrum) from the baryon_response theory block. The table must
        # cover the full redshift range; its node boost follows the
        # three-point accuracy preset.
        # ------------------------------------------------------------------
        self.feedback = {}
        if self.external_baryon_response:
            response = self.provider.get_result("baryon_response")
            self.feedback = dict(response["native"])
            if self.feedback["z"][-1] < self.z_interp_2D[-1]:
                raise ValueError("The baryon-response zmax must cover the likelihood.")
            self.feedback["boost"] = ci.accuracy_count(
                accuracy=self.accuracy,
                baseline=self.feedback["boost"],
                stage="feedback_table_boost",
            )

        # ------------------------------------------------------------------
        # Optional power-only feedback (external_baryon_suppression): the
        # xi rows receive P_DMO * R_P, with R_P from the bfmt block. The
        # attribute p_nonlinear keeps the gravity-only array; without the
        # option the native power is that same array object, unchanged.
        # ------------------------------------------------------------------
        p_nonlinear_xi = self.p_nonlinear
        if self.external_baryon_suppression:
            p_nonlinear_xi = self.p_nonlinear * self.baryon_suppression_table()

        # ------------------------------------------------------------------
        # Native cosmology. The tables here are [z, k]; the C side stores
        # [k, z], and flatten(order="F") (Fortran order: the first index,
        # z, runs fastest) produces exactly that memory order. G_growth and
        # chi_1D are on z_growth and z_interp_1D.
        # ------------------------------------------------------------------
        ci.set_cosmology(
            omegam=omegam,
            H0=100.0 * self.h,
            log10k_2D=self.log10k_interp_2D,
            z_2D=self.z_interp_2D,
            lnP_linear=np.log(self.p_linear).flatten(order="F"),
            lnP_nonlinear=np.log(p_nonlinear_xi).flatten(order="F"),
            G=G_growth,
            z_1D=self.z_interp_1D,
            chi=chi_1D,
            omegab=omegab,
            z_G=z_growth,
            omegan2=omegan2,
            lnP_linear_cb=np.log(p_linear_cb).flatten(order="F"),
        )

    def baryon_suppression_table(self):
        """Return the bfmt power response R_P on the table grid [z, k in h/Mpc].

        Hot path: runs at every sampled point when external_baryon_suppression
        is on. The bfmt block returns a dictionary {z: R_P array}, with
        R_P = P_feedback/P_DMO evaluated at the fixed wavenumbers requested
        in get_requirements: the numbers 10^log10k_interp_2D read as k in
        1/Mpc. The table nodes are k_h in h/Mpc, i.e. the physical
        wavenumbers h * k_h, so R_P must be read at log10(k_h) + log10(h).

        Both grids are the same uniform log10 k grid with spacing d, so the
        read is a constant shift of log10(h)/d grid cells: every table node
        sits between two neighbouring request nodes at the same fraction w,
        and linear interpolation in log10 k of ln R_P needs only index
        arithmetic, with one weight w for the whole table. Table
        nodes below the first request node (h * k_h < 10^log10k_min per
        Mpc, the largest scales, where every model has R_P = 1) hold the
        response of that first node.

        Accuracy: for the seven example models this read differs from
        bfmt evaluated directly at h * k by at most about 2e-3 between
        0.05 and 8 h/Mpc. A 4 to 16 times denser request grid leaves that
        difference unchanged, so it is not this read: bfmt evaluates each
        model on its own coarse nz x nk grid placed over the requested
        range and splines the result, and its options nz and nk set that
        accuracy (tests/test_bfmt_suppression.py).

        Returns:
          float64 array [power_nz, power_nk], R_P on z_interp_2D and the
          h/Mpc nodes 10^log10k_interp_2D.

        Raises:
          ValueError when the bfmt result lacks a requested redshift,
          returns an array of the wrong length or a non-positive or
          non-finite ratio, or when h > 1 (the shifted nodes would then
          leave the requested range at its high-k end).
        """
        # ------------------------------------------------------------------
        # Validation of the provider result and of h. The dictionary keys
        # are the requested z_interp_2D floats themselves, so an exact
        # lookup is the right test.
        # ------------------------------------------------------------------
        rows = self.provider.get_result("baryon_suppression")
        nz = self.z_interp_2D.size
        nk = self.log10k_interp_2D.size
        if 1.0 < self.h:
            raise ValueError(
                f"external_baryon_suppression requires h <= 1; observed "
                f"h = {self.h}. The shifted table nodes h * k would exceed the "
                "largest wavenumber requested from bfmt.",
            )
        log_response = np.empty((nz, nk))
        for index in range(nz):
            redshift = self.z_interp_2D[index]
            if redshift not in rows:
                raise ValueError(
                    f"The bfmt baryon_suppression result lacks z = {redshift}; "
                    "it must return every requested redshift.",
                )
            values = np.asarray(rows[redshift], dtype=np.float64)
            if values.shape != (nk,):
                raise ValueError(
                    f"The bfmt R_P at z = {redshift} must have {nk} values; "
                    f"observed shape {values.shape}.",
                )
            if not np.all(np.isfinite(values)) or np.any(0.0 >= values):
                raise ValueError(
                    f"The bfmt R_P at z = {redshift} must be positive and "
                    f"finite; observed minimum {np.min(values)}.",
                )
            log_response[index] = np.log(values)

        # ------------------------------------------------------------------
        # Shift by log10(h). cells = log10(h)/d is negative for h < 1;
        # table node j lies between request nodes lower[j] and
        # lower[j] + 1, at fraction weight. np.clip sends indices below 0
        # to 0, which turns the interpolation there into a hold of the
        # first request node (both neighbours become node 0).
        # ------------------------------------------------------------------
        spacing = self.log10k_interp_2D[1] - self.log10k_interp_2D[0]
        cells = np.log10(self.h) / spacing
        offset = int(np.floor(cells))
        weight = cells - offset
        nodes = np.arange(nk) + offset
        lower = np.clip(
            nodes,
            0,
            nk - 1,
        )
        upper = np.clip(
            nodes + 1,
            0,
            nk - 1,
        )
        shifted = ((1.0 - weight) * log_response[:, lower]
                   + weight * log_response[:, upper])
        return np.exp(shifted)

    def set_source_related(self, **params):
        """Send the shifted source n(z) and nuisance parameters to cosmolike.

        Hot path: Cobaya calls this at every sampled point, after
        set_cosmo_related. Both probes use the same reconstructed, shifted
        sources and the same CosmoLike intrinsic-alignment amplitudes; this
        method also builds the Python-side Map3 physics model from the
        arrays set_cosmo_related stored.

        Arguments:
          **params = the sampled nuisance values by name: DES_DZ_S1..4 (photo-z
                     shifts), DES_M1..4 (shear calibrations), DES_A1_1, DES_A1_2,
                     DES_A2_1, DES_A2_2, DES_BTA_1, DES_CT_1 (intrinsic
                     alignment). A name the run does not sample reads as 0 (no
                     shift, no calibration, no alignment).

        Side effects: sets cosmolike's source and lens samples and nuisance
        parameters; sets the attributes calibration, sources, ia and model
        (and, with external feedback, the native nonlinear power) that
        internal_get_datavector reads at the same point.
        """
        # ------------------------------------------------------------------
        # Per-bin photo-z shifts and multiplicative shear calibrations from
        # the sampled parameters (bin i reads DES_DZ_S<i> and DES_M<i>).
        # ------------------------------------------------------------------
        shifts = np.zeros(self.source_ntomo)
        self.calibration = np.zeros(self.source_ntomo)
        for index in range(self.source_ntomo):
            shifts[index] = params.get(survey + "_DZ_S" + str(index + 1), 0.0)
            self.calibration[index] = params.get(survey + "_M" + str(index + 1), 0.0)

        # ------------------------------------------------------------------
        # Reconstruct the source n(z) on the common source_z grid, with the
        # shifts applied, from the measured curves initialize read. The
        # second returned value (diagnostics) is not needed here; "_" is
        # the conventional name for a discarded value.
        # ------------------------------------------------------------------
        self.sources, _ = reconstructed_sources(
            native_z=self.source_native_z,
            native_sources=self.source_native,
            source_z=self.source_z,
            shifts=shifts,
            reconstruction=self.source_interpolation,
            padding=self.source_padding,
            native_low=self.source_native_low,
            native_high=self.source_native_high,
        )

        # ------------------------------------------------------------------
        # Native samples. The table is one column of redshifts followed by
        # one n(z) column per bin. Reuse the first source curve for the
        # unused lens bin declared in initialize.
        # ------------------------------------------------------------------
        source_table = np.column_stack((self.source_z, self.sources.T))
        ci.set_source_sample(nofz=source_table)
        ci.set_lens_sample(nofz=source_table[:, :2].copy())

        # These sources already contain the shift, and the multiplicative
        # calibration (1 + m_i) is applied in Python after projection, once
        # per shear leg of each statistic (two factors for xi, three for
        # Map3). The native per-bin photo-z and calibration are therefore
        # set to zero so neither correction is applied twice.
        ci.set_nuisance_shear_photoz(bias=np.zeros(self.source_ntomo))
        ci.set_nuisance_shear_calib(M=np.zeros(self.source_ntomo))

        # ------------------------------------------------------------------
        # Intrinsic-alignment amplitudes. init_IA selected the power-law
        # redshift evolution, under which cosmolike reads the per-bin
        # arrays as parameter slots, not as bins: slot 0 holds the
        # amplitude and slot 1 the redshift exponent of
        # A(z) = a * ((1 + z)/(1 + zpivot))^eta. The remaining slots must
        # be zero. DES_A1_1/DES_A1_2 (a1, eta1) are the tidal-alignment
        # term, DES_A2_1/DES_A2_2 (a2, eta2) the tidal-torquing term, and
        # DES_BTA_1 (bta, amplitude only) the density weighting of the
        # TATT expansion; a1 ... bta below are those values.
        # ------------------------------------------------------------------
        a1 = np.zeros(self.source_ntomo)
        a2 = np.zeros(self.source_ntomo)
        bta = np.zeros(self.source_ntomo)
        a1[:2] = [params.get(survey + "_A1_1", 0.0), params.get(survey + "_A1_2", 0.0)]
        a2[:2] = [params.get(survey + "_A2_1", 0.0), params.get(survey + "_A2_2", 0.0)]
        bta[0] = params.get(survey + "_BTA_1", 0.0)
        ci.set_nuisance_ia(
            A1=a1,
            A2=a2,
            B_TA=bta,
        )

        # ------------------------------------------------------------------
        # The IA record of the Map3 model: the same amplitudes plus the
        # fixed CosmoLike normalization c1rho = 0.01389 and pivot
        # zpivot = 0.62, the IA power prescription (power_mode), the
        # velocity-shear amplitude ct = DES_CT_1, and the feedback
        # switches. ct is in units of the tidal-alignment coefficient:
        # C_t(z) = ct * C_1(z). The Map3 model reads it from this record
        # and internal_get_datavector passes the same value to the xi
        # rows, so one parameter moves both statistics; ct = 0 is TATT.
        # The Map3 model and the two-point core read these amplitudes in
        # one convention, the TATT expansion
        #   gamma^I_ij = C_1 s_ij + C_1delta (delta s_ij)
        #              + C_2 (s_ik s_kj - delta_ij s^2/3) + C_t t_ij
        # with C_1delta = b_TA C_1 (Blazek et al., arXiv:1708.09247;
        # Gomes et al., arXiv:2601.09133), so no factor is applied here.
        # tests/test_ia_convention.py compares the Map3 model's bispectra
        # at this record with the equations of the second paper.
        # fb = 0 leaves the alignment power unsuppressed by feedback.
        # feedback_amplitude = 1.0 switches the model's bispectrum
        # response R_B on (0.0 = gravity-only); the float cast turns the
        # yaml's True/False into that switch.
        # ------------------------------------------------------------------
        self.ia = {
            "a1": a1[0],
            "eta1": a1[1],
            "a2": a2[0],
            "eta2": a2[1],
            "bta": bta[0],
            "c1rho": 0.01389,
            "zpivot": 0.62,
            "power_mode": self.power_mode,
            "ct": params.get(survey + "_CT_1", 0.0),
            "fb": 0.0,
            "feedback_amplitude": float(self.external_baryon_response),
        }

        # ------------------------------------------------------------------
        # With power-only feedback no Map3 row is computed (initialize
        # refused every kept Map3 row), so the Map3 physics model, which
        # would otherwise carry a gravity-only bispectrum, is not built.
        # ------------------------------------------------------------------
        if self.external_baryon_suppression:
            self._model_inputs = None
            self.model = None
            return

        # ------------------------------------------------------------------
        # The Map3 physics model. normalization rescales the linear power
        # entering the model's IA terms when the bispectrum producer's
        # metadata declares a linear_power_normalization; the chained .get
        # calls read metadata -> linear_power_normalization and fall back
        # to the default 1.0 (no rescaling) at either missing key. It never
        # rescales the ordinary two-point CAMB power. The accuracy preset
        # resolves the kernel and table node counts.
        # ------------------------------------------------------------------
        normalization = self.baseline.get("metadata", {}).get(
            "linear_power_normalization",
            1.0,
        )
        settings = ci.accuracy_model_settings(
            accuracy=self.accuracy,
            kernel_nz=self.kernel_nz,
            table_boost=self.table_boost,
        )
        inputs = dict(
            k=10.0**self.log10k_interp_2D,
            p_linear0=self.p_linear[0] * normalization,
            z=self.z_interp_2D,
            p_nonlinear=self.p_nonlinear,
            chi=self.chi,
            dz_dchi=self.dz_dchi,
            growth=self.growth,
            sources=self.sources,
            source_z=self.source_z,
            los_zmin=self.los_zmin,
            nlos=self.los_order,
            omega_m=float(self.omega_m_z[0]),
            omega_m_z=self.omega_m_z,
            sigma8=self.sigma8,
            baseline=self.baseline["native"],
            kernel_nz=settings["kernel_nz"],
            table_boost=settings["table_boost"],
            source_readers=False,
            feedback=self.feedback,
        )

        # IA and calibration enter later. A photo-z shift changes the
        # reconstructed source array and therefore requires a new model.
        # Preserving self.model on a true hit also lets the transform plan
        # reuse its uncalibrated Map3 vector when only shear calibration
        # changes; IA changes keep the model but recompute that vector.
        signature = _map3_model_inputs(inputs)
        fit_mode = "fit" == inputs["baseline"].get("mode")
        log_b = inputs["baseline"].get("log_bispectrum")
        previous = getattr(self, "_model_inputs", None)
        if (signature is None or previous is None or previous[0] != signature
                or previous[1] is not self.model
                or (not fit_mode and (
                    not hasattr(self.model, "matches_bispectrum")
                    or not self.model.matches_bispectrum(log_bispectrum=log_b)
                ))):
            self.model = ci.production.PhysicsModelWithBispectrum(**inputs)
            self._model_inputs = (
                (signature, self.model) if signature is not None else None
            )

        # ------------------------------------------------------------------
        # Optional baryonic feedback of the two-point probe. The Map3 model
        # keeps the gravity-only (DMO, dark-matter-only: power without
        # baryonic feedback) power for its quadratic IA terms and applies
        # R_B to the matter/NLA bispectrum; the ordinary two-point core
        # instead receives P_DMO * R_P. Query the model's own response
        # reader here, so both probes use its uniform cubic preparation and
        # linear reads. Linear TATT power stays DMO. Each call starts from
        # the provider's fresh DMO array.
        # ------------------------------------------------------------------
        if self.external_baryon_response:
            wave, redshift = np.meshgrid(
                10.0**self.log10k_interp_2D,
                self.z_interp_2D,
            )
            power_response = self.model.power_response(
                k=wave.ravel(),
                z=redshift.ravel(),
                amplitude=1.0,
            ).reshape(self.p_nonlinear.shape)
            ci.set_non_linear_power_spectrum(
                log10k=self.log10k_interp_2D,
                z=self.z_interp_2D,
                lnP=np.log(self.p_nonlinear * power_response).flatten(order="F"),
            )

    def compute_logp(self, datavector):
        """Evaluate the native joint log-density of one theory vector.

        Hot path: runs at every sampled point. ci.compute_joint_loglike
        returns a normalized log-density. With mock_count = 0 it is the
        Gaussian, which differs from -chi2/2 by a fixed constant. With
        mock_count > 0 it is the Percival finite-simulation density,
        -(m/2) ln(1 + chi2/(N_s - 1)) plus its own constant, where N_s is
        the number of simulations and m the exponent the native code
        computes from N_s, the number of data rows and parameter_count.
        Keeping the normalization constants permits evidence comparisons
        between the two likelihood choices. Cobaya adds the parameter
        priors itself.

        Arguments:
          datavector = theory vector [ndata] in the measured row order.

        Returns:
          float, the log-density of the data given this theory vector.
        """
        return ci.compute_joint_loglike(prediction=datavector)

    def logp(self, **params):
        """Return the log-likelihood of one sampled point (Cobaya's entry).

        Hot path: Cobaya calls this at every sampled point.

        Arguments:
          **params = the sampled nuisance values by name (the list is in the
                     set_source_related docstring).

        Returns:
          float, the joint log-likelihood.

        Side effects: stores the scored theory vector in
        self.last_datavector, so notebooks can build Fisher derivatives
        after a model.loglike call without repeating the entire native
        projection or bypassing the Cobaya theory route.
        """
        self.last_datavector = self.get_datavector(**params)
        return self.compute_logp(datavector=self.last_datavector)

    def get_datavector(self, **params):
        """Return the theory data vector at one sampled point.

        Hot path: runs at every sampled point. internal_get_datavector
        builds its result with np.empty, so it is already a contiguous
        float64 array, the type the native likelihood call requires;
        np.asarray returns that same array without a copy.

        Arguments:
          **params = the sampled nuisance values by name.

        Returns:
          float64 array [ndata], every xi_+/xi_-/Map3 row in the input
          measurement order.
        """
        return np.asarray(self.internal_get_datavector(**params))

    def internal_get_datavector(self, **params):
        """Set the physical inputs and project both probes into one vector.

        Hot path: runs at every sampled point. First the two setters send
        the current cosmology and nuisance parameters to cosmolike, then
        the xi rows come from the native shear spectra and the fixed
        quadrature, and the Map3 rows from the aperture engine; each block
        lands at its own row indices of the measured order.

        Arguments:
          **params = the sampled nuisance values by name.

        Returns:
          float array [ndata] in the measured row order; with
          external_baryon_suppression the Map3 entries are NaN (refused,
          never computed).
        """
        # ------------------------------------------------------------------
        # Current point: cosmology, sources and nuisance parameters into
        # cosmolike and the Map3 model.
        # ------------------------------------------------------------------
        self.set_cosmo_related()
        self.set_source_related(**params)
        ci.set_omp_threads(n=self.omp_threads)
        result = np.empty(self.rows.values.size)

        # ------------------------------------------------------------------
        # The xi block: native E- and B-mode shear spectra per bin pair,
        # then the fixed multipole quadrature and bin average of initialize
        # turn them into the binned xi_+ (E + B) and xi_- (E - B) rows,
        # with the (1 + m_i)(1 + m_j) calibration applied per row. A
        # nonzero velocity-shear amplitude adds its one-loop terms to the
        # E-mode spectra, at the same multipoles and, as in the shipped
        # DES Y3 setup (zero_at_measured_edges, zmax = 3.1,
        # DES_DZ_S* <= 0.1), the same line-of-sight nodes; it has no
        # B mode. With ct = 0 the native call is skipped and
        # the spectra are the TATT ones, unchanged.
        # ------------------------------------------------------------------
        even, odd = ci.shear_power_rows(
            ell=self.xi_ell,
            bins=self.xi_rows.bins[:, :2],
        )
        if 0.0 != self.ia["ct"]:
            even = even + ci.velocity_shear_power_rows(
                ell=self.xi_ell,
                bins=self.xi_rows.bins[:, :2],
                ct=self.ia["ct"],
            )
        result[self.xi_indices] = ci.production.xi_from_power(
            ell=self.xi_ell,
            dell=self.xi_dell,
            theta=self.xi_theta,
            theta_weight=self.xi_weight,
            sign=self.xi_sign,
            bins=np.ascontiguousarray(self.xi_rows.bins[:, :2], dtype=np.int32),
            spectra_e=even,
            spectra_b=odd,
            calibration=self.calibration,
        )

        # ------------------------------------------------------------------
        # The Map3 block: the aperture engine projects the physics model
        # and the IA record into one value per bin triple and filter scale,
        # with three calibration factors per row. Under power-only feedback
        # the Map3 rows are refused: they hold NaN (not a number), which
        # marks them as never computed; initialize guaranteed that the
        # mask keeps none of them, and the native chi2 reads kept rows only.
        # ------------------------------------------------------------------
        if self.external_baryon_suppression:
            result[self.map_indices] = np.nan
            return result
        result[self.map_indices] = self.map_engine.aperture_vector(
            model=self.model,
            ia=self.ia,
            calibration=self.calibration,
        )
        return result
