#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>
#include <spdlog/spdlog.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <optional>
#include <pybind11/numpy.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_spline.h>
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/pt_cfastpt_wrapper.hpp"
#include "cosmolike/cosmo3D_wrapper.hpp"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/cosmo2D_wrapper.hpp"
namespace py = pybind11;
#include "cosmolike/3pcf/threepcf_interface.hpp"
#include "cosmolike/3pcf/threepcf.h"
#include "cosmolike/3pcf/physics_interface.hpp"
#include "cosmolike/3pcf/transform_interface.hpp"
// The analytic covariance code is optional, as in lsst_y1. The Makefile
// defines COSMOLIKE_NO_COVARIANCE when the user sets the Cocoa key
// IGNORE_COSMOLIKE_DES_3PCF_COVARIANCE; the covariance header and its
// Python functions are then left out of the build.
#ifndef COSMOLIKE_NO_COVARIANCE
#include "cosmolike/3pcf/covariance_interface.hpp"
#endif

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Velocity-shear intrinsic alignment in the E-mode shear power spectra
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// The two-point core (cosmo2D.c) evaluates TATT: the tidal field s_ij with
// amplitude C_1, the density-weighted tidal field (delta s)_ij with
// C_1delta = b_TA C_1, and the tidal-torquing field (s s)_ij with C_2. The
// Map3 model (cosmolike/3pcf/physics_3pcf.c) carries one more operator, the
// velocity shear
//
//   t_ij = (d_i d_j / nabla^2 - delta_ij / 3) (theta - delta),
//
// with theta the velocity divergence normalized to the density contrast
// delta at linear order, and amplitude C_t = ct C_1. The functions below add
// that operator to the two-point side, so one amplitude ct moves both
// statistics:
//
//   init_velocity_shear         numerical settings (called once, initialize)
//   velocity_shear_power_rows   the E-mode increment [row, ell] at a point
//   velocity_shear_spectra      the four loop spectra, for tests and plots
//
// t_ij vanishes at linear order (theta = delta there), so it enters the
// one-loop spectra only. With every spectrum built from the linear power at
// a = 1 and scaled by D(a)^4, as the core's ten TATT spectra are:
//
//   density x shape :  C_t X
//   shape x shape, E:  2 C_1 C_t X + 2 C_1delta C_t P_0EtE
//                      + 2 C_2 C_t P_E2tE + C_t^2 P_tEtE
//   shape x shape, B:  nothing (t_ij is a helicity-0 operator)
//
//   X      = -(4/7) D22 + X13
//   P_0EtE = -(1/7) T22 - (6/7) sqrt(2/3) M22
//   P_E2tE =  (2/21) T22 - (2/7) sqrt(2/3) M22
//   P_tEtE =  (8/49) T22
//
// D22, T22 and M22 are mode-coupling integrals of two linear spectra,
//
//   I[K](k) = int d^3q/(2 pi)^3 K(q, k-q) P_lin(q) P_lin(|k-q|),
//
// with c the cosine of the angle between q and k - q and the kernels
//
//   D22: F_2 (1 - c^2),
//        F_2 = 5/7 + (c/2)(q/|k-q| + |k-q|/q) + (2/7) c^2
//   T22: (1 - c^2)^2
//   M22: (1 - c^2) K_34,
//        K_34 = c (2 c (q^2 + |k-q|^2) + 3 q |k-q| + q |k-q| c^2)
//               / (sqrt(6) k^2)
//
// X13 = <delta^(1) t^(3)> is the propagator-type term,
// (P13_theta,theta - P13_delta,delta)/2:
//
//   X13 = k^2 P_lin(k)/(8 pi^2) int dln q  q P_lin(q) g(q/k)
//   g(r) = (2/21)(r^-2 - 11/3 - 11 r^2/3 + r^4)
//          - (1/21)(r^2 - 1)^4 r^-3 ln|(1 + r)/(1 - r)|
//
// P_0EtE, P_E2tE and P_tEtE equal the outputs of FAST-PT's IA_ct. X is not
// FAST-PT's P_0tE = -(8/7) D22 + 4 X13: the -(4/7) follows from the
// second-order kernel of t_ij, G_2 - F_2 = -(2/7)(1 - c^2), the same kernel
// that gives P_tEtE = (8/49) T22.
//
// Normalization. Every operator enters at unit weight in the convention of
// the core's TATT spectra (Blazek et al. 2019, FAST-PT): for a wavevector
// along x the E mode of a shape tensor T is T_xx - T_yy, so the linear term
// is C_1 delta and the tree-level density-density-E bispectrum of this term
// is 2 C_t (G_2 - F_2) P P = -(4/7) C_t (1 - c^2) P P, which is Eq. 62 of
// Gomes et al. (arXiv:2601.09133).
// The Map3 model builds its vertices with the same weights (ia_coefficients
// in the core's physics_3pcf.c: -4 C_t/5 for this term), so ct here and in
// the Map3 model's record is the sampled DES_CT_1.
//
// Signs. IA_A1_Z1 (IA.c) returns a positive amplitude for A_1 > 0 and the
// integrand applies the minus sign of C_1; IA_A2_Z1 leaves out the factor 5
// of C_2. With Ct_i = ct IA_A1_Z1 (positive, like C_1), the increment of the
// core's EE integrand (int_for_C_ss_tomo_limber_tatt_EE_core) is
//
//   - WS1 WK2 Ct1 X - WS2 WK1 Ct2 X
//   + WS1 WS2 ( (C11 Ct2 + C12 Ct1) X
//             + (C11 bta1 Ct2 + C12 bta2 Ct1) P_0EtE
//             - 5 (C21 Ct2 + C22 Ct1) P_E2tE
//             + Ct1 Ct2 P_tEtE ).
//
// Units are the core's: k in H0/c, P in (c/H0)^3, distances in c/H0.
// ---------------------------------------------------------------------------

// Output wavenumbers of the loop spectra [h/Mpc]; the spectra read as zero
// outside. (The core's TATT tables read as zero outside FPTIA.krange, a
// slightly wider interval.)
static const double VELOCITY_SHEAR_KMIN = 1.0e-4;
static const double VELOCITY_SHEAR_KMAX = 300.0;
// The loop integrals run over q from (first table k)/EXTEND to
// (last table k)*EXTEND; p_lin continues the table with power laws.
static const double VELOCITY_SHEAR_EXTEND = 30.0;
// The nk loop nodes are splined onto REFINE times as many intervals, a
// uniform ln k table read by linear interpolation at every (node, ell).
static const int VELOCITY_SHEAR_REFINE = 8;

// Numerical settings (init_velocity_shear) and the loop spectra of the
// current cosmology: fine[m] holds spectrum m at a = 1 on the uniform ln k
// grid lnk_min + i dlnk, k in H0/c; m = 0 X, 1 P_0EtE, 2 P_E2tE, 3 P_tEtE.
// random_cosmology is the cosmology.random value the spectra were built
// for; every cosmology setter draws a new one when its input changes.
static struct {
  int nk = 0;
  int nq = 0;
  int nmu = 0;
  int ready = 0;
  uint64_t random_cosmology = 0;
  double lnk_min = 0.0;
  double dlnk = 0.0;
  std::vector<double> fine[4];
} velocity_shear;

// ---------------------------------------------------------------------------
// Set the quadrature sizes of the velocity-shear loop integrals.
//
// Parameters:
//   nk  - output wavenumbers of the loop spectra, uniform in ln k between
//         VELOCITY_SHEAR_KMIN and VELOCITY_SHEAR_KMAX (at least 16)
//   nq  - radial nodes of the loop integrals, uniform in ln q (at least 32)
//   nmu - Gauss-Legendre nodes of the angular integral (at least 8)
// No count may exceed 65536 (the table sizes are computed with int).
//
// Cache invalidation: the loop spectra are rebuilt at the next
// velocity_shear_power_rows or velocity_shear_spectra call.
// ---------------------------------------------------------------------------
static void init_velocity_shear(
    const int nk,  // loop-spectrum output wavenumber nodes
    const int nq,  // radial ln q quadrature nodes
    const int nmu  // angular Gauss-Legendre nodes
  )
{
  if (nk < 16 || nq < 32 || nmu < 8 ||
      nk > 65536 || nq > 65536 || nmu > 65536) {
    throw py::value_error("init_velocity_shear: 16 <= nk <= 65536, "
      "32 <= nq <= 65536 and 8 <= nmu <= 65536 are required (got nk = " +
      std::to_string(nk) + ", nq = " + std::to_string(nq) + ", nmu = " +
      std::to_string(nmu) + ").");
  }
  velocity_shear.nk = nk;
  velocity_shear.nq = nq;
  velocity_shear.nmu = nmu;
  velocity_shear.ready = 0;
}

// ---------------------------------------------------------------------------
// Angular integral of the <delta^(1) t^(3)> kernel, r = q/k (g(r) above).
// The limits g -> -(256/315) r^2 (r -> 0) and
// g -> -256/315 + (256/735) r^-2 (r -> infinity) replace the expression
// where its terms cancel numerically.
// ---------------------------------------------------------------------------
static double velocity_shear_propagator_kernel(const double r)
{
  if (r < 2.0e-3) {
    return -(256.0/315.0)*r*r;
  }
  if (r > 80.0) {
    return -256.0/315.0 + (256.0/735.0)/(r*r);
  }
  const double x = (std::abs(r - 1.0) < 1.0e-12) ? 1.0 + 1.0e-12 : r;
  const double x2 = x*x;
  const double logarithm = std::log(std::abs((1.0 + x)/(1.0 - x)));
  const double difference = x2 - 1.0;
  const double fourth = difference*difference*difference*difference;
  return (2.0/21.0)*(1.0/x2 - 11.0/3.0 - 11.0*x2/3.0 + x2*x2)
         - (1.0/21.0)*fourth/(x2*x)*logarithm;
}

// ---------------------------------------------------------------------------
// Build the four loop spectra at a = 1 from the core's linear power
// (p_lin, the reader behind the core's own TATT spectra).
//
// Mode-coupling integrals. The integrand is symmetric under q <-> k - q, so
// the integral runs over the half q <= |k - q| and is doubled, which removes
// the point |k - q| -> 0:
//
//   I(k) = (1/(2 pi^2)) int dln q q^3 P(q)
//          int_{-1}^{mu_max} dmu K P(|k - q|),   mu_max = min(1, k/(2 q)),
//
// with mu the cosine between q and k. The radial rule is the trapezoid
// rule on nq nodes uniform in ln q; the angular rule is Gauss-Legendre with
// nmu nodes on [-1, mu_max], whose symmetric nodes cancel the O(k/q) pieces
// of F_2 at small q/k.
//
// Cache invalidation: rebuilt when cosmology.random changes or after
// init_velocity_shear. The core's setters draw a new cosmology.random
// whenever a table they receive differs from the installed one, so points
// that resend identical tables reuse the spectra. A run that installs a
// feedback-scaled nonlinear power after the gravity-only one
// (external_baryon_response) changes the installed table at every point
// and rebuilds at every point.
//
// Refuses: a call before the linear power is installed (set_cosmology).
// ---------------------------------------------------------------------------
static void velocity_shear_loop_spectra(void)
{
  if (1 == velocity_shear.ready &&
      velocity_shear.random_cosmology == cosmology.random) {
    return;
  }
  if (NULL == cosmology.lnPL) {
    throw py::value_error("velocity shear: the linear power is not "
      "installed; call set_cosmology first.");
  }
  const int nk = velocity_shear.nk;
  const int nq = velocity_shear.nq;
  const int nmu = velocity_shear.nmu;
  const double coverH0 = cosmology.coverH0;

  // radial nodes: the table range of the linear power, extended
  const double table_min = std::pow(10.0,
    cosmology.lnPL[0][Ntable.lnPL_nz]);
  const double table_max = std::pow(10.0,
    cosmology.lnPL[Ntable.lnPL_nk - 1][Ntable.lnPL_nz]);
  const double lnq_min = std::log(table_min*coverH0/VELOCITY_SHEAR_EXTEND);
  const double lnq_max = std::log(table_max*coverH0*VELOCITY_SHEAR_EXTEND);
  const double dlnq = (lnq_max - lnq_min)/(nq - 1);
  std::vector<double> q(nq), power_q(nq), weight_q(nq);
  for (int j=0; j<nq; j++) {
    q[j] = std::exp(lnq_min + j*dlnq);
    power_q[j] = p_lin(q[j], 1.0);
    weight_q[j] = (0 == j || nq - 1 == j) ? 0.5*dlnq : dlnq;
  }

  // angular nodes on [-1, 1]
  std::vector<double> x(nmu), weight_x(nmu);
  gsl_integration_glfixed_table* rule =
      gsl_integration_glfixed_table_alloc(nmu);
  for (int m=0; m<nmu; m++) {
    gsl_integration_glfixed_point(-1.0, 1.0, m, &x[m], &weight_x[m], rule);
  }
  gsl_integration_glfixed_table_free(rule);

  // output wavenumbers
  const double lnk_min = std::log(VELOCITY_SHEAR_KMIN*coverH0);
  const double lnk_max = std::log(VELOCITY_SHEAR_KMAX*coverH0);
  const double dlnk = (lnk_max - lnk_min)/(nk - 1);
  std::vector<double> lnk(nk);
  std::vector<double> coarse[4];
  for (int m=0; m<4; m++) {
    coarse[m].assign(nk, 0.0);
  }

  const double sqrt6 = std::sqrt(6.0);
  const double sqrt23 = std::sqrt(2.0/3.0);
  const double pi2 = M_PI*M_PI;
  #pragma omp parallel for schedule(dynamic)
  for (int i=0; i<nk; i++) {
    lnk[i] = lnk_min + i*dlnk;
    const double k = std::exp(lnk[i]);
    double d22 = 0.0, t22 = 0.0, m22 = 0.0, propagator = 0.0;
    for (int j=0; j<nq; j++) {
      const double r = q[j]/k;
      const double mu_max = std::min(1.0, 0.5/r);
      const double half = 0.5*(mu_max + 1.0);
      double sum_d = 0.0, sum_t = 0.0, sum_m = 0.0;
      for (int m=0; m<nmu; m++) {
        const double mu = -1.0 + half*(x[m] + 1.0);
        const double y = 1.0 + r*r - 2.0*r*mu;    // |k - q|^2/k^2
        const double root = std::sqrt(y);
        const double cosine = (mu - r)/root;
        const double sine2 = 1.0 - cosine*cosine;
        const double f2 = 5.0/7.0 + 0.5*cosine*(r/root + root/r)
                          + (2.0/7.0)*cosine*cosine;
        const double k34 = cosine*(2.0*cosine*(r*r + y) + 3.0*r*root
                                   + r*root*cosine*cosine)/sqrt6;
        const double other = p_lin(k*root, 1.0)*half*weight_x[m];
        sum_d += f2*sine2*other;
        sum_t += sine2*sine2*other;
        sum_m += sine2*k34*other;
      }
      const double radial = q[j]*q[j]*q[j]*power_q[j]*weight_q[j]/(2.0*pi2);
      d22 += radial*sum_d;
      t22 += radial*sum_t;
      m22 += radial*sum_m;
      propagator += q[j]*power_q[j]*weight_q[j]
                    *velocity_shear_propagator_kernel(r);
    }
    const double x13 = k*k*p_lin(k, 1.0)/(8.0*pi2)*propagator;
    coarse[0][i] = -(4.0/7.0)*d22 + x13;
    coarse[1][i] = -(1.0/7.0)*t22 - (6.0/7.0)*sqrt23*m22;
    coarse[2][i] = (2.0/21.0)*t22 - (2.0/7.0)*sqrt23*m22;
    coarse[3][i] = (8.0/49.0)*t22;
  }

  // cubic spline in ln k onto the fine read table
  const int nfine = (nk - 1)*VELOCITY_SHEAR_REFINE + 1;
  gsl_interp_accel* accel = gsl_interp_accel_alloc();
  gsl_spline* spline = gsl_spline_alloc(gsl_interp_cspline, nk);
  for (int m=0; m<4; m++) {
    gsl_spline_init(spline, lnk.data(), coarse[m].data(), nk);
    velocity_shear.fine[m].assign(nfine, 0.0);
    for (int i=0; i<nfine; i++) {
      const double node = std::min(lnk_min + i*dlnk/VELOCITY_SHEAR_REFINE,
                                   lnk[nk - 1]);
      velocity_shear.fine[m][i] = gsl_spline_eval(spline, node, accel);
    }
  }
  gsl_spline_free(spline);
  gsl_interp_accel_free(accel);
  velocity_shear.lnk_min = lnk_min;
  velocity_shear.dlnk = dlnk/VELOCITY_SHEAR_REFINE;
  velocity_shear.random_cosmology = cosmology.random;
  velocity_shear.ready = 1;
}

// ---------------------------------------------------------------------------
// The four loop spectra of the current cosmology at a = 1, on the table
// velocity_shear_power_rows reads. Tests compare them with independent
// calculations and notebooks plot them; the likelihood does not call this.
//
// Returns:
//   dictionary: "k" [h/Mpc] and "X", "P_0EtE", "P_E2tE", "P_tEtE"
//   [(Mpc/h)^3], each of length (nk - 1) VELOCITY_SHEAR_REFINE + 1
//
// Refuses: a call before init_velocity_shear or before the linear power
// is installed.
// ---------------------------------------------------------------------------
static py::dict velocity_shear_spectra(void)
{
  if (velocity_shear.nk <= 0) {
    throw py::value_error("velocity_shear_spectra: call "
      "init_velocity_shear first.");
  }
  velocity_shear_loop_spectra();
  const int nfine = (int) velocity_shear.fine[0].size();
  const double coverH0 = cosmology.coverH0;
  const char* names[4] = {"X", "P_0EtE", "P_E2tE", "P_tEtE"};
  py::dict result;
  py::array_t<double> k(nfine);
  for (int i=0; i<nfine; i++) {
    k.mutable_data()[i] = std::exp(velocity_shear.lnk_min
                                   + i*velocity_shear.dlnk)/coverH0;
  }
  result["k"] = k;
  for (int m=0; m<4; m++) {
    py::array_t<double> values(nfine);
    for (int i=0; i<nfine; i++) {
      values.mutable_data()[i] = velocity_shear.fine[m][i]
                                 *coverH0*coverH0*coverH0;
    }
    result[names[m]] = values;
  }
  return result;
}

// ---------------------------------------------------------------------------
// E-mode shear power added by the velocity-shear operator, for the
// requested source-bin pairs: the Limber integral of the increment written
// at the top of this block. It follows the core's shear spectra
// (C_ss_tomo_limber_nointerp_ells): Gauss-Legendre nodes in the scale
// factor between the far edge of the shifted source sample and
// z = min(max(first table redshift, 1e-6), 0.01), the same kernels W_kappa
// and W_source, the same amplitudes IA_A1_Z1, IA_A2_Z1 and IA_BTA_Z1, the
// Limber wavenumber k = (ell + 1/2)/chi and the curved-sky factor
// ell (ell-1) (ell+1) (ell+2)/(ell + 1/2)^4. The likelihood adds the result
// to the E-mode rows of shear_power_rows before the xi transform. The
// B-mode rows receive nothing.
//
// The nodes and weights equal those of the core when the last n(z) sample
// of every source bin is zero, as in the shipped DES Y3 setup
// (zero_at_measured_edges, zmax = 3.1, DES_DZ_S* <= 0.1). For a nonzero
// last sample the core adapts its rule to the edge of n(z) (shear_nodes,
// cosmo2D.c); this function does not.
//
// Call it after the cosmology, the source sample and set_nuisance_ia are
// in place, as shear_power_rows is.
//
// Parameters:
//   ell  - multipoles [nell] (need not be integers)
//   bins - source-bin pairs [row, 2]; (i, j) and (j, i) give the same row
//   ct   - velocity-shear amplitude: C_t(z) = ct C_1(z)
//
// Returns:
//   Delta C_ell^E [row, nell]; zeros when ct = 0
//
// Refuses: a call before init_velocity_shear; an IA model other than TATT
// (NLA is TATT with A_2 = b_TA = 0 in this project); the halo-model IA
// branch, which replaces the TATT integrand; a non-finite ct; a pair table
// not shaped [row, 2] or a bin outside the current source sample; a
// multipole that is not finite or not above -1/2; a nonzero ct before the
// linear power is installed.
// ---------------------------------------------------------------------------
static py::array_t<double> velocity_shear_power_rows(
    const py::array_t<double, py::array::c_style |
      py::array::forcecast>& ell, // multipoles [nell]
    const py::array_t<int, py::array::c_style |
      py::array::forcecast>& bins, // bin pairs [rows,2]
    const double ct // velocity-shear amplitude C_t/C_1
  )
{
  if (velocity_shear.nk <= 0) {
    throw py::value_error("velocity_shear_power_rows: call "
      "init_velocity_shear first.");
  }
  if (1 != ell.ndim() || 0 == ell.shape(0)) {
    throw py::value_error("velocity_shear_power_rows: ell must be a "
      "nonempty one-dimensional array.");
  }
  if (2 != bins.ndim() || 2 != bins.shape(1) || 0 == bins.shape(0)) {
    throw py::value_error("velocity_shear_power_rows: shear pairs require "
      "a nonempty [row,2] array.");
  }
  if (!std::isfinite(ct)) {
    throw py::value_error("velocity_shear_power_rows: ct must be finite.");
  }
  if (IA_MODEL_TATT != nuisance.IA_MODEL) {
    throw py::value_error("velocity_shear_power_rows: the velocity-shear "
      "term extends TATT; select ia_model = 1 in init_IA.");
  }
  if (1 == get_include_halo_IA()) {
    throw py::value_error("velocity_shear_power_rows: the halo-model IA "
      "branch replaces the TATT integrand; set include_halo_IA = 0.");
  }
  const int max_count = std::numeric_limits<int>::max();
  if (bins.shape(0) > max_count || ell.shape(0) > max_count) {
    throw py::value_error("velocity_shear_power_rows: input shape exceeds "
      "the native index range.");
  }
  const int nrow = (int) bins.shape(0);
  const int nell = (int) ell.shape(0);
  const int nbin = redshift.shear_nbin;
  if (nbin > 0 && nbin > max_count/nbin) {
    throw py::value_error("velocity_shear_power_rows: too many source bins.");
  }
  for (int row=0; row<nrow; row++) {
    const int first = bins.data()[2*row];
    const int second = bins.data()[2*row + 1];
    if (first < 0 || first >= nbin || second < 0 || second >= nbin) {
      throw py::value_error("velocity_shear_power_rows: requested shear "
        "bin is outside the current sample.");
    }
  }
  for (int i=0; i<nell; i++) {
    if (!std::isfinite(ell.data()[i]) || ell.data()[i] <= -0.5) {
      throw py::value_error("velocity_shear_power_rows: every ell must be "
        "finite and larger than -1/2.");
    }
  }
  py::array_t<double> result({nrow, nell});
  std::fill_n(result.mutable_data(), (size_t) nrow*nell, 0.0);
  if (0.0 == ct) {
    return result;
  }

  velocity_shear_loop_spectra();

  // ---------------------------------------------------------------------
  // Quadrature nodes: the first order that the core's shear spectra try,
  // the integration_accuracy ladder times integration_accuracy_ss.
  // ---------------------------------------------------------------------
  const int hdi = std::abs(Ntable.high_def_integration);
  const int szint = (0 == hdi) ? 96 :
                    (1 == hdi) ? 128 :
                    (2 == hdi) ? 256 :
                    (3 == hdi) ? 512 :
                    (4 == hdi) ? 1024 :
                    (5 == hdi) ? 2048 :
                    (6 == hdi) ? 4096 : 8192;
  if (NULL == cosmology.chi || NULL == cosmology.G ||
      NULL == redshift.shear_zdist_table) {
    throw py::value_error("velocity_shear_power_rows: initialize distances, "
      "growth and source redshifts first.");
  }
  const double amin = 1.0/(zmax_source_photoz() + 1.0);
  const double amax = 1.0/(1.0 +
    fmin(fmax(redshift.shear_zdist_zall[RANGE_MIN], 1.0e-6), 0.01));
  if (!std::isfinite(amin) || !std::isfinite(amax) || !(amin < amax)) {
    throw py::value_error("velocity_shear_power_rows: invalid source "
      "integration interval.");
  }
  const double requested = std::ceil(szint*Ntable.integration_accuracy_ss);
  const int per_node_limit = max_count/std::max(4, nbin);
  if (!(requested >= 1.0 && requested <= per_node_limit)) {
    throw py::value_error("velocity_shear_power_rows: integration grid "
      "exceeds the native index range.");
  }
  gsl_integration_glfixed_table* w = malloc_gslint_glfixed_scaled(szint,
    Ntable.integration_accuracy_ss, 1, "integration_accuracy_ss");
  if (NULL == w) {
    throw py::value_error("velocity_shear_power_rows: quadrature allocation "
      "failed.");
  }
  const int npts = (int) w->n;

  // ---------------------------------------------------------------------
  // Per node, single-threaded (the kernel functions build their static
  // tables on first use): measure[p] = weight * dchi/da / chi^2 * D^4,
  // ln chi, and per bin W_kappa, W_source, C_1, C_2 and b_TA.
  // ---------------------------------------------------------------------
  std::vector<double> measure(npts), lnchi(npts);
  std::vector<double> WK(nbin*npts), WS(nbin*npts);
  std::vector<double> C1(nbin*npts), C2(nbin*npts), BTA(nbin*npts);
  for (int p=0; p<npts; p++) {
    double a, weight;
    gsl_integration_glfixed_point(amin, amax, p, &a, &weight, w);
    const struct chis chidchi = chi_all(a);
    const double fK = chidchi.chi;
    if (!(fK > 0.0) || !std::isfinite(fK)) {
      gsl_integration_glfixed_table_free(w);
      throw py::value_error("velocity_shear_power_rows: comoving distance "
        "must be finite and positive.");
    }
    const double growth = growfac(a);
    const double hoh0 = hoverh0v2(a, chidchi.dchida);
    measure[p] = weight*chidchi.dchida/(fK*fK)*growth*growth*growth*growth;
    lnchi[p] = std::log(fK);
    for (int b=0; b<nbin; b++) {
      WK[b*npts + p] = W_kappa(a, fK, b);
      WS[b*npts + p] = W_source(a, b, hoh0);
      C1[b*npts + p] = IA_A1_Z1(a, growth, b);
      C2[b*npts + p] = IA_A2_Z1(a, growth, b);
      BTA[b*npts + p] = IA_BTA_Z1(a, growth, b);
    }
  }
  gsl_integration_glfixed_table_free(w);

  // ---------------------------------------------------------------------
  // Radial coefficients of the four spectra, once per unordered bin pair
  // (pair[row] names the pair of each requested row).
  // ---------------------------------------------------------------------
  std::vector<int> slot(nbin*nbin, -1);
  std::vector<int> pair(nrow);
  std::vector<double> coefficient;
  int npair = 0;
  for (int row=0; row<nrow; row++) {
    const int n1 = std::min(bins.data()[2*row], bins.data()[2*row + 1]);
    const int n2 = std::max(bins.data()[2*row], bins.data()[2*row + 1]);
    if (slot[n1*nbin + n2] >= 0) {
      pair[row] = slot[n1*nbin + n2];
      continue;
    }
    slot[n1*nbin + n2] = npair;
    pair[row] = npair;
    coefficient.resize((size_t) (npair + 1)*4*npts);
    double* weight = coefficient.data() + (size_t) npair*4*npts;
    npair++;
    for (int p=0; p<npts; p++) {
      const double WK1 = WK[n1*npts + p], WK2 = WK[n2*npts + p];
      const double WS1 = WS[n1*npts + p], WS2 = WS[n2*npts + p];
      const double C11 = C1[n1*npts + p], C12 = C1[n2*npts + p];
      const double C21 = C2[n1*npts + p], C22 = C2[n2*npts + p];
      const double bta1 = BTA[n1*npts + p], bta2 = BTA[n2*npts + p];
      const double Ct1 = ct*C11, Ct2 = ct*C12;
      weight[0*npts + p] = measure[p]*(-WS1*WK2*Ct1 - WS2*WK1*Ct2
                             + WS1*WS2*(C11*Ct2 + C12*Ct1));
      weight[1*npts + p] = measure[p]*WS1*WS2*(C11*bta1*Ct2 + C12*bta2*Ct1);
      weight[2*npts + p] = -5.0*measure[p]*WS1*WS2*(C21*Ct2 + C22*Ct1);
      weight[3*npts + p] = measure[p]*WS1*WS2*Ct1*Ct2;
    }
  }

  // ---------------------------------------------------------------------
  // Limber sums. Per multipole: the four spectra at the Limber wavenumber
  // of every node (linear interpolation on the fine ln k table, zero
  // outside it), then one sum per bin pair. Each multipole is computed by
  // one thread with fixed summation order, so the result does not depend
  // on the thread count.
  // ---------------------------------------------------------------------
  const int nfine = (int) velocity_shear.fine[0].size();
  const double lnk_min = velocity_shear.lnk_min;
  const double dlnk = velocity_shear.dlnk;
  const double lnk_max = lnk_min + (nfine - 1)*dlnk;
  std::vector<double> sums((size_t) npair*nell);
  #pragma omp parallel
  {
    std::vector<double> value((size_t) 4*npts);
    #pragma omp for schedule(static)
    for (int i=0; i<nell; i++) {
      const double l = ell.data()[i];
      const double x = l + 0.5;
      const double lnell = std::log(x);
      const double prefactor = l*(l - 1.0)*(l + 1.0)*(l + 2.0)/(x*x*x*x);
      for (int p=0; p<npts; p++) {
        const double lnk = lnell - lnchi[p];
        if (!(lnk >= lnk_min && lnk <= lnk_max)) {
          for (int m=0; m<4; m++) {
            value[m*npts + p] = 0.0;
          }
          continue;
        }
        const double position = (lnk - lnk_min)/dlnk;
        const int index = std::min((int) position, nfine - 2);
        const double fraction = position - index;
        for (int m=0; m<4; m++) {
          const double* table = velocity_shear.fine[m].data();
          value[m*npts + p] =
            table[index] + fraction*(table[index + 1] - table[index]);
        }
      }
      for (int n=0; n<npair; n++) {
        const double* weight = coefficient.data() + (size_t) n*4*npts;
        double sum = 0.0;
        for (int j=0; j<4*npts; j++) {
          sum += weight[j]*value[j];
        }
        sums[(size_t) n*nell + i] = prefactor*sum;
      }
    }
  }
  for (int row=0; row<nrow; row++) {
    const double* source = sums.data() + (size_t) pair[row]*nell;
    std::copy(source, source + nell, result.mutable_data() + (size_t) row*nell);
  }
  return result;
}

// Register the existing two-point initializers and spectra beside the
// three-point kernels. Both probes use this project's native state.
PYBIND11_MODULE(cosmolike_des_3pcf_interface, module)
{
  cosmolike_interface::bind_pt_cfastpt(module);
  module.def("growfac", &cosmolike_interface::growfac_cpp,
      "Linear growth factor D(a), normalized to D(1) = 1.", py::arg("a"));
  module.def("p_lin", &cosmolike_interface::p_lin_cpp,
      "Linear power in (c/H0)^3 at k in H0/c.", py::arg("k"), py::arg("a"));

  module.doc() =
      "Physical shear bispectra, transforms and aperture covariance.";
  cosmolike_interface::bind_threepcf(module);
  cosmolike_interface::bind_threepcf_physics(module);
  cosmolike_interface::bind_threepcf_transform(module);
  // has_covariance tells Python which build it loaded: True when the
  // covariance functions exist, False when the build omitted them, so
  // Python code can check the build before calling a covariance function.
#ifndef COSMOLIKE_NO_COVARIANCE
  cosmolike_interface::bind_threepcf_covariance(module);
  module.attr("has_covariance") = true;
#else
  module.attr("has_covariance") = false;
#endif


  module.def("init_ntable_ell_internal",
      &cosmolike_interface::init_ntable_ell_internal,
      "Coarse exact-quadrature ell nodes of the C_ss/C_gs/C_gk/C_ks "
      "tables and of the scale-cut tables' ell axis, cubic-spline "
      "upsampled to N_ell; 0 = exact per-node quadrature",
      (py::arg("nell_internal") = 192).none(false)
    );

  // accuracy_boost scales the interpolation tables. The magnitude of
  // integration_accuracy selects the quadrature level. Each factor
  // multiplies the node count for one probe and defaults to one.
  // ss measures shear, gs galaxy-galaxy lensing and gg clustering.
  // The two-point part of this likelihood varies only ss.
  module.def("init_accuracy_boost",
      [](double accuracy_boost, int integration_accuracy,
         double integration_accuracy_ss,
         double integration_accuracy_gs,
         double integration_accuracy_gg,
         std::optional<double> internal_accuracyboost) {
        cosmolike_interface::validate_accuracy_boost(
          accuracy_boost, integration_accuracy);
        cosmolike_interface::apply_cosmo2D_accuracy_boost(
          accuracy_boost, integration_accuracy, integration_accuracy_ss,
          integration_accuracy_gs, integration_accuracy_gg);
        cosmolike_interface::apply_redshift_spline_accuracy_boost(
          accuracy_boost);
        cosmolike_interface::apply_nonlimber_accuracy_boost(
          accuracy_boost);
        cosmolike_interface::apply_halo_accuracy_boost(accuracy_boost);
        cosmolike_interface::apply_cosmo3D_accuracy_boost(
          accuracy_boost);
        cosmolike_interface::apply_pt_cfastpt_accuracy_boost(
          accuracy_boost, internal_accuracyboost);
        Ntable.random = cosmolike_interface::RandomNumber::get_instance().get();
        spdlog::debug("{}: {}", "init_accuracy_boost",
                  cosmolike_interface::errends);
      },
      "accuracy_boost scales the tables; integration_accuracy selects the "
      "quadrature level; integration_accuracy_<probe> multiplies the nodes "
      "of one probe. internal_accuracyboost replaces, for this call only, "
      "the stored C FAST-PT ratio of convolution grid to output grid. "
      "Larger values are slower",
      (py::arg("accuracy_boost") = 1.0).none(false),
      (py::arg("integration_accuracy") = 0).none(false),
      (py::arg("integration_accuracy_ss") = 1.0).none(false),
      (py::arg("integration_accuracy_gs") = 1.0).none(false),
      (py::arg("integration_accuracy_gg") = 1.0).none(false),
      py::kw_only(), py::arg("internal_accuracyboost") = py::none()
    );

  module.def("get_shear_quadrature_nodes", &get_shear_quadrature_nodes,
      "Last resolved shear order in this model, or zero if unavailable.");

  module.def("init_photoz_histogram_akima",
      &cosmolike_interface::init_photoz_histogram_akima,
      "Select n(z): 0 original midpoint curve, 1 histogram + Akima",
      (py::arg("enabled") = 0).none(false),
      (py::arg("preparation_factor") = 3).none(false)
    );

  module.def("init_photoz_conventions",
      &cosmolike_interface::init_photoz_conventions,
      "Set the n(z) interpolation type (0: cspline, 1: linear, 2+: steffen) "
      "and the n(z) file z-column convention (0: Z_LOW, 1: Z_MID)",
      (py::arg("interpolation_type") = 0).none(false),
      (py::arg("zmid_convention") = 0).none(false)
    );

  module.def("init_fpt_internal_boost",
      &cosmolike_interface::init_fpt_internal_boost,
      "Set the C-FAST-PT internal (convolution) grid as a fraction of the "
      "output table (1.0 = grids equal, the exact legacy path)",
      (py::arg("internal_boost") = 1.0).none(false)
    );

  module.def("init_include_halo_IA",
      &cosmolike_interface::init_include_halo_IA,
      "Cosmic shear and ggl: 0 = the init_IA model (default), 1 = "
      "halo-model IA (Fortuna et al. 2021; NLA, Limber gs, no HOD; "
      "needs set_nuisance_ia_halo)",
      (py::arg("include_halo_IA") = 0).none(false)
    );

  module.def("init_velocity_shear",
      &init_velocity_shear,
      "Set the quadrature sizes of the velocity-shear loop integrals of the "
      "two-point prediction: nk output wavenumbers, nq radial nodes "
      "(uniform in ln q) and nmu Gauss-Legendre angular nodes",
      py::arg("nk").none(false),
      py::arg("nq").none(false),
      py::arg("nmu").none(false)
    );

  module.def("velocity_shear_spectra",
      &velocity_shear_spectra,
      "The four velocity-shear loop spectra of the current cosmology at "
      "a = 1: dictionary with k [h/Mpc] and X, P_0EtE, P_E2tE, P_tEtE "
      "[(Mpc/h)^3]"
    );

  module.def("velocity_shear_power_rows",
      &velocity_shear_power_rows,
      "E-mode shear power added by the velocity-shear IA operator "
      "(C_t = ct C_1) for the requested source-bin pairs, [row, ell]; "
      "add it to the E-mode rows of shear_power_rows",
      py::arg("ell").none(false),
      py::arg("bins").none(false),
      py::arg("ct").none(false)
    );

  module.def("init_cosmo_runmode",
      &cosmolike_interface::init_cosmo_runmode,
      "Init Run Mode (should we force the matter power spectrum to be linear)",
      py::arg("is_linear").none(false)
    );

  module.def("init_IA",
      [](const int ia_model, const int ia_redshift_evolution,
         const int ia_code) {
        if (0 != ia_code) {
          spdlog::critical("des_3pcf supports only IA_code = 0 "
                           "(C-FAST-PT); got {}", ia_code);
          std::exit(1);
        }
        cosmolike_interface::init_IA_fastpt(
            ia_model, ia_redshift_evolution, ia_code);
      },
      "Init IA options; des_3pcf supports IA_code = 0 (C-FAST-PT)",
      py::arg("ia_model").none(false).noconvert(),
      py::arg("ia_redshift_evolution").none(false).noconvert(),
      py::arg("ia_code").none(false).noconvert()
    );

  module.def("init_probes",
      &cosmolike_interface::init_probes,
      "Init Probes (cosmic shear or 2x2pt or 3x2pt...)",
      py::arg("possible_probes").none(false)
    );

  module.def("initial_setup",
      []() {
        cosmolike_interface::initial_setup();
        reset_threepcf_core_bridge();
        cosmolike_interface::reset_threepcf_state();
        velocity_shear = {};
      },
      "Initialize Cosmolike Variables to their Default Values"
    );

  module.def("init_lens_sample_size",
      &cosmolike_interface::set_lens_sample_size,
      "Set the lens number of tomo bins",
      py::arg("Ntomo").none(false).noconvert()
    );

  module.def("init_source_sample_size",
      &cosmolike_interface::set_source_sample_size,
      "Set the source number of tomo bins",
      py::arg("Ntomo").none(false).noconvert()
    );

  module.def("init_ntomo_powerspectra",
    &cosmolike_interface::init_ntomo_powerspectra,
    "Set the number of power spectra"
  );

  // Install the feedback-corrected nonlinear spectrum after the owned
  // 3pcf model has copied its DMO inputs. The shared setter performs the
  // same validation and cache invalidation as set_cosmology below.
  module.def("set_non_linear_power_spectrum",
      [](const cosmolike_interface::CosmologyArray& io_logk,
         const cosmolike_interface::CosmologyArray& io_z,
         const cosmolike_interface::CosmologyArray& io_power)
      {
        using namespace cosmolike_interface;
        // These views borrow the NumPy columns until the setter copies
        // the feedback spectrum into the core's own power table.
        const std::span<const double> logk =
            cosmology_column(io_logk, "log10k");
        const std::span<const double> redshift = cosmology_column(io_z, "z");
        const std::span<const double> power = cosmology_column(io_power, "lnP");
        set_non_linear_power_spectrum(logk, redshift, power);
      },
      "Set ln P_nonlinear, P in (Mpc/h)^3, on grids of log10 k (k in h/Mpc) "
      "and z. lnP is flat with z varying fastest: "
      "lnP[i*nz + j] = ln P(k_i, z_j)",
      py::arg("log10k").none(false),
      py::arg("z").none(false),
      py::arg("lnP").none(false)
    );

  module.def("set_cosmology",
      [](const double omega_matter,
         const double hubble,
         const cosmolike_interface::CosmologyArray& io_log10k_2D,
         const cosmolike_interface::CosmologyArray& io_z_2D,
         const cosmolike_interface::CosmologyArray& io_lnP_linear,
         const cosmolike_interface::CosmologyArray& io_lnP_nonlinear,
         const cosmolike_interface::CosmologyArray& io_G,
         const cosmolike_interface::CosmologyArray& io_z_1D,
         const cosmolike_interface::CosmologyArray& io_chi,
         const double omega_baryon,
         const cosmolike_interface::CosmologyArray& io_z_G,
         const double omega_nu_h2,
         const cosmolike_interface::CosmologyArray& io_lnP_linear_cb)
      {
        spdlog::debug("\x1b[90m{}\x1b[0m: Begins", "set_cosmology");
        using namespace cosmolike_interface;
        // Validate every view before changing any cosmological state.
        const std::span<const double> logk =
            cosmology_column(io_log10k_2D, "log10k_2D");
        const std::span<const double> z_power =
            cosmology_column(io_z_2D, "z_2D");
        const std::span<const double> linear =
            cosmology_column(io_lnP_linear, "lnP_linear");
        const std::span<const double> cb =
            cosmology_column(io_lnP_linear_cb, "lnP_linear_cb");
        const std::span<const double> nonlinear =
            cosmology_column(io_lnP_nonlinear, "lnP_nonlinear");
        const std::span<const double> growth = cosmology_column(io_G, "G");
        const std::span<const double> z_growth =
            cosmology_column(io_z_G, "z_G");
        const std::span<const double> z_distance =
            cosmology_column(io_z_1D, "z_1D");
        const std::span<const double> distance =
            cosmology_column(io_chi, "chi");

        set_cosmological_parameters(omega_matter, omega_baryon, hubble,
                                    omega_nu_h2);
        set_linear_power_spectrum(logk, z_power, linear);
        // An omitted cold-matter + baryon table clears the previous one.
        set_linear_power_spectrum_cb(logk, z_power, cb);
        set_non_linear_power_spectrum(logk, z_power, nonlinear);
        // G can have a denser redshift grid than CAMB's transfer tables.
        set_growth(z_growth.empty() ? z_power : z_growth, growth);
        set_distances(z_distance, distance);
        spdlog::debug("\x1b[90m{}\x1b[0m: Ends", "set_cosmology");
      },
      "Set the cosmology. H0 in km/s/Mpc; log10k_2D = log10 of k in h/Mpc; "
      "lnP = ln of P in (Mpc/h)^3, with z as the fastest index; "
      "G = D(z) (1 + z); chi in Mpc/h; omegan2 = Omega_nu h^2; "
      "lnP_linear_cb = the linear power of cold dark matter + baryons",
       py::arg("omegam").none(false),
       py::arg("H0").none(false),
       py::arg("log10k_2D").none(false),
       py::arg("z_2D").none(false),
       py::arg("lnP_linear").none(false),
       py::arg("lnP_nonlinear").none(false),
       py::arg("G").none(false),
       py::arg("z_1D").none(false),
       py::arg("chi").none(false),
       py::arg("omegab").none(false) = 0.0,
       py::arg("z_G").none(false) = cosmolike_interface::CosmologyArray(0),
       // Omega_nu h^2 of the massive neutrinos (CAMB's omnuh2)
       py::arg("omegan2").none(false) = 0.0,
       // ln P_cb [(Mpc/h)^3], flattened as lnP_linear; empty = none
       py::arg("lnP_linear_cb").none(false) =
         cosmolike_interface::CosmologyArray(0),
       py::return_value_policy::move
    );

  module.def("set_nuisance_ia",
      &cosmolike_interface::set_nuisance_IA,
      "Set nuisance Intrinsic Alignment (IA) amplitudes",
      py::arg("A1").none(false),
      py::arg("A2").none(false),
      py::arg("B_TA").none(false),
      py::return_value_policy::move
    );

  module.def("set_nuisance_shear_calib",
      &cosmolike_interface::set_nuisance_shear_calib,
      "Set nuisance shear calibration amplitudes",
      py::arg("M").none(false),
      py::return_value_policy::move
    );

  module.def("set_nuisance_shear_photoz",
      &cosmolike_interface::set_nuisance_shear_photoz,
      "Set nuisance shear photo-z bias amplitudes",
      py::arg("bias").none(false),
      py::return_value_policy::move
    );

  module.def("set_lens_sample",
      &cosmolike_interface::set_lens_sample,
      "Set the lens n(z) from a numpy n(z) histogram",
      py::arg("nofz").none(false)
    );

  module.def("set_source_sample",
      &cosmolike_interface::set_source_sample,
      "Set the source n(z) from a numpy n(z) histogram",
      py::arg("nofz").none(false)
    );

  module.def("reset_bary_struct",
      &reset_bary_struct,
       "Set the Baryon Functions to not contaminate the MPS w/ Baryon effects"
    );

  module.def("C_ss_tomo_limber",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::C_ss_tomo_limber_cpp
      ),
      "Compute shear-shear (fourier - limber) data vector at a single"
      " tomographic bin and ell value",
      py::arg("l").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert()
    );

  module.def("C_ss_tomo_limber",
      py::overload_cast<arma::Col<double>>(
        &cosmolike_interface::C_ss_tomo_limber_cpp),
      "Compute shear-shear (fourier - limber) data vector at all tomographic"
      " bins and many ell (vectorized). Returns (EE, BB); only the pairs "
      "ni <= nj are filled, the others are 0",
      py::arg("l").none(false),
      py::return_value_policy::move
    );
}
