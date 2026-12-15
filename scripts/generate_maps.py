"""Fit and generate a bounded GPTG shear-map pilot on the DES Y3 footprint.

GPTG (general point-transformed Gaussian, Zhong et al., arXiv:2411.04759)
makes a non-Gaussian convergence map kappa in three steps:

  1. draw a correlated Gaussian field on the sphere;
  2. apply one monotone function to the value of every pixel (the point
     transformation);
  3. rescale to the physical amplitude.

The Gaussian spectra are chosen so that the transformed field has the
target convergence power. The shear maps then follow from kappa in
harmonic space, and white shape noise is added per pixel. The footprint
is the HEALPix pixel list of the downloaded CosmoGrid DES Y3 maps
(chains/rafael/maps_cov_512_v2/indices_512.npy).

This is a research implementation of that method, not the authors'
released code or fitted model. Its first calibration (the fit operation)
uses a masked convergence reconstruction and an approximate E-minus-B
spectrum. Forward comparisons expose the errors from those
approximations. Generated maps must not be called validated DES
simulations on the basis of this fit.

Dependencies: numpy, scipy, ducc0, PyYAML, astropy and astropy-healpix.
Use one BLAS thread and between one and eight native transform workers
(--workers; the command refuses more). Run from this folder:

  python generate_maps.py fit --runs 32
  python generate_maps.py generate --count 64

The two commands are separate operations. The generate operation only
reproduces the original 64-map pilot; the ensemble entry point is
scripts/generate_ensemble_mpi.py, which imports this module. Generated
maps and fit products stay under the project's ignored chains/gptg_method
directory.
"""

import argparse
import os
from pathlib import Path
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
# Preserve an explicit MPI/Slurm allocation when this module is imported.
os.environ.setdefault('OMP_NUM_THREADS', '4')

from astropy import units as u
from astropy_healpix import HEALPix
import ducc0
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import roots_hermitenorm, roots_legendre, ndtri, expit
import yaml

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / 'chains' / 'gptg_method'
# First random seeds: the digits of arXiv 2411.04759 (the GPTG paper)
# behind a leading 2 (this pilot), 3 (ensemble comparison group) or 4
# (ensemble validation group). Map n of a group uses its start + n.
PILOT_SEED_START = 241104759
COMPARISON_SEED_START = 341104759
VALIDATION_SEED_START = 441104759
# Iterative harmonic solve (ducc0 pseudo_analysis) of every generator.
# gpu_scalar_sht.solve's defaults equal these values numerically, but its
# tolerance bounds the conjugate-gradient normal residual, a different
# quantity from ducc0's epsilon, so the constants are not shared there.
SOLVER_MAXITER = 30
SOLVER_EPSILON = 1.e-6


def transform(
    gaussian,  # input samples of the latent standard normal field
    parameters,  # five parameters of the Gaussian-to-convergence point transform
):
    """Evaluate the five-parameter unnormalized point transformation.

    The function is the five-parameter family of Zhong et al.
    (arXiv:2411.04759): for a Gaussian value x and parameters
    (a1, a2, b, x0, t),

        y(x) = (exp(a1 x - a1^2/2) + b x) * exp((a2 - a1)/t * ln(1 + exp(t (x - x0)))),

    so the logarithmic slope moves from a1 below x0 to a2 above it, over a
    transition of width about 1/t. The input is a unit-variance Gaussian
    field. logaddexp evaluates
    log(1+exp(x)) without overflowing. Normalization and physical amplitude
    are applied separately, with their Gaussian expectations held fixed.
    """
    (
        a1,
        a2,
        b,
        x0,
        transition,
    ) = parameters
    return (np.exp(a1*gaussian-a1*a1/2.)+b*gaussian) * np.exp(
        (a2-a1)/transition*np.logaddexp(0., transition*(gaussian-x0)),
    )


def normalized_transform(
    gaussian,  # input samples of the latent standard normal field
    parameters,  # five parameters of the Gaussian-to-convergence point transform
    nodes,  # nodes for Gaussian quadrature over the latent normal field
    weights,  # quadrature weights for the latent normal field
):
    """Subtract the ensemble mean and divide by its ensemble standard deviation.

    This is not a per-map rescaling: normalizing each simulated map by its
    measured scatter would remove fluctuations needed by a covariance test.
    A physical convergence amplitude is restored after this unit conversion.
    """
    values = transform(
        gaussian=nodes,
        parameters=parameters,
    )
    mean = weights @ values
    variance = weights @ (values-mean)**2
    return (transform(
        gaussian=gaussian,
        parameters=parameters,
    )-mean)/np.sqrt(variance)


def transform_slope_sign(
    gaussian,  # input samples of the latent standard normal field
    parameters,  # five parameters of the Gaussian-to-convergence point transform
):
    """Return the derivative divided by its positive transition factor.

    A good fit to central quantiles can still turn over in a tail. Such a
    fit is not the monotone inverse-Gaussianization assumed by the method.
    This check covers the fitted quantiles and the Gaussian quadrature tails.
    """
    (
        a1,
        a2,
        b,
        x0,
        transition,
    ) = parameters
    exponential = np.exp(a1*gaussian-a1*a1/2.)
    return (a1*exponential+b + (exponential+b*gaussian)*(a2-a1)
            * expit(transition*(gaussian-x0)))


def harmonic_indices(lmax):
    """Name ell for the m-major triangular harmonic storage used by ducc0.

    ducc0 stores the coefficients a_lm of a real field only for m >= 0,
    m-major: first m = 0 with l = 0..lmax, then m = 1 with l = 1..lmax, and
    so on. The returned array gives the ell of each stored position, so
    ell-dependent factors can multiply the whole coefficient array at once.
    """
    return np.concatenate([np.arange(m, lmax+1) for m in range(lmax+1)])


def spectra(
    first,  # packed harmonic coefficients of the first field
    second,  # packed harmonic coefficients of the second field
    ell,  # multipoles of the requested spectra
    lmax,  # largest spherical harmonic degree retained
):
    """Average a_lm b_lm* over m, including the unstored negative m modes."""
    products = (first*second.conj()).real.copy()
    products[lmax+1:] *= 2.
    return np.bincount(
        ell,
        weights=products,
        minlength=lmax+1,
    )/(2*np.arange(lmax+1)+1)


def aperture_weights(
    indices,  # one-dimensional HEALPix RING pixel IDs at the given NSIDE
    nside=512,  # map resolution; the angular apertures stay fixed
):
    """Build the fixed tangential-shear weights without reading any map.

    Equal-area HEALPix pixels approximate the angular integral. The Gaussian
    Q filter is truncated at four aperture radii, retaining 99.698% of its
    flat-sky radial weight. Disk counts reject footprint edges first; a
    second check requires 99% of the truncated filter weight at both radii.
    This also detects small mask holes near a filter's peak. The exact
    retained weight is saved; missing pixels are never filled with zero.

    Arguments:
      indices = one-dimensional HEALPix RING pixel IDs at the given NSIDE.
      nside   = map resolution; the angular apertures stay fixed.
    Returns:
      first, second = sparse [128,npixel] matrices multiplying g1 and g2.
      geometry = [64,5] center pixel ID, RA, Dec, two retained Q weights.
    Raises:
      ValueError if there are fewer than 64 sufficiently enclosed centers.
    """
    healpix = HEALPix(nside=nside, order="ring")
    longitude, latitude = healpix.healpix_to_lonlat(healpix_index=indices)
    ra = longitude.to_value(unit=u.rad)
    dec = latitude.to_value(unit=u.rad)
    xyz = np.column_stack(
        (
            np.cos(dec) * np.cos(ra),
            np.cos(dec) * np.sin(ra),
            np.sin(dec),
        ),
    )
    tree = cKDTree(data=xyz)
    # 60 arcminutes is the larger aperture radius; four radii span 4 degrees.
    radii = np.deg2rad([0.5, 1.0])
    outer_angle = 4. * radii[-1]
    chord = 2. * np.sin(outer_angle / 2.)
    pixel_area = 4. * np.pi / (12 * nside**2)
    expected_count = 2. * np.pi * (1. - np.cos(outer_angle)) / pixel_area
    # Pick centers from geometry alone, before any covariance is inspected.
    # The broad candidates follow the retained pixels' deterministic order.
    candidates = np.linspace(
        0,
        len(indices) - 1,
        2048,
        dtype=int,
    )
    enclosed = []
    for index in candidates:
        count = tree.query_ball_point(
            x=xyz[index],
            r=chord,
            return_length=True,
        )
        if count >= 0.99 * expected_count:
            nearby = tree.query_ball_point(x=xyz[index], r=chord)
            cosine = xyz[nearby] @ xyz[index]
            angles = np.arccos(np.clip(
                cosine,
                -1.,
                1.,
            ))
            covered = True
            for radius in radii:
                x = angles / radius
                weight = pixel_area * x**2 * np.exp(-0.5 * x**2)
                weight /= 4. * np.pi * radius**2
                weight[4. < x] = 0.
                # Integral of x^3 exp(-x^2/2)/2 from zero to four: the
                # weight of the filter truncated at 4R, 1 - 9 exp(-8) = 0.99698.
                truncated_weight = 1. - 9. * np.exp(-8.)
                if np.sum(a=weight) < 0.99 * truncated_weight:
                    covered = False
            if covered:
                enclosed.append(index)
    if 64 > len(enclosed):
        raise ValueError("Fewer than 64 enclosed centers; inspect the footprint.")
    positions = np.linspace(
        0,
        len(enclosed) - 1,
        64,
        dtype=int,
    )
    centers = np.asarray(enclosed)[positions]
    row_numbers = []
    column_numbers = []
    first_values = []
    second_values = []
    geometry = np.zeros(shape=(64, 5))
    for center_number, center in enumerate(centers):
        neighbors = tree.query_ball_point(x=xyz[center], r=chord)
        neighbors = np.asarray(neighbors, dtype=int)
        cosine = xyz[neighbors] @ xyz[center]
        angle = np.arccos(np.clip(
            cosine,
            -1.,
            1.,
        ))
        # Bearing is measured at each shear pixel, toward the aperture center.
        # Using a bearing at the center instead would rotate the wrong basis.
        east = np.column_stack(
            (
                -np.sin(ra[neighbors]),
                np.cos(ra[neighbors]),
                np.zeros(shape=len(neighbors)),
            ),
        )
        north = np.column_stack(
            (
                -np.sin(dec[neighbors]) * np.cos(ra[neighbors]),
                -np.sin(dec[neighbors]) * np.sin(ra[neighbors]),
                np.cos(dec[neighbors]),
            ),
        )
        east_projection = east @ xyz[center]
        north_projection = north @ xyz[center]
        tangent_length2 = east_projection**2 + north_projection**2
        not_center = 1.e-7 < angle
        cos2 = np.zeros(shape=len(neighbors))
        sin2 = np.zeros(shape=len(neighbors))
        cos2[not_center] = (east_projection[not_center]**2
                           - north_projection[not_center]**2)
        cos2[not_center] /= tangent_length2[not_center]
        sin2[not_center] = 2. * east_projection[not_center]
        sin2[not_center] *= north_projection[not_center]
        sin2[not_center] /= tangent_length2[not_center]
        geometry[center_number, :3] = [
            indices[center],
            np.rad2deg(ra[center]),
            np.rad2deg(dec[center]),
        ]
        for radius_index, radius in enumerate(radii):
            x = angle / radius
            weight = pixel_area * x**2 * np.exp(-0.5 * x**2)
            weight /= 4. * np.pi * radius**2
            weight[4. < x] = 0.
            weight[~not_center] = 0.
            geometry[center_number, 3 + radius_index] = np.sum(a=weight)
            used = 0. < weight
            count = np.count_nonzero(a=used)
            # [row] * count is a Python list holding this sparse-matrix row
            # number once per retained pixel: each retained pixel of this
            # aperture adds one (row, pixel column, weight) triple below.
            row_numbers.extend([radius_index * 64 + center_number] * count)
            column_numbers.extend(neighbors[used])
            first_values.extend(-weight[used] * cos2[used])
            second_values.extend(-weight[used] * sin2[used])
    shape = (128, len(indices))
    first = csr_matrix((first_values, (row_numbers, column_numbers)), shape=shape)
    second = csr_matrix((second_values, (row_numbers, column_numbers)), shape=shape)
    return (
        first,
        second,
        geometry,
    )


def setup(
    lmax,  # largest spherical harmonic degree retained
    nside=512,  # HEALPix resolution of the target sky
    indices=None,  # indices of the retained survey footprint pixels
    index_nside=512,  # HEALPix resolution at which the footprint indices were defined
):
    """Set geometry and retain the same footprint when pixels are refined.

    Input indices use RING ordering at index_nside. In NESTED ordering each
    parent has contiguous children. Convert through that ordering to select
    every child, then sort the resulting RING IDs for map storage. This keeps
    the old mask boundary; it does not supply a finer measured DES mask.
    Refining pixels does not extend the supplied harmonic spectrum.
    """
    if (1 > index_nside or nside < index_nside or nside % index_nside
            or nside & (nside-1) or index_nside & (index_nside-1)
            or not 1 <= lmax < 3*nside):
        raise ValueError('Use power-of-two NSIDE refinement and lmax < 3*NSIDE.')
    if indices is None:
        indices = np.load(file=PROJECT/'chains/rafael/maps_cov_512_v2/indices_512.npy')
    if nside != index_nside:
        parent = ducc0.healpix.Healpix_Base(index_nside, 'RING')
        target = ducc0.healpix.Healpix_Base(nside, 'RING')
        children = (nside//index_nside)**2
        nested = parent.ring2nest(indices.astype(np.int64))
        nested = (nested[:, None]*children + np.arange(children)).ravel()
        indices = np.sort(target.nest2ring(nested))
    geometry = ducc0.healpix.Healpix_Base(nside, 'RING').sht_info()
    ell = harmonic_indices(lmax=lmax)
    # factor converts convergence harmonics kappa_lm into E-mode shear
    # harmonics: -sqrt((l + 2)(l - 1)/(l (l + 1))), zero for l < 2, where a
    # spin-2 field has no modes.
    factor = np.zeros(len(ell))
    valid = 2 <= ell
    factor[valid] = -np.sqrt(
        (ell[valid]+2.)*(ell[valid]-1.) /
                            (ell[valid]*(ell[valid]+1.)),
    )
    # 160 Gauss-Hermite nodes of the probabilists' weight exp(-x^2/2);
    # dividing by sqrt(2 pi) makes weights @ f(nodes) the expectation of
    # f over a unit Gaussian.
    nodes, weights = roots_hermitenorm(160)
    weights /= np.sqrt(2*np.pi)
    return (
        indices,
        geometry,
        ell,
        factor,
        nodes,
        weights,
    )


def pseudo_modes(
    shear,  # two-component shear samples in the retained footprint
    indices,  # indices of the retained survey footprint pixels
    geometry,  # HEALPix ring geometry for the spherical harmonic transforms
    lmax,  # largest spherical harmonic degree retained
    workers,  # number of workers used by the native calculation
    second_sign=1.,  # sign applied to the second component before harmonic analysis
):
    """Measure masked E/B harmonics with a fixed equal-area pixel quadrature.

    Zeros encode the known window inside a pseudo-spectrum transform.
    They are not additional observed zero-shear galaxies. No deconvolution
    of the mask is implied by this operation.
    """
    maps = np.zeros((2, 12*512**2))
    maps[:, indices] = shear
    maps[1] *= second_sign
    return ducc0.sht.adjoint_synthesis(
        map=maps,
        spin=2,
        lmax=lmax,
        nthreads=workers,
        **geometry,
    ) * (4*np.pi/maps.shape[-1])


def nearest_psd(matrices):
    """Clip negative eigenvalues: the nearest positive-semidefinite matrices.

    Arguments:
      matrices = array [n, k, k] of symmetric matrices.
    Returns:
      the rebuilt array [n, k, k], same shape.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(matrices)
    clipped = np.maximum(eigenvalues, 0.)
    return (eigenvectors * clipped[:, None, :]) @ eigenvectors.swapaxes(-1, -2)


def measure_fit_inputs(
    paths,  # paths to the independent primary shear maps
    indices,  # indices of the retained survey footprint pixels
    geometry,  # HEALPix ring geometry for the spherical harmonic transforms
    ell,  # angular multipole values used by the calculation
    factor,  # harmonic conversion factor from convergence to E-mode shear
    lmax,  # largest spherical harmonic degree retained
    workers,  # number of workers used by the native calculation
    sign,  # sign of the second shear component in the transform convention
    first_weight,  # aperture weight for the first shear component
    second_weight,  # aperture weight for the second shear component
    centers,  # footprint pixel neighborhoods of the sampled aperture centers
):
    """Measure the pseudo-spectra, convergence proxies and apertures of each map.

    Arguments:
      paths               = the primary map files.
      indices, geometry, ell, factor = setup().
      lmax, workers, sign = the --lmax, --workers and --second-sign options.
      first_weight, second_weight, centers = aperture_weights().
    Returns:
      (spectrum[2, 4, 4, lmax+1], reconstruction, apertures): the mean E
      and B pseudo-spectra, and per map the smoothed convergence values at
      the aperture centers and the aperture values.
    """
    spectrum = np.zeros((
        2,
        4,
        4,
        lmax+1,
    ))
    reconstruction = []
    apertures = []
    # Sample geometry, not map amplitudes, to choose reconstruction pixels.
    sample_pixels = centers[:, 0].astype(int)
    for run, path in enumerate(paths):
        shear = np.load(
            file=path,
            mmap_mode='r',
        )
        modes = []
        proxy = []
        for source in range(4):
            result = pseudo_modes(
                shear=shear[source],
                indices=indices,
                geometry=geometry,
                lmax=lmax,
                workers=workers,
                second_sign=sign,
            )
            modes.append(result)
            inverse_factor = np.zeros_like(factor)
            inverse_factor[2 <= ell] = 1./factor[2 <= ell]
            # The same smoothing and mask must be applied to generated maps
            # when testing this reconstructed distribution.
            smooth = np.exp(-ell*(ell+1)*np.deg2rad(10./60.)**2/2.)
            convergence = ducc0.sht.synthesis(
                alm=result[:1]*inverse_factor*smooth,
                spin=0,
                lmax=lmax,
                nthreads=workers,
                **geometry,
            )
            proxy.append(convergence[0, sample_pixels])
        modes = np.asarray(modes)
        for i in range(4):
            for j in range(i, 4):
                for parity in range(2):
                    value = spectra(
                        modes[i, parity],
                        modes[j, parity],
                        ell,
                        lmax,
                    )
                    spectrum[parity, i, j] += value
                    if i != j:
                        spectrum[parity, j, i] += value
        reconstruction.append(proxy)
        aperture = first_weight @ shear[:, 0].T + second_weight @ shear[:, 1].T
        apertures.append(aperture.T.reshape(
            4,
            2,
            64,
        ))
        print(
            'fit map',
            run+1,
            '/',
            len(paths),
            flush=True,
        )
    spectrum /= len(paths)
    return (
        spectrum,
        reconstruction,
        apertures,
    )


def deconvolve_spectra(
    spectrum,  # [2, 4, 4, lmax+1] mean E and B pseudo-spectra
    pixel_count,  # number of footprint pixels at NSIDE 512
    lmax,  # the harmonic cutoff
):
    """Turn the mean pseudo-spectra into target convergence spectra and noise.

    Arguments:
      spectrum    = [2, 4, 4, lmax+1] mean E and B pseudo-spectra.
      pixel_count = number of footprint pixels at NSIDE 512.
      lmax        = the harmonic cutoff.
    Returns:
      (cl[lmax+1, 4, 4], sigma_noise[4], change): the repaired target
      spectra, the per-pixel noise sigma of each source bin, and the
      relative size of the positive-semidefinite repair.
    """
    # The mask approximation below is only an initial spectrum estimate.
    # The later forward measurement uses the actual mask again and reports
    # its mismatch instead of declaring this deconvolution exact.
    fsky = pixel_count/(12*512**2)
    multipoles = np.arange(lmax+1)
    # Up to 17 bands with log-spaced integer edges from ell = 10 to lmax
    # (np.unique merges duplicated integer edges at low ell). Band averages
    # smooth the mask-induced mode coupling before the spectra are
    # interpolated back to every ell; no convergence test of the edge
    # count 18 is recorded in the repository.
    band_edges = np.unique(np.geomspace(
        10,
        lmax+1,
        18,
    ).astype(int))
    cl = np.zeros((
        lmax+1,
        4,
        4,
    ))
    sigma_noise = np.zeros(4)
    # The noise level is read from the top quarter of the multipole range,
    # where the masked B-mode pseudo-spectrum is closest to the flat white
    # noise N_ell = Omega_pix sigma_n^2 (notes/gptg_simulations); no
    # convergence test of the 0.75 fraction is recorded in the repository.
    high = multipoles >= int(0.75*lmax)
    pixel_area = 4*np.pi/(12*512**2)
    for i in range(4):
        white_noise = np.average(spectrum[1, i, i, high], weights=2*multipoles[high]+1)
        sigma_noise[i] = np.sqrt(max(white_noise/fsky/pixel_area, 0.))
        for j in range(i, 4):
            centers_l = []
            values = []
            for lower, upper in zip(band_edges[:-1], band_edges[1:]):
                take = (multipoles >= lower) & (multipoles < upper)
                weight = 2*multipoles[take]+1
                signal = (spectrum[0, i, j, take]-spectrum[1, i, j, take])/fsky
                # Gamma_E power differs from convergence power on the sphere.
                ratio = ((multipoles[take]+2.)*(multipoles[take]-1.) /
                         (multipoles[take]*(multipoles[take]+1.)))
                centers_l.append(np.average(multipoles[take], weights=weight))
                values.append(np.average(signal/ratio, weights=weight))
            cl[:, i, j] = np.interp(
                multipoles,
                centers_l,
                values,
            )
            cl[:, j, i] = cl[:, i, j]
    cl[:2] = 0.
    # Sampling and the approximate mask correction can make cross-spectra
    # incompatible. Record the PSD projection instead of hiding its size.
    repaired = nearest_psd(cl)
    change = np.linalg.norm(repaired-cl)/np.linalg.norm(cl)
    return (
        repaired,
        sigma_noise,
        change,
    )


def quantile_residual(
    values,  # trial parameters of the point transform being fitted
    quantiles,  # target quantiles of the standardized convergence sample
    gaussian_quantiles,  # standard normal quantiles at the fitted probabilities
    nodes,  # nodes for Gaussian quadrature over the latent normal field
    weights,  # quadrature weights for the latent normal field
):
    """Return the quantile misfit plus a penalty on negative slopes.

    The first block compares the normalized transform at the
    Gaussian quantiles with the measured quantiles; the second is
    20 times every negative slope on a wide grid, so a fit that
    turns over in a tail costs more than a small quantile error.
    """
    predicted = normalized_transform(
        gaussian_quantiles,
        values,
        nodes,
        weights,
    )
    tail_slope = transform_slope_sign(np.linspace(
        -40.,
        40.,
        321,
    ), values)
    return np.concatenate([predicted-quantiles,
                           20.*np.minimum(tail_slope, 0.)])


def four_parameter_residual(
    values,  # four fitted parameters with the linear term held at zero
    quantiles,  # target quantiles of the standardized convergence sample
    gaussian_quantiles,  # standard normal quantiles at the fitted probabilities
    nodes,  # nodes for Gaussian quadrature over the latent normal field
    weights,  # quadrature weights for the latent normal field
):
    """Return the quantile misfit of the four-parameter family.

    values = (a1, a2, x0, t); b is inserted as zero, so the
    five-parameter transform evaluates the restricted family.
    """
    full = np.array([
        values[0],
        values[1],
        0.,
        values[2],
        values[3],
    ])
    predicted = normalized_transform(
        gaussian_quantiles,
        full,
        nodes,
        weights,
    )
    return predicted-quantiles


def fit_point_transform(
    observed,  # the reconstructed convergence values of one source bin
    probabilities,  # the cumulative probabilities of the fitted quantiles
    nodes,  # nodes for Gaussian quadrature over the latent normal field
    weights,  # quadrature weights for the latent normal field
):
    """Fit the point transformation of one source bin to its quantiles.

    Arguments:
      observed       = the reconstructed convergence values of one source bin.
      probabilities  = the cumulative probabilities of the fitted quantiles.
      nodes, weights = the Gaussian quadrature of setup().
    Returns:
      (parameters[5], family, rms): the chosen (a1, a2, b, x0, t), the
      name of the fitted family and the quantile misfit RMS.
    """
    # Quantiles rank the reconstructed convergence values. Because a
    # monotone transform preserves ranks, its value at a Gaussian quantile
    # predicts the corresponding output quantile. The fitted distribution
    # is a noisy/smoothed proxy, not a recovered noiseless convergence PDF.
    gaussian_quantiles = ndtri(probabilities)
    observed = (observed-observed.mean())/observed.std()
    quantiles = np.quantile(observed, probabilities)
    result = least_squares(
        fun=quantile_residual,
        x0=[
            0.2,
            0.15,
            0.05,
            0.,
            1.,
        ],
        bounds=([
            0.005,
            0.005,
            0.,
            -3.,
            0.2,
        ], [
            1.5,
            1.5,
            1.,
            3.,
            4.,
        ]),
        max_nfev=300,
        args=(
            quantiles,
            gaussian_quantiles,
            nodes,
            weights,
        ),
    )
    chosen = result.x
    family = 'five-parameter'
    if -1.e-8 > np.min(transform_slope_sign(np.linspace(
        -40.,
        40.,
        4001,
    ), chosen)):
        # The same paper also gives a four-parameter family with b = 0.
        # Its logarithmic derivative interpolates between positive a1
        # and a2, making it monotone for every real Gaussian input.
        # Record this model restriction; do not hide a turnover by
        # clipping generated tail values after drawing a map.
        four = least_squares(
            fun=four_parameter_residual,
            x0=[
                0.15,
                0.15,
                0.,
                1.,
            ],
            bounds=([
                0.005,
                0.005,
                -3.,
                0.2,
            ], [
                1.5,
                1.5,
                3.,
                4.,
            ]),
            max_nfev=300,
            args=(
                quantiles,
                gaussian_quantiles,
                nodes,
                weights,
            ),
        )
        chosen = np.array([
            four.x[0],
            four.x[1],
            0.,
            four.x[2],
            four.x[3],
        ])
        family = 'four-parameter; b fixed to zero for global monotonicity'
    error = normalized_transform(
        gaussian_quantiles,
        chosen,
        nodes,
        weights,
    )
    error = error-quantiles
    rms = float(np.sqrt(np.mean(error**2)))
    return (
        chosen,
        family,
        rms,
    )


def fit(args):
    """Fit an initial generator, then leave its accuracy to forward tests.

    One cut and one draw are used from each selected run. The approximate
    E-minus-B power removes isotropic noise and some mask leakage; it is
    not an exact pseudo-Cl deconvolution. Quantile fits use a filtered,
    masked E reconstruction. Their parameters are initial estimates of
    a forward model, not measurements of a noiseless convergence PDF.
    """
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )
    (
        indices,
        geometry,
        ell,
        factor,
        nodes,
        weights,
    ) = setup(lmax=args.lmax)
    (
        first_weight,
        second_weight,
        centers,
    ) = aperture_weights(indices=indices)
    folder = PROJECT/'chains/rafael/maps_cov_512_v2'
    paths = sorted(folder.glob('ShearMaps_DESY3_run_*_ncut0_nreal0.npy'))[:args.runs]
    if len(paths) != args.runs:
        raise ValueError(
            f'Requested {args.runs} primary maps; found {len(paths)} in '
            f'{folder}; download more runs or lower --runs.',
        )
    timing = time.monotonic()
    sign = args.second_sign
    (
        spectrum,
        reconstruction,
        apertures,
    ) = measure_fit_inputs(
        paths=paths,
        indices=indices,
        geometry=geometry,
        ell=ell,
        factor=factor,
        lmax=args.lmax,
        workers=args.workers,
        sign=sign,
        first_weight=first_weight,
        second_weight=second_weight,
        centers=centers,
    )
    np.savez_compressed(
        OUTPUT/'fit_measurements.npz',
        pseudo_cl=spectrum,
        reconstruction=reconstruction,
        aperture=apertures,
        centers=centers,
    )
    (
        cl,
        sigma_noise,
        change,
    ) = deconvolve_spectra(
        spectrum,
        len(indices),
        args.lmax,
    )
    probabilities = np.linspace(
        0.02,
        0.98,
        49,
    )
    parameters = []
    fit_residuals = []
    fitted_family = []
    for source in range(4):
        observed = np.asarray(reconstruction)[:, source].ravel()
        (
            chosen,
            family,
            rms,
        ) = fit_point_transform(
            observed,
            probabilities,
            nodes,
            weights,
        )
        parameters.append(chosen)
        fitted_family.append(family)
        fit_residuals.append(rms)
    np.savez_compressed(
        OUTPUT/'calibration.npz',
        cl_target=cl,
        parameters=parameters,
        noise_sigma=sigma_noise,
    )
    record = {
        'method': 'GPTG initial masked-field fit; not validated DES simulations',
        'paper': 'https://arxiv.org/abs/2411.04759',
        'nside': 512,
        'lmax': args.lmax,
        'workers': args.workers,
        'second_component_sign_for_ducc': sign,
        'source_files': [path.name for path in paths],
        'noise_model': 'constant independent Gaussian per pixel and source bin',
        'noise_sigma_per_component': sigma_noise.tolist(),
        'point_parameters_a1_a2_b_x0_t': np.asarray(parameters).tolist(),
        'fitted_family': fitted_family,
        'reconstructed_pdf_quantile_rms': fit_residuals,
        'target_cl_psd_relative_change': float(change),
        'elapsed_seconds': time.monotonic()-timing,
    }
    (OUTPUT/'calibration.yaml').write_text(yaml.safe_dump(record, sort_keys=False))
    print(yaml.safe_dump(record, sort_keys=False), flush=True)


def gaussian_spectra(
    cl,  # target angular spectra for the source-bin pairs at each multipole
    parameters,  # fitted point-transform parameters for each source bin
    nodes,  # nodes for Gaussian quadrature over the latent normal field
    weights,  # quadrature weights for the latent normal field
):
    """Invert the point-transform correlation relation before drawing fields.

    Hermite coefficients turn the Gaussian two-point integral into a power
    series in its correlation. Legendre transforms connect that correlation
    to angular spectra. Positive spectra and normalized Gaussian variances
    are checked after the finite transform; changes are reported.
    """
    lmax = len(cl)-1
    variance = np.einsum(
        'l,lii->i',
        (2*np.arange(lmax+1)+1)/(4*np.pi),
        cl,
    )
    if np.any(0. >= variance):
        raise ValueError('The initial signal fit has a nonpositive variance.')
    # Orthonormal Hermite coefficients convert a correlated Gaussian
    # expectation into sum_n a_in*a_jn*rho**n. This avoids reevaluating a
    # two-dimensional integral for every angular separation and bin pair.
    # The series is truncated at degree 64: the convergence check of
    # notes/gptg_simulations ("Separate numerical checks from physical
    # matching") finds that the 64-term relation agrees with direct
    # bivariate quadrature within 5.9e-12 at the checked correlations and
    # that extending to 96 terms changes it by less than 4.5e-13.
    hermite = np.empty((65, len(nodes)))
    hermite[0] = 1.
    hermite[1] = nodes
    for degree in range(1, 64):
        previous_term = np.sqrt(degree)*hermite[degree-1]
        hermite[degree+1] = (nodes*hermite[degree]-previous_term)/np.sqrt(degree+1)
    coefficients = []
    for values in parameters:
        if -1.e-8 > np.min(transform_slope_sign(np.linspace(
            -40.,
            40.,
            4001,
        ), values)):
            raise ValueError('Nonmonotone transformation: refit before generating maps.')
        field = normalized_transform(
            nodes,
            values,
            nodes,
            weights,
        )
        coefficients.append(hermite @ (weights*field))
    coefficients = np.asarray(coefficients)
    # Legendre quadrature connects angular correlations and spectra.
    # Pairwise invertibility is weaker than matrix positivity: the final
    # spectral matrices must also permit a joint four-bin Gaussian draw.
    mu, quadrature = roots_legendre(2*lmax+2)
    legendre = np.polynomial.legendre.legvander(mu, lmax)
    # The relation sum_n a_in*a_jn*rho**n is tabulated on 8193 evenly
    # spaced correlations (spacing 2/8192) and inverted below by linear
    # interpolation (np.interp); no convergence test of this grid density
    # is recorded in the repository.
    rho = np.linspace(
        -1.,
        1.,
        8193,
    )
    latent = np.zeros_like(cl)
    for i in range(4):
        for j in range(i, 4):
            series = coefficients[i]*coefficients[j]
            series[0] = 0.
            relation = np.polynomial.polynomial.polyval(rho, series)
            if np.any(0. >= np.diff(relation)):
                raise ValueError(
                    'The fitted point-transform correlation is not monotone.',
                )
            target = legendre @ ((2*np.arange(lmax+1)+1)*cl[:, i, j]/(4*np.pi))
            target /= np.sqrt(variance[i]*variance[j])
            if target.min() < relation.min()-1.e-5 or target.max() > relation.max()+1.e-5:
                raise ValueError(
                    'Target cross-correlation is not realizable by these fitted PDFs.',
                )
            gaussian = np.interp(
                target,
                relation,
                rho,
            )
            latent[:, i, j] = 2*np.pi*(legendre.T @ (quadrature*gaussian))
            latent[:, j, i] = latent[:, i, j]
    repaired = nearest_psd(latent)
    correction = np.linalg.norm(repaired-latent)/np.linalg.norm(latent)
    latent = repaired
    diagonal = np.einsum(
        'l,lii->i',
        (2*np.arange(lmax+1)+1)/(4*np.pi),
        latent,
    )
    latent /= np.sqrt(diagonal[None, :, None]*diagonal[None, None, :])
    return (
        latent,
        variance,
        correction,
        diagonal,
    )


def generate(args):
    """Save independent fitted maps and measure the same raw aperture moments.

    Each saved file has four bins, two components and the original footprint
    pixel order. No generated map is thrown away because its covariance
    correction looks bad. The seeds and generation approximations are saved.
    """
    record = yaml.safe_load((OUTPUT/'calibration.yaml').read_text())
    lmax = record['lmax']
    (
        indices,
        geometry,
        ell,
        factor,
        nodes,
        weights,
    ) = setup(lmax=lmax)
    (
        first_weight,
        second_weight,
        centers,
    ) = aperture_weights(indices=indices)
    data = np.load(file=OUTPUT/'calibration.npz')
    (
        latent,
        variance,
        correction,
        diagonal,
    ) = gaussian_spectra(
        cl=data['cl_target'],
        parameters=data['parameters'],
        nodes=nodes,
        weights=weights,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(latent)
    roots = eigenvectors*np.sqrt(np.maximum(eigenvalues, 0.))[:, None, :]
    maps_folder = OUTPUT/'maps'
    maps_folder.mkdir(exist_ok=True)
    np.save(
        file=maps_folder/'indices_512.npy',
        arr=indices,
    )
    moments = []
    aperture_all = []
    stages = []
    # Float64 is an explicit small-reference option for the storage test.
    # Production maps use float32; all numerical work remains float64.
    storage_dtype = np.float32
    if args.float64_reference:
        storage_dtype = np.float64
    sign = record['second_component_sign_for_ducc']
    for number in range(args.count):
        path = maps_folder/f'GPTG_DES_{number:06d}.npy'
        if path.exists():
            raise FileExistsError(
                f'{path} exists; keep the previous experiment separate.',
            )
        start = time.monotonic()
        rng = np.random.default_rng(seed=args.seed+number)
        white_real = rng.normal(size=(len(ell), 4))
        white_imaginary = rng.normal(size=(len(ell), 4))
        white = (white_real+1j*white_imaginary)/np.sqrt(2.)
        # m=0 has real coefficients of full variance. Every stored m>0
        # coefficient has two components with half that variance; reality
        # supplies its unstored negative-m partner.
        white[:lmax+1] = np.sqrt(2.)*white[:lmax+1].real
        alms = np.einsum(
            'nij,nj->ni',
            roots[ell],
            white,
        ).T
        shears = []
        for source in range(4):
            gaussian = ducc0.sht.synthesis(
                alm=alms[source:source+1],
                spin=0,
                lmax=lmax,
                nthreads=args.workers,
                **geometry,
            )
            kappa = np.sqrt(variance[source])*normalized_transform(
                gaussian=gaussian,
                parameters=data['parameters'][source],
                nodes=nodes,
                weights=weights,
            )
            # A nonlinear point function adds angular frequencies beyond
            # lmax. The iterative transform projects onto the retained
            # modes; its map residual includes discarded high frequencies.
            # This projection is a physical-resolution approximation even
            # when the least-squares solver has converged.
            result = ducc0.sht.pseudo_analysis(
                map=kappa,
                spin=0,
                lmax=lmax,
                nthreads=args.workers,
                maxiter=SOLVER_MAXITER,
                epsilon=SOLVER_EPSILON,
                **geometry,
            )
            if result[1] not in (1, 2):
                raise RuntimeError(f'Transform did not converge: {result[1:]}')
            shear = ducc0.sht.synthesis(
                alm=result[0]*factor,
                spin=2,
                mode='GRAD_ONLY',
                lmax=lmax,
                nthreads=args.workers,
                **geometry,
            )[:, indices]
            shear[1] *= sign
            # Noise is drawn independently in every retained pixel and
            # source/component. It is not generated by transforming a
            # scalar convergence field, which would force an E-only noise.
            shear += data['noise_sigma'][source]*rng.normal(size=shear.shape)
            shears.append(shear)
        shears = np.asarray(shears)
        made = time.monotonic()
        stored = shears.astype(storage_dtype)
        np.save(
            file=path,
            arr=stored,
        )
        shears = stored.astype(np.float64)
        saved = time.monotonic()
        values = first_weight @ shears[:, 0].T + second_weight @ shears[:, 1].T
        values = values.T.reshape(
            4,
            2,
            64,
        )
        aperture_all.append(values)
        moments.append(
            np.concatenate(
                [
                    (values**2).mean(axis=2).ravel(),
                    (values**3).mean(axis=2).ravel(),
                ],
            ),
        )
        stages.append([
            made-start,
            saved-made,
            time.monotonic()-saved,
        ])
        print(
            'saved map',
            number+1,
            '/',
            args.count,
            'seconds',
            stages[-1],
            flush=True,
        )
    np.savetxt(
        fname=OUTPUT/'generated_moments.txt',
        X=moments,
    )
    np.savez_compressed(OUTPUT/'generated_measurements.npz', aperture=aperture_all)
    np.savetxt(
        fname=OUTPUT/'generation_timing.txt',
        X=stages,
        header='generation_with_noise save_npy aperture_measurement_seconds',
    )
    (OUTPUT/'generation.yaml').write_text(
        yaml.safe_dump(
            {
                'count': args.count,
                'seed_start': args.seed,
                'workers': args.workers,
                'latent_cl_psd_relative_change': float(correction),
                'latent_variance_before_normalization': diagonal.tolist(),
                'dtype': np.dtype(storage_dtype).name,
                'shape': [
                    4,
                    2,
                    len(indices),
                ],
                'noise': record['noise_model'],
                'status': 'initial calibrated pilot; forward validation required',
            },
            sort_keys=False,
        ),
    )


if '__main__' == __name__:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'operation',
        choices=['fit', 'generate'],
        help='fit: calibrate from the downloaded maps; generate: draw pilot maps.',
    )
    parser.add_argument(
        '--runs',
        type=int,
        default=32,
        help='fit: number of downloaded primary maps (cut 0, draw 0) to use.',
    )
    parser.add_argument(
        '--count',
        type=int,
        default=64,
        help='generate: number of pilot maps to draw.',
    )
    parser.add_argument(
        '--lmax',
        type=int,
        default=1024,
        help='fit: harmonic cutoff; generate reads it from calibration.yaml.',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Native ducc0 transform threads, one to eight.',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=PILOT_SEED_START,
        help='generate: first random seed; map n uses seed + n. Default: the '
             'digits of arXiv 2411.04759 behind a leading 2.',
    )
    parser.add_argument(
        '--second-sign',
        type=float,
        choices=[-1., 1.],
        default=1.,
        help='fit: sign applied to the second shear component before ducc0; '
             'recorded in calibration.yaml.',
    )
    parser.add_argument(
        '--float64-reference',
        action='store_true',
        help='generate: store float64 maps for storage tests; default float32.',
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Use one to eight workers; BLAS remains one.')
    if 'fit' == args.operation:
        fit(args)
    else:
        generate(args)
