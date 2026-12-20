"""Describe the survey rows and read the ASCII inputs of the likelihood.

The joint vector is ordered as xi_plus, xi_minus, then the third-order
aperture-mass moments Map3. xi_+ and xi_- are the shear two-point
correlation functions of one source-bin pair in one angular bin. A Map3
row is the average of the product of three aperture masses, each the
shear field filtered by a compensated filter of one radius around a
point, so it carries three source labels and three filter radii:
permuting the labels without the corresponding radii would define a
different observable.

The inputs follow lsst_y1. The .dataset file names ASCII files in data/:
data_file and mask_file ("index value" per line), cov_file ("i j value"
per line, upper triangle) and nz_source_file ("z n1 ... n4" per line).
The row geometry is not in those files: survey_rows rebuilds it from the
.dataset keys (source_ntomo, n_theta, theta_min_arcmin, theta_max_arcmin,
map3_radii_arcmin), as lsst_y1 does. scripts/convert_desy3_fits.py writes
the ASCII files from the released DES Y3 FITS files in data/upstream_y3/
and data/upstream_y3_observed/ and checks that their rows equal those
rebuilt rows; no likelihood code opens a FITS file.
"""

from itertools import combinations_with_replacement

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from cosmolike_notebook_utils.fisher import symmetric_matrix


# One arcminute in radians; every compiled angular calculation uses radians.
ARCMIN_TO_RADIAN = np.pi / (180.0 * 60.0)


class SurveyRows:
    """Hold the explicit observable definition and optional measured values.

    Arguments:
      kind   = [nrow] strings 'xip', 'xim', or 'map3'.
      bins   = [nrow,3] zero-based source bins; third entry is -1 for xi.
      angles = [nrow,3] radians: xi lower/upper/center, or three aperture radii.
      values = [nrow] observed dimensionless shear correlations/moments.
      labels = unique strings identifying rows independently of their values.
    Returns:
      a record that owns copies of its arrays.
    """

    def __init__(
        self,
        kind,  # statistic type of each survey row, distinguishing xi+, xi- and Map3
        bins,  # source-bin labels for the shear legs of each survey row
        angles,  # angular coordinates of each shear or aperture measurement
        values,  # measured statistics in the same order as the labels
        labels,  # survey row labels in data-vector order
    ):
        """Copy the five measurement columns into ordinary public arrays.

        Changing rows after native initialization requires reinitializing
        its weights and covariance, as with other Cocoa input arrays.
        """
        self.kind = np.array(object=kind, copy=True)
        self.bins = np.array(object=bins, copy=True)
        self.angles = np.array(object=angles, copy=True)
        self.values = np.array(object=values, copy=True)
        self.labels = np.array(object=labels, copy=True)

    def select(self, indices):
        """Keep exactly the requested rows in their requested order.

        Arguments:
          indices = unique integer row indices within this record.
        Returns:
          a new SurveyRows containing owned selected arrays.
        Raises:
          ValueError for noninteger, repeated or out-of-range indices.
        """
        selected = np.asarray(indices)
        # One predicate per failure mode: the selection must be
        # one-dimensional; integer-typed (dtype.kind "i"/"u" are numpy's
        # signed and unsigned integer classes), because a float index
        # would be truncated silently; nonnegative, because a negative
        # index would wrap around to the end of the arrays; within the
        # row count; and free of repeats, because a repeated row would
        # silently double its weight in anything matched against these
        # rows.
        if 1 != selected.ndim or selected.dtype.kind not in "iu":
            raise ValueError(
                f"The row selection has shape {selected.shape} and dtype "
                f"{selected.dtype}; it must be a one-dimensional array of "
                "integer row indices. Pass integers, not floats or booleans.",
            )
        if np.any(0 > selected) or np.any(selected >= self.values.size):
            raise ValueError(
                f"The row selection spans {selected.min()}..{selected.max()}; "
                f"every index must lie in 0..{self.values.size - 1}, the rows "
                "of this record. Remove the out-of-range indices.",
            )
        unique, counts = np.unique(selected, return_counts=True)
        if np.any(1 < counts):
            raise ValueError(
                f"The row selection repeats the indices "
                f"{unique[counts > 1].tolist()}; every row may be selected "
                "once. Remove the repeats.",
            )
        return SurveyRows(
            kind=self.kind[selected].copy(),
            bins=self.bins[selected].copy(),
            angles=self.angles[selected].copy(),
            values=self.values[selected].copy(),
            labels=self.labels[selected].copy(),
        )


def read_vector(
    path,  # ASCII file with one "index value" pair per line
    size,  # expected number of lines (the number of survey rows)
):
    """Read an "index value" file: a data vector or a 0/1 mask.

    Arguments:
      path = ASCII file with one "index value" pair per line.
      size = expected number of lines (the number of survey rows).
    Returns:
      values[size], in index order.
    Raises:
      ValueError when the indices are not 0, 1, ..., size-1 in order or a
      value is not finite.
    """
    table = np.loadtxt(path, ndmin=2)
    if table.shape != (size, 2):
        raise ValueError(
            f"{path} holds a table of shape {table.shape}; it must hold "
            f"{size} lines 'index value', one per survey row. Check that the "
            "file belongs to the rows the .dataset keys define.",
        )
    wrong = np.flatnonzero(table[:, 0] != np.arange(size))
    if 0 < wrong.size:
        line = int(wrong[0])
        raise ValueError(
            f"{path} line {line + 1} has index {table[line, 0]:g}; the "
            f"'index value' lines must give the indices 0..{size - 1} in order.",
        )
    wrong = np.flatnonzero(~np.isfinite(table[:, 1]))
    if 0 < wrong.size:
        line = int(wrong[0])
        raise ValueError(
            f"{path} line {line + 1} has the value {table[line, 1]}; every "
            "'index value' line needs a finite value.",
        )
    return table[:, 1].copy()


def read_covariance(
    path,  # ASCII file; each line gives one entry and its mirror (j, i)
    size,  # number of survey rows
):
    """Read an "i j value" covariance file (upper triangle, i <= j).

    Arguments:
      path = ASCII file; each line gives one entry and its mirror (j, i).
      size = number of survey rows.
    Returns:
      the symmetric, positive definite [size, size] matrix.
    Raises:
      ValueError for indices outside 0..size-1, a missing or repeated entry
      of the upper triangle, or a matrix that is not positive definite.
    """
    table = np.loadtxt(path, ndmin=2)
    if 3 != table.shape[1]:
        raise ValueError(
            f"{path} has {table.shape[1]} columns; it must hold lines "
            "'i j value', one covariance entry per line.",
        )
    i = table[:, 0].astype(np.int64)
    j = table[:, 1].astype(np.int64)
    wrong = np.flatnonzero((i != table[:, 0]) | (j != table[:, 1]))
    if 0 < wrong.size:
        line = int(wrong[0])
        raise ValueError(
            f"{path} line {line + 1} has the indices ({table[line, 0]:g}, "
            f"{table[line, 1]:g}); i and j must be whole numbers.",
        )
    wrong = np.flatnonzero((0 > i) | (0 > j) | (i >= size) | (j >= size))
    if 0 < wrong.size:
        line = int(wrong[0])
        raise ValueError(
            f"{path} line {line + 1} has the indices ({i[line]}, {j[line]}); "
            f"both must lie in 0..{size - 1}, the survey rows. Check that the "
            "file belongs to the rows the .dataset keys define.",
        )
    # upper = one integer key per unordered pair, min(i, j) * size +
    # max(i, j); counting the distinct keys detects an entry given twice,
    # also when it appears once as (i, j) and once as (j, i).
    upper = np.minimum(i, j) * size + np.maximum(i, j)
    keys, counts = np.unique(upper, return_counts=True)
    if np.any(1 < counts):
        repeated = int(keys[1 < counts][0])
        raise ValueError(
            f"{path} gives the entry ({repeated // size}, {repeated % size}) "
            f"{int(counts[counts > 1][0])} times; every entry i <= j < {size} "
            "must appear exactly once, as (i, j) or as (j, i).",
        )
    if upper.size != size * (size + 1) // 2:
        raise ValueError(
            f"{path} has {upper.size} entries; the upper triangle of a "
            f"{size} x {size} matrix has {size * (size + 1) // 2}, and every "
            f"entry i <= j < {size} must appear exactly once.",
        )
    matrix = np.zeros((size, size))
    matrix[i, j] = table[:, 2]
    matrix[j, i] = table[:, 2]
    # symmetric_matrix (cosmolike_notebook_utils/fisher.py) checks the
    # symmetry entry by entry, averages the two triangles and, with
    # positive=True, refuses a matrix without a Cholesky factorization.
    return symmetric_matrix(
        matrix,
        name="Joint covariance",
        positive=True,
    )


def read_sources(
    path,  # ASCII n(z) file
    nbin,  # number of source bins (columns after z)
    bin_width,  # redshift width of every cell (dataset key nz_source_bin_width)
):
    """Read the source n(z) file "z n1 ... n_nbin" of histogram cells.

    Each line is a redshift cell of width bin_width centred on z, so its
    edges are z -+ bin_width / 2. The cell values are kept as given; no
    hidden renormalization.

    Arguments:
      path      = ASCII n(z) file.
      nbin      = number of source bins (columns after z).
      bin_width = redshift width of every cell (dataset key nz_source_bin_width).
    Returns:
      z[nz], sources[nbin, nz], low[nz] and high[nz] (the cell edges).
    Raises:
      ValueError for a wrong column count, z not increasing or negative,
      or a negative or nonfinite n(z) value.
    """
    table = np.loadtxt(path, ndmin=2)
    z = table[:, 0].copy()
    sources = np.ascontiguousarray(table[:, 1:].T)
    if table.shape[1] != nbin + 1:
        raise ValueError(
            f"{path} has {table.shape[1]} columns; it must hold lines "
            f"'z n1 ... n{nbin}' ({nbin + 1} columns) for {nbin} source bins.",
        )
    if 2 > z.size:
        raise ValueError(
            f"{path} has {z.size} redshift lines; the n(z) table needs at "
            "least two.",
        )
    wrong = np.flatnonzero(~np.all(np.isfinite(table), axis=1))
    if 0 < wrong.size:
        line = int(wrong[0])
        raise ValueError(
            f"{path} line {line + 1} holds a nonfinite entry "
            f"{table[line].tolist()}; every z and n(z) value must be finite.",
        )
    if np.any(0.0 > z):
        raise ValueError(
            f"{path} starts at z = {z.min():.6g}; the redshifts must be "
            "nonnegative.",
        )
    wrong = np.flatnonzero(0.0 >= np.diff(z))
    if 0 < wrong.size:
        line = int(wrong[0]) + 1
        raise ValueError(
            f"{path} line {line + 1} has z = {z[line]:.6g} after "
            f"z = {z[line - 1]:.6g}; z must increase strictly from line to line.",
        )
    if np.any(0.0 > sources):
        source_bin, line = np.argwhere(0.0 > sources)[0]
        raise ValueError(
            f"{path} line {line + 1} has n{source_bin + 1}(z) = "
            f"{sources[source_bin, line]:.6g}; the n(z) values must be "
            "nonnegative.",
        )
    if not 0.0 < bin_width:
        raise ValueError(
            f"nz_source_bin_width = {bin_width!r}; the width of the redshift "
            "cells must be positive. Set it in the .dataset file.",
        )
    return (
        z,
        sources,
        z - 0.5 * bin_width,
        z + 0.5 * bin_width,
    )


def survey_rows(
    nbin,  # number of source bins, a positive integer
    aperture_radii,  # filter radii defining the aperture-mass rows
    xi_edges=None,  # separation-bin edges defining the two-point shear rows
):
    """Define the survey rows from their geometry.

    The likelihood builds its rows here from the .dataset keys, as
    lsst_y1 does: every source pair and angular bin for xi_+ and xi_-,
    then every source triplet and aperture radius for Map3 (equal radii
    on the three legs, ordered by triplet, then radius).
    scripts/convert_desy3_fits.py checks that the released FITS rows are
    exactly these rebuilt rows; tests call this function at chosen
    angles. The values are zeros; the likelihood fills them from
    data_file.

    Arguments:
      nbin           = number of source bins, a positive integer (the .dataset key
                       source_ntomo).
      aperture_radii = aperture filter radii in radians: distinct, positive and
                       finite. An empty array builds no Map3 rows.
      xi_edges       = angular bin edges in radians, positive, finite and strictly
                       increasing; None builds no xi rows.
    Returns:
      SurveyRows with explicit labels and zero values.
    Raises:
      ValueError naming the offending argument and its value, or when
      neither xi edges nor radii were given (a likelihood without rows
      has no data vector).
    """
    if int(nbin) != nbin or 1 > nbin:
        raise ValueError(
            f"nbin = {nbin!r}; the number of source bins must be a positive "
            "integer (the .dataset key source_ntomo).",
        )
    radii = np.asarray(aperture_radii, dtype=np.float64)
    if 1 != radii.ndim:
        raise ValueError(
            f"aperture_radii has shape {radii.shape}; give a one-dimensional "
            "list of aperture filter radii (empty for no Map3 rows).",
        )
    if not np.all(np.isfinite(radii)) or np.any(0.0 >= radii):
        raise ValueError(
            f"aperture_radii = {radii.tolist()}; every aperture filter radius "
            "must be a positive, finite angle in radians.",
        )
    if np.unique(radii).size != radii.size:
        raise ValueError(
            f"aperture_radii = {radii.tolist()} repeats a radius; a repeated "
            "radius would define the same Map3 rows twice. Remove the repeat.",
        )
    kinds = []
    bins = []
    angles = []
    labels = []
    if xi_edges is not None:
        edges = np.asarray(xi_edges, dtype=np.float64)
        if 1 != edges.ndim or 2 > edges.size:
            raise ValueError(
                f"xi_edges has shape {edges.shape}; the angular bin edges must "
                "be a one-dimensional list of at least two angles.",
            )
        if not np.all(np.isfinite(edges)) or np.any(0.0 >= edges):
            raise ValueError(
                f"xi_edges = {edges.tolist()}; every angular bin edge must be "
                "a positive, finite angle in radians.",
            )
        if np.any(0.0 >= np.diff(edges)):
            raise ValueError(
                f"xi_edges = {edges.tolist()} is not strictly increasing; every "
                "angular bin needs its lower edge below its upper edge.",
            )
        for kind in ("xip", "xim"):
            # combinations_with_replacement(range(nbin), 2) yields every
            # unordered source pair (0,0), (0,1), ..., each once; xi is
            # symmetric in the pair, so one row per pair is enough.
            for pair in combinations_with_replacement(range(nbin), 2):
                for index in range(edges.size - 1):
                    low = float(edges[index])
                    high = float(edges[index + 1])
                    kinds.append(kind)
                    bins.append((
                        pair[0],
                        pair[1],
                        -1,
                    ))
                    angles.append((
                        low,
                        high,
                        np.sqrt(low * high),
                    ))
                    # float.hex() writes the edge exactly (no decimal
                    # rounding). The last bits of an edge differ between
                    # machines, so compare labels with labels_match of
                    # likelihood/compression.py, not with ==.
                    labels.append(f"{kind}:{pair[0]}:{pair[1]}:{low.hex()}:{high.hex()}")
    # The same construct for the source triplets: every unordered triple
    # i <= j <= k, each once. With equal radii on the three legs, Map3 is
    # symmetric in its three source labels, so one row per triple is enough.
    for triplet in combinations_with_replacement(range(nbin), 3):
        for radius in radii:
            kinds.append("map3")
            bins.append(triplet)
            angles.append((
                radius,
                radius,
                radius,
            ))
            labels.append(
                f"map3:{triplet[0]}:{triplet[1]}:{triplet[2]}:{float(radius).hex()}",
            )
    if not kinds:
        raise ValueError(
            "No survey row was built: xi_edges is None and aperture_radii is "
            "empty. Give xi_edges, aperture radii or both; a likelihood "
            "without rows has no data vector.",
        )
    return SurveyRows(
        kind=np.asarray(kinds, dtype="U4"),
        bins=np.asarray(bins, dtype=np.int32),
        angles=np.asarray(angles, dtype=np.float64),
        values=np.zeros(len(kinds), dtype=np.float64),
        labels=np.asarray(labels),
    )


def _source_edge_arrays(
    native_z,  # redshift midpoint of each tabulated source cell
    native_low,  # lower redshift edge of each input source cell
    native_high,  # upper redshift edge of each input source cell
):
    """Check supplied cell edges without inferring widths from midpoint spacing.

    The DES input includes a zero-valued observer row (the z = 0 line of
    the n(z) file) whose cell overlaps the next cell. These supplied
    edges are kept as given. They set only the outer support of the
    PCHIP reconstruction; the cells are not integrated as a histogram
    and their individual probabilities are not reconstructed.
    """
    low = np.asarray(native_low, dtype=np.float64)
    high = np.asarray(native_high, dtype=np.float64)
    # One predicate per failure mode: the edge arrays must match the
    # midpoint grid in shape and be finite; both must strictly increase
    # (the cells come in redshift order); every cell must be nonempty
    # (low < high); and every midpoint must sit inside its own cell.
    # Neighboring cells may overlap: the DES zero-valued observer row
    # legitimately overlaps the next cell, so overlap is deliberately
    # not refused here.
    if low.shape != native_z.shape or high.shape != native_z.shape:
        raise ValueError(
            f"native_low has shape {low.shape} and native_high {high.shape}; "
            f"measured-edge padding needs both cell edges with the shape "
            f"{native_z.shape} of the midpoints native_z (one lower and one "
            "upper edge per cell).",
        )
    for name, edge in (("native_low", low), ("native_high", high)):
        if not np.all(np.isfinite(edge)):
            raise ValueError(
                f"{name} = {edge.tolist()} holds a nonfinite value; every "
                "redshift cell edge must be finite.",
            )
        wrong = np.flatnonzero(0.0 >= np.diff(edge))
        if 0 < wrong.size:
            cell = int(wrong[0]) + 1
            raise ValueError(
                f"{name}[{cell}] = {edge[cell]:.6g} does not exceed "
                f"{name}[{cell - 1}] = {edge[cell - 1]:.6g}; the cell edges "
                "must increase strictly, in the order of the midpoints.",
            )
    wrong = np.flatnonzero(low >= high)
    if 0 < wrong.size:
        cell = int(wrong[0])
        raise ValueError(
            f"Cell {cell} has native_low = {low[cell]:.6g} >= native_high = "
            f"{high[cell]:.6g}; every redshift cell needs low < high.",
        )
    wrong = np.flatnonzero((native_z < low) | (native_z > high))
    if 0 < wrong.size:
        cell = int(wrong[0])
        raise ValueError(
            f"Midpoint native_z[{cell}] = {native_z[cell]:.6g} lies outside its "
            f"cell [{low[cell]:.6g}, {high[cell]:.6g}]; each midpoint must sit "
            "inside its own cell. Check that the edges belong to these midpoints.",
        )
    return low, high


def shifted_sources(
    z,  # increasing 1D redshift grid
    sources,  # nonnegative [nbin,nz] densities per unit redshift
    shifts,  # finite [nbin] redshift biases
):
    """Apply n_i(z-delta_z_i) and normalize each shifted distribution.

    The shifts delta_z_i are the photo-z calibration parameters of the
    DES source bins (DES_DZ_S1..DES_DZ_S4 in the example yamls): each sampled point
    moves bin i's redshift distribution rigidly by delta_z_i before the
    lensing kernels are built. This function applies the shift on the
    caller's own grid and serves the forecast tests
    (tests/test_forecast.py); the likelihood shifts through
    reconstructed_sources below, which also lands the curves on the
    fixed uniform grid the compiled model indexes.

    Positive delta_z moves galaxies toward larger redshift. Values beyond
    the supplied support are zero. Normalizing after the shift makes the
    treatment of support loss explicit; increase the grid if that loss
    matters for a derivative. The original arrays are never changed.

    Arguments:
      z       = increasing 1D redshift grid.
      sources = nonnegative [nbin,nz] densities per unit redshift.
      shifts  = finite [nbin] redshift biases.
    Returns:
      C-contiguous float64 [nbin,nz] densities with unit trapezoidal integrals.
    Raises:
      ValueError for malformed inputs or a shift removing all source support.
    """
    z = np.asarray(z, dtype=np.float64)
    sources = np.asarray(sources, dtype=np.float64)
    shifts = np.asarray(shifts, dtype=np.float64)
    if 1 != z.ndim or 2 > z.size:
        raise ValueError(
            f"z has shape {z.shape}; the redshift grid must be one-dimensional "
            "with at least two points.",
        )
    if not np.all(np.isfinite(z)):
        raise ValueError(
            f"z = {z.tolist()} holds a nonfinite value; every redshift of the "
            "grid must be finite.",
        )
    wrong = np.flatnonzero(0.0 >= np.diff(z))
    if 0 < wrong.size:
        node = int(wrong[0]) + 1
        raise ValueError(
            f"z[{node}] = {z[node]:.6g} does not exceed z[{node - 1}] = "
            f"{z[node - 1]:.6g}; the redshift grid must increase strictly.",
        )
    if 2 != sources.ndim or sources.shape[1] != z.size:
        raise ValueError(
            f"sources has shape {sources.shape} for {z.size} redshifts; it must "
            f"be [nbin, {z.size}], one row per source bin on the grid z.",
        )
    if shifts.shape != (sources.shape[0],):
        raise ValueError(
            f"shifts has shape {shifts.shape} for {sources.shape[0]} source "
            "bins; give one photo-z shift per bin.",
        )
    if not np.all(np.isfinite(shifts)):
        raise ValueError(
            f"shifts = {shifts.tolist()}; every photo-z shift must be finite.",
        )
    if not np.all(np.isfinite(sources)):
        source_bin, node = np.argwhere(~np.isfinite(sources))[0]
        raise ValueError(
            f"sources[{source_bin}, {node}] = {sources[source_bin, node]} at "
            f"z = {z[node]:.6g}; every source density must be finite.",
        )
    if np.any(0.0 > sources):
        source_bin, node = np.argwhere(0.0 > sources)[0]
        raise ValueError(
            f"sources[{source_bin}, {node}] = {sources[source_bin, node]:.6g} "
            f"at z = {z[node]:.6g}; source densities must be nonnegative.",
        )
    output = np.empty_like(sources, order="C")
    for index in range(sources.shape[0]):
        output[index] = np.interp(
            z - shifts[index],
            z,
            sources[index],
            left=0.0,
            right=0.0,
        )
        # A shifted curve is defined only at positive source distance. Pin
        # its observer endpoint before normalization, also for negative
        # shifts. A finite grid interpolates over this first cell; refine
        # the source grid if appreciable probability reaches that cell.
        if 0.0 == z[0]:
            output[index, 0] = 0.0
        normalization = trapezoid(output[index], x=z)
        if 0.0 >= normalization:
            raise ValueError(f"Photo-z shift removes all sources in bin {index + 1}.")
        output[index] /= normalization
    return output


def reconstructed_sources(
    native_z,  # original increasing midpoint coordinates [nnative]
    native_sources,  # original nonnegative densities [nbin,nnative]
    source_z,  # fixed uniform grid [nsource], starting at the observer zero
    shifts,  # absolute photo-z shifts [nbin]; positive moves sources upward
    reconstruction="linear_midpoint",  # linear_midpoint or explicitly selected pchip_midpoint
    padding="zero_outside_native",  # zero_outside_native for linear
    native_low=None,  # lower redshift edge of each input source cell
    native_high=None,  # upper redshift edge of each input source cell
):
    """Shift the original source curve onto a fixed independent uniform grid.

    The likelihood's set_source_related calls this at every sampled
    point: the measured midpoint curves that initialize read are
    shifted by the sampled photo-z parameters dz_i and interpolated
    onto the fixed uniform source_z grid of the compiled model. The
    second return value records the choices made, so a caller can
    store them with its outputs.

    Two reconstructions exist, selected by the likelihood yaml:

    - linear_midpoint interpolates linearly between the measured
      midpoint samples and is zero outside their range.
    - pchip_midpoint uses PCHIP (piecewise cubic Hermite interpolation,
      scipy's PchipInterpolator): a cubic between samples whose slopes
      are chosen so the curve never overshoots its neighbours, hence
      stays nonnegative for nonnegative samples.

    PCHIP is a modelling choice, not an accuracy setting: it changes
    the reconstructed curve, not the calibration. Its padding policy
    adds explicit zero-valued endpoint samples, recorded in the second
    return value:

    - zero_at_observer_and_background_edge pads at the observer, z = 0,
      and at the background edge source_z[-1].
    - zero_at_measured_edges pads at the supplied outer FITS edges,
      intersected with z >= 0, and adds a zero plateau up to the
      background edge. This preserves that support, not each histogram
      cell's probability.

    Each shifted curve is normalized to a unit trapezoidal integral on
    the fixed grid, so surviving support is renormalized after each
    shift. The recorded norms are the integrals before that
    renormalization: they expose support loss and quadrature changes,
    not exact probabilities. The observer sample is zero even when a
    negative shift carries density there. Input arrays are never
    changed, and no previously shifted curve is used as input.

    Nonnegativity holds for the samples this function returns. The C
    model's later cubic interpolation of the divided intrinsic-alignment
    kernel is a separate finite-grid approximation; its node-refinement
    checks are recorded in tests/studies/source_policy_validation.md.

    Arguments:
      native_z       = original increasing midpoint coordinates [nnative].
      native_sources = original nonnegative densities [nbin,nnative].
      source_z       = fixed uniform grid [nsource], starting at the observer zero.
      shifts         = absolute photo-z shifts [nbin]; positive moves sources
                       upward.
      reconstruction = linear_midpoint or explicitly selected pchip_midpoint.
      padding        = zero_outside_native for linear, or the explicit PCHIP policy
                       zero_at_observer_and_background_edge or
                       zero_at_measured_edges.
      native_low, native_high = original Z_LOW/Z_HIGH [nnative], required for
          measured-edge padding; never inferred from midpoints.
    Returns:
      normalized sources [nbin,nsource] and a source preparation record
      (the reconstruction, padding, grid size, shifts, norms and the
      normalization and observer conventions; measured-edge padding also
      records its support).
    Raises:
      ValueError naming the offending array or value: malformed inputs,
      a support the fixed grid cannot hold, or a shift that removes a
      bin's sources.
    """
    native_z = np.asarray(native_z, dtype=np.float64)
    native = np.asarray(native_sources, dtype=np.float64)
    nodes = np.asarray(source_z, dtype=np.float64)
    offsets = np.asarray(shifts, dtype=np.float64)
    if 1 != native_z.ndim or 2 > native_z.size:
        raise ValueError(
            f"native_z has shape {native_z.shape}; the measured redshift "
            "midpoints must be a one-dimensional list of at least two values "
            "(check the nz_source_file).",
        )
    if not np.all(np.isfinite(native_z)):
        raise ValueError(
            f"native_z = {native_z.tolist()} holds a nonfinite value; every "
            "measured redshift midpoint must be finite.",
        )
    if 0.0 > native_z[0]:
        raise ValueError(
            f"native_z starts at {native_z[0]:.6g}; the measured redshift "
            "midpoints must be nonnegative.",
        )
    wrong = np.flatnonzero(0.0 >= np.diff(native_z))
    if 0 < wrong.size:
        node = int(wrong[0]) + 1
        raise ValueError(
            f"native_z[{node}] = {native_z[node]:.6g} does not exceed "
            f"native_z[{node - 1}] = {native_z[node - 1]:.6g}; the measured "
            "redshift midpoints must increase strictly.",
        )
    if (2 != native.ndim or 0 == native.shape[0]
            or native.shape[1] != native_z.size):
        raise ValueError(
            f"native_sources has shape {native.shape} for {native_z.size} "
            "redshift midpoints; it must be a [nbin, nnative] table with at "
            "least one source bin and one column per midpoint.",
        )
    if not np.all(np.isfinite(native)):
        source_bin, node = np.argwhere(~np.isfinite(native))[0]
        raise ValueError(
            f"native_sources[{source_bin}, {node}] = {native[source_bin, node]} "
            f"at z = {native_z[node]:.6g}; every n(z) value must be finite.",
        )
    if np.any(0.0 > native):
        source_bin, node = np.argwhere(0.0 > native)[0]
        raise ValueError(
            f"native_sources[{source_bin}, {node}] = "
            f"{native[source_bin, node]:.6g} at z = {native_z[node]:.6g}; "
            "the n(z) values must be nonnegative.",
        )
    if offsets.shape != (native.shape[0],):
        raise ValueError(
            f"shifts has shape {offsets.shape} for {native.shape[0]} source "
            "bins; give one photo-z shift per bin.",
        )
    if not np.all(np.isfinite(offsets)):
        raise ValueError(
            f"shifts = {offsets.tolist()}; every photo-z shift must be finite.",
        )
    if 1 != nodes.ndim or 4 > nodes.size:
        raise ValueError(
            f"source_z has shape {nodes.shape}; the fixed source grid must be "
            "one-dimensional with at least four nodes.",
        )
    if not np.all(np.isfinite(nodes)):
        raise ValueError(
            "source_z holds a nonfinite node; every node of the fixed source "
            "grid must be finite.",
        )
    if 0.0 != nodes[0]:
        raise ValueError(
            f"source_z starts at {nodes[0]:.6g}; the fixed source grid must "
            "start at the observer, z = 0.",
        )
    wrong = np.flatnonzero(0.0 >= np.diff(nodes))
    if 0 < wrong.size:
        node = int(wrong[0]) + 1
        raise ValueError(
            f"source_z[{node}] = {nodes[node]:.6g} does not exceed "
            f"source_z[{node - 1}] = {nodes[node - 1]:.6g}; the fixed source "
            "grid must increase strictly.",
        )
    # The compiled model locates source samples by index arithmetic on
    # a uniform grid instead of searching, so the prepared grid must be
    # exactly uniform ("ordinary-core bridge" in the message names that
    # hand-over to the ordinary cosmolike core). The tolerance 32 eps
    # of the endpoint accepts the rounding of a linspace computed
    # elsewhere while rejecting any real non-uniformity.
    expected = np.linspace(
        start=0.0,
        stop=nodes[-1],
        num=nodes.size,
    )
    if not np.allclose(
        nodes,
        expected,
        rtol=0.0,
        atol=32.0 * np.finfo(float).eps * nodes[-1],
    ):
        raise ValueError(
            "Prepared source_z must be uniform for the ordinary-core bridge.",
        )
    if np.any(0.0 != native[:, native_z > nodes[-1]]):
        raise ValueError("Nonzero native source support exceeds the background edge.")
    support = (0.0, float(nodes[-1]))
    if "linear_midpoint" == reconstruction:
        if "zero_outside_native" != padding:
            raise ValueError(
                "Linear midpoint sources require zero_outside_native padding.",
            )
        curve = None
    elif "pchip_midpoint" == reconstruction:
        if padding not in (
            "zero_at_observer_and_background_edge",
            "zero_at_measured_edges",
        ):
            raise ValueError("PCHIP requires explicit zero endpoint padding.")
        if "zero_at_measured_edges" == padding:
            low, high = _source_edge_arrays(
                native_z=native_z,
                native_low=native_low,
                native_high=native_high,
            )
            support = (max(0.0, float(low[0])), float(high[-1]))
            if support[1] >= nodes[-1]:
                raise ValueError(
                    f"Measured-edge PCHIP needs background beyond the source "
                    f"upper edge {support[1]:.6g} for its explicit zero "
                    f"plateau, but source_z ends at {nodes[-1]:.6g}. Raise the "
                    "likelihood key zmax.",
                )
        inside = (native_z >= support[0]) & (native_z <= support[1])
        if np.any(0.0 != native[:, ~inside]):
            raise ValueError(
                "Positive native samples lie outside the selected source support.",
            )
        knots = native_z[inside].copy()
        values = native[:, inside].copy()
        if 2 > knots.size:
            raise ValueError(
                "PCHIP needs at least two native samples inside the background.",
            )

        # Pad a zero sample at the lower support edge unless a native
        # sample already sits there; an existing nonzero sample at the
        # edge must never be overwritten by padding.
        if knots[0] > support[0]:
            knots = np.concatenate((np.asarray([support[0]]), knots))
            values = np.column_stack((np.zeros(native.shape[0]), values))
        elif np.any(0.0 != values[:, 0]):
            raise ValueError(
                "PCHIP lower padding cannot replace a nonzero native sample.",
            )

        # The same at the upper support edge: pad a zero sample there,
        # and refuse to overwrite a nonzero native one.
        if knots[-1] < support[1]:
            knots = np.concatenate((knots, np.asarray([support[1]])))
            values = np.column_stack((values, np.zeros(native.shape[0])))
        elif np.any(0.0 != values[:, -1]):
            raise ValueError(
                "A nonzero native sample occupies the selected upper support edge; "
                "choose a different explicit support policy rather than overwrite it.",
            )
        # Extend the knots down to z = 0 with a zero segment, so the
        # curve is defined (and zero) between the observer and the
        # measured lower edge. A physical observer edge at zero need
        # not have a zero derivative; the photo-z derivative step checks
        # of tests/studies/source_policy_validation.md are made on
        # curves prepared through this truncation and renormalization.
        if 0.0 < support[0]:
            knots = np.concatenate((np.zeros(1), knots))
            values = np.column_stack((np.zeros(native.shape[0]), values))

        # Extend a zero plateau from the measured upper edge to the
        # background edge. Together with the zero sample at that edge,
        # the plateau makes the PCHIP derivative zero there, so the
        # cubic adds no sources beyond the declared support.
        if support[1] < nodes[-1]:
            knots = np.concatenate((knots, nodes[-1:]))
            values = np.column_stack((values, np.zeros(native.shape[0])))
        curve = PchipInterpolator(
            x=knots,
            y=values,
            axis=1,
            extrapolate=False,
        )
    else:
        raise ValueError("Choose linear_midpoint or pchip_midpoint reconstruction.")
    output = np.zeros(shape=(native.shape[0], nodes.size), dtype=np.float64)
    normalizations = np.empty(shape=native.shape[0])
    for index in range(native.shape[0]):
        coordinates = nodes - offsets[index]
        if curve is None:
            output[index] = np.interp(
                x=coordinates,
                xp=native_z,
                fp=native[index],
                left=0.0,
                right=0.0,
            )
        else:
            # Strict inequalities: the support endpoints themselves keep
            # the padded zero value already present in output.
            inside = (coordinates > support[0]) & (coordinates < support[1])
            # The PCHIP object interpolates all bins at once (axis=1 at
            # construction), so curve(...) returns every bin's values
            # at these coordinates and [index] selects this bin's row.
            # Cold path: clarity over building one interpolator per bin.
            output[index, inside] = curve(coordinates[inside])[index]
        # The observer sample is pinned to zero even when a negative
        # shift carries density there: a source density is defined only
        # at positive distance (the convention the docstring states).
        output[index, 0] = 0.0
        if not np.all(np.isfinite(output[index])) or np.any(0.0 > output[index]):
            raise ValueError(
                "Source reconstruction produced invalid density; no clipping.",
            )
        normalization = trapezoid(output[index], x=nodes)
        if not np.isfinite(normalization) or 0.0 >= normalization:
            raise ValueError(f"Photo-z shift removes sources in bin {index + 1}.")
        normalizations[index] = normalization
        output[index] /= normalization
    record = {
        "source_reconstruction": reconstruction,
        "source_padding": padding,
        "source_nz": int(nodes.size),
        "source_shift_normalizations": normalizations.tolist(),
        "source_shifts": offsets.tolist(),
        "source_normalization": "unit fixed-grid trapezoidal area after each shift",
        "source_observer_value": "zero at actual z=0",
    }
    if "zero_at_measured_edges" == padding:
        record["source_unshifted_support"] = list(support)
        record["source_support_convention"] = (
            "unshifted outer Z_LOW/Z_HIGH intersected with nonnegative redshift; "
            "PCHIP preserves support, not individual histogram cell areas"
        )
    return output, record
