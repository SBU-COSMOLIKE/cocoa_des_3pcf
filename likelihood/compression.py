"""Train, store and apply a fixed linear compression of the joint data vector.

A compression multiplies data, model and derivatives by one matrix T, and
the covariance by T on the left and T transpose on the right, so the chi2
runs over a few linear modes instead of every measured row. T is prepared
once, from training derivatives and a covariance model at one fixed point;
rebuilding it at each sampled cosmology would change the measured statistic.

Terms used in this file:
  MOPED      = the classic linear compression of Heavens, Jimenez and Lahav
               (2000, arXiv:astro-ph/9911102): for a Gaussian likelihood it
               keeps one mode per parameter, chosen so the Fisher matrix at
               the training point is unchanged, and discards every other
               direction.
  whitening  = the change of coordinates d -> L^-1 d, where C = L L^T is the
               Cholesky factorization of the covariance. In the new
               coordinates the covariance is the identity: every direction
               has variance one, like rescaling each covariance eigenvector
               by one over the square root of its eigenvalue. Ranks, angles
               and singular values read off in these coordinates are then
               statements about information, not about the rows' units.
  response subspace = the span of the whitened derivative columns: the set
               of measured directions that move when the trained parameters
               change. Projecting onto it keeps D^T C^-1 D (the Fisher
               matrix) without ever constructing C^-1.

The xi-only mode applies MOPED to the xi rows and keeps every Map3 row
unchanged. The conditional-xi mode additionally accounts for the
correlations between the xi rows and the retained Map3 rows, so the joint
Gaussian Fisher matrix at the training point is preserved even where
xi-only MOPED loses joint information. Both statements are exact for the
linear Gaussian model at the training point.

fit_compression trains a matrix here (EXAMPLE_COMPRESSION.ipynb uses it
for case 5). The published DES Y3 MOPED matrix of case 1 is not trained
here: scripts/convert_desy3_fits.py wraps it in a LinearCompression and
saves it as data/des_y3_moped_compression.npz. The likelihood reads either
file directly with numpy and checks its input labels.

finite_simulation_factors computes the variance factors of a parameter
fit whose covariance was estimated from a finite number of simulations
(Hartlap, Dodelson-Schneider and Percival; its docstring defines each).
The factors grow with the number of data points, the growth that
motivates compressing; tests/test_compression.py prints them for
the covariance-factor table of the project README.
"""

import json
import numbers
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from cosmolike_notebook_utils.fisher import hartlap_factor, symmetric_matrix


def labels_match(
    first,  # row labels, e.g. the input labels stored with a compression
    second,  # row labels to compare with them, in the same order
):
    """Tell whether two label arrays name the same rows in the same order.

    A survey label is "kind:bins:angles" with every angle written by
    float.hex() (survey_rows of likelihood/survey.py). The xi bin edges
    come from np.geomspace, whose last bits depend on the math library of
    the machine, so the same .dataset keys give labels that differ in the
    last hexadecimal digits from one machine to another. A compression
    trained on one machine must load on another: the text fields of two
    labels must be equal, and an angle may differ by 1e-12 of its value,
    which is far below the width of any bin.

    Arguments:
      first  = [nrow] text labels.
      second = [nrow] text labels to compare with them.

    Returns:
      True when every pair of labels names the same row, else False.
    """
    first = np.asarray(first, dtype=str)
    second = np.asarray(second, dtype=str)
    if first.shape != second.shape:
        return False
    for one, two in zip(first.ravel(), second.ravel()):
        if one == two:
            continue
        left = one.split(":")
        right = two.split(":")
        if len(left) != len(right):
            return False
        for field, other in zip(left, right):
            if field == other:
                continue
            # Only two float.hex() angles may differ, and only in their
            # last bits; a different kind or source bin is another row.
            if not (field.startswith("0x") and other.startswith("0x")):
                return False
            angle = float.fromhex(field)
            if not 1.0e-12 * abs(angle) >= abs(angle - float.fromhex(other)):
                return False
    return True


class CompressedRows:
    """Labels the compressed modes of a data vector.

    tests/likelihood_example.py uses it to label the active data of a
    compressed run, where SurveyRows does not apply: a compressed row is
    an abstract linear mode, not a measurement at an angle in a bin
    pair, so the SurveyRows fields (angle, bin indices, row kind) have
    no meaning for it and only a label and a value exist.
    """

    def __init__(
        self,
        labels,  # one text label per mode
        values,  # one measured (compressed) value per mode
    ):
        """Copy the mode labels and their one-dimensional values.

        Arguments:
          labels = one text label per mode.
          values = one measured (compressed) value per mode.

        Side effects: copies both arrays, so later caller edits cannot
        change this object.
        """
        self.labels = np.array(
            labels,
            dtype=str,
            copy=True,
        )
        self.values = np.array(
            values,
            dtype=float,
            copy=True,
        )


class LinearCompression:
    """Owns a fixed compression matrix and the exact input row identities.

    The stored input labels pin the measurement order the matrix was
    trained on: check_labels refuses any data whose rows differ, so the
    transform can never be applied to a reordered or re-cut vector.

    Arguments:
      matrix        = finite [noutput,ninput] matrix with independent rows.
      input_labels  = unique labels in original measurement order.
      output_labels = unique names for modes and retained measurements.
      metadata      = JSON-compatible provenance of training or an imported
                      matrix.
    Side effects:
      Copies all arrays. Subsequent caller edits cannot change the statistic.
    """

    def __init__(
        self,
        matrix,  # linear map from original data rows to compressed modes
        input_labels,  # ordered labels of survey rows along the matrix columns
        output_labels,  # ordered compressed mode labels along the matrix rows
        metadata,  # provenance of the fitted compression to save with its matrix
    ):
        """Validate dimensions and numerical rank before accepting a statistic.

        Arguments:
          matrix, input_labels, output_labels, metadata = see the class
                                                          docstring.

        Raises:
          ValueError when the matrix is not a finite short-wide 2D array,
          when either label set is not unique and matched to its matrix
          axis, when a matrix row is zero or linearly dependent on the
          others, or when the metadata is not a nonempty dictionary.

        Side effects: stores copies of every input and the metadata both
        as a dictionary and as its canonical JSON text (used verbatim by
        save).
        """
        # ------------------------------------------------------------------
        # Copy the inputs; the checks below then run on data the caller can
        # no longer change.
        # ------------------------------------------------------------------
        matrix = np.array(
            matrix,
            dtype=float,
            copy=True,
        )
        original = np.asarray(input_labels, dtype=str)
        output = np.asarray(output_labels, dtype=str)

        # ------------------------------------------------------------------
        # Shape: a compression is short and wide (at most as many output
        # modes as input rows), two-dimensional, nonempty and finite.
        # ------------------------------------------------------------------
        if (2 != matrix.ndim or 1 > min(matrix.shape)
                or matrix.shape[0] > matrix.shape[1]
                or not np.all(np.isfinite(matrix))):
            raise ValueError("Compression needs a finite, nonempty short-wide matrix.")

        # ------------------------------------------------------------------
        # Labels: the loop runs the same check twice, once per axis: the
        # input labels against the column count and the output labels
        # against the row count; each set must be unique and nonempty.
        # ------------------------------------------------------------------
        for labels, count in ((original, matrix.shape[1]), (output, matrix.shape[0])):
            if (labels.shape != (count,) or np.unique(labels).size != count
                    or np.any(0 == np.char.str_len(labels))):
                raise ValueError("Compression labels must be unique and match its axes.")

        # ------------------------------------------------------------------
        # Rank: normalize each row by its largest entry before the rank
        # test, so changing a mode's units cannot make it appear linearly
        # dependent on another mode.
        # ------------------------------------------------------------------
        scale = np.max(np.abs(matrix), axis=1)
        if np.any(0.0 == scale):
            raise ValueError("Compression has a zero row; remove that mode.")
        if np.linalg.matrix_rank(matrix / scale[:, None]) != matrix.shape[0]:
            raise ValueError("Compression rows are dependent; remove duplicate modes.")

        # ------------------------------------------------------------------
        # Provenance: the metadata must say where the matrix came from.
        # Round-tripping it through canonical JSON (sorted keys, no NaN)
        # both validates that it is JSON-compatible and fixes the exact
        # text that save writes.
        # ------------------------------------------------------------------
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError("Compression requires explicit training/source metadata.")
        self.metadata_json = json.dumps(
            metadata,
            allow_nan=False,
            sort_keys=True,
        )
        self.matrix = matrix.copy()
        self.input_labels = original.copy()
        self.output_labels = output.copy()
        self.metadata = json.loads(self.metadata_json)

    def check_labels(self, labels):
        """Refuse any input whose row order differs from the training rows.

        Arguments:
          labels = the row labels of the data about to be transformed.

        Raises:
          ValueError when the labels differ from the stored input labels in
          content or order (labels_match states what counts as equal).
        """
        if not labels_match(
            first=self.input_labels,
            second=labels,
        ):
            raise ValueError("Compression input labels differ; select the training rows.")

    def apply(self, values):
        """Transform a data vector or a derivative matrix into mode space.

        Arguments:
          values = vector [ninput] or derivative matrix [ninput,nparameter],
                   finite, in the training row order.

        Returns:
          the product T @ values: [noutput] or [noutput,nparameter].

        Raises:
          ValueError when the input is not 1D or 2D with the trained row
          count, or contains nonfinite entries.
        """
        values = np.asarray(values, dtype=float)
        if (values.ndim not in (1, 2) or values.shape[0] != self.matrix.shape[1]
                or not np.all(np.isfinite(values))):
            raise ValueError(
                "Compression input must be finite with the trained row count.",
            )
        return self.matrix @ values

    def covariance(self, values):
        """Transform a covariance into mode space, on both axes.

        The two-sided product T C T^T keeps every cross-correlation
        between the output modes, including those between compressed and
        retained rows.

        Arguments:
          values = symmetric covariance [ninput,ninput] in the training row
                   order.

        Returns:
          compressed covariance [noutput,noutput].

        Raises:
          ValueError (from symmetric_matrix or the size check) when the
          input is not a symmetric matrix with the trained row count.
        """
        matrix = symmetric_matrix(values=values, name="Compression covariance")
        if matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError("Compression covariance must have the trained row count.")
        return self.matrix @ matrix @ self.matrix.T

    def save(self, path):
        """Write the matrix, labels and JSON metadata to an npz file.

        The file is written without pickle, so it can be loaded with
        allow_pickle=False. An existing file is refused (the "xb" open
        mode fails when the path exists): a saved transform defines an
        experiment and must not be silently replaced.

        Arguments:
          path = destination file name.

        Raises:
          FileExistsError when the destination already exists.

        Side effects: creates the npz file at path.
        """
        destination = Path(path)
        with destination.open("xb") as stream:
            np.savez_compressed(
                stream,
                matrix=self.matrix,
                input_labels=self.input_labels,
                output_labels=self.output_labels,
                metadata=np.asarray(self.metadata_json),
            )


def load_compression(path):
    """Read a saved transform back, with its recorded labels and provenance.

    The npz archive is read with allow_pickle=False, and the returned
    LinearCompression re-runs every constructor check on the loaded
    arrays.

    Arguments:
      path = npz file written by LinearCompression.save.

    Returns:
      LinearCompression with the saved matrix, labels and metadata.

    Raises:
      ValueError (from the constructor) when the saved arrays fail any
      construction check.
    """
    with np.load(Path(path), allow_pickle=False) as saved:
        return LinearCompression(
            matrix=saved["matrix"],
            input_labels=saved["input_labels"],
            output_labels=saved["output_labels"],
            metadata=json.loads(str(saved["metadata"].item())),
        )


def fit_compression(
    covariance,  # positive [ndata,ndata] training covariance
    derivatives,  # [ndata,nparameter], including every varied nuisance column
    labels,  # survey row labels in data-vector order
    kind,  # statistic type of each survey row, distinguishing xi+, xi- and Map3
    mode,  # 'joint', 'xi_moped', or 'conditional_xi'
    metadata,  # source and training point, supplied by the caller
    rtol=1.e-10,  # relative singular-value cutoff after unit-norm column scaling
):
    """Train a Gaussian response-subspace compression at one fixed point.

    The mechanism, in whitened coordinates (module docstring): with
    C = L L^T, the whitened derivatives L^-1 D have unit covariance, and
    their left singular vectors span every measured direction the trained
    parameters excite. Projecting onto that span keeps the Fisher matrix
    D^T C^-1 D without constructing C^-1. In the conditional-xi mode the
    block subscripts are x = the compressed xi rows and z = the retained
    Map3 rows: the xi block is first conditioned on the Map3 rows, using
    the Schur complement S = Cxx - Cxz Czz^-1 Czx as covariance and
    J = Dx - Cxz Czz^-1 Dz as derivatives. This prevents the failure of
    xi-only MOPED, which discards the part of the xi response that is
    correlated with the kept Map3 rows and so loses joint information; the
    uncompressed Map3 rows already carry the subtracted response.

    Arguments:
      covariance   = positive [ndata,ndata] training covariance.
      derivatives  = [ndata,nparameter], including every varied nuisance
                     column.
      labels, kind = [ndata] row labels and xip/xim/map3 identifiers.
      mode         = 'joint', 'xi_moped', or 'conditional_xi'. The latter two
                     retain each Map3 row and compress only xi. No implicit
                     default.
      metadata     = source and training point, supplied by the caller.
      rtol         = relative singular-value cutoff after unit-norm column
                     scaling. The default 1e-10 sits far below any physically
                     distinct response direction yet far above the float64
                     round-off of the scaled SVD (about 1e-15), so it drops
                     only numerically duplicate modes.
    Returns:
      LinearCompression holding its own copies of the matrix and labels;
      its metadata records the rank and singular values.
    Raises:
      ValueError when the metadata is missing, the covariance is not
      positive, the derivative and row arrays are inconsistent, the mode
      or rtol is invalid, the row kinds do not support a partial
      compression, the compression block is empty, or the training
      derivatives contain no response to retain.
    """
    # ----------------------------------------------------------------------
    # Validation: provenance, a positive training covariance, consistent
    # derivative and row arrays, a named mode and a usable cutoff, all
    # checked before any linear algebra.
    # ----------------------------------------------------------------------
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("Training requires explicit source and fiducial metadata.")
    covariance = symmetric_matrix(
        values=covariance,
        name="Training covariance",
        positive=True,
    )
    derivatives = np.asarray(derivatives, dtype=float)
    labels = np.asarray(labels, dtype=str)
    kind = np.asarray(kind, dtype=str)
    size = covariance.shape[0]
    if (2 != derivatives.ndim or derivatives.shape[0] != size
            or 1 > derivatives.shape[1] or not np.all(np.isfinite(derivatives))
            or labels.shape != (size,) or kind.shape != (size,)):
        raise ValueError(
            "Training derivatives and row descriptions have inconsistent sizes.",
        )
    if mode not in (
        "joint",
        "xi_moped",
        "conditional_xi",
    ):
        raise ValueError("Compression mode must be joint, xi_moped or conditional_xi.")
    if not np.isfinite(rtol) or not 0.0 < rtol < 1.0:
        raise ValueError("Compression rtol must lie strictly between zero and one.")

    # ----------------------------------------------------------------------
    # Row split: the joint mode compresses every row; the two partial modes
    # retain each Map3 row unchanged and compress only the xi rows.
    # ----------------------------------------------------------------------
    retained = np.empty(0, dtype=int)
    compressed = np.arange(size)
    if "joint" != mode:
        if not np.all(np.isin(kind, [
            "xip",
            "xim",
            "map3",
        ])):
            raise ValueError("Partial compression requires xip/xim/map3 row kinds.")
        retained = np.flatnonzero("map3" == kind)
        compressed = np.flatnonzero("map3" != kind)
    if 0 == compressed.size:
        raise ValueError("There are no rows in the requested compression block.")

    # ----------------------------------------------------------------------
    # Conditioning (conditional_xi only): subtract from the xi covariance
    # and derivatives the part explained by the retained Map3 rows (the
    # Schur complement S and conditioned derivatives J of the docstring).
    # The triangular solves apply Lz^-1 without forming Czz^-1.
    # np.ix_ builds the index mesh so covariance[np.ix_(rows, cols)] is
    # the [len(rows), len(cols)] submatrix with those rows and columns.
    # ----------------------------------------------------------------------
    conditional = covariance[np.ix_(compressed, compressed)].copy()
    response = derivatives[compressed].copy()
    if "conditional_xi" == mode and retained.size:
        other = covariance[np.ix_(retained, retained)]
        cross = covariance[np.ix_(compressed, retained)]
        factor = np.linalg.cholesky(other)
        whitened_cross = solve_triangular(
            a=factor,
            b=cross.T,
            lower=True,
        )
        whitened_response = solve_triangular(
            a=factor,
            b=derivatives[retained],
            lower=True,
        )
        conditional -= whitened_cross.T @ whitened_cross
        response -= whitened_cross.T @ whitened_response

    # ----------------------------------------------------------------------
    # Whitening: factor the (conditioned) covariance and map the response
    # into coordinates where that covariance is the identity.
    # ----------------------------------------------------------------------
    factor = np.linalg.cholesky(
        symmetric_matrix(
            values=conditional,
            name="Conditional training covariance",
            positive=True,
        ),
    )
    whitened = solve_triangular(
        a=factor,
        b=response,
        lower=True,
    )

    # ----------------------------------------------------------------------
    # Scaled SVD: parameter units cannot decide numerical rank, so each
    # nonzero response column is scaled to order one before the singular
    # value decomposition; the scales go into the record. The rank counts
    # the singular values above rtol times the largest one. With no
    # nonzero column at all, the basis is empty and the rank is zero.
    # ----------------------------------------------------------------------
    if not np.all(np.isfinite(whitened)):
        raise ValueError("Whitened derivatives overflow; rescale the training units.")
    maxima = np.max(np.abs(whitened), axis=0)
    active = 0.0 < maxima
    scales = np.zeros(derivatives.shape[1])
    if np.any(active):
        scaled = whitened[:, active] / maxima[active]
        scales[active] = np.linalg.norm(scaled, axis=0)
        (
            basis,
            singular,
            _,
        ) = np.linalg.svd(scaled / scales[active], full_matrices=False)
        rank = int(np.count_nonzero(singular > rtol * singular[0]))
    else:
        basis = np.empty((compressed.size, 0))
        singular = np.empty(0)
        rank = 0
    if 0 == rank + retained.size:
        raise ValueError("Training derivatives contain no response to retain.")

    # ----------------------------------------------------------------------
    # Matrix assembly: undo the whitening on the kept basis (the transpose
    # solve applies L^-T), place those mode rows on the compressed columns,
    # and give each retained Map3 row an identity row of its own.
    # ----------------------------------------------------------------------
    weights = solve_triangular(
        a=factor.T,
        b=basis[:, :rank],
        lower=False,
    ).T
    matrix = np.zeros((rank + retained.size, size))
    matrix[:rank, compressed] = weights
    matrix[rank + np.arange(retained.size), retained] = 1.0
    output = [f"{mode}_mode_{index + 1}" for index in range(rank)]
    output.extend(labels[retained].tolist())

    # ----------------------------------------------------------------------
    # Record: the caller's metadata plus everything needed to audit the
    # training (mode, rank, cutoff, column scalings, singular values).
    # ----------------------------------------------------------------------
    record = dict(metadata)
    record.update(
        mode=mode,
        rank=rank,
        rtol=float(rtol),
        column_maxima=maxima.tolist(),
        scaled_column_norms=scales.tolist(),
        singular_values=singular.tolist(),
    )
    return LinearCompression(
        matrix=matrix,
        input_labels=labels,
        output_labels=output,
        metadata=record,
    )


def finite_simulation_factors(
    simulations,  # N_s, the number of simulations behind the covariance
    size,  # n_d, the number of data points (after any compression)
    parameters,  # n_p, the number of sampled parameters
    chi2_min,  # minimum chi-squared used in the finite-simulation variance factor
):
    """Return the variance factors of a covariance estimated from simulations.

    A covariance estimated from N_s simulations is noisy, and a fit of
    n_p parameters to n_d data points inherits that noise. The model is
    linear with design matrix D, the n_d x n_p matrix of the model
    derivatives; the data are Gaussian with covariance Sigma, and S is
    the sample covariance of N_s independent simulations (Wishart).
    Write q = n_d - n_p.

    hartlap corrects the precision matrix; it is not a parameter
    variance. Every other variance factor is in units of the same
    reference, F_Sigma^-1, the inverse Fisher matrix of the exact
    covariance, averaged over the noise in S (and in the data, where
    they depend on it). tests/test_compression.py checks each
    one against a Monte Carlo of this model and prints the
    covariance-factor table of the project README.

    The factors are defined for every N_s > n_d + 4. The Percival
    density itself is normalized only when m > n_d: for the 480-row
    joint vector with the 796 footprint simulations, m = 337.4 < 480,
    so the two Percival factors there evaluate the formula where no
    normalized density exists, and the compiled likelihood refuses that
    configuration (shown in the same test file).

    Arguments:
      simulations = N_s, the number of simulations behind the covariance.
      size        = n_d, the number of data points (after any compression).
      parameters  = n_p, the number of sampled parameters (the .dataset key
                    parameter_count).
      chi2_min    = best-fit chi2 of the data with the raw S^-1, as in the
                    Percival density; 0 for a noise-free vector.
    Returns:
      dict with
        hartlap = alpha = (N_s - n_d - 2) / (N_s - 1): E[S^-1] =
                  Sigma^-1 / alpha, so alpha S^-1 is an unbiased
                  precision matrix (Hartlap et al. 2007).
        inverse_fisher = (N_s - q - 1) / (N_s - 1), the exact mean of
                  F_S^-1, the variance read from the Fisher matrix
                  F_S = D^T S^-1 D of the raw S^-1 (Percival et al. 2022).
                  With alpha S^-1 it is this value divided by alpha.
        best_fit_scatter = (N_s - 2) / (N_s - q - 2), the exact
                  covariance of the best-fit parameters across data and
                  simulation sets (the alpha factor cancels in the best
                  fit).
        dodelson_schneider = 1 + B q, with B = (N_s - n_d - 2) /
                  [(N_s - n_d - 1) (N_s - n_d - 4)], the second-order
                  approximation of best_fit_scatter (Dodelson &
                  Schneider 2013).
        percival_exponent = m = n_p + 2 + (N_s - 1 + B q) / (1 + B q),
                  the exponent of the Percival t-density, the value
                  ci.get_joint_exponent returns (Percival et al. 2022).
        chi2_min_mean = q (N_s - 1) / (N_s - q - 2), the exact mean of
                  the best-fit chi2 with the raw S^-1 (times alpha with
                  alpha S^-1).
        percival_noise_free = (N_s - 1) / (m - n_p - 2) * inverse_fisher,
                  the Percival posterior variance at chi2_min = 0. At
                  given data and S the posterior variance is
                  (N_s - 1 + chi2_min) / (m - n_p - 2) F_S^-1 (Percival
                  et al. 2022); chi2_min and F_S^-1 are independent, so
                  the mean over S multiplies by inverse_fisher.
        percival = (N_s - 1 + chi2_min) / (m - n_p - 2) * inverse_fisher,
                  the same at chi2_min. At chi2_min = chi2_min_mean it
                  is the posterior variance averaged over data and S,
                  close to dodelson_schneider by the choice of m.
    Raises:
      ValueError for counts that are not positive integers, n_p > n_d,
      N_s <= n_d + 4, or a negative or nonfinite chi2_min.
    """
    for name, value in (
        ("simulations", simulations),
        ("size", size),
        ("parameters", parameters),
    ):
        # A bool or non-numeric value is refused before np.isfinite,
        # which would raise TypeError on it.
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or int(value) != value or 1 > value):
            raise ValueError(
                f"{name} = {value!r}; the simulation, data and parameter "
                "counts must be positive integers.",
            )
    mocks = int(simulations)
    rows = int(size)
    sampled = int(parameters)
    if sampled > rows:
        raise ValueError(
            f"parameters = {sampled} exceeds size = {rows}; the Percival "
            "likelihood needs 1 <= n_p <= n_d. Check parameter_count.",
        )
    if mocks <= rows + 4:
        raise ValueError(
            f"simulations = {mocks} for size = {rows}; the factors need "
            "N_s > n_d + 4, because B divides by N_s - n_d - 4. Compress the "
            "data vector or use more simulations.",
        )
    if (isinstance(chi2_min, bool) or not isinstance(chi2_min, numbers.Real)
            or not np.isfinite(chi2_min) or 0.0 > chi2_min):
        raise ValueError(
            f"chi2_min = {chi2_min!r}; the best-fit chi2 must be finite and "
            "nonnegative (0 for a noise-free vector).",
        )

    # The same arithmetic, in the same order, as the compiled likelihood's
    # Percival exponent (cosmolike/3pcf/threepcf_interface.cpp).
    alpha = hartlap_factor(simulations=mocks, size=rows)
    difference = float(mocks - rows)
    correction = (difference - 2.0) / ((difference - 1.0) * (difference - 4.0))
    product = correction * (rows - sampled)
    exponent = sampled + 2.0 + (mocks - 1.0 + product) / (1.0 + product)

    excess = float(rows - sampled)
    inverse_fisher = (mocks - excess - 1.0) / (mocks - 1.0)
    posterior = inverse_fisher / (exponent - sampled - 2.0)
    return {
        "hartlap": alpha,
        "inverse_fisher": inverse_fisher,
        "best_fit_scatter": (mocks - 2.0) / (mocks - excess - 2.0),
        "dodelson_schneider": 1.0 + product,
        "percival_exponent": exponent,
        "chi2_min_mean": excess * (mocks - 1.0) / (mocks - excess - 2.0),
        "percival_noise_free": (mocks - 1.0) * posterior,
        "percival": (mocks - 1.0 + chi2_min) * posterior,
    }
