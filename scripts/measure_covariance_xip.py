"""Compare a bounded map measurement with the released DES Y3 xi-plus rows.

The joint covariance has 200 xi-plus, 200 xi-minus and 80 Map3 rows. This
check measures only source-bin slot four, selecting the four xi-plus bins
from 39.622 to 99.527 arcminutes (the released bin edges).

Equal pixel weights, NSIDE 512, and the unresolved shear signs prevent
claiming the published catalogue estimator is exactly reproduced.

TreeCorr supplies the shear pair measurement (Mike Jarvis and contributors):
https://rmjarvis.github.io/TreeCorr/_build/html/gg.html

  - Both g2 signs are measured on the first map; all parents then use the
    explicit east/north assumption (flip_g2=True). Agreement is not used
    to choose a convention.
  - Only cut zero and draw zero of each selected run are used.
  - No precision correction is trained on the released covariance: it may
    share parent skies with these files and is itself simulation-estimated.

Run from Cocoa after installing TreeCorr 5.1.2 and LSSTDESC.Coord 1.3.0:

  python projects/des_3pcf/scripts/measure_covariance_xip.py --runs 32

The first eight runs also test cross-correlations between realization labels
and between run labels. At most two maps are held at once, and only small
text vectors are saved in chains/.
"""

import argparse
import os
from pathlib import Path
import time

# Leave room for the independent, single-threaded aperture-map stream.
# Three OpenMP workers leave one core for that stream; BLAS stays one.
os.environ["OMP_NUM_THREADS"] = "3"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy_healpix import HEALPix
import treecorr
from threadpoolctl import threadpool_limits

# TreeCorr threads: match the three OpenMP workers reserved above.
TREECORR_THREADS = 3
# Size of the pixel subset used by every tree-versus-brute check: small
# enough that direct pair enumeration (~2 million pairs) runs in seconds.
CHECK_PIXELS = 2048


def load_footprint(folder):
    """Return the footprint pixel positions of the downloaded maps.

    Arguments:
      folder = chains/rafael/maps_cov_512_v2, holding indices_512.npy (RING
               pixel IDs of the DES Y3 footprint at NSIDE 512).
    Returns:
      (indices, ra_deg, dec_deg): the pixel IDs and their sky positions
      in degrees, each one-dimensional with one entry per retained pixel.
    """
    indices = np.load(file=folder / "indices_512.npy", allow_pickle=False)
    healpix = HEALPix(nside=512, order="ring")
    longitude, latitude = healpix.healpix_to_lonlat(healpix_index=indices)
    ra_deg = longitude.to_value(unit=u.deg)
    dec_deg = latitude.to_value(unit=u.deg)
    return (
        indices,
        ra_deg,
        dec_deg,
    )


def released_bins(data):
    """Read the four released source-bin-four xi-plus rows being compared.

    The released FITS table lists every xi-plus row of the joint vector.
    This selects the (4, 4) source pair and the angular bins whose edges
    lie inside 39 to 100 arcminutes, and refuses anything but the expected
    zero-based angular bins 12..15, so a changed release cannot silently
    shift which covariance rows the comparison refers to.

    Arguments:
      data = the upstream_y3_observed/data folder of the released files.
    Returns:
      (rows, selected): the full xip FITS table and the boolean row mask.
    Raises:
      ValueError when the selected rows are not angular bins 12..15.
    """
    rows = fits.getdata(
        filename=data / "dv" / "real_2pt_desy3_unblind_g2flip_matchElisa_2025Mar10.fits",
        extname="xip",
    )
    selected = (4 == rows["BIN1"]) & (4 == rows["BIN2"])
    selected &= 39. <= rows["ANGLEMIN"]
    selected &= 100. >= rows["ANGLEMAX"]
    angular_bins = rows["ANGBIN"][selected]
    if not np.array_equal(angular_bins, np.arange(12, 16)):
        raise ValueError(
            f"Released source-bin-four angular rows are bins {angular_bins}, "
            "expected 12..15; inspect the released FITS file.",
        )
    return rows, selected


def shear_catalog(
    ra_deg,  # right ascensions of the footprint pixels in degrees
    dec_deg,  # declinations of the footprint pixels in degrees
    g1,  # first component of the catalog shear
    g2,  # second component of the catalog shear
    flip_g2=False,  # reverse the second shear component for the TreeCorr basis
):
    """Build one TreeCorr catalogue of the whole footprint.

    Arguments:
      ra_deg, dec_deg = pixel positions in degrees.
      g1, g2          = the two shear components, one value per pixel.
      flip_g2         = True reverses g2: the maps store east/north
                        components while TreeCorr's spherical basis points
                        west and north. False is used only for the recorded
                        alternative-sign measurement and for values that are
                        already in TreeCorr's basis.
    Returns:
      a treecorr.Catalog with equal pixel weights.
    """
    return treecorr.Catalog(
        ra=ra_deg,
        dec=dec_deg,
        ra_units="deg",
        dec_units="deg",
        g1=np.array(g1),
        g2=np.array(g2),
        flip_g2=flip_g2,
    )


def exact_correlation(
    theta_min_arcmin,  # smallest pair separation in arcminutes
    theta_max_arcmin,  # largest pair separation in arcminutes
    brute=False,  # True for the direct-pair reference estimator
):
    """Build the four-bin shear correlation with every approximation off.

    bin_slop=0 and angle_slop=0 make the tree traversal place every pair
    in its exact angular bin; brute=True additionally disables the tree
    grouping entirely (direct pair enumeration), which the checks below
    use as the reference.

    Arguments:
      theta_min_arcmin, theta_max_arcmin = the released outer bin edges.
      brute = True for the direct-pair reference estimator.
    Returns:
      an unprocessed treecorr.GGCorrelation.
    """
    return treecorr.GGCorrelation(
        min_sep=float(theta_min_arcmin),
        max_sep=float(theta_max_arcmin),
        nbins=4,
        sep_units="arcmin",
        bin_slop=0.,
        angle_slop=0.,
        metric="Arc",
        verbose=0,
        brute=brute,
    )


def check_tree_against_pairs(
    catalog,  # the first (subset) catalogue
    partner,  # optional second catalog for a cross-correlation
    theta_min,  # lower limit of the angular separation range
    theta_max,  # upper limit of the angular separation range
    output_path,  # text file receiving the compared values
    header,  # the saved file's column description
    rtol,  # relative tolerance of both comparisons
):
    """Verify the tree estimator against direct pair enumeration on a subset.

    Both estimators run on the same catalogues; the tree result must equal
    the brute-force result to within float accumulation error, and the pair
    counts must match. This checks TreeCorr's exact-binning mode,
    independently of the tree grouping, without paying the full-footprint
    brute-force cost.

    Arguments:
      catalog              = the first (subset) catalogue.
      partner              = the second subset catalogue for a
                             cross-correlation, or None for an
                             auto-correlation.
      theta_min, theta_max = outer bin edges in arcminutes.
      output_path          = text file receiving the compared values.
      header               = the saved file's column description.
      rtol                 = relative tolerance of both comparisons (the
                             absolute one is 1e-16 for xi-plus and zero for
                             the pair counts).
    Raises:
      ValueError when the tree and direct estimates or pair counts differ.
    Side effects:
      writes output_path (tree xi-plus, brute xi-plus, pair count).
    """
    tree = exact_correlation(theta_min, theta_max)
    tree.process(
        cat1=catalog,
        cat2=partner,
        num_threads=TREECORR_THREADS,
    )
    direct = exact_correlation(
        theta_min,
        theta_max,
        brute=True,
    )
    direct.process(
        cat1=catalog,
        cat2=partner,
        num_threads=TREECORR_THREADS,
    )
    xi_close = np.allclose(
        tree.xip,
        direct.xip,
        rtol=rtol,
        atol=1.e-16,
    )
    pairs_close = np.allclose(
        tree.npairs,
        direct.npairs,
        rtol=rtol,
        atol=0.,
    )
    if not (xi_close and pairs_close):
        largest = np.max(np.abs(tree.xip - direct.xip))
        raise ValueError(
            f"Tree and direct-pair estimates disagree (largest xi-plus "
            f"difference {largest:.3e}; pair counts {tree.npairs} versus "
            f"{direct.npairs}): exact binning is broken in this TreeCorr "
            "build; reinstall TreeCorr 5.1.2.",
        )
    np.savetxt(
        fname=output_path,
        X=np.column_stack((
            tree.xip,
            direct.xip,
            tree.npairs,
        )),
        header=header,
    )


def measure_primaries(
    paths,  # the primary map files (run label varies; cut 0, draw 0)
    indices,  # indices of the retained survey footprint pixels
    ra_deg,  # right ascensions of the footprint pixels in degrees
    dec_deg,  # declinations of the footprint pixels in degrees
    theta_min_edges,  # lower edge of each angular separation interval
    theta_max_edges,  # upper edge of each angular separation interval
    output,  # the output folder
):
    """Measure xi-plus of every primary map and run the first-map checks.

    The first map is measured with both g2 signs, recording the unresolved
    convention; every later map uses flip_g2=True only. On the first map,
    each sign also gets the tree-versus-brute subset check.

    Arguments:
      paths  = the primary map files (run label varies; cut 0, draw 0).
      indices, ra_deg, dec_deg = the footprint (load_footprint).
      theta_min_edges, theta_max_edges = the released per-bin edge arrays of
          the four selected rows, in arcminutes.
      output = the output folder.
    Raises:
      ValueError for a wrong map shape or shifted measured bin edges.
    Side effects:
      writes xip.txt (one line per map and sign) and the two
      tree_check_flip*.txt files.
    """
    with (output / "xip.txt").open("w") as stream:
        stream.write("# run flip_g2 followed by four xi-plus entries\n")
        for number, path in enumerate(paths):
            run = int(path.name.split("_run_")[1].split("_")[0])
            shear = np.load(
                file=path,
                mmap_mode="r",
                allow_pickle=False,
            )
            if shear.shape != (
                4,
                2,
                len(indices),
            ):
                raise ValueError(
                    f"{path.name}: shape {shear.shape}, expected "
                    f"(4, 2, {len(indices)}); the download is damaged.",
                )
            # Record both sign conventions once; the main sample then uses
            # the explicit east/north assumption only.
            flips = (True,)
            if 0 == number:
                flips = (False, True)
            for flip in flips:
                catalog = shear_catalog(
                    ra_deg,
                    dec_deg,
                    g1=shear[3, 0],
                    g2=shear[3, 1],
                    flip_g2=flip,
                )
                correlation = exact_correlation(theta_min_edges[0],
                                                theta_max_edges[-1])
                correlation.process(cat1=catalog,
                                    num_threads=TREECORR_THREADS)
                if not np.allclose(
                    correlation.left_edges,
                    theta_min_edges,
                    rtol=1.e-12,
                    atol=0.,
                ):
                    raise ValueError(
                        f"Measured bin edges {correlation.left_edges} differ "
                        f"from the released edges {theta_min_edges}; "
                        "check the TreeCorr version.",
                    )
                text = " ".join(f"{x:.17e}" for x in correlation.xip)
                stream.write(f"{run} {int(flip)} " + text + "\n")
                if 0 == number:
                    # Evenly spaced subset of the footprint, chosen from
                    # geometry alone (never from map values).
                    sample = np.linspace(
                        0,
                        len(indices) - 1,
                        CHECK_PIXELS,
                        dtype=int,
                    )
                    small = shear_catalog(
                        ra_deg[sample],
                        dec_deg[sample],
                        g1=shear[3, 0, sample],
                        g2=shear[3, 1, sample],
                        flip_g2=flip,
                    )
                    check_tree_against_pairs(
                        catalog=small,
                        partner=None,
                        theta_min=theta_min_edges[0],
                        theta_max=theta_max_edges[-1],
                        output_path=output / f"tree_check_flip{int(flip)}.txt",
                        header="tree_xip brute_xip pair_count; "
                               "2048-pixel subset",
                        rtol=1.e-7,
                    )
                    del small
                del catalog, correlation
            del shear
            stream.flush()
            print(f"Measured {number + 1}/{len(paths)} parents", flush=True)


def check_self_cross(
    catalog,  # the first primary map's catalogue (flip_g2=True applied)
    ra_deg,  # right ascensions of the footprint pixels in degrees
    dec_deg,  # declinations of the footprint pixels in degrees
    theta_min,  # lower limit of the angular separation range
    theta_max,  # upper limit of the angular separation range
    run,  # the primary map's run label, used to find its saved auto row
    output,  # the output folder holding xip.txt
):
    """Positive control: crossing two copies of one field recovers its auto.

    Two distinct catalogue objects holding the same shear field must give
    the auto-correlation back through the cross-correlation code path.
    This checks the cross route's normalization, not only whether two maps
    differ. The copy takes the catalogue's g1/g2 directly, already in
    TreeCorr's basis, so flip_g2 must not be applied a second time.

    Arguments:
      catalog              = the first primary map's catalogue (flip_g2=True
                             applied).
      ra_deg, dec_deg      = the footprint pixel positions in degrees.
      theta_min, theta_max = outer bin edges in arcminutes.
      run                  = the primary map's run label, used to find its
                             saved auto row.
      output               = the output folder holding xip.txt.
    Raises:
      ValueError when the self-cross differs from the saved auto result.
    Side effects:
      writes self_cross_check.txt.
    """
    copied = treecorr.Catalog(
        ra=ra_deg,
        dec=dec_deg,
        ra_units="deg",
        dec_units="deg",
        g1=catalog.g1.copy(),
        g2=catalog.g2.copy(),
    )
    self_cross = exact_correlation(theta_min, theta_max)
    self_cross.process(
        cat1=catalog,
        cat2=copied,
        num_threads=TREECORR_THREADS,
    )
    primary = np.loadtxt(fname=output / "xip.txt")
    selected = (primary[:, 0] == run) & (1 == primary[:, 1])
    auto = primary[selected, 2:][0]
    if not np.allclose(
        self_cross.xip,
        auto,
        rtol=0.,
        atol=1.e-16,
    ):
        raise ValueError(
            f"Cross-correlating two copies of one field gave {self_cross.xip}, "
            f"not its auto-correlation {auto}; the cross route of this "
            "TreeCorr build is not normalized like the auto route.",
        )
    np.savetxt(
        fname=output / "self_cross_check.txt",
        X=np.column_stack((auto, self_cross.xip)),
        header="auto_xip cross_of_two_copies_xip; first primary map",
    )


def measure_cross_pairs(
    paths,  # the primary map files
    indices,  # indices of the retained survey footprint pixels
    ra_deg,  # right ascensions of the footprint pixels in degrees
    dec_deg,  # declinations of the footprint pixels in degrees
    theta_min_edges,  # lower edge of each angular separation interval
    theta_max_edges,  # upper edge of each angular separation interval
    output,  # destination for the calculation results
):
    """Cross-correlate same-run draws and different-run pairs as controls.

    If the draw label (nreal) changes only independent shape noise,
    correlating two draws of one sky keeps the common sky signal but
    averages away that noise. Different run labels provide a control whose
    ensemble signal should vanish if the runs are independent. One pair is
    noisy, so up to eight pairs are measured, with disjoint run labels in
    the different-run control.

    Arguments:
      paths = the primary map files; the first half of up to 16 supply
        the pairs, the second half the disjoint different-run partners.
      others as in measure_primaries.
    Returns:
      the number of pairs measured.
    Side effects:
      writes cross_xip.txt, and on the first pair the self-cross and
      cross tree-versus-brute check files.
    """
    pair_count = min(8, len(paths) // 2)
    with (output / "cross_xip.txt").open("w") as stream:
        stream.write("# run partner_run partner_draw followed by four cross-xip\n")
        for number in range(pair_count):
            path = paths[number]
            run = int(path.name.split("_run_")[1].split("_")[0])
            shear = np.load(
                file=path,
                mmap_mode="r",
                allow_pickle=False,
            )
            catalog = shear_catalog(
                ra_deg,
                dec_deg,
                g1=shear[3, 0],
                g2=shear[3, 1],
                flip_g2=True,
            )
            del shear
            partners = (
                path.with_name(path.name.replace("_nreal0.npy", "_nreal1.npy")),
                paths[number + pair_count],
            )
            for partner_path in partners:
                partner_run = int(partner_path.name.split("_run_")[1].split("_")[0])
                partner_draw = int(partner_path.stem.split("_nreal")[1])
                partner = np.load(
                    file=partner_path,
                    mmap_mode="r",
                    allow_pickle=False,
                )
                partner_catalog = shear_catalog(
                    ra_deg,
                    dec_deg,
                    g1=partner[3, 0],
                    g2=partner[3, 1],
                    flip_g2=True,
                )
                correlation = exact_correlation(theta_min_edges[0],
                                                theta_max_edges[-1])
                correlation.process(
                    cat1=catalog,
                    cat2=partner_catalog,
                    num_threads=TREECORR_THREADS,
                )
                text = " ".join(f"{x:.17e}" for x in correlation.xip)
                stream.write(f"{run} {partner_run} {partner_draw} "
                             + text + "\n")
                if 0 == number and 1 == partner_draw:
                    check_self_cross(
                        catalog,
                        ra_deg,
                        dec_deg,
                        theta_min_edges[0],
                        theta_max_edges[-1],
                        run,
                        output,
                    )
                    # The different-map cross route also gets a direct-pair
                    # check. The catalogue g2 values are already in
                    # TreeCorr's basis: they must not be flipped again.
                    subset = np.linspace(
                        0,
                        len(indices) - 1,
                        CHECK_PIXELS,
                        dtype=int,
                    )
                    small_first = treecorr.Catalog(
                        ra=ra_deg[subset],
                        dec=dec_deg[subset],
                        ra_units="deg",
                        dec_units="deg",
                        g1=catalog.g1[subset],
                        g2=catalog.g2[subset],
                    )
                    small_second = treecorr.Catalog(
                        ra=ra_deg[subset],
                        dec=dec_deg[subset],
                        ra_units="deg",
                        dec_units="deg",
                        g1=partner_catalog.g1[subset],
                        g2=partner_catalog.g2[subset],
                    )
                    check_tree_against_pairs(
                        catalog=small_first,
                        partner=small_second,
                        theta_min=theta_min_edges[0],
                        theta_max=theta_max_edges[-1],
                        output_path=output / "cross_tree_check.txt",
                        header="tree_cross_xip brute_cross_xip pair_count; "
                               "2048 pixels",
                        rtol=0.,
                    )
                    del small_first, small_second
                del partner, partner_catalog, correlation
            del catalog
            stream.flush()
            print(f"Measured cross-correlation pair {number + 1}/{pair_count}",
                  flush=True)
    return pair_count


def main():
    """Measure exact angular bins and check the tree against direct pairs.

    Reads the released xi-plus rows and the downloaded primary maps, then
    runs measure_primaries and measure_cross_pairs under a one-thread BLAS
    limit, and finally writes the provenance record. Both approximation
    tolerances are zero throughout.

    Returns:
      nothing; prints progress and the provenance record.
    Raises:
      ValueError if the requested count, map shapes, released bins or any
      of the tree/self-cross controls disagree.
    Side effects:
      writes xi-plus vectors, angular rows, check files and provenance
      under chains/covariance_xip_comparison. Never changes input arrays.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=int,
        default=32,
        help="Number of primary parent maps to measure.",
    )
    args = parser.parse_args()
    if 1 > args.runs:
        raise ValueError(
            f"Requested {args.runs} runs; choose at least one for a "
            "measurement and more than one for a covariance.",
        )
    project = Path(__file__).resolve().parents[1]
    folder = project / "chains/rafael/maps_cov_512_v2"
    data = project / "data" / "upstream_y3_observed" / "data"
    output = project / "chains" / "covariance_xip_comparison"
    (
        indices,
        ra_deg,
        dec_deg,
    ) = load_footprint(folder)
    rows, selected = released_bins(data)
    theta_min_edges = rows["ANGLEMIN"][selected]
    theta_max_edges = rows["ANGLEMAX"][selected]
    paths = sorted(folder.glob("ShearMaps_DESY3_run_*_ncut0_nreal0.npy"))[:args.runs]
    if len(paths) != args.runs:
        raise ValueError(
            f"Requested {args.runs} primary maps; found {len(paths)} in "
            f"{folder}; download more runs or lower --runs.",
        )
    output.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        fname=output / "rows.txt",
        X=np.column_stack(
            (
                np.flatnonzero(a=selected),
                theta_min_edges,
                theta_max_edges,
                rows["ANG"][selected],
            ),
        ),
        header="joint_row theta_min_arcmin theta_max_arcmin published_mean_theta",
    )
    start = time.monotonic()
    with threadpool_limits(limits=1, user_api="blas"):
        measure_primaries(
            paths,
            indices,
            ra_deg,
            dec_deg,
            theta_min_edges,
            theta_max_edges,
            output,
        )
        pair_count = measure_cross_pairs(
            paths,
            indices,
            ra_deg,
            dec_deg,
            theta_min_edges,
            theta_max_edges,
            output,
        )
    record = (
        f"Parents: {len(paths)}\nCut: 0\nDraw: 0\nSource-bin slot: 4\n"
        f"TreeCorr version: {treecorr.__version__}\n"
        f"OpenMP: {TREECORR_THREADS}\nBLAS: 1\n"
        "Weights: equal per retained pixel; producer weights unavailable\n"
        "Tree approximations: bin_slop=0 angle_slop=0; 2048-pixel tree/brute check\n"
        "Metric: Arc\nNSIDE: 512\nPixel ordering: RING inferred from footprint\n"
        "Signs: first map both signs; main sample flip_g2=True (assumed east/north)\n"
        "Bins: released xi-plus rows 192..195, 39.622..99.527 arcmin\n"
        "No catalogue-noise covariance from TreeCorr is used\n"
        "Released matrix may share parent simulations; this is a consistency check\n"
        f"Cross tests: {pair_count} same-run draw pairs "
        "and disjoint different-run pairs\n"
        f"Elapsed seconds: {time.monotonic() - start:.3f}\n"
    )
    (output / "measurement.txt").write_text(record)
    print(record, flush=True)


if "__main__" == __name__:
    main()
