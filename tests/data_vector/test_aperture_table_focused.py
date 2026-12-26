"""Opt-in CAMB comparison of table and FFT on the saved 25 focused points.

Set COCOA_TEST_APERTURE_FOCUSED=1 to run this expensive survey check. Each
point solves its theory once, then the pair entry evaluates both transforms
against the same projected grids and IA parameters.
"""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))
from shared_test_units import common  # noqa: E402
from shared_test_units.reference_store import read_point_table  # noqa: E402
from shared_test_units.threepcf_comparison import compare_routes  # noqa: E402


@pytest.mark.skipif(
    os.environ.get("COCOA_TEST_APERTURE_FOCUSED") != "1",
    reason="Set COCOA_TEST_APERTURE_FOCUSED=1 for the 26-point CAMB comparison.",
)
@pytest.mark.parametrize("case", [3, 4], ids=["NLA", "TATT"])
def test_fiducial_and_focused_25(case, monkeypatch):
    """Require delta chi2 below 0.2 at every point for both IA models."""
    from cobaya.yaml import yaml_load_file

    sys.path.insert(0, str(PROJECT / "interface"))
    import cosmolike_des_3pcf_interface as ci

    monkeypatch.setenv("COBAYA_NOMPI", "1")
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")

    source = yaml_load_file(str(PROJECT / f"EXAMPLE_EVALUATE{case}.yaml"))
    varying = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE6.yaml"))
    # The saved table varies w and w+wa; cases 3 and 4 ordinarily fix both.
    for name in ("w", "w0pwa", "wa"):
        source["params"][name] = varying["params"][name]
    # The existing w0wa Fisher points span the NLA parameters only.
    # Use the example's TATT amplitudes and slope for the extra inputs.
    fiducial = source.pop("sampler")["evaluate"]["override"]
    source["likelihood"]["des_3pcf.joint_shear"]["omp_threads"] = 1
    source.pop("output", None)
    source["timing"] = False
    focused = read_point_table(
        PROJECT / "tests/fisher_reference/w0wa/focused_25.txt"
    )
    assert len(focused) == 25
    reference = json.loads(
        (PROJECT / "tests/fisher_reference/w0wa/reference.json").read_text()
    )
    center = dict(zip(reference["names"], reference["center"]))
    points = [center, *focused]
    largest_relative = 0.0
    largest_chi2 = 0.0
    table_seconds = 0.0
    fft_seconds = 0.0
    with common.make_model(info=source) as model:
        likelihood = model.likelihood["des_3pcf.joint_shear"]
        assert len(likelihood.map_indices) == 80
        covariance = np.array(ci.get_joint_covariance(), copy=True)
        kept = ci.select_joint_data_vector(
            prediction=np.arange(likelihood.rows.values.size, dtype=np.float64)
        ).astype(np.intp)
        assert covariance.shape == (len(kept), len(kept))
        required = set(model.parameterization.sampled_params())
        for index, draw in enumerate(points):
            point = {**fiducial, **draw}
            assert set(point) == required, set(point) ^ required
            posterior = model.logposterior(params_values=point, cached=False)
            if not np.isfinite(posterior.logpost):
                raise AssertionError(f"Nonfinite posterior at point {index}.")
            table = np.array(likelihood.last_datavector, copy=True)
            pair_table, pair_fft, table_time, fft_time = (
                likelihood.map_engine.aperture_vector_pair(
                    model=likelihood.model,
                    ia=likelihood.ia,
                    calibration=likelihood.calibration,
                    timing=True,
                )
            )
            table_seconds += table_time
            fft_seconds += fft_time
            np.testing.assert_array_equal(
                table[likelihood.map_indices].view(np.uint64),
                pair_table.view(np.uint64),
            )
            table[likelihood.map_indices] = pair_table
            fft = table.copy()
            fft[likelihood.map_indices] = pair_fft
            chi2, relative = compare_routes(
                table, fft, covariance, likelihood.map_indices, kept_rows=kept,
            )
            largest_chi2 = max(largest_chi2, chi2)
            largest_relative = max(largest_relative, relative)
            print(
                f"case={case} point={index} delta_chi2={chi2:.17g} "
                f"max_Map3_relative={relative:.17g}", flush=True,
            )
    print(
        f"case={case} max_delta_chi2={largest_chi2:.17g} "
        f"max_Map3_relative={largest_relative:.17g} "
        f"table_seconds={table_seconds:.6f} fft_seconds={fft_seconds:.6f}",
        flush=True,
    )


def test_comparison_rejects_deliberate_weight_error():
    """A changed Map3 weight large enough to exceed 0.2 fails the score."""
    covariance = np.eye(3)
    reference = np.array([1.0, 2.0, 3.0])
    weights = np.array([1.0, 1.0])
    inputs = np.array([2.0, 1.0])
    weights[1] += 1.0
    changed = reference.copy()
    changed[2] = weights @ inputs
    with pytest.raises(AssertionError, match="delta chi2"):
        compare_routes(changed, reference, covariance, map_rows=[2])
