"""The EMUL2 route stays within Delta chi2 < 0.2 of CAMB (mead2020).

Runs tests/studies/emul2_route_accuracy.py at its seven points (the five
example fiducials and two displaced case-3 cosmologies) and requires
every EMUL2-versus-CAMB distance to stay below the project's 0.2 limit.
It takes about 7 minutes; a missing mead2020 emulator skips it.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_emul2_route_accuracy.py
"""

import importlib.util
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
COCOA = PROJECT.parents[1]
NONLINEAR = COCOA / "external_modules/data/emultrf/emulmps/w0wa_mead2020"


@pytest.mark.skipif(
    not (NONLINEAR / "emulator_mead2020.keras").is_file(),
    reason="the mead2020 matter emulator is not installed",
)
@pytest.mark.skipif(
    not (PROJECT / "chains/independent_pilot_compression.npz").is_file(),
    reason="independent_pilot_compression.npz not present",
)
def test_emul2_route_matches_camb_mead2020():
    """Every point's EMUL2-versus-CAMB Delta chi2 is finite and below 0.2."""
    # Load the study by path (tests/studies is not a package).
    path = PROJECT / "tests/studies/emul2_route_accuracy.py"
    spec = importlib.util.spec_from_file_location("emul2_route_accuracy", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    rows = study.run()
    assert len(rows) == len(study.POINTS)
    for row in rows:
        assert 0.0 <= row["delta_chi2"] < 0.2, row
