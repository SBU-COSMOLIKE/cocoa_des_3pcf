"""Check the saved DES three-point validation files without building a model."""

import hashlib
import json
from pathlib import Path


ARCHIVE = Path(__file__).parent / "studies/results/native_3pcf"


def test_native_record_integrity():
    """Check the file list and each stored digest, including Git LFS arrays."""
    index = json.loads((ARCHIVE / "provenance.json").read_text())
    expected = set()
    for entry in index["files"]:
        path = ARCHIVE / entry["path"]
        assert path not in expected, path
        expected.add(path)
        data = path.read_bytes()
        assert len(data) == entry["bytes"], path
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], path
        if ".json" == path.suffix:
            json.loads(data)
    stored = set()
    for path in ARCHIVE.rglob("*"):
        if path.is_file() and path != ARCHIVE / "provenance.json":
            stored.add(path)
    assert expected and stored == expected


def test_bridge_trial_records():
    """Each saved compiler or input failure points to its own recorded attempt."""
    folder = ARCHIVE / "bridge_cache_check"
    inputs = json.loads((folder / "records/bridge_inputs.json").read_text())
    data = (folder / "bridge_inputs.npz").read_bytes()
    assert hashlib.sha256(data).hexdigest() == inputs["input_sha256"]
    record = json.loads((folder / "validation.json").read_text())
    assert record["failed_setup_attempts"]
    for attempt in record["failed_setup_attempts"]:
        path = folder / attempt["record"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == attempt["sha256"]


def test_supplied_baseline_inputs():
    """The projection comparisons refer to the archived inputs and reference arrays."""
    folder = ARCHIVE / "supplied_baseline_check"
    record = json.loads((folder / "validation.json").read_text())
    for name, digest in record["input_manifest_sha256"].items():
        data = (folder / "manifests" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name
    for name, digest in record["reference_files_sha256"].items():
        data = (folder / "reference" / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name


def test_variance_stages():
    """The snapshot, fit and endpoint checks belong to different builds."""
    folder = ARCHIVE / "threepcf_variance_check"
    snapshot = json.loads((folder / "validation.json").read_text())
    for name in ("powerlaw_probe.json", "curved_probe.json"):
        data = (folder / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == snapshot["hashes"][name]
    fit = json.loads((folder / "fit_validation.json").read_text())
    tails = json.loads((folder / "tail_validation.json").read_text())
    assert 19 == snapshot["strict"]["passed"] == snapshot["debug_ubsan"]["passed"]
    assert 42 == fit["test_runs"]["strict"]["tests"] == fit["test_runs"]["debug"]["tests"]
    assert 54 == tails["strict_passed"] == tails["debug_passed"]
