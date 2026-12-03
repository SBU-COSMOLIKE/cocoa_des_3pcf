"""Print every number quoted by shared_variance_validation.md from its records.

The committed records in results/shared_variance/ are byte copies of the
shared-variance comparison outputs; provenance.json beside them pins each
file's source path, source revision and SHA-256 hash. This reader

  1. refuses any record whose bytes do not match provenance.json;
  2. recomputes, for each comparison and derivative step, the three saved
     maxima (whitened derivative change, marginalized-error change and
     parameter-pair figure-of-merit change) from the per-parameter and
     per-pair entries, and requires equality with the saved maxima;
  3. recomputes the pass decision under the acceptance bounds of the
     producing script compare_shared_forecasts.py.txt, and requires
     equality with the saved decision;
  4. prints the power multipliers of check_power_normalization.json and
     the legacy multiplier of results/bihalofit_joint_y3.json.

Standard library only; no likelihood, no CAMB. Runs in well under a second.

Run from activated Cocoa:

    python projects/des_3pcf/tests/studies/shared_variance_records.py
"""

import hashlib
import json
from pathlib import Path

RECORDS = Path(__file__).resolve().parent / "results" / "shared_variance"

# Acceptance bounds of compare_shared_forecasts.py.txt.
MEAN_BOUND = 0.01
DERIVATIVE_BOUND = 1.0e-3
ERROR_BOUND = 5.0e-3
FOM_BOUND = 5.0e-3

# Printed in this order.
COMPARISONS = (
    "nla_shared2_fisher_comparison.json",
    "nla_shared1_to2_comparison.json",
    "nla_refined_legacy_shared_normalized4_comparison.json",
    "highaccuracy_nla_shared4_comparison.json",
    "highaccuracy_nla_shared8_comparison.json",
    "highaccuracy_nla_refinement_comparison.json",
    "highaccuracy_tatt_shared4_comparison.json",
)


def check_hashes():
    """Stop if any record differs from the hash in provenance.json."""
    provenance = json.loads((RECORDS / "provenance.json").read_text())
    listed = {"provenance.json"}
    for entry in provenance["files"]:
        data = (RECORDS / entry["path"]).read_bytes()
        if len(data) != entry["bytes"]:
            raise ValueError(entry["path"] + " has a different size than provenance.json")
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(entry["path"] + " does not match provenance.json")
        listed.add(entry["path"])
    unlisted = sorted(
        path.name
        for path in RECORDS.iterdir()
        if path.is_file() and path.name not in listed
    )
    if unlisted:
        raise ValueError("files not listed in provenance.json: " + ", ".join(unlisted))


def step_maxima(step):
    """Recompute the three maxima of one derivative step from its entries.

    Returns the largest whitened-derivative relative change, the largest
    relative change of a marginalized error and the largest relative
    change of a parameter-pair figure of merit. Raises ValueError when a
    recomputed maximum differs from the maximum the record saved.
    """
    derivative = 0.0
    error = 0.0
    for values in step["columns"].values():
        derivative = max(derivative, values["whitened_derivative_relative_error"])
        error = max(error, abs(values["marginalized_error_ratio"] - 1.0))
    fom = 0.0
    for ratio in step["pair_fom_ratios"].values():
        fom = max(fom, abs(ratio - 1.0))
    # The recomputed maxima must equal the ones the record saved.
    if (derivative != step["maximum_derivative_error"]
            or error != step["maximum_marginalized_error_change"]
            or fom != step["maximum_pair_fom_change"]):
        raise ValueError("Saved maxima differ from the per-entry values.")
    return (
        derivative,
        error,
        fom,
    )


def print_comparison(name):
    """Print one comparison: mean change, then the maxima per step.

    The pass decision is recomputed from the printed values under the
    bounds above; ValueError means the record's saved decision differs.
    """
    record = json.loads((RECORDS / name).read_text())
    parameters = len(record["steps"]["h"]["columns"])
    # Five-point stencils at h and h/2 share the points at +-h, so each
    # parameter adds six points to the one fiducial point.
    points = 6 * parameters + 1
    print(name)
    print(
        "  parameters",
        parameters,
        "stencil points",
        points,
    )
    print("  mean delta chi2", record["mean_delta_chi2"])
    print("  two-point rows bitwise equal", record["two_point_all_stencil_rows_equal"])
    passed = (record["mean_delta_chi2"] <= MEAN_BOUND
              and record["two_point_all_stencil_rows_equal"])
    for label in ("h", "h2"):
        (
            derivative,
            error,
            fom,
        ) = step_maxima(step=record["steps"][label])
        step_passed = (derivative <= DERIVATIVE_BOUND and error <= ERROR_BOUND
                       and fom <= FOM_BOUND)
        if step_passed != record["steps"][label]["passed"]:
            raise ValueError(
                name + ": recomputed decision of step " + label
                             + " differs from the record.",
            )
        passed = passed and step_passed
        print(
            "  step",
            label,
            "derivative %.5g%%" % (100.0 * derivative),
            "error %.5g%%" % (100.0 * error),
            "FoM %.5g%%" % (100.0 * fom),
            "passed",
            step_passed,
        )
    if passed != record["passed"]:
        raise ValueError(name + ": recomputed decision differs from the record.")
    print("  passed", passed)


def print_normalization():
    """Print the multiplier range of the nine-point check, then the legacy value.

    check_power_normalization.json samples the sigma_8 renormalization
    multiplier on the refined CAMB inputs at nine points; the Y3 joint
    record holds the legacy multiplier before that refinement.
    """
    entries = json.loads((RECORDS / "check_power_normalization.json").read_text())
    smallest = entries[0]["power_normalization"]
    largest = smallest
    for entry in entries:
        smallest = min(smallest, entry["power_normalization"])
        largest = max(largest, entry["power_normalization"])
    print("check_power_normalization.json")
    print("  points", len(entries))
    print(
        "  multiplier range",
        smallest,
        largest,
    )
    print("  largest |multiplier - 1|", max(1.0 - smallest, largest - 1.0))
    # Before the CAMB refinement: the Y3 joint record holds the legacy
    # multiplier for the same fiducial k, P_lin(k, z=0) and sigma8 inputs.
    joint = json.loads((RECORDS.parent / "bihalofit_joint_y3.json").read_text())
    for case in joint["cases"]:
        if "baseline" in case:
            print(
                "bihalofit_joint_y3.json",
                case["name"],
                "legacy multiplier",
                case["baseline"]["power_normalization"],
            )


def main():
    """Check the records, then print every comparison and the multipliers."""
    check_hashes()
    for name in COMPARISONS:
        print_comparison(name=name)
    print_normalization()


if "__main__" == __name__:
    main()
