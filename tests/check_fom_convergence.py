"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) is 1/sqrt(det C_{w0,wa}): the inverse area of the
forecast w0-wa ellipse after the other parameters are marginalized (C is
the inverse Fisher matrix restricted to the dark-energy pair). This file
runs compare_emulator_camb.main(fisher=True) with CAMB. It builds one full
Fisher matrix at the example's ordinary settings, then recomputes the
selected derivatives with the Map3 triangle_boost raised to 1.25 and 1.5
(Higher and Highest), holding CAMB and the two-point settings fixed, and
at Highest+1: triangle_boost 1.75 with CosmoLike accuracyboost 4,
integration_accuracy 3 and CAMB AccuracyBoost 4, k_per_logint 100.
Fourth differences of each five-point stencil estimate the derivative
noise, and the estimated FoM change from Highest to Highest+1 must stay
below 1%; otherwise the exit status is 1.

Method, limits, thread settings and the MPI command: tests/data_vector/
README.md, section "FoM convergence". The run writes fisher/fom_accuracy.tsv
under the project's chains/ folder.

Without --ladder the settings are Default, Higher, Highest and
Highest+1, and the check compares Highest with Highest+1. --ladder
joint runs a joint accuracy ladder instead (LADDERS below).
Every run reports three FoM targets from the same Fisher matrix: (w0,
wa); (10^9 A_s, Omega_m) with w0 and wa marginalized; and (10^9 A_s,
Omega_m) with w0 = -1 and wa = 0 fixed, which needs a fiducial at
w0 = -1, wa = 0. The run passes only when every target passes.
"""

from compare_emulator_camb import main

# Joint accuracy ladder for --ladder, the joint ladder of DES Y6
# (projects/des_y6/tests/check_fom_convergence.py) without the non-Limber
# radial boost, which this Limber-only likelihood does not have. Each
# rung is a pair of control dictionaries, CosmoLike then CAMB, applied
# to the ordinary settings of the YAML; the last two rungs decide the
# pass. Every rung also raises the Map3 triangle grid (triangle_boost);
# the global 3PCF sampling and integration boosts stay at the yaml
# values (raising them to 3-4 costs minutes per evaluation). The driver
# merges each rung's threepcf_accuracy into the configuration's.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 1,
            "threepcf_accuracy": {"triangle_boost": 1.25},
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 2,
            "threepcf_accuracy": {"triangle_boost": 1.5},
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 3,
            "threepcf_accuracy": {"triangle_boost": 1.75},
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {"joint": JOINT_LADDER}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
