"""Measure the EMUL2 route against CAMB at the five example fiducials.

The EMUL2 samplers (mcmc/EXAMPLE_EMUL2_MCMC<n>.yaml) replace CAMB
everywhere: emulated H(z), distances, sigma8(z) and the linear and
nonlinear matter power (the mead2020 emulator). The CAMB reference is
EXAMPLE_EVALUATE<n>.yaml, whose nonlinear power is CAMB's mead2020.
At each point both routes predict the full data vector, and the
distance between them is

    Delta chi2 = d^T C^-1 d,  d = EMUL2 prediction - CAMB prediction,

after the case's own mask and compression (C = the case's covariance).
The points are the five fiducials and two displaced case-3 cosmologies.
Numerical settings pass when Delta chi2 < 0.2 at every point.

Run from activated Cocoa (about 7 minutes with 4 threads):

    python projects/des_3pcf/tests/studies/emul2_route_accuracy.py

It writes tests/studies/results/emul2_route_accuracy.json.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from cobaya.model import get_model
from cobaya.yaml import yaml_load_file

PROJECT = Path(__file__).resolve().parents[2]
COCOA = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT / "interface"))
import cosmolike_des_3pcf_interface as ci

RECORD = PROJECT / "tests/studies/results/emul2_route_accuracy.json"

# (case, parameter changes from its fiducial): the five fiducials, then a
# low-H0, high-Omega_m and a high-H0, low-Omega_m case-3 cosmology.
POINTS = (
    (1, {}),
    (2, {}),
    (3, {}),
    (4, {}),
    (5, {}),
    (3, {
        "H0": 62.0,
        "omegam": 0.34,
        "As_1e9": 1.6,
        "ns": 0.99,
    }),
    (3, {
        "H0": 78.0,
        "omegam": 0.24,
        "As_1e9": 2.6,
        "ns": 0.93,
        "omegab": 0.055,
    }),
)


def prediction(
    info,  # Cobaya configuration (sampler and output already removed)
    point,  # values of the sampled parameters (extra entries are ignored)
):
    """Evaluate one configuration at one point; return its full data vector.

    Arguments:
      info  = Cobaya configuration (sampler and output already removed).
      point = values of the sampled parameters (extra entries are ignored).

    Returns:
      numpy array, the likelihood's full theory vector at the point.
    """
    with get_model(info_or_yaml_or_file=info) as model:
        sampled = model.parameterization.sampled_params()
        model.logposterior(params_values={k: point[k] for k in sampled},
                           cached=False)
        return np.array(
            model.likelihood["des_3pcf.joint_shear"].last_datavector,
            copy=True,
        )


def delta_chi2(
    first,  # first prediction in survey data-vector order
    second,  # second prediction in the same survey row order
):
    """Return d^T C^-1 d with the mask, compression and covariance loaded last.

    Arguments:
      first, second = full theory vectors of the same case.

    Returns:
      float, the covariance-weighted squared distance of the selected rows.
    """
    d = (np.asarray(ci.select_joint_data_vector(first))
         - np.asarray(ci.select_joint_data_vector(second)))
    return float(d @ np.linalg.solve(np.asarray(ci.get_joint_covariance()), d))


def run(points=POINTS):
    """Score every point; return the list of record rows.

    Arguments:
      points = tuple of (case, parameter changes) pairs.

    Returns:
      list of dicts {case, changes, delta_chi2}.
    """
    rows = []
    for case, changes in points:
        # Step 1: the point = the case's fiducial with the changes applied.
        camb = yaml_load_file(str(PROJECT / f"EXAMPLE_EVALUATE{case}.yaml"))
        point = dict(camb["sampler"]["evaluate"]["override"]) | changes
        emul2 = yaml_load_file(
            str(PROJECT / f"mcmc/EXAMPLE_EMUL2_MCMC{case}.yaml"))
        for info in (camb, emul2):
            info.pop("sampler", None)
            info.pop("output", None)
        camb["theory"]["camb"]["path"] = str(COCOA / "external_modules/code/CAMB")

        # Step 2: both predictions. The EMUL2 model is built last, so the
        # compiled interface holds this case's mask and covariance.
        reference = prediction(camb, point)
        candidate = prediction(emul2, point)
        rows.append(
            {
                "case": case,
                "changes": changes,
                "delta_chi2": delta_chi2(candidate, reference),
            },
        )
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    # No options: --help prints this module's docstring without evaluating.
    argparse.ArgumentParser(description=__doc__).parse_args()
    record = {
        "script": "tests/studies/emul2_route_accuracy.py",
        "camb": "EXAMPLE_EVALUATE<case>.yaml (halofit_version mead2020)",
        "emul2": "mcmc/EXAMPLE_EMUL2_MCMC<case>.yaml",
        "limit": 0.2,
        "points": run(),
    }
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
