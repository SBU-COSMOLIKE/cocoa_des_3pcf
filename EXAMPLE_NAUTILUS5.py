"""Runs the des_3pcf physical-theory nautilus mode for case 5 (TATT intrinsic
alignments on synthetic data, with a fixed independent-pilot MOPED
compression and the Percival likelihood): nested sampling with the
Nautilus package (Bayesian evidence and weighted posterior samples).

Case 5 scores a synthetic joint vector in the DES Y3 row layout of
two-point shear correlations (xi_+ and xi_-) and third-order
aperture-mass moments (Map3), made at the fiducial point; the
project README's table of the five examples describes each case. In these
physical-theory examples CAMB and the BiHalofit matter bispectrum run as
Cobaya theory blocks at every likelihood evaluation; no trained emulator
replaces them (hybrid=False below).

This file binds the shared driver run() of
cosmolike_core/cocoa_hybrid_sampling.py (its module docstring, which
--help prints, explains the modes and every option) to this project
and to EXAMPLE_NAUTILUS5.yaml, which defines the Cobaya model and its
priors. That YAML's
sampler.evaluate.override block is the fiducial point evaluated by
--check, and its likelihood dataset names the fixed inputs in data/.

From the Cocoa/ folder, with Cocoa activated (start_cocoa.sh), check the
setup without sampling:

    python ./projects/des_3pcf/EXAMPLE_NAUTILUS5.py --check

The results go to projects/des_3pcf/chains/EXAMPLE_NAUTILUS5.*
(--outroot changes the name; an existing result is never overwritten). The
project README gives the MPI commands.
"""

from pathlib import Path
import sys

# project = the folder of this file (projects/des_3pcf); core = the
# cosmolike_core checkout, which holds cocoa_hybrid_sampling.py and is
# put first on the import path (sys.path). Cobaya finds the des_3pcf
# likelihood through Cocoa's own registration, not through this path.
project = Path(__file__).resolve().parent
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# __name__ is "__main__" only when this file runs as a script; run()
# parses the command line and performs the whole run. hybrid=False
# reads EXAMPLE_NAUTILUS<example>.yaml and skips the emulator-only
# checks (use_emulator: 2, no CAMB block) that the hybrid examples need.
if __name__ == "__main__":
    run(
        mode="nautilus",
        project=project,
        example=5,
        hybrid=False,
    )
