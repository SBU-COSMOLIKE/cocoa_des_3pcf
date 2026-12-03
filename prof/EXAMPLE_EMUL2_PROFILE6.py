"""Runs the des_3pcf EMUL2 profile mode for case 6.

Profile likelihood: one sampled parameter fixed on a grid, the
others minimized (--profile NAME selects it; --minfile names the
minimization record that seeds the grid).

Case 6: case 1 with w0wa dark energy (w and w0pwa = w0 + wa sampled): the
observed DES Y3 joint xi_+/xi_-/Map3 vector with the published setup
(des_y3_joint6.dataset), NLA intrinsic alignments; the project README's
case table describes every case.

EMUL2 (use_emulator: 2): emulators replace CAMB for the matter power
spectra, sigma8(z), H(z) and the distances; the nonlinear power is the
mead2020 (HMcode) emulator, matched by a mead2020 CAMB baseline in
the examples. BiHalofit and CosmoLike compute the rest.
Configuration: mcmc/EXAMPLE_EMUL2_MCMC6.yaml. Shared driver: run()
of cosmolike_core/cocoa_hybrid_sampling.py (--help lists the options).

From the Cocoa/ folder, with Cocoa activated (source start_cocoa.sh):

    python projects/des_3pcf/prof/EXAMPLE_EMUL2_PROFILE6.py --check
"""

from pathlib import Path
import sys

project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


if "__main__" == __name__:
    run(mode="profile", project=project, example=6, mcmc_config=True)
