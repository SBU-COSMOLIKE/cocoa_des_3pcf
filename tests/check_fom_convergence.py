"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) is 1/sqrt(det C_{w0,wa}): the inverse area of the
forecast w0-wa ellipse after the other parameters are marginalized (C is
the inverse Fisher matrix restricted to the dark-energy pair). This file
runs compare_emulator_camb.main(fisher=True) with CAMB. It builds one full
Fisher matrix at the example's ordinary settings, then recomputes the
selected derivatives with the Map3 triangle_boost raised to 1.25 and 1.5,
holding CAMB and the two-point settings fixed. Fourth differences of each
five-point stencil estimate the derivative noise, and the estimated FoM
change from the higher to the highest setting must stay below 1%;
otherwise the exit status is 1.

Method, limits, thread settings and the MPI command: tests/data_vector/
README.md, section "FoM convergence". The run writes fisher/fom_accuracy.tsv
under the project's chains/ folder.
"""

from compare_emulator_camb import main


if __name__ == "__main__":
    main(fisher=True)
