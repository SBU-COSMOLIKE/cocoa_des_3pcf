# Marks this directory as a Python package. Cocoa links
# projects/des_3pcf/likelihood into Cobaya's likelihoods directory under
# the name des_3pcf, so Python imports it as cobaya.likelihoods.des_3pcf.
# The package holds the likelihood module joint_shear (with its yaml file
# of option defaults, joint_shear.yaml), the shared base class
# _cosmolike_prototype_base.py, survey.py, which reads the ASCII data
# vector, covariance, mask and source n(z) files named by a .dataset, and
# compression.py, which trains and stores the optional fixed linear
# compression of the data vector and computes the finite-simulation
# covariance factors (Hartlap, Dodelson-Schneider and Percival).
