# Table of contents

1. [Overview](#overview)
2. [Downloading the maps](#download)
3. [Start with the viewing notebook](#viewing)
4. [What a file contains](#contents)
5. [Recovering the DES footprint](#footprint)
6. [Reading a filename](#filename)
7. [A file is not an independent Universe](#independence)
8. [Open inputs from the producer](#open_inputs)
9. [From maps to a joint covariance](#joint)
10. [Measuring the downloaded maps](#measuring)
11. [Generating and measuring a new ensemble](#campaign)
    1. [The compute pattern](#compute_pattern)
    2. [Running map generation](#generation)
    3. [Running the TreeCorr measurement](#treecorr)

# Overview <a name="overview"></a>

This page owns map production for the simulation covariance route: the
downloaded CosmoGrid DES Y3 shear maps (their download, format and
labels, and the drivers that measure them) and the
[campaign](#campaign) that generates and measures a new synthetic
ensemble. The maps were supplied by the author of the DES Y3
measurement ([acknowledgements](../../data/README.md#acknowledgements))
and support the covariance work of the
[methods paper](https://arxiv.org/abs/2503.03964) and its
[analysis code](https://github.com/rchgomes/3pcf_integrator).

The download inventory:

- 15,997 map files at NSIDE 512; the coarse diagnostic measures every
  one of them.
- 200 distinct `run` labels. The paper used 199 parent simulations and
  only the `nreal0` noise draw; the download also contains repeated
  noise realizations, and the extra parent label is not yet mapped to
  the published selection ([open inputs](#open_inputs)).
- Three combinations of the observed labels are absent: run 168/cut
  2/draws 7 and 19, and run 168/cut 3/draw 19.

# Downloading the maps <a name="download"></a>

Both simulation folders are on the group's server, pinned by committed
SHA-256 manifests:
[data/rafael_maps_cov_512_v2.sha256](../../data/rafael_maps_cov_512_v2.sha256)
lists 15,999 files (378 GB: the 15,997 maps plus `indices_512.npy` and
`missing.txt`), and
[data/rafael_datavector_2pt3pt.sha256](../../data/rafael_datavector_2pt3pt.sha256)
lists 800 files (21 MB). The manifests pin the redistributed copies; no
producer checksums were supplied.

**Step :one:**: from `projects/des_3pcf`, download one folder or both into
`chains/rafael/`:

```bash
bash scripts/download_rafael_sims.sh maps_cov_512_v2
```

The first argument `datavector_2pt3pt` selects the measured vectors instead,
and `all` selects both folders. The script keeps a file only after its
SHA-256 matches the manifest, skips files already present with the right
hash, and stops on an existing mismatched file, so an interrupted download
can be restarted.

The map archive is at `chains/rafael/maps_cov_512_v2/`, beside
`chains/rafael/datavector_2pt3pt/`. The notebook reads the maps from that
location; no map copies are needed. What is tracked and what is not:

- Tracked: this guide and the viewing notebook, under
  `notes/covariance_from_simulations/`.
- Ignored by Git: the numerical map files, including `indices_512.npy`,
  under `chains/rafael/maps_cov_512_v2/`.
- Generated figures and measured data vectors go under the project's
  ignored `chains/` directory. Do not commit the simulation download.

# Start with the viewing notebook <a name="viewing"></a>

[EXAMPLE_VIEW_MAPS.ipynb](EXAMPLE_VIEW_MAPS.ipynb) reads only two
explicitly named map files, prints their shapes and a small sample, and
contains the footprint and shear-component plots. Plotting uses
`indices_512.npy` and `astropy-healpix`; the supplied index file has
369,190 unique integer entries, matching both inspected maps. The
viewing notebook itself runs no covariance measurement; a separate
[aperture-moment pilot](../../EXAMPLE_COVARIANCE_MAPS.ipynb) studies a
bounded measurement from these maps ([measuring](#measuring)).

**Step :one:**: add the optional plotting dependency to the active
notebook environment (the pin works with the NumPy 1.x Cocoa
environment):

```bash
python -m pip install --no-deps astropy-healpix==1.0.3
```

**Step :two:**: open the notebook with this directory as the working
directory and run its cells.

The saved notebook outputs include the bounded map inspection and
plots. How the plots identify the pixel ordering and the footprint is
in [recovering the DES footprint](#footprint).

# What a file contains <a name="contents"></a>

The files are NSIDE 512 CosmoGrid shear maps. Only pixels where the
DES footprint is nonzero are retained, and the companion
`indices_512.npy` lists those HEALPix pixel indices. The final array
axis is therefore a list of retained pixels, not a rectangular image
and not a list of individual galaxies. Missing sky pixels are
unobserved; do not fill them with zero shear when measuring
correlations.

Two inspected files are:

- `ShearMaps_DESY3_run_0000_ncut0_nreal0.npy`
- `ShearMaps_DESY3_run_0000_ncut0_nreal1.npy`

Both contain C-order `float64` arrays of shape `(4, 2, 369190)`,
occupying 23,628,288 bytes including the NPY header. The axes are four
source-redshift bins, two shear components and the retained pixels.
The source-bin order, component order, signs and coordinate basis are
not yet documented; treat them as open inputs for any correlation
measurement ([open inputs](#open_inputs)). The all-map driver
(`scripts/measure_covariance_maps.py`) checks for finite values
throughout every map it measures and stops on the first nonfinite
value; these numerical checks do not establish archive completeness or
replace producer checksums. NPY records array shape and type, not the
scientific conventions.

For a one-dimensional common index list, `maps[b, g, j]` belongs to
HEALPix pixel `indices[j]`. Here `b` selects a source bin, `g` a shear
component and `j` the compressed pixel position.

> [!Warning]
> Preserve this pairing. Sorting indices without applying the same
> permutation to the shear values moves the signal to the wrong sky
> positions.

The inspected index file is a common one-dimensional list. Whether the
other `ncut` files share it is an [open input](#open_inputs); do not
infer that separate cut labels imply different index files or
identical sky rotations.

# Recovering the DES footprint <a name="footprint"></a>

HEALPix partitions the sphere into equal-area pixels. NSIDE 512
implies `12 * 512**2 = 3145728` full-sky pixels; the maps retain only
a subset. Each pixel covers about 47.2 square arcminutes (the sphere's
148,510,661 square arcminutes divided by the 3,145,728 pixels),
corresponding to a square about 6.87 arcminutes across. That square is
only a useful angular scale: HEALPix pixels do not form a rectangular
image.

HEALPix has two index conventions, RING and NESTED. Both use the same
integer range but assign different positions to those integers, so
NSIDE alone does not specify the ordering. The
[viewing notebook](EXAMPLE_VIEW_MAPS.ipynb) compares both
interpretations with `astropy_healpix.HEALPix`: RING places the
retained pixels in the recognizable connected DES southern footprint
with its equatorial extension, while NESTED scatters them across all
longitudes in a disconnected pattern. The previews therefore use
`order="ring"` and interpret the coordinates as RA/Dec from the
footprint match; compare Figure 1 of the
[DES Y3 shape-catalog paper](https://academic.oup.com/mnras/article/504/3/4312/6211014).
RING is also the ordering the producer states. The coordinate and
shear-basis conventions remain distinct from the pixel-order
declaration ([open inputs](#open_inputs)).

The notebook plots the retained-pixel footprint and both components of
two maps in the first source bin. It uses at most 30,000 evenly
selected array positions per panel to keep rendering small, so the
displayed footprint is a preview. Both realizations use the same color
range, and longitude is wrapped at 180 degrees to display a footprint
crossing zero. This is a coordinate scatter plot, not an equal-area
projection or a science estimator; a scalar component plot does not
rotate the spin-2 shear basis, and any actual correlation measurement
must use the producer's shear-basis convention.

# Reading a filename <a name="filename"></a>

For example, `ShearMaps_DESY3_run_0000_ncut0_nreal17.npy` separates into:

| Part | Meaning |
|---|---|
| `ShearMaps` | The stored quantities are shear-map values. |
| `DESY3` | The maps target DES Year 3; the precise source distributions and weights are [open inputs](#open_inputs). |
| `run_0000` | Parent CosmoGrid lightcone simulation 0, padded to four digits. |
| `ncut0` | DES cutout 0 of the four per parent full sky, each an independent survey realization. |
| `nreal17` | Noise realization 17 on the same sky and cutout. The paper used only `nreal0`. |
| `.npy` | NumPy's array file format. It records array shape and numerical type, not the scientific meaning of these labels. |

The intended reading is run 0, footprint cut 0, realization 17. The
labels are identifiers, not source-bin indices, shear-component
indices, resolution settings or version numbers: source bins and
components are axes inside each file, and NSIDE 512 comes from the
producer's description and the folder name.

The `_v2` in the folder name is a release label, not a noise
realization. No change record explaining that release revision is
available.

# A file is not an independent Universe <a name="independence"></a>

This section owns the independence rule for the labels. Two files
differing only in `nreal` share the parent sky and cutout while
changing the noise draw: galaxy shape noise on the same sky is not a
new independent realization of cosmic structure, and the paper used
`nreal0` alone. Two files differing only in `ncut` select different
cutouts of the same parent, and the four cutouts do count as
independent survey realizations: the released covariance was built
that way (796 mocks = 199 parents x 4 cutouts;
[input guide](../../data/README.md#inputs)), and this project follows
that choice.

Count each cutout (one `run`, `ncut` pair) once, and retain all three
labels in measured-vector records. Never pass the number of files as
the realization count. Do not average different footprints and call
that one DES survey; that changes the measurement whose covariance is
being estimated.

# Open inputs from the producer <a name="open_inputs"></a>

Noiseless convergence and shear maps can be generated from CosmoGrid
or from GowerSt2 (DES Y6), but these downloaded maps still lack:

- the exact parent selection, and the mapping of the 200th `run` label
  to the published 199 parents;
- the cosmology, source-bin distributions, weights and shape-noise
  prescription;
- the coordinate basis, the shear-component signs, and the source-bin
  and component order inside each file;
- the footprint weights and pixel occupancies;
- the index-file convention for the other `ncut` labels (whether they
  share `indices_512.npy`);
- producer checksums (the committed manifests pin only the
  redistributed copies).

The download can be used for bounded previews while these details
arrive; a survey covariance requires them.

# From maps to a joint covariance <a name="joint"></a>

The inference data vector consists of measured two-point correlations
and third-order aperture statistics, not the shear pixels themselves.
Measure both statistics on each selected realization using the same
mask, weights, angular cuts and bin definitions as the analysis, and
pair them before estimating a covariance so that their
cross-covariance is retained. Store the measured vectors, row
definitions and parent IDs under the project's ignored `chains/`
directory.

The methods paper describes maps at NSIDE 1024, whereas these maps are
512. Its pixel treatment and small-scale cuts therefore need a new
check: degrading a map changes its small-scale signal, noise and
covariance, and that is not corrected by changing a filename or
rescaling the survey area. Until resolution and estimator matching are
tested, the maps can teach and test the covariance workflow, but they
do not establish a matched published likelihood.

The separate `datavector_2pt3pt` download holds the NSIDE 1024
paper-estimator measurements
([input guide](../../data/README.md#inputs)); they are not the coarse
moments measured by the pilot below. The
[PME notebook](../../EXAMPLE_COVARIANCE_PME.ipynb) explains how
simulations can correct an analytic precision matrix, and the
[introductory notes](covariance_from_simulations.pdf) derive the
method, explain repeated-noise realizations and describe the
validation needed before using the correction in a forecast. Neither
claims that a DES covariance has already been calibrated from this
download.

# Measuring the downloaded maps <a name="measuring"></a>

The [measurement driver](../../scripts/measure_covariance_maps.py)
streams one map at a time, with OpenMP limited to four workers and
BLAS to one. It saves 16 coarse aperture moments per map and a small
set of primary aperture values under the project's ignored `chains/`
directory; it never copies a map or writes a per-map figure. The
default bounded pass reads cut zero, draws 0-3, and 48 run labels: 192
files, whose generated tables take less than 1 MB.

The pilot integrates Gaussian tangential-shear filters at 30 and 60
arcminutes around 64 fixed centers, separately in all four source-bin
slots. Its raw squared and cubed moments retain noise self-products;
they are not the published catalogue or finite-triangle estimator.

We assume Cocoa is activated and the current folder is `cocoa/Cocoa/`.

**Step :one:**: run one of the three alternatives below; copy only the
chosen block.

- **Measure the bounded sample**:

      python projects/des_3pcf/scripts/measure_covariance_maps.py --max-runs 48

- **Measure all complete, settled files currently present**:

      python projects/des_3pcf/scripts/measure_covariance_maps.py --all

- **After another download batch, append files not previously
  measured**:

      python projects/des_3pcf/scripts/measure_covariance_maps.py --all --resume

Resume is for a completed prior pass with the same estimator and
geometry. It checks the saved input sizes and timestamps and the
center table; files modified in the preceding two minutes, incomplete
NPY payloads, and files that change during reading are deferred. The
notebook analyzes the small text tables without reopening any maps. A
local inventory is not a release manifest; confirm completion and
integrity against the producer's record.

The pilot's precision estimates, their eigenvalue diagnostics and the
repeated-draw discussion are computed and printed by
[EXAMPLE_COVARIANCE_MAPS.ipynb](../../EXAMPLE_COVARIANCE_MAPS.ipynb).

The separate [pair driver](../../scripts/measure_covariance_xip.py)
measures a bounded xi-plus comparison with exact angular binning and
saves only small text vectors: source-bin slot four, cut zero, draw
zero, and the released bins from 39.622 to 99.527 arcminutes. It needs
two more optional packages beside the viewing notebook's
`astropy-healpix`:

**Step :one:**: install the pinned packages.

```bash
python -m pip install --no-deps treecorr==5.1.2 LSSTDESC.Coord==1.3.0
```

**Step :two:**: from Cocoa, measure 32 primary run labels.

```bash
python projects/des_3pcf/scripts/measure_covariance_xip.py --runs 32
```

The comparison is conditional on equal pixel weights and the specified
shear basis, and it does not remove the 512-versus-1024 resolution
difference. It compares single-survey fluctuations, so the covariance
is not divided by the number of runs, and if the released covariance
shares these parent skies it is not independent validation. The
measured variance ratios against the released covariance, their
leave-one-run-out uncertainties, and the draw cross-correlation tests
(same-run draw pairs against pairs of different runs) are computed and
printed by
[EXAMPLE_COVARIANCE_MAPS.ipynb](../../EXAMPLE_COVARIANCE_MAPS.ipynb).

Two notes own the matrix-level studies on these measurements. The
[comparison note](../covariance_comparison/covariance_comparison.pdf)
and its
[notebook](../covariance_comparison/EXAMPLE_COVARIANCE_COMPARISON.ipynb)
compare the direct covariance of all measured aperture vectors with
the second-, fourth- and sixth-order precision expansions, and the
matching xi-plus measurements with the released four-bin DES
covariance; compact records reproduce their figures without reopening
the maps. The
[map-generation note](../gptg_simulations/gptg_simulations.pdf) and its
[worked notebook](../gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb)
fit a point-transformed Gaussian model to supplied maps and save new
four-bin maps with a stated Gaussian noise model under
`chains/gptg_method/maps/`; their names begin `GPTG_DES_`, and they
are not the original downloaded realizations or validated replacements
for the supplied N-body simulations.

Generated-map ensembles use float32 files and float64 calculations.
The 64-map check bounds the relative precision-direction change from
storage rounding at 5.3e-8
([record](../../tests/gptg_pilot/float32_storage_check.txt)); the
float64 pilot (`generate_maps.py generate --float64-reference`) is a
small reference for repeating that test, and the downloaded inputs are
never converted.

# Generating and measuring a new ensemble <a name="campaign"></a>

This campaign generates an ensemble of synthetic DES-footprint shear
maps with the point-transformed Gaussian method of
[Zhong et al.](https://arxiv.org/abs/2411.04759), then measures each
map's 480-entry joint vector (400 $`\xi_\pm`$ entries and 80
third-order aperture entries) with TreeCorr. The covariance analysis
consumes only complete vectors. The method, its calibration and its
validation limits are derived in the
[map note](../gptg_simulations/gptg_simulations.pdf) with its
[companion notebook](../gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb).

The subsections explain the compute pattern once, then run each job as
a worked example on the University of Arizona cluster. The two
`sbatch` files generalize to any Slurm machine: only their
site-specific directives and network-interface line change. Besides
TreeCorr (installed through its Cocoa key;
[running the first example](../../README.md#running_cosmolike_projects)),
both jobs need `ducc0`, `astropy-healpix` and `mpi4py` built on the
cluster, with `mpi4py` using the cluster's MPI installation.

> [!NOTE]
> The multi-node note of the project README's
> [HPC section](../../README.md#hpc) (network interface, environment,
> Slurm geometry) applies to these jobs as well.

## The compute pattern <a name="compute_pattern"></a>

Both jobs run one MPI program with the same layout: rank zero coordinates
and is the only writer, and every other rank owns one whole map at a time.
A finished task is checkpointed by writing a temporary file and then
renaming it over the map's output in one atomic step (a reader sees either
the old file or the new one, never a half-written file), so a task
interrupted before its save reruns and saved work survives any
interruption. Generation and measurement are
separate submissions; neither starts the other.

Each generation worker runs its spherical transforms with the number of
native threads given by `--threads` (one in the worked example). Each TreeCorr measurement
worker uses one CPU, even though TreeCorr is built with OpenMP. BLAS stays
at one thread in every rank.

| Slurm directive | What it controls | How to choose it |
|---|---|---|
| `--account` | The allocation charged | Site policy; always edited |
| `--partition` | The queue | Site policy; always edited |
| `--time` | The wall-time limit | Site policy; resume by resubmitting |
| `--nodes` | Node count | With the two rows below, tasks per node times CPUs per task must fit the allocated physical cores |
| `--ntasks-per-node` | MPI ranks per node | The total rank count includes the coordinator |
| `--cpus-per-task` | CPUs per rank | One in both worked examples; generation passes it to `--threads` (script default four) |
| `--export=ALL` | The job's environment | The job inherits the activated Cocoa paths and the `GPTG_*` keys |

The measurement script also accepts Slurm array indices. With its range
size setting $`R`$, array task $`k`$ owns map IDs $`[kR,(k+1)R)`$: at the
default size, task 0 handles IDs 0-4999, task 1 handles 5000-9999 and
task 2 handles 10000-14999. Each task writes under its own
`full_joint_480_shards/<start>_<stop>/` directory, so concurrent array
tasks never share a checkpoint directory. Keep the range size fixed across
resubmissions so a task finds its checkpoints.

On resume, the script reads each map's saved 480-entry vector:

- **All entries finite:** skip the entire map.
- **Some tasks saved:** compute only tasks with missing or `NaN` entries.
- **No saved vector:** compute all tasks for that map.

> [!Warning]
> Never run two jobs against the same checkpoint directory at the same
> time; there is no inter-job lock. Different array indices are safe
> exactly because their directories differ. Do not run one array index
> twice at once.

## Running map generation (worked example: University of Arizona) <a name="generation"></a>

[EXAMPLE_GPTG_GENERATE_UOFA.sbatch](../../scripts/EXAMPLE_GPTG_GENERATE_UOFA.sbatch)
holds the Slurm directives, the Cocoa activation and the `mpirun` command
for `scripts/generate_ensemble_mpi.py` in one standalone file. Its
site-specific lines are the account, partition, node/task/time directives
and the TCP interface exclusion list; the `mpirun` command, the
environment forwarding and the `GPTG_*` keys transfer unchanged to
another cluster. The maps use total $`\Omega_{\rm m}=0.26`$ with
$`m_\nu=0.06`$ eV; the fixed analytical two-point block of the later
analysis uses that same total $`\Omega_{\rm m}`$ with $`m_\nu=0`$
([map note](../gptg_simulations/gptg_simulations.pdf)).

**Step :one:**: prepare the calibration package with the "Prepare the
physical-power model" section of the
[companion notebook](../gptg_simulations/EXAMPLE_GPTG_SIMULATIONS.ipynb).
These are the only generation inputs to transfer:

| File | Meaning |
|---|---|
| `calibration.yaml` | Cosmology, resolution, noise and model assumptions |
| `calibration.npz` | Target convergence spectra, point parameters and pixel noise |
| `indices_2048.npy` | RING pixel addresses of the refined footprint |

**Step :two:**: copy the three files (for example with `rsync -avP`) from
the local `chains/gptg_physical_l4096/` to an absolute calibration
directory on the cluster's shared storage.

**Step :three:**: on the cluster, activate Cocoa from its top directory
and select the keys below; keep both paths unchanged on resubmission.
Export `GPTG_COMPARISON_COUNT` and `GPTG_VALIDATION_COUNT` to choose the
two group sizes (their seed ranges are separate; validation may be zero
for a pilot), or unset them to use the submission file's defaults:
10,000 comparison and 5,000 validation maps.

```bash
source start_cocoa.sh
```

```bash
export GPTG_CALIBRATION_DIR="/absolute/path/to/gptg_calibration"
export GPTG_OUTPUT_DIR="${ROOTDIR}/projects/des_3pcf/chains/gptg_refined"
export GPTG_NSIDE=2048
export GPTG_LMAX=4096
```

**Step :four:**: check one worker before filling the allocation; the
command-line Slurm options override the file's header. The pilot
directory and reduced counts are one-command assignments on the
submission itself: they replace the production values of Step :three:
in the submitting shell for this one command, and the job inherits
them through the file's `--export=ALL`. (Whether an explicit
`--export="ALL,VAR=value"` list overrides an already-exported value
depends on the Slurm version, so a pilot submitted that way can write
into the production directory.) Check the completed pilot's `MaxRSS`
and map-generation time with `sacct` before choosing how many ranks
share a node.

```bash
GPTG_OUTPUT_DIR="${GPTG_OUTPUT_DIR}_pilot" GPTG_COMPARISON_COUNT=1 GPTG_VALIDATION_COUNT=0 \
  sbatch --nodes=1 --ntasks=2 --ntasks-per-node=2 --ntasks-per-socket=1 \
  projects/des_3pcf/scripts/EXAMPLE_GPTG_GENERATE_UOFA.sbatch
```

**Step :five:**: submit the production allocation after the pilot
succeeds. Resubmit the same command with the same output and calibration
after a wall-time stop; completed map IDs are skipped.

```bash
sbatch projects/des_3pcf/scripts/EXAMPLE_GPTG_GENERATE_UOFA.sbatch
```

**Step :six:**: after completion, audit the expected IDs, seeds, map
headers and file lengths; the audit does not run TreeCorr or scan every
pixel.

```bash
python projects/des_3pcf/scripts/verify_ensemble.py "$GPTG_OUTPUT_DIR"
```

## Running the TreeCorr measurement (worked example: University of Arizona) <a name="treecorr"></a>

[EXAMPLE_GPTG_TREECORR_UOFA.sbatch](../../scripts/EXAMPLE_GPTG_TREECORR_UOFA.sbatch)
is the matching standalone submission file for
`scripts/measure_full_joint_mpi.py`. The measurement needs the project
checkout, with its bundled `data/upstream_y3/` inputs, on storage visible
at the same path on every node.

**Step :one:**: with the Conda environment of the project README's
[basic instructions](../../README.md#running_cosmolike_projects) active,
initialize Cocoa once before submission, so the batch job inherits its
paths:

```bash
source start_cocoa.sh
```

**Step :two:**: point the job at the ensemble's absolute parent directory
and check its layout.

```bash
export GPTG_MAP_DIR="/absolute/path/to/gptg"
```

| File or folder under `$GPTG_MAP_DIR` | Requirement |
|---|---|
| `indices_512.npy` | Required at startup; the footprint pixel indices matching these maps |
| `comparison/` | Holds the comparison maps `GPTG_DES_*.npy`; create it before uploading |
| `validation/` | Holds the validation maps; create it even while its upload has not started |
| `calibration.yaml`, `calibration.npz`, `ensemble.yaml` | Generation provenance; kept beside the maps to interpret the ensemble |
| `full_joint_480/` | Output, created automatically; preserve it and its partial vectors when resuming |

> [!NOTE]
> To start measuring while uploads continue, export
> `GPTG_WAIT_FOR_READY=1` before `sbatch`. Each map then needs a companion
> `.npy.ready` marker created only after its transfer succeeded, because
> file existence alone cannot distinguish a complete map from an
> interrupted upload. Workers measure marked maps, poll for later
> arrivals, and consume allocated wall time while waiting.

**Step :three:**: submit the allocation, covering only map IDs that
exist. A worker that reaches a missing map does not skip it: it prints
`waiting for <path>` and waits for the file indefinitely, even without
the readiness-marker mode. The generation defaults produce 15,000 maps
(10,000 comparison and 5,000 validation), whose measurement IDs are
0-14999; the submission without an array index passes `--count 40000`,
the full layout. Each labelled command is one alternative; copy only
the chosen block.

- **Default 15,000-map ensemble**: the three 5,000-ID array ranges
  that cover IDs 0-14999 (add `--array=<k>` to resubmit one range).

      sbatch --array=0-2 projects/des_3pcf/scripts/EXAMPLE_GPTG_TREECORR_UOFA.sbatch

- **Full 40,000-ID layout**: only after generating 40,000 maps
  (`GPTG_COMPARISON_COUNT=30000`, `GPTG_VALIDATION_COUNT=10000`).

      sbatch projects/des_3pcf/scripts/EXAMPLE_GPTG_TREECORR_UOFA.sbatch

**Step :four:**: inspect the queue (`squeue -u "$USER"`) and the log,
`D3PCF_TC-<jobid>.out` in the submission directory. A map prints one line
when it finishes its $`\xi_\pm`$ block (`2pt done`) and one for its Map3
block (`3pt done`):

```text
map 60 2pt done compute seconds this run 1040.5 completed entries 400/480
map 60 3pt done compute seconds this run 24000.8 completed entries 480/480
```

`map` is the simulation ID, the seconds are the worker's summed task
times for the block in this allocation only, and `completed entries`
counts finite entries for that map, out of 480. A quiet log can mean workers are
computing inside a block; three-point entries cost far more than
two-point entries.

**Step :five:**: after a wall-time stop, wait until the old job has left
the queue (including `COMPLETING`), then resubmit the same script with the
same `GPTG_MAP_DIR`. No resume flag exists; the per-map rules of the
[compute pattern](#compute_pattern) decide what is recomputed.

**Step :six:**: after all measurement jobs have ended, combine the shard
checkpoints into `full_joint_480/`. The merge fills missing entries and
refuses conflicting finite values; run it only when every writer has
stopped.

```bash
python projects/des_3pcf/scripts/measure_full_joint_mpi.py --merge-shards --maps-dir "$GPTG_MAP_DIR"
```

Measurement IDs are immutable, so partial vectors stay valid when the
ensemble target grows; they are not a contiguous comparison/validation
split:

| Measurement ID | Input group | Local map ID |
|---|---|---|
| 0-9999 | comparison | 0-9999 |
| 10000-14999 | validation | 0-4999 |
| 15000-34999 | comparison | 10000-29999 |
| 35000-39999 | validation | 5000-9999 |

The runner records its estimator revision in the saved vectors and refuses
to resume or merge results measured with a different revision; use a fresh
measurement directory for a changed estimator or a replacement ensemble.
It selects NSIDE 512 geometry, so the refined NSIDE 2048 ensemble needs
its geometry and angular settings validated before measurement. The
analytical two-point block of the fixed-block analysis comes from the
DES Y3 project's covariance driver, run at the maps' total matter
fraction. The supplied `projects/des_y3/EXAMPLE_EVALUATE_COVARIANCE.yaml`
fixes `omegam: 0.3` and `mnu: 0.0`, so the command below, run as
shipped, computes the $`\Omega_{\rm m}=0.3`$ block; renaming the
output file does not change the cosmology. The fixed-block analysis
uses $`\Omega_{\rm m}=0.26`$ with $`m_\nu=0`$
([map note](../gptg_simulations/gptg_simulations.pdf)): copy the YAML,
set `omegam: 0.26` in the copy, and pass the copy's path to the
command in place of the shipped YAML.

```bash
python projects/des_y3/covariance/compute_covariance.py projects/des_y3/EXAMPLE_EVALUATE_COVARIANCE.yaml --output projects/des_3pcf/chains/gptg_ensemble_15000/des_y3_full_covariance.npz
```

Measured precision, timing and completeness evidence for the generator and
the measurement lives under
[tests/gptg_pilot/](../../tests/gptg_pilot/); the
[map note](../gptg_simulations/gptg_simulations.pdf) derives the
estimator, the shared-pixel Map3 recovery, the optional GPU transforms and
the fixed-block analysis.
