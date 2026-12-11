---
name: des-3pcf
description: >-
  Maintain the DES joint two-point and three-point Cocoa project: likelihoods,
  YAML examples, Nautilus launchers, notebooks, inputs, tests and documentation.
  Use for changes to projects/des_3pcf and its shared Python dependencies.
---

# DES 3PCF project conventions

Check every change against the Cocoa
[golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).

Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
refreeze), check every configuration it reads twice against the current
standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned CAMB
set, MCMC
accuracy for route comparisons, Fisher settings only for derivatives.

## Where things live

| topic | where |
|---|---|
| rules, layout, file ownership, scientific boundaries, writing | this file |
| the required likelihood pattern, the emulator/FoM protocol, "do not overengineer", the golden rules | the [cocoa-maintenance skill](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md) |
| figure style (rcParams, palette, legends, captions, plot folders) | the [figures skill](../../../../../../.claude/skills/figures/SKILL.md) |
| the GPTG map campaign: model limits, ensemble design, generation and measurement procedures, the fixed-block experiment, note conventions | `references/map_campaign.md` |
| measured pilot evidence: storage precision, compute precision, GPU transforms and scheduling, memory, high-multipole validation | `tests/gptg_pilot/` |
| the GPTG teaching note and its companion notebook | `notes/gptg_simulations/` |
| the covariance introduction; the covariance-comparison note and notebook | `notes/covariance_from_simulations/`, `notes/covariance_comparison/` |
| frozen predictions and numerical validation evidence | `tests/` |

## Required Cocoa likelihood pattern

Follow the [required Cocoa likelihood pattern](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#required-cocoa-likelihood-pattern):
the LSST Y1 implementation and coding style
(`projects/lsst_y1/likelihood/_cosmolike_prototype_base.py` and the
corresponding probe subclass), not a new interpretation of its
architecture. The one wording of the pattern - the class methods and
call order, no helper layers or registries, numerical controls in the
C++ initialization, explicit named native arguments - lives there.
des_3pcf additions:

- Production YAMLs and notebooks use CosmoLike's IA normalization and pivot
  directly: `c1rho = 0.01389` and `zpivot = 0.62`. A conversion from an
  upstream convention belongs only to the explicit code-comparison notebook.
- Keep native calls visibly under `ci`, as in LSST Y1. Load optional
  compression matrices and check their input row labels directly in
  `initialize`; native initialization validates and applies the matrix.
  Compression-training utilities are not a runtime likelihood layer.
- Numbered evaluate, MCMC and Nautilus examples must select identical
  likelihoods, theory, parameters and priors. Only sampler settings and
  output prefixes differ. Cases 1-6 currently use simulation covariances;
  do not replace them with analytical covariances as a sampler change.
- Teach optional theory choices inside the numbered examples as commented
  YAML blocks, following LSST Y1's FAST-PT/bfmt examples. Include the matching
  commented parameters and likelihood switch. Do not create named variants
  such as EXAMPLE_EVALUATE_BACCO.yaml for these choices.

## Consistency comes first

Consistency with LSST Y1 and Roman is a non-negotiable requirement. Ordinary
prediction and inference run through Cobaya and the project's likelihood
class; do not create a parallel run_3pcf driver, provider framework or
scripts/des3pcf package. For ordinary Fisher calculations follow LSST Y1: write the orchestration
in EXAMPLE_EVALUATE notebooks and call the shared core Fisher functions.
Only an explicitly identified expensive Fisher calculation justifies one
thin driver in scripts/ (the cocoa-maintenance thin-driver rule), like the
base subcommand of LSST Y1 x DESI scripts/compute_fisher_base_mpi.py; its
project functions go in cosmolike_des_3pcf_notebook_wrappers.py and Fisher
algebra in cosmolike_notebook_utils/fisher.py. Do not add a general Fisher CLI
or a top-level python package as an automatic exception. Native numerical operations and their
validation belong in the existing generic 3pcf or project C++ interface.
Do not disguise a second run framework as a renamed helper module.

[Do not overengineer](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#do-not-overengineer)
(the one wording lives there). In this project in particular: no
attribute sealing and no notebook protection framework. Keep ordinary
copies of caller-supplied arrays where needed, and the existing
numerical and cache checks. Repeated clear code is preferable to a new
framework.

Before adding a file, directory, launcher, YAML option or notebook workflow,
inspect the corresponding implementation in LSST Y1 and DES Y3. Follow its
layout, naming, calling sequence and documentation style. Do not invent a
parallel project framework. Repeating straightforward code is acceptable;
abstraction is not a reason to make this project harder to recognize.

For Nautilus, use LSST Y1's EXAMPLE_EMUL2_NAUTILUS1.py as the reference.
For Cobaya, use the other projects' likelihood directories and evaluate
YAMLs. Explain any scientific difference that prevents an exact match.
Check the actual files before claiming consistency; similar names alone
are insufficient.

## Shared physical quantities

The growth factor D(z), sigma8 and S8, P_cb, distances and Omega_X(z)
come from the shared implementation, never from a private
re-derivation in this project. Growth is read off the linear power
ratio, D(z) = sqrt(P_lin(z, k)/P_lin(0, k)) at growth_k = 0.05/Mpc, as
in lsst_y1; under EMUL2, sigma8(z) comes from the emulmps `sigma8_z`
product, and EMUL2 never calls CAMB for anything, distances and
derived sigma8/S8 included. A project review compares these quantities
numerically with lsst_y1 at one shared parameter point and states what
it did not compare.

## File ownership

- `likelihood/` contains the survey's Cobaya likelihood and YAML defaults.
  Cocoa's normal project-link setup exposes it as `des_3pcf.joint_shear`.
  Users must be able to name it in an ordinary evaluate or sampler YAML.
- `interface/` holds exactly two Python files, as in LSST Y1:
  `cosmolike_des_3pcf_interface.py` (the loader stub of the compiled
  library) and `cosmolike_des_3pcf_notebook_wrappers.py` (general
  observables at any parameter point, project fiducial as keyword
  defaults). Notebook-specific procedures live in their notebook. See
  the cocoa-maintenance skill, "Required Cocoa project layout".
- The 3pcf code is a port of fastnc and of the Y3 aperture integrator.
  The project never imports or runs either (notebooks, tests and
  generator scripts included); it compares with saved JSON fixtures
  that record the source commit.
- `scripts/` contains expensive production programs and support they actually
  use. Lightweight preparation, comparisons and plotting belong in the
  associated notebook. Do not create a top-level `python/` package.
- There is no `cosmolike_3pcf/` Python package. Numerical preparation and
  evaluation belong in the existing C++ interfaces under `cosmolike/3pcf/`.
  This includes fixed quadrature, aperture row grouping and IA decomposition.
  Extend existing interfaces; do not add Python owner or adapter layers.
- The likelihood reads its survey inputs directly, as in LSST Y1. Do not
  introduce a `scripts/des3pcf/` input or prediction framework.
  Reusable plots and statistical algebra belong in `cosmolike_notebook_utils/`.
- General Fisher algebra belongs in the existing
  `cosmolike_notebook_utils/fisher.py`, not in a 3PCF-specific duplicate.
  DES saved-file handling stays in project scripts.
- Matter-bispectrum prescriptions belong in `cosmolike_core/theory/`.
  BiHalofit supplies the `matter_bispectrum` provider result. BACCO response
  machinery is separate under `theory/bacco_bispectrum/`; its Cobaya
  component supplies `baryon_response` through the same producer as offline
  studies. Use it alongside an absolute matter-bispectrum producer; set
  `external_baryon_response: true` in the likelihood. It reads solved CAMB
  products, including cold sigma8, and never runs private CAMB. Do not fold BACCO into the existing `bfmt`
  block. Follow Cocoa's installation keys and start/stop symlink conventions.
- Supplied theory arrays use ordinary dictionaries. Keep basic shape, grid
  and background checks in the project likelihood base; do not introduce
  a separate bispectrum container or input-validation framework.
- Numerical initialization follows LSST Y1: YAML options reach the C++
  interface through the likelihood. Theory-provider grids remain owned by
  their theory components; do not build a separate Python accuracy framework.
- `data/` contains actual inputs: measurements, sources, covariances,
  intentional mock inputs and their provenance. Bundle required public
  inputs; do not make a user run a custom fetch script.
- `tests/` contains frozen predictions and numerical validation evidence.
- `chains/` contains generated theory tables, predictions, Fisher products,
  compression matrices, plots, logs and sampler results. Ignore it in Git.
  Do not introduce `outputs/`, `plots/` or `runs/` for these products.
- `chains/rafael/maps_cov_512_v2/` is a local simulation download. Ignore its contents
  entirely; never stage the map arrays. Its tracked MAPS_README.md and
  EXAMPLE_VIEW_MAPS.ipynb live under notes/covariance_from_simulations/.
  The maps are NSIDE 512, RING ordering, with the footprint pixel IDs in
  `indices_512.npy`; run is the parent lightcone, ncut selects one of
  four cutouts, nreal is a repeated noise realization (the paper used
  nreal0). Shear signs are unconfirmed; confirm them separately. The preview uses astropy-healpix, not healpy.
  File counts are not independent-sky counts. Keep previews bounded and
  store generated measurements in `chains/`. The covariance introduction
  lives in `notes/covariance_from_simulations/` with its LaTeX source and PDF.
- `scripts/measure_covariance_maps.py` is a bounded map diagnostic, not the
  published xi/Map3 estimator. It streams maps with OpenMP <=4 and BLAS=1;
  `--all --resume` appends arrivals after a completed pass without map copies.
  Its 16 raw aperture moments keep noise self-products. The map notebook's
  original Gaussian reference used a separate calibration group and is not a
  noiseless CosmoLike theory covariance. The current comparison keeps that
  starting matrix fixed and uses all 15,997 measured vectors in both methods;
  do not refit it or restore the former three-group split in the
  covariance-comparison note. Keep these limits and unconfirmed shear/parent
  conventions explicit. Never treat a failed or indefinite PME as a forecast.
- `scripts/measure_covariance_xip.py` compares four actual released xi-plus
  bins with the joint 480-row covariance. It uses exact TreeCorr binning,
  a direct-pair subset check, and bounded same-run/different-run cross tests.
  All-map moments remain a different estimator. Released covariance and
  downloaded maps may share parents: their agreement is a consistency test,
  not independent validation. Record the FITS NSIM=500 versus paired-config
  796 discrepancy; do not silently change the reference or simulation count.
  The covariance-comparison note and its executable notebook live together
  under `notes/covariance_comparison/`. Compact measured records live under
  `tests/covariance_map_comparison/`; the notebook's visible measurement
  switch writes fresh bounded results under `chains/`. The comparison note
  contains only the complete-sample direct-versus-Eifler comparison and the
  separate matched-bin DES comparison (32 measured primary runs). Show
  normalized differences and split-triangle correlations for both. State
  the nominal degrees of freedom used in the noisy-square formula without
  identifying the file count as an established independent count. Earlier
  split-sample and same-run cross tests remain in the main map notebook as
  history; keep the actual meaning of nreal unresolved until the generating
  procedure is supplied.
- Prefer YAML or plain text to JSON outside frozen test evidence. Keep
  binary scientific arrays where their format is useful; do not convert
  FITS or NPZ arrays to text merely to avoid a file extension.

Keep notebook settings visible in the notebook unless an existing project
pattern calls for a YAML. Do not add a same-name YAML just to hide a few
settings. Examples must not depend on another project's review notes,
private scratch directories or absolute paths from this laptop.

## Emulator accuracy and cheap FoM tests

For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
parameters together, reuse fixed-seed points and keep known failures as
separate checks. Prefer these samples to a sample of a check's own:
points far from the fiducial usually belong to the N-models check.
Use posterior or Fisher draws for the focus. Keep every
point, focused or broad, inside the emulator-friendly region (Cocoa
maintenance skill, section "The emulator-friendly region for tests").
Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
misses guide postprocessing. Broad-prior failures, however many, do not by
themselves justify higher ordinary defaults. Select by golden rule 1 of the
Cocoa maintenance skill (fixed scripted order, local controls first, 10% rule
on committed times); timings taken during a run never select.
Timings are descriptive across machines; apply YAML changes explicitly.
Start the Fisher screen at those ordinary controls with the same cap and
both early exits disabled. Use a short global High/Higher/Highest ladder
and the approximate FoM from selected refined derivatives only.

Follow Cocoa's [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate):
the benchmark protocol, the EMUL2 rules, the cheap FoM recipe and the
laptop schedule live there, once. des_3pcf specifics: the BACCO
response component reads solved CAMB products through the provider and
never runs private CAMB ("File ownership"), and the Fisher step and
noise-helper conventions are in "Fisher, IA and baryon notebooks".

## Scientific boundaries

The likelihood joins two-point shear and third-order aperture statistics.
Its dataset declares rows, covariance, model settings and whether the data
are observed or synthetic. Priors belong in the Cobaya parameter block and
must enter the posterior exactly once.

The native projection consumes a supplied matter bispectrum. BiHalofit is
one theory producer, not a definition of the project. The evaluation and Nautilus YAMLs configure CAMB and a separate
bispectrum theory block. The likelihood reads both through `self.provider`;
never call CAMB or a model-specific producer inside the likelihood. A matching file layout does not establish scientific agreement
with a paper's estimator or likelihood.

## Writing and validation

Keep one top-level README with a table of contents and appendices. Explain
how to run an example and what its result establishes. General numerical
controls and Fisher derivations belong in core documentation; model-specific
equations belong beside the theory code. Give prominent bold thanks to Sunao
Sugiyama and Rafael Gomes, with their original repositories and papers.

Second- through sixth-order covariance research is taught in EXAMPLE_COVARIANCE_PME.ipynb
and notes/covariance_from_simulations/. The exact Wick-contraction script
verifies the Wishart matrix-power coefficients. The distinct-pair estimator
uses fixed independent pairs and descending-degree updates to avoid reusing
a random factor in a product; it assumes a fixed reference and independent
vectors, but does not need Gaussian moments or a calibration/validation split.
Unbiasedness concerns the truncated precision, not its inverse covariance
or the exact infinite-order precision. Keep Gaussian/lognormal derivations
and tests in those teaching notes. The covariance-comparison note contains
second/fourth/sixth-order results from the same full sample, explicit nominal-count
assumptions, and the separate matched-bin DES comparison. Explain jackknife
deletions, pseudovalues and the prefactor with a four-number worked example.

For undergraduate teaching notes, use the LSST Y1 x DESI Fisher note's
level of explanation. Put matrix definitions and algebraic operations in
separate numbered equation environments, with prose explaining each step.
Do not hide a derivation in inline math or jump directly from expectations
to a corrected estimator. Work through numerical matrices and distinguish
an observed estimate, its ensemble expectation and the unknown truth.
Depth takes precedence over a short page count when the user asks for it.

Use plain explanations for a physics student. Explain units, array shapes,
assumptions and the reason for a non-obvious operation. Avoid unnecessary
frameworks, compressed control flow and implicit behavior. Put separate
shell commands in separate fenced blocks.

Do not use these words in new prose: commendable, comprehensive, crucial,
crucially, delve, delves, delving, dwelve, innovative, intricate,
meticulous, multifaceted, notable, notably, pivotal, thereby,
transformative, versatile, showcase, showcases, showcasing, underscore,
underscores, underscoring, unveil, unveils, unveiling. Exact external titles
and identifiers retain their spelling. Avoid decorative claims, bot closers,
and phrases such as "it is worth noting" or "provides valuable insights".

After moving code, update all imports, YAML component names, notebook source
cells and file hashes used to reject obsolete saved results. Test a real
Cobaya load and evaluation, not only a Python import. Preserve saved notebook
outputs unless a rerun is requested; do not present old outputs as new runs.
Validate notebook structure and README links. Keep BLAS at one worker and
use the user's current OpenMP limit; run numerical checks serially.

Commit explicit paths in the correct repository. DES uses `main`; core uses
`lowrank_fftlog`. Preserve unrelated working-tree changes. Never push or
amend a commit without a new user instruction.

## Map campaign: standing rules

The campaign's design record - the model and its limits, ensemble
design and identifiers, generation arithmetic and Metal transforms,
TreeCorr scheduling and HPC submission, the fixed-block experiment,
and the campaign's note, comment and README conventions - is
`references/map_campaign.md`; measured pilot evidence lives under
`tests/gptg_pilot/`. The standing rules:

- **Storage is float32, arithmetic is float64.** Generated maps are
  saved as float32; harmonic generation, normalization, filter
  weights, aperture accumulation, measured vectors, covariance and
  precision arithmetic stay float64 unless a flag explicitly selects
  otherwise. Decode saved float32 pixels to float64 before
  measurement, so saved measurements reproduce the files users will
  later read.
- **One ensemble entry point**: `scripts/generate_ensemble_mpi.py`.
  With one MPI process rank zero computes and journals directly; with
  multiple processes rank zero coordinates. No separate serial driver.
- **Never two writers to one ensemble**: one coordinator per output
  directory, and the same folder on resubmission.
- **The script-count rule.** `scripts/` is for expensive production
  jobs (map generation, TreeCorr) plus the support code they actually
  call; lightweight analysis and plotting belong in the associated
  example or note notebook. Do not move an unwanted framework into
  another package and call that compliance.
- **Never import or run fastnc or another original code** (notebooks,
  tests and generator scripts included); compare with saved JSON
  fixtures that record the source commit ("File ownership").

## Fisher, IA and baryon notebooks

The IA, accuracy and BACCO Fisher notebooks evaluate numbered Cobaya
models directly and call shared core Fisher functions in visible
cells, following the ordinary LSST Y1 pattern. Do not introduce a
FisherWorkflow or AccuracyStudy abstraction, a Fisher CLI, private
wrapper modules or a private CAMB route into these examples: their
scientific calculations live in the notebooks and are tested through
the actual cells. Their unmasked, uncompressed row labels match
numbered cases 3 and 4; other selections need matching labels and
covariance. DES steps are absolute physical offsets; the noise helper
receives zero-centered offsets so negative or zero fiducials cannot
change that meaning. Gaussian priors enter once. Full physical reruns
remain distinct from the small API/algebra tests.

IA and baryon studies belong in notes/intrinsic_alignments/ and
notes/baryonic_feedback/, respectively, with one teaching TeX/PDF and
its companion notebook. These use the ordinary numbered Cobaya
likelihoods and shared Fisher functions; no model is prepared
privately inside a wrapper. Small examples and plotting stay visible
in the notebooks, not in new analysis scripts. Empty outputs mean the
new physical calculation has not run; never present older results as
its output. Preserve actual numerical evidence in tests without making
a second historical workflow.

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.
