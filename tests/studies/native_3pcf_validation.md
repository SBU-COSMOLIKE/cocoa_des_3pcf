# Native three-point validation

The shared tests exercise the native code with small, controlled inputs.
This project supplies the DES extension, example arrays and comparison
records. The records cover different builds. Each count belongs to the
specific run named in the table.

## What the saved runs establish

| Check | Recorded result | Evidence |
| --- | --- | --- |
| Bridge cache | The strict and UBSan runs each passed 829 tests. The saved comparisons cover the query parameters, table replacement and borrowed arrays. | [Bridge validation](results/native_3pcf/bridge_cache_check/validation.json) and [inputs](results/native_3pcf/bridge_cache_check/records/bridge_inputs.json) |
| Supplied matter bispectrum | Each build passed 767 project tests. The follow-up checks of the Python producer have their own input hashes. | [Projection and covariance](results/native_3pcf/supplied_baseline_check/validation.json) and [producer](results/native_3pcf/supplied_baseline_check/producer_followup.json) |
| Retained FFTW plans | Each private build passed 94 tests on the recorded project revision. The test combined retained-owner checks with that revision's transforms. | [Plan validation](results/native_3pcf/threepcf_fft_plan_check/validation.json) |
| Initial variance snapshot | Each build passed 19 checks. The power-law and curved-spectrum residuals belong to this stage. | [Snapshot](results/native_3pcf/threepcf_variance_check/validation.json), [power law](results/native_3pcf/threepcf_variance_check/powerlaw_probe.json), [curved spectrum](results/native_3pcf/threepcf_variance_check/curved_probe.json) |
| Fit and snapshot inputs | The combined fit and snapshot checks passed 42 tests per build. | [Fit inputs](results/native_3pcf/threepcf_variance_check/fit_validation.json) |
| FFTLog endpoints | The expanded suite passed 54 tests per build after the power-law endpoint correction. It also compared 18 snapshot fields bit for bit. | [Endpoint checks](results/native_3pcf/threepcf_variance_check/tail_validation.json) |

The separate combined run before the endpoint correction passed 875 strict
checks. Its UBSan validation ran 833 project checks and 42 variance checks
in separate commands. See [the combined study report](https://github.com/SBU-COSMOLIKE/cocoa/blob/452d0d6134bb4a514a1fc08765ff22825ad28914/to_reproduce/threepcf_consolidation_20261119/VALIDATION.md#component-and-ordinary-interface-checks).
Do not add results from different revisions. A component check does not
measure the accuracy of a survey forecast.

## How to read the archive

[The index](results/native_3pcf/provenance.json) lists the size and SHA-256
digest of each stored file. For a record with portable paths,
`source_sha256` identifies its original bytes in the named core revision.
A source path without a separate `original_path` is unchanged relative to
the original test directory. A duplicate has one stored copy. The allocator
record remains in the core, identified by `core_allocator`.

Path labels such as `${SCRATCH}`, `${ROOTDIR}` and `${CONDA_PREFIX}` describe
the build environment. The index defines them. A log or binary digest
identifies a historical input even when the file itself is absent.
The saved NPZ files retain their original bytes. The reference tables for
the retired internal fit and its separate halo components cannot be used
as expected outputs for a full supplied bispectrum.

## Checking a current build

From an activated `Cocoa/` session with a covariance-enabled DES 3PCF
extension, select the local interface and the controlled input functions.
Use the thread settings in [the study guide](README.md#optional_studies).

```bash
CORE="$ROOTDIR/external_modules/code/cosmolike_core"
PROJECT="$ROOTDIR/projects/des_3pcf"
MODULE=cosmolike_des_3pcf_interface
HELPER="$PROJECT/tests/cocoa_test_utils.py"
INTERFACE="$PROJECT/interface"
```

Run the bridge checks in fresh processes. To compare the same sequence
across two compatible builds, add `--reference-interface` with the
directory of the second build.

```bash
python "$CORE/shared_test_units/tests/bridge_state_check/check_bridge_state.py" \
  --interface "$INTERFACE" --module "$MODULE" --threads 1
```

Use the selected extension for the variance and supplied-input checks.
The one-thread and four-thread cases need an OpenMP limit of at least four.

```bash
COCOA_3PCF_MODULE="$MODULE" COCOA_3PCF_TEST_HELPER="$HELPER" \
  PYTHONPATH="$INTERFACE:$PROJECT/tests:$CORE:${PYTHONPATH:-}" \
  python -m pytest -q "$CORE/shared_test_units/tests/threepcf_variance_check"
```

For a new comparison, follow the core guides under `shared_test_units/tests/`:
`bridge_cache_check/README.md`, `supplied_baseline_check/VALIDATION.md` and
`threepcf_fft_plan_check/RUN_RECORD.md`. Select the same DES inputs above.
Set `TESTS` to the project's `tests/` folder and `OUT` to a fresh directory
under `chains/` for the captures. Use a separate temporary directory
outside Cocoa for an instrumented build.
