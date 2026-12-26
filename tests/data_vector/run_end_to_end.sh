#!/bin/bash
# Run the DES 3PCF data-vector checks from the Cocoa/ directory after
# source start_cocoa.sh and the thread exports in tests/data_vector/README.md:
#   source projects/des_3pcf/tests/data_vector/run_end_to_end.sh
#   source projects/des_3pcf/tests/data_vector/run_end_to_end.sh --case 5
#   source projects/des_3pcf/tests/data_vector/run_end_to_end.sh --resume DIR
#
# Each case uses one output folder. draw saves its points there; scan and
# nmodels read those same points. Case 5 needs external compression chains
# and is therefore selected explicitly. --with-fisher adds the separate
# w0wa FoM ladder after the data-vector checks. --with-regression adds the
# existing physical data-vector pytest sector, excluding the optional E5.
#
# A failed scan or nmodels step, for example a failed accuracy verdict,
# only warns; the launcher goes on with the next step and the next case.
# Every other failed step stops the launcher. The launcher returns 1
# while any failed step has not passed, also when that step failed
# before a --resume.

if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  printf '%s\n' 'SOURCE this script from Cocoa/; do not run it with bash.' >&2
  exit 1
fi

# A subshell keeps every variable and helper below out of the caller's
# environment, including on an early return after a failed step.
(
if [ -z "${ROOTDIR:-}" ]; then
  source start_cocoa.sh || return 1
fi
( source ./installation_scripts/flags_check.sh --test-root ) || return 1
# A filter in PYTEST_ADDOPTS can shrink the suite even with -o addopts=.
# Clear it in this subshell only. The caller keeps its own pytest options.
unset PYTEST_ADDOPTS || return 1

unset_env_vars () {
  unset -v PROJECT_DIR CORE_DIR RANK_ENTRY TESTS_DIR DATA_VECTOR_DIR SCRIPT PYTHON MPIRUN
  unset -v RESUME CASES CASE CASE_REQUESTED WITH_FISHER WITH_REGRESSION RUN_NAME
  unset -v OUTPUT_ROOT RUN_DIR
  unset -v PROGRESS SUMMARY SAVED_CASES RANKS THREADS ITEM START STATUS
  unset -v STEP_NAME LOG END_STATUS LAUNCHER CHECKED PASSED FAILED
  unset -v PROJECT_COMMIT CORE_COMMIT
}

unset_env_funcs () {
  unset -f error warning step_done run_step display_run_path
  unset -f unset_env_vars unset_env_funcs
}

unset_all () {
  local RESULT="${1:-0}"
  unset_env_vars
  unset_env_funcs
  unset -f unset_all
  return "${RESULT}"
}

error () {
  fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "${1}"
  unset_all 1
}

warning () {
  warning_script_msg "$(basename "${BASH_SOURCE[0]}")" "${1}"
}

display_run_path () {
  case "${1:?}" in
    "${ROOTDIR%/}/"*)
      printf '${ROOTDIR}/%s' "${1#"${ROOTDIR%/}/"}" ;;
    *) printf '%s' "${1}" ;;
  esac
}

# The last progress line for a step is its state. A stopped step leaves 0;
# a finished step leaves 1. For example, "case1_draw 0" followed by
# "case1_draw 1" makes --resume skip that draw.
step_done () {
  local NAME STATE LAST
  LAST=0
  while IFS=' ' read -r NAME STATE; do
    if [ "${NAME}" = "${1:?}" ]; then
      LAST="${STATE}"
    fi
  done < "${PROGRESS:?}"
  [ "${LAST}" = 1 ]
}

# Save the complete output of each command while printing one short status.
# A failed step remains at 0 in progress.txt, so --resume retries it.
run_step () {
  local NAME="${1:?}"
  local LOG="${RUN_DIR:?}/logs/${1:?}.log"
  local START STATUS STEP_SECONDS LINE
  local -a RESULTS
  shift
  if [ "${NAME}" != worker_preflight ] && step_done "${NAME}"; then
    printf 'SKIP %s (finished)\n' "${NAME}"
    return 0
  fi
  printf 'RUN  %s\n' "${NAME}"
  printf '%s 0\n' "${NAME}" >> "${PROGRESS:?}" || return 1
  {
    printf 'Command:'
    printf ' %q' "$@"
    printf '\n'
  } > "${LOG:?}" || return 1
  START="$(date +%s)"
  # The first command is the test. For example, 1 0 0 means the test
  # failed while tee saved its output and the screen filter succeeded.
  if (
    export OMP_NUM_THREADS="${THREADS:?}"
    export OMP_THREAD_LIMIT="${THREADS:?}"
    export OMP_DYNAMIC=FALSE
    export COCOA_TEST_OMP_THREADS="${THREADS:?}"
    export OPENBLAS_NUM_THREADS=1
    export OPENBLAS_DEFAULT_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export COBAYA_NOMPI=1
    export PYTHONDONTWRITEBYTECODE=1
    "$@"
  ) 2>&1 | tee -a "${LOG:?}" | while IFS= read -r LINE; do
    case "${LINE}" in
      *Progress*|*progress*|*skipped:*|*checked*|*passed*|*failed*|*FAIL*|*Error*|*ERROR*|*Traceback*)
        printf '%s\n' "${LINE}" ;;
    esac
  done; then
    RESULTS=("${PIPESTATUS[@]}")
  else
    RESULTS=("${PIPESTATUS[@]}")
  fi
  STATUS="${RESULTS[0]}"
  if [ "${RESULTS[1]}" != 0 ] || [ "${RESULTS[2]}" != 0 ]; then
    STATUS=1
  fi
  STEP_SECONDS=$(($(date +%s) - START))
  printf '%s\t%s\t%s\n' "${NAME}" "${STATUS}" "${STEP_SECONDS}" \
    >> "${SUMMARY:?}" || return 1
  CHECKED=$((CHECKED + 1))
  if [ "${STATUS}" = 0 ]; then
    printf '%s 1\n' "${NAME}" >> "${PROGRESS:?}" || return 1
    PASSED=$((PASSED + 1))
    printf 'DONE %s (%s s)\n' "${NAME}" "${STEP_SECONDS}"
  else
    FAILED=$((FAILED + 1))
    printf 'FAIL %s (%s s); log: %s\n' "${NAME}" "${STEP_SECONDS}" \
      "$(display_run_path "${LOG}")" >&2
    tail -n 8 "${LOG:?}" >&2
  fi
  printf 'PROGRESS: %s checked, %s passed, %s failed\n' \
    "${CHECKED}" "${PASSED}" "${FAILED}"
  return "${STATUS}"
}

RESUME=""
CASES='1 2 3 4 6'
CASE_REQUESTED=0
WITH_FISHER=0
WITH_REGRESSION=0
while [ "${#}" -gt 0 ]; do
  case "${1}" in
    --case)
      if [ -z "${2:-}" ]; then
        error '--case needs a number from 1 to 6'; return 1
      fi
      case "${2}" in
        1|2|3|4|5|6) CASES="${2}"; CASE_REQUESTED=1 ;;
        *) error '--case needs a number from 1 to 6'; return 1 ;;
      esac
      shift 2
      ;;
    --resume)
      if [ -z "${2:-}" ]; then error '--resume needs a run folder'; return 1; fi
      RESUME="${2}"
      shift 2
      ;;
    --with-fisher)
      WITH_FISHER=1
      shift
      ;;
    --with-regression)
      WITH_REGRESSION=1
      shift
      ;;
    *) error "unknown option: ${1}"; return 1 ;;
  esac
done

PROJECT_DIR="${ROOTDIR%/}/projects/des_3pcf"
CORE_DIR="${ROOTDIR%/}/external_modules/code/cosmolike_core"
RANK_ENTRY="${CORE_DIR}/shared_test_units/worker_process.py"
TESTS_DIR="${PROJECT_DIR:?}/tests"
DATA_VECTOR_DIR="${TESTS_DIR:?}/data_vector"
SCRIPT="${DATA_VECTOR_DIR:?}/check_accuracy.py"
PYTHON="${ROOTDIR%/}/.local/bin/python"
MPIRUN="${CONDA_PREFIX:-}/bin/mpirun"
RANKS="${COCOA_RANKS:-1}"
THREADS="${OMP_NUM_THREADS:-}"
if [ ! -x "${PYTHON:?}" ] || [ ! -x "${MPIRUN:?}" ]; then
  error 'activate Cocoa so .local Python and conda mpirun exist'; return 1
fi
case "${RANKS}" in
  ''|0|*[!0-9]*) error 'COCOA_RANKS must be a positive integer'; return 1 ;;
esac
case "${THREADS}" in
  ''|0|*[!0-9]*) error 'OMP_NUM_THREADS must be a positive integer'; return 1 ;;
esac
if [ ! -f "${SCRIPT:?}" ]; then
  error "missing ${SCRIPT}"; return 1
fi

# The launcher follows Cocoa's macOS and Linux MPI examples. Each rank
# receives the same OpenMP and single-worker BLAS environment.
declare -a LAUNCHER=("${MPIRUN:?}" -n "${RANKS:?}" --oversubscribe)
case "${OSTYPE:-}" in
  linux*)
    LAUNCHER+=(--mca pml ob1 --mca btl vader,tcp,self)
    LAUNCHER+=(--mca btl_tcp_if_exclude lo,docker0,virbr0,ib0)
    for ITEM in PATH LD_LIBRARY_PATH PYTHONPATH CONDA_PREFIX ROOTDIR \
      OMP_NUM_THREADS OMP_THREAD_LIMIT OMP_DYNAMIC OMP_PROC_BIND OMP_PLACES \
      COCOA_TEST_OMP_THREADS \
      OPENBLAS_NUM_THREADS OPENBLAS_DEFAULT_NUM_THREADS MKL_NUM_THREADS \
      VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS COBAYA_NOMPI \
      PYTHONDONTWRITEBYTECODE; do
      LAUNCHER+=(-x "${ITEM}")
    done
    LAUNCHER+=(--bind-to core:overload-allowed --rank-by slot)
    LAUNCHER+=(--map-by "numa:pe=${THREADS:?}")
    ;;
  darwin*) ;;
  *) error "unsupported OSTYPE: ${OSTYPE:-unset}"; return 1 ;;
esac

OUTPUT_ROOT="${PROJECT_DIR:?}/chains/data_vector_tests"
mkdir -p "${OUTPUT_ROOT:?}" || { error "cannot create ${OUTPUT_ROOT}"; return 1; }
OUTPUT_ROOT="$(cd "${OUTPUT_ROOT:?}" && pwd -P)" \
  || { error "cannot resolve ${OUTPUT_ROOT}"; return 1; }
if [ -n "${RESUME:-}" ]; then
  RUN_DIR="$(cd "${RESUME:?}" && pwd -P)" \
    || { error "run folder does not exist: ${RESUME}"; return 1; }
  case "${RUN_DIR}" in
    "${OUTPUT_ROOT}/"*) ;;
    *) error "--resume must name a folder below ${OUTPUT_ROOT}"; return 1 ;;
  esac
  if [ ! -f "${RUN_DIR:?}/cases.txt" ] || [ ! -f "${RUN_DIR:?}/progress.txt" ]; then
    error "not a data-vector run folder: ${RUN_DIR}"; return 1
  fi
  IFS= read -r SAVED_CASES < "${RUN_DIR:?}/cases.txt"
  case "${SAVED_CASES}" in
    '1 2 3 4 6'|1|2|3|4|5|6) ;;
    *) error 'cases.txt has no supported case selection'; return 1 ;;
  esac
  if [ "${CASE_REQUESTED}" = 0 ]; then
    CASES="${SAVED_CASES}"
  fi
  if [ "${SAVED_CASES}" != "${CASES}" ]; then
    error "--resume cases are ${SAVED_CASES}; select the same --case"
    return 1
  fi
else
  RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:-$(date +%m%d-%H%M%S)}}"
  case "${RUN_NAME}" in
    ''|.|..|*[!A-Za-z0-9._-]*)
      error 'COCOA_RUN_NAME must use letters, digits, dot, underscore or hyphen'
      return 1 ;;
  esac
  RUN_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}"
  if [ -z "${COCOA_RUN_NAME:-}" ]; then
    ITEM=1
    while [ -e "${RUN_DIR:?}" ]; do
      ITEM=$((ITEM + 1))
      RUN_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}-${ITEM}"
    done
  elif [ -e "${RUN_DIR:?}" ]; then
    error "run folder exists; use --resume: ${RUN_DIR}"; return 1
  fi
  # Only the process that creates the folder may initialize the case
  # list and progress log. A resume uses the existing folder instead.
  mkdir "${RUN_DIR:?}" || { error "cannot create ${RUN_DIR}"; return 1; }
  printf '%s\n' "${CASES}" > "${RUN_DIR:?}/cases.txt" \
    || { error 'cannot save case selection'; return 1; }
  : > "${RUN_DIR:?}/progress.txt" || { error 'cannot create progress.txt'; return 1; }
fi
mkdir -p "${RUN_DIR:?}/logs" || { error 'cannot create logs/'; return 1; }
PROGRESS="${RUN_DIR:?}/progress.txt"
SUMMARY="${RUN_DIR:?}/summary.txt"
source "${CORE_DIR:?}/shared_test_units/run_options.sh" --with-regression || return 1

if [ ! -f "${SUMMARY:?}" ]; then
  printf 'step\tstatus\tseconds\n' > "${SUMMARY:?}" \
    || { error 'cannot create summary.txt'; return 1; }
fi
PROJECT_COMMIT="$(git -C "${PROJECT_DIR:?}" rev-parse HEAD)" \
  || { error 'cannot read DES 3PCF commit'; return 1; }
CORE_COMMIT="$(git -C "${CORE_DIR:?}" rev-parse HEAD)" \
  || { error 'cannot read CosmoLike commit'; return 1; }
printf '# %s project %s core %s ranks %s threads %s\n' \
  "$(date +%Y-%m-%dT%H:%M:%S)" "${PROJECT_COMMIT}" "${CORE_COMMIT}" \
  "${RANKS:?}" "${THREADS:?}" >> "${SUMMARY:?}" \
  || { error 'cannot save run provenance'; return 1; }
CHECKED=0
PASSED=0
FAILED=0
printf 'RUN FOLDER: %s\n' "$(display_run_path "${RUN_DIR:?}")"

run_step worker_preflight "${LAUNCHER[@]}" "${PYTHON:?}" -u -m mpi4py "${RANK_ENTRY}" \
  "${CORE_DIR}/shared_test_units/worker_process.py" --preflight "${PROJECT_DIR}" \
  --ranks "${RANKS}" --threads "${THREADS}" --directory "${RUN_DIR}" \
  || { error 'OpenMP worker preflight failed'; return 1; }

# Check every selected configuration before any model is built. Case 5 is
# available with --case 5 after its external compression chains are present.
for CASE in ${CASES:?}; do
  mkdir -p "${RUN_DIR:?}/case${CASE}" || { error 'cannot create case folder'; return 1; }
  run_step "case${CASE}_check" "${PYTHON:?}" -u "${RANK_ENTRY}" "${SCRIPT:?}" check \
    --case "${CASE}" --output "${RUN_DIR:?}/case${CASE}" \
    || { error "settings check failed for case ${CASE}"; return 1; }
done

# The focused controls are cheap. The rest of the data-vector regression
# sector includes physical calculations and runs only on explicit request.
run_step pytest_controls "${PYTHON:?}" -u "${RANK_ENTRY}" -m pytest -o addopts= -q \
  -p no:cacheprovider "${DATA_VECTOR_DIR:?}/test_joint_accuracy.py" \
  "${CORE_DIR}/shared_test_units/tests/test_workers_and_distribution.py" \
  "${TESTS_DIR:?}/test_accuracy_controls.py" \
  || { error 'accuracy controls pytest failed'; return 1; }
if [ "${WITH_REGRESSION:-0}" = 1 ]; then
  run_step pytest_regression "${PYTHON:?}" -u "${RANK_ENTRY}" -m pytest -o addopts= -q \
    -p no:cacheprovider "${DATA_VECTOR_DIR:?}" -k 'not e5' \
    || { error 'data-vector regression pytest failed'; return 1; }
fi

for CASE in ${CASES:?}; do
  run_step "case${CASE}_draw" "${LAUNCHER[@]}" "${PYTHON:?}" -u -m mpi4py "${RANK_ENTRY}" \
    "${SCRIPT:?}" draw --case "${CASE}" --output "${RUN_DIR:?}/case${CASE}" --mpi \
    || { error "draw failed for case ${CASE}"; return 1; }
  # A failed scan or nmodels step only warns, so the later cases still run.
  # The step stays at 0 in progress.txt, so --resume runs it again.
  run_step "case${CASE}_scan" "${LAUNCHER[@]}" "${PYTHON:?}" -u -m mpi4py "${RANK_ENTRY}" \
    "${SCRIPT:?}" scan --case "${CASE}" --output "${RUN_DIR:?}/case${CASE}" --mpi \
    || warning "TEST FAILED: case${CASE}_scan"
  # nmodels reads scan_predictions.npz. The scan saves that file before it
  # scores the points, so nmodels also runs after a failed scan verdict.
  # When the scan stopped before it saved the file, nmodels cannot run:
  # record it as failed (0 in progress.txt, status 1 in summary.txt) and
  # go on with the next case.
  if [ ! -f "${RUN_DIR:?}/case${CASE}/scan_predictions.npz" ]; then
    warning "SKIP case${CASE}_nmodels: scan_predictions.npz is missing"
    printf 'case%s_nmodels 0\n' "${CASE}" >> "${PROGRESS:?}" \
      || { error "cannot record case${CASE}_nmodels failure"; return 1; }
    printf 'case%s_nmodels\t1\t0\n' "${CASE}" >> "${SUMMARY:?}" \
      || { error "cannot summarize case${CASE}_nmodels failure"; return 1; }
    CHECKED=$((CHECKED + 1))
    FAILED=$((FAILED + 1))
    continue
  fi
  run_step "case${CASE}_nmodels" "${LAUNCHER[@]}" "${PYTHON:?}" -u -m mpi4py "${RANK_ENTRY}" \
    "${SCRIPT:?}" nmodels --case "${CASE}" --output "${RUN_DIR:?}/case${CASE}" --mpi \
    || warning "TEST FAILED: case${CASE}_nmodels"
done

if [ "${WITH_FISHER}" = 1 ]; then
  run_step fisher "${LAUNCHER[@]}" "${PYTHON:?}" -u -m mpi4py "${RANK_ENTRY}" \
    "${TESTS_DIR:?}/check_fom_convergence.py" --mpi --ladder joint \
    --output "${RUN_DIR:?}/fisher" \
    || { error 'FoM convergence failed'; return 1; }
fi

printf 'SUMMARY: %s\n' "$(display_run_path "${SUMMARY:?}")"
# The final status is 1 when a step failed in this attempt, or when
# summary.txt holds a failure (status not 0) of a step that has not
# passed since. summary.txt keeps the lines of every attempt, so a step
# that failed before a --resume and was not run again still counts. The
# header line "step", the provenance lines "#" and empty lines are not
# steps. For example, when summary.txt has a case1_scan line with status
# 1 from an earlier attempt:
#   last progress.txt line "case1_scan 0" (not passed since) -> 1
#   last progress.txt line "case1_scan 1" (passed on resume) -> no change
END_STATUS=0
if [ "${FAILED:-0}" -ne 0 ]; then
  END_STATUS=1
fi
while IFS=$'\t' read -r STEP STATUS STEP_SECONDS; do
  case "${STEP}" in
    ""|step|\#*) continue ;;
  esac
  if [ "${STATUS}" != "0" ] && ! step_done "${STEP}"; then
    END_STATUS=1
  fi
done < "${SUMMARY:?}"
unset_all "${END_STATUS}"
)
