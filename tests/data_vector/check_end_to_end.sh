#!/bin/bash
# Cheap preflight for the DES 3PCF data-vector run. Source this from Cocoa/
# after source start_cocoa.sh. Logs go under chains/data_vector_tests/check-*.

if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  printf '%s\n' 'SOURCE this script from Cocoa/; do not run it with bash.' >&2
  exit 1
fi

# The checks can activate Cocoa when needed without changing the caller's
# variables or functions; a sourced subshell returns its final status.
(
if [ -z "${ROOTDIR:-}" ]; then
  source start_cocoa.sh || return 1
fi
( source ./installation_scripts/flags_check.sh --test-root ) || return 1
# A filter in PYTEST_ADDOPTS can shrink the suite even with -o addopts=.
# Clear it in this subshell only. The caller keeps its own pytest options.
unset PYTEST_ADDOPTS || return 1

unset_env_vars () {
  unset -v PROJECT_DIR TESTS_DIR DATA_VECTOR_DIR SCRIPT PYTHON CHECK_DIR
  unset -v COUNT FAILURES CASE LOG NAME RUN_NAME OUTPUT_ROOT ITEM END_STATUS
}

unset_env_funcs () {
  unset -f error check display_run_path unset_env_vars unset_env_funcs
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

display_run_path () {
  case "${1:?}" in
    "${ROOTDIR%/}/"*)
      printf '${ROOTDIR}/%s' "${1#"${ROOTDIR%/}/"}" ;;
    *) printf '%s' "${1}" ;;
  esac
}

# A failure prints the numbered log while the other preflight checks run.
check () {
  local NAME="${1:?}"
  local LOG
  shift
  COUNT=$((COUNT + 1))
  LOG="${CHECK_DIR:?}/logs/check-${COUNT}.log"
  {
    printf 'Command:'
    printf ' %q' "$@"
    printf '\n'
  } > "${LOG:?}" || {
    FAILURES=$((FAILURES + 1))
    printf 'FAIL %s; cannot write %s\n' "${NAME}" \
      "$(display_run_path "${LOG}")" >&2
    return 0
  }
  if (
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
    export OMP_THREAD_LIMIT="${OMP_NUM_THREADS:-4}"
    export OMP_DYNAMIC=FALSE
    export COCOA_TEST_OMP_THREADS="${OMP_NUM_THREADS:-4}"
    export OPENBLAS_NUM_THREADS=1
    export OPENBLAS_DEFAULT_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
    export COBAYA_NOMPI=1
    export PYTHONDONTWRITEBYTECODE=1
    "$@"
  ) >> "${LOG:?}" 2>&1; then
    printf 'PASS %s\n' "${NAME}"
  else
    FAILURES=$((FAILURES + 1))
    printf 'FAIL %s; log: %s\n' "${NAME}" \
      "$(display_run_path "${LOG}")" >&2
    tail -n 8 "${LOG:?}" >&2
  fi
}

PROJECT_DIR="${ROOTDIR%/}/projects/des_3pcf"
TESTS_DIR="${PROJECT_DIR:?}/tests"
DATA_VECTOR_DIR="${TESTS_DIR:?}/data_vector"
SCRIPT="${DATA_VECTOR_DIR:?}/check_accuracy.py"
PYTHON="${ROOTDIR%/}/.local/bin/python"
if [ ! -x "${PYTHON:?}" ]; then
  error 'activate Cocoa so .local Python exists'; return 1
fi
if [ ! -f "${SCRIPT:?}" ]; then
  error "missing ${SCRIPT}"; return 1
fi

OUTPUT_ROOT="${PROJECT_DIR:?}/chains/data_vector_tests"
RUN_NAME="check-$(date +%m%d-%H%M%S)"
CHECK_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}"
ITEM=1
while [ -e "${CHECK_DIR:?}" ]; do
  ITEM=$((ITEM + 1))
  CHECK_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}-${ITEM}"
done
mkdir -p "${CHECK_DIR:?}/logs" || { error 'cannot create check folder'; return 1; }
COUNT=0
FAILURES=0
printf 'CHECK FOLDER: %s\n' "$(display_run_path "${CHECK_DIR:?}")"

# bash -n reads the scripts without running the science or the batch job.
check syntax_runner bash -n "${DATA_VECTOR_DIR:?}/run_end_to_end.sh"
check syntax_checker bash -n "${DATA_VECTOR_DIR:?}/check_end_to_end.sh"
check syntax_batch bash -n "${DATA_VECTOR_DIR:?}/run_uofa.sbatch"
check accuracy_help "${PYTHON:?}" "${SCRIPT:?}" --help

# The settings check reads all ordinary numbered configurations and may
# write a small report, but it does not evaluate a model.
for CASE in 1 2 3 4 6; do
  mkdir -p "${CHECK_DIR:?}/case${CASE}" \
    || { error "cannot create case${CASE} check folder"; return 1; }
  check "case${CASE}_settings" "${PYTHON:?}" "${SCRIPT:?}" check \
    --case "${CASE}" --output "${CHECK_DIR:?}/case${CASE}"
done

# Collection imports the test modules but runs none of their test bodies.
# E5 is a separate, expensive emulator comparison.
check pytest_collect "${PYTHON:?}" -m pytest -o addopts= --collect-only -q \
  -p no:cacheprovider "${DATA_VECTOR_DIR:?}" \
  "${TESTS_DIR:?}/test_accuracy_controls.py" -k 'not e5'
check joint_accuracy "${PYTHON:?}" -m pytest -o addopts= -q \
  -p no:cacheprovider "${DATA_VECTOR_DIR:?}/test_joint_accuracy.py"
check accuracy_controls "${PYTHON:?}" -m pytest -o addopts= -q \
  -p no:cacheprovider "${TESTS_DIR:?}/test_accuracy_controls.py"

printf 'CHECKS: %s passed, %s failed; logs: %s/logs\n' \
  "$((COUNT - FAILURES))" "${FAILURES}" \
  "$(display_run_path "${CHECK_DIR:?}")"
END_STATUS=0
if [ "${FAILURES}" != 0 ]; then END_STATUS=1; fi
unset_all "${END_STATUS}"
)
