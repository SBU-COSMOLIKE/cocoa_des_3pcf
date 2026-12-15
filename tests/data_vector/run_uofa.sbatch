#!/bin/bash
#SBATCH --job-name=DES3PCFAcc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=18
#SBATCH --ntasks-per-node=18
#SBATCH --ntasks-per-socket=9
#SBATCH --cpus-per-task=5
#SBATCH --exclusive
#SBATCH --time=05:00:00
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --account=timeifler
#SBATCH --export=ALL

# Submit from the activated Cocoa/ folder. The cluster allocation has
# 18 ranks with 5 OpenMP threads each; --case 5 needs the external
# compression chains. No cluster modules are assumed here.
#   sbatch projects/des_3pcf/tests/data_vector/run_uofa.sbatch
#   sbatch projects/des_3pcf/tests/data_vector/run_uofa.sbatch --case 5
#   sbatch projects/des_3pcf/tests/data_vector/run_uofa.sbatch --resume DIR
#   sbatch projects/des_3pcf/tests/data_vector/run_uofa.sbatch --with-fisher

(
  cd "${SLURM_SUBMIT_DIR:?}" || { printf '%s\n' 'Cannot enter submit directory.' >&2; exit 1; }
  if [ -z "${ROOTDIR:-}" ]; then
    sleep "$((5 + ${SLURM_ARRAY_TASK_ID:-0} * 25))" || exit 1
    if [ -z "${CONDA_PREFIX:-}" ]; then
      source ~/.bashrc || exit 1
      if [ -z "${ROOTDIR:-}" ]; then
        conda activate cocoa || exit 1
      fi
    fi
  fi
  if [ -n "${ROOTDIR:-}" ]; then
    source "${ROOTDIR:?}/installation_scripts/flags_derived.sh" --functions-only || exit 1
  else
    source start_cocoa.sh || exit 1
  fi

  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-5}"
  export COCOA_RANKS="${SLURM_NTASKS:?}"
  export OMP_DYNAMIC=FALSE
  export OMP_PROC_BIND=close
  export OMP_PLACES=cores
  export OPENBLAS_NUM_THREADS=1
  export OPENBLAS_DEFAULT_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export VECLIB_MAXIMUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export COCOA_RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:?}}"

  source projects/des_3pcf/tests/data_vector/run_end_to_end.sh "$@"
)
