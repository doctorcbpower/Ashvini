#!/bin/bash
# One parameter set per array task. From the top of the Ashvini checkout, after setup.sh and the data copy (README.md):
#   sbatch --account=<project> --array=0 --export=ALL studies/feedback/ozstar/sweep.sbatch       # one set first
#   sbatch --account=<project> --array=1-64 --export=ALL studies/feedback/ozstar/sweep.sbatch    # then the rest
# Needs PY_MODULE, VENV and ASHVINI_OUTPUT_DIR in the environment. Resubmitting skips what is saved.
#SBATCH --job-name=ashvini-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=sweep_%A_%a.out
set -eo pipefail
: "${PY_MODULE:?}" "${VENV:?}" "${ASHVINI_OUTPUT_DIR:?}"
cd "$SLURM_SUBMIT_DIR"
module load "$PY_MODULE"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=1
srun python -m studies.feedback.sweep run "$SLURM_ARRAY_TASK_ID" "$SLURM_CPUS_PER_TASK"
