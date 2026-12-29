#!/bin/bash
# The sweep of ../dorcha_sweep.py, one block of 8 sets per array task. Same environment as sweep.sbatch. From the top of the
# checkout, after setup.sh and the data copy (README.md):
#   sbatch --account=<project> --array=0 --export=ALL studies/feedback/ozstar/dorcha.sbatch       # one block first
#   sbatch --account=<project> --array=1-64 --export=ALL studies/feedback/ozstar/dorcha.sbatch    # then the rest
# Resubmitting skips the sets already saved.
#SBATCH --job-name=ashvini-dorcha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=dorcha_%A_%a.out
set -eo pipefail
: "${PY_MODULE:?}" "${VENV:?}" "${ASHVINI_OUTPUT_DIR:?}"
cd "$SLURM_SUBMIT_DIR"
module load "$PY_MODULE"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=1
srun python -m studies.feedback.dorcha_sweep run "$SLURM_ARRAY_TASK_ID" "$SLURM_CPUS_PER_TASK"
