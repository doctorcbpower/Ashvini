#!/bin/bash
# The runs of ../robust.py, one test or one Lyman-Werner set per array task. Same environment as sweep.sbatch. From the top of
# the checkout, after the sweep (its set 0 is the baseline, and lw reads its design.csv):
#   sbatch --account=<project> --array=0-6 --export=ALL studies/feedback/ozstar/robust.sbatch test
#   sbatch --account=<project> --array=0-64 --export=ALL studies/feedback/ozstar/robust.sbatch lw
# then, on a login node with the venv active:  python -m studies.feedback.robust collect
# Resubmitting skips what is saved.
#SBATCH --job-name=ashvini-robust
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=robust_%A_%a.out
set -eo pipefail
: "${PY_MODULE:?}" "${VENV:?}" "${ASHVINI_OUTPUT_DIR:?}"
kind="${1:?say test or lw}"
cd "$SLURM_SUBMIT_DIR"
module load "$PY_MODULE"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=1
srun python -m studies.feedback.robust run "$kind" "$SLURM_ARRAY_TASK_ID" "$SLURM_CPUS_PER_TASK"
