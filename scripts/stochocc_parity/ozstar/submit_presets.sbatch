#!/bin/bash
# Ashvini event integrator against Stochastic_Occupation, one (preset, history) cell per array task, both codes in the same task.
#   sbatch --array=0-127 scripts/stochocc_parity/ozstar/submit_presets.sbatch
# Task i: preset = PRESETS[i / 16], history = the (i % 16)-th of the 16 production histories. Finished tasks are skipped (resume).
#SBATCH --job-name=stochocc_parity
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH --output=logs/parity_%A_%a.out
set -euo pipefail
ROOT="${PARITY_ROOT:-/fred/oz009/cpower/ashvini_parity}"; STOCH="${STOCHOCC_ROOT:-/home/cpower/MyCodes/Stochastic_Occupation}"
PRESETS=(main_Z014 scan_kroupa scan_chabrier scan_salp_nuK scan_wind0.5 scan_wind2.0 scan_rei8 scan_rei6)
SEEDS=(4000 4001 4002 4003 4005 4006 4007 4008 4009 4010 4011 4012 4014 4015 4017 4018)
EPS="${EPS:-0.5}"; N="${N:-100}"
P="${PRESETS[$((SLURM_ARRAY_TASK_ID / 16))]}"; SEED="${SEEDS[$((SLURM_ARRAY_TASK_ID % 16))]}"
source "$ROOT/venv/bin/activate"
export DATA_DIR="$STOCH/data/stellar_lifetimes" NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
OUT="$ROOT/results"; cd "$ROOT"; mkdir -p logs
echo "task ${SLURM_ARRAY_TASK_ID}: preset $P history $SEED eps $EPS n $N on $(hostname) at $(date)"
echo "ROOT=$ROOT STOCH=$STOCH script=$0"
[ -d "$STOCH/src/stochocc" ] || { echo "no Stochastic_Occupation checkout at $STOCH: set STOCHOCC_ROOT in this script or submit with sbatch --export=ALL,STOCHOCC_ROOT=..." >&2; exit 1; }
if [ ! -s "$OUT/A_${P}_${SEED}.json" ]; then
  (cd "$ROOT/Ashvini" && python scripts/stochocc_parity/ashvini_side.py "$ROOT/histories.npz" "$P" "$EPS" "$OUT/A_${P}_${SEED}.json" --n "$N" --only "$SEED")
fi
if [ ! -s "$OUT/S_${P}_${SEED}.json" ]; then
  (cd "$STOCH" && PYTHONPATH="$STOCH/src:$STOCH/analysis:$(cat "$ROOT/foraois_src.txt")" python "$ROOT/Ashvini/scripts/stochocc_parity/stochocc_side.py" "$P" "$EPS" "$OUT/S_${P}_${SEED}.json" --n "$N" --only "$SEED")
fi
echo "finished at $(date)"
