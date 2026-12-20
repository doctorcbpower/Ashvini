#!/bin/bash
# The multi-panel configurations (panel_configs.py), both codes, one tree per array task: 48 trees = --array=0-47.
#   sbatch -D /fred/oz009/cpower/ashvini_parity --array=0-47 /fred/oz009/cpower/ashvini_parity/Ashvini/scripts/stochocc_parity/ozstar/submit_panel.sbatch
# Needs $ROOT/panel_histories_native.npz (dump_panel_histories.py --native: the tree's own nodes). Task i runs the i-th tree of that file; finished sides are skipped (resume).
# The heavy trees (z_obs = 5, 1e8 Msun) take hours; the time limit is long on purpose.
#SBATCH --job-name=stochocc_panel
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=12:00:00
#SBATCH --output=logs/panel_%A_%a.out
set -euo pipefail
ROOT="${PARITY_ROOT:-/fred/oz009/cpower/ashvini_parity}"; STOCH="${STOCHOCC_ROOT:-/home/cpower/MyCodes/Stochastic_Occupation}"
N="${N:-8}"
source "$ROOT/venv/bin/activate"
export DATA_DIR="$STOCH/data/stellar_lifetimes" NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
OUT="$ROOT/results_panel_native"; cd "$ROOT"; mkdir -p logs "$OUT"
KEY=$(python -c "import numpy as np,sys; print(str(np.load('$ROOT/panel_histories_native.npz')['keys'][int(sys.argv[1])]))" "$SLURM_ARRAY_TASK_ID")
echo "task ${SLURM_ARRAY_TASK_ID}: tree $KEY n $N on $(hostname) at $(date)"
echo "ROOT=$ROOT STOCH=$STOCH script=$0"
[ -d "$STOCH/src/stochocc" ] || { echo "no Stochastic_Occupation checkout at $STOCH: set STOCHOCC_ROOT" >&2; exit 1; }
if [ ! -s "$OUT/A_${KEY}.json" ]; then
  (cd "$ROOT/Ashvini" && python scripts/stochocc_parity/ashvini_panel_side.py "$ROOT/panel_histories_native.npz" "$OUT/A_${KEY}.json" --n "$N" --only "$KEY")
fi
if [ ! -s "$OUT/S_${KEY}.json" ]; then
  (cd "$STOCH" && PYTHONPATH="$STOCH/src:$STOCH/analysis:$(cat "$ROOT/foraois_src.txt")" python "$ROOT/Ashvini/scripts/stochocc_parity/stochocc_panel_side.py" "$ROOT/panel_histories_native.npz" "$OUT/S_${KEY}.json" --n "$N" --only "$KEY")
fi
echo "finished at $(date)"
