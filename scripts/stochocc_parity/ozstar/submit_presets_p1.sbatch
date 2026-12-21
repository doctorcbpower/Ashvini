#!/bin/bash
# The production presets that need the diagnostic options (lifetime scale, unclipped ejection, signed linear system, event size), one cell per array task:
#   sbatch -D /fred/oz009/cpower/ashvini_parity --array=0-85 /fred/oz009/cpower/ashvini_parity/Ashvini/scripts/stochocc_parity/ozstar/submit_presets_p1.sbatch
# Tasks 0-79: preset = (main_texp clipoff scan_kscale2 scan_kscale4 scan_kscale8)[i / 16] on the i % 16 -th of the 16 production histories, eps 0.5.
# Tasks 80-85: preset linear on its 6 histories (stochocc's selection), eps 0.5 and 0.1. These are slow (many realisations of a runaway system).
# Both codes run in the same task. Finished outputs are skipped, so a task can be resubmitted.
#SBATCH --job-name=stochocc_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/p1_%A_%a.out
set -euo pipefail
ROOT="${PARITY_ROOT:-/fred/oz009/cpower/ashvini_parity}"; STOCH="${STOCHOCC_ROOT:-/home/cpower/MyCodes/Stochastic_Occupation}"
PRESETS=(main_texp clipoff scan_kscale2 scan_kscale4 scan_kscale8)
SEEDS=(4000 4001 4002 4003 4005 4006 4007 4008 4009 4010 4011 4012 4014 4015 4017 4018)
LINEAR_SEEDS=(4014 4017 4000 4003 4008 4009)
N="${N:-100}"; i=$SLURM_ARRAY_TASK_ID
if [ "$i" -ge 80 ]; then P=linear; SEED="${LINEAR_SEEDS[$((i - 80))]}"; EPS="0.5,0.1"
else P="${PRESETS[$((i / 16))]}"; SEED="${SEEDS[$((i % 16))]}"; EPS="${EPS:-0.5}"; fi
source "$ROOT/venv/bin/activate"
export DATA_DIR="$STOCH/data/stellar_lifetimes" NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_cache_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
OUT="$ROOT/results_p1"; cd "$ROOT"; mkdir -p logs "$OUT"
echo "task $i: preset $P history $SEED eps $EPS n $N on $(hostname) at $(date)"
[ -d "$STOCH/src/stochocc" ] || { echo "no Stochastic_Occupation checkout at $STOCH: set STOCHOCC_ROOT" >&2; exit 1; }
if [ ! -s "$OUT/A_${P}_${SEED}.json" ]; then
  (cd "$ROOT/Ashvini" && python scripts/stochocc_parity/ashvini_side.py "$ROOT/histories.npz" "$P" "$EPS" "$OUT/A_${P}_${SEED}.json" --n "$N" --only "$SEED")
fi
if [ ! -s "$OUT/S_${P}_${SEED}.json" ]; then
  (cd "$STOCH" && PYTHONPATH="$STOCH/src:$STOCH/analysis:$(cat "$ROOT/foraois_src.txt")" python "$ROOT/Ashvini/scripts/stochocc_parity/stochocc_side.py" "$P" "$EPS" "$OUT/S_${P}_${SEED}.json" --n "$N" --only "$SEED")
fi
echo "finished at $(date)"
