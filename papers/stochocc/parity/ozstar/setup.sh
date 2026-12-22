#!/bin/bash
# One-off setup on OzSTAR/NT (login node). Creates $ROOT/venv with Ashvini and the stochocc dependencies and unpacks Ashvini.
#   bash setup.sh ASHVINI_TARBALL HISTORIES_NPZ
# Settings (environment variables, all optional except where the check below fails):
#   STOCHOCC_ROOT  Stochastic_Occupation checkout (needs src/, analysis/ and data/stellar_lifetimes)   default /fred/oz009/cpower/Stochastic_Occupation
#   FORAOIS_SRC    the foraois source directory (the one that contains the 'foraois' package; commit in hpc/foraois_commit.txt)
#   PYTHON         interpreter to build the venv from (3.11 or newer)                                    default python3
#   PARITY_ROOT    where everything goes                                                                 default /fred/oz009/cpower/ashvini_parity
set -euo pipefail
TAR="${1:?usage: bash setup.sh ASHVINI_TARBALL HISTORIES_NPZ}"; NPZ="${2:?usage: bash setup.sh ASHVINI_TARBALL HISTORIES_NPZ}"
ROOT="${PARITY_ROOT:-/fred/oz009/cpower/ashvini_parity}"; STOCH="${STOCHOCC_ROOT:-/home/cpower/MyCodes/Stochastic_Occupation}"
PY="${PYTHON:-python3}"

fail() { echo "setup.sh: $*" >&2; exit 1; }
[ -d "$STOCH/src/stochocc" ] || fail "no Stochastic_Occupation checkout at $STOCH (src/stochocc missing). Set STOCHOCC_ROOT to it (git clone it first if it is not on OzSTAR)."
[ -d "$STOCH/analysis" ] || fail "$STOCH/analysis is missing"
[ -d "$STOCH/data/stellar_lifetimes" ] || fail "$STOCH/data/stellar_lifetimes is missing: copy it from the laptop (Stochastic_Occupation/data/stellar_lifetimes, 24 MB)"
"$PY" -c "import sys; assert sys.version_info >= (3, 11), sys.version" || fail "$PY is older than Python 3.11: set PYTHON"
if [ -z "${FORAOIS_SRC:-}" ]; then
  FORAOIS_SRC="$("$PY" -c "import foraois, pathlib; print(pathlib.Path(foraois.__file__).resolve().parents[1])" 2>/dev/null)" \
    || fail "cannot find foraois: set FORAOIS_SRC to its src directory (the one containing the 'foraois' package)"
fi
[ -d "$FORAOIS_SRC/foraois" ] || fail "$FORAOIS_SRC has no 'foraois' package"

mkdir -p "$ROOT/Ashvini" "$ROOT/logs" "$ROOT/results"
tar -xf "$TAR" -C "$ROOT/Ashvini"; cp "$NPZ" "$ROOT/histories.npz"
echo "$FORAOIS_SRC" > "$ROOT/foraois_src.txt"
"$PY" -m venv "$ROOT/venv"
source "$ROOT/venv/bin/activate"
pip install --upgrade pip
pip install numpy==2.4.6 scipy==1.17.1 numba==0.67.0 llvmlite==0.49.0 camb==2.0.3 pyyaml astropy h5py pytest
pip install -e "$ROOT/Ashvini"
PYTHONPATH="$FORAOIS_SRC" python - <<'PY'
import numpy, scipy, numba, camb, astropy, h5py, ashvini, foraois
print("numpy", numpy.__version__, "scipy", scipy.__version__, "numba", numba.__version__, "camb", camb.__version__, "- ashvini and foraois import")
PY
echo "ready: $ROOT   (stochocc: $STOCH, foraois: $FORAOIS_SRC)"
