#!/bin/bash
# One-off setup on OzSTAR/NT (login node). Creates $ROOT/venv with Ashvini and the stochocc dependencies and unpacks Ashvini.
# Usage: bash setup.sh ASHVINI_TARBALL HISTORIES_NPZ       (both copied over from the laptop; see README.md)
# Uses the Python of the existing Stochastic_Occupation venv, so no module name has to be guessed, and foraois from that venv's install.
set -euo pipefail
TAR="${1:?usage: bash setup.sh ASHVINI_TARBALL HISTORIES_NPZ}"; NPZ="${2:?usage: bash setup.sh ASHVINI_TARBALL HISTORIES_NPZ}"
ROOT="${PARITY_ROOT:-/fred/oz009/cpower/ashvini_parity}"; STOCH="${STOCHOCC_ROOT:-/fred/oz009/cpower/Stochastic_Occupation}"
mkdir -p "$ROOT/Ashvini" "$ROOT/logs" "$ROOT/results"
tar -xf "$TAR" -C "$ROOT/Ashvini"; cp "$NPZ" "$ROOT/histories.npz"
"$STOCH/venv/bin/python" -m venv "$ROOT/venv"
source "$ROOT/venv/bin/activate"
pip install --upgrade pip
pip install numpy==2.4.6 scipy==1.17.1 numba==0.67.0 llvmlite==0.49.0 camb==2.0.3 pyyaml astropy h5py pytest
pip install -e "$ROOT/Ashvini"
# foraois is used from the source tree the existing venv has installed (the commit in Stochastic_Occupation/hpc/foraois_commit.txt)
"$STOCH/venv/bin/python" -c "import foraois, pathlib; print(pathlib.Path(foraois.__file__).resolve().parents[1])" > "$ROOT/foraois_src.txt"
cat "$ROOT/foraois_src.txt"
ls "$STOCH/data/stellar_lifetimes" > /dev/null
python - <<'PY'
import numpy, scipy, numba, camb, astropy, h5py, ashvini
print("numpy", numpy.__version__, "scipy", scipy.__version__, "numba", numba.__version__, "camb", camb.__version__, "ashvini ok")
PY
echo "ready: $ROOT"
