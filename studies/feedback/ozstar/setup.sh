#!/bin/bash
# Once, on a login node (compute nodes have no internet). From the top of the Ashvini checkout:
#   module spider python-scientific                      # pick a version with Python >= 3.10
#   PY_MODULE=python-scientific/<version> VENV=/fred/<project>/$USER/venv-ashvini bash studies/feedback/ozstar/setup.sh
set -eo pipefail
: "${PY_MODULE:?set PY_MODULE, e.g. python-scientific/<version>}"
: "${VENV:?set VENV to a directory under /fred}"
module load "$PY_MODULE"
python -c 'import sys; assert sys.version_info >= (3, 10), "need Python >= 3.10"'
python -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
pip install -e . matplotlib
python -c 'from studies.feedback import sweep; print("imports ok")'
