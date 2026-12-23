#!/usr/bin/env bash
# ./reproduce.sh            rerun the exact experiments, rescore the saved fits, rebuild all plots and tables
# ./reproduce.sh --retrain  also regenerate the targets and refit all 840 models
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export JOBS="${JOBS:-$(nproc)}"

(cd circuits && "$PY" Transformer_Circuits.py)
cd surrogates
if [ "${1:-}" = "--retrain" ]; then
  "$PY" teacher.py
  "$PY" fit.py
fi
"$PY" verify.py
"$PY" results.py
cd ..
"$PY" check_paper.py
