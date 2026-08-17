#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
VENV="$ROOT/.venv-export"

"$PYTHON_BIN" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  torch==2.8.0
"$VENV/bin/python" -m pip install numpy==2.5.1
"$VENV/bin/python" -m pip install --no-deps -e "$ROOT"
"$VENV/bin/python" -c 'import torch; assert torch.__version__ == "2.8.0+cpu"; print(torch.__version__)'
