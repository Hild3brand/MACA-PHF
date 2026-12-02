#!/usr/bin/env bash
# Setup otomatis MACA-PHF untuk Linux / macOS
# Pemakaian:  bash scripts/setup.sh [--optional]
set -e
cd "$(dirname "$0")/.."

PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then echo "Python 3.10+ tidak ditemukan."; exit 1; fi
echo ">> Memakai: $PY ($($PY --version))"

[ -d .venv ] || "$PY" -m venv .venv
VPY=.venv/bin/python
"$VPY" -m pip install --upgrade pip

if [ "$(uname)" = "Linux" ]; then
  echo ">> Install PyTorch (CPU). Untuk GPU lihat https://pytorch.org/get-started/locally/"
  "$VPY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
"$VPY" -m pip install -r requirements.txt
[ "$1" = "--optional" ] && "$VPY" -m pip install -r requirements-optional.txt
"$VPY" -m pip install -e . --no-deps

echo
.venv/bin/maca check
echo
echo "Selesai! Aktifkan environment:  source .venv/bin/activate"
echo "Lalu coba:                      maca quickstart"
