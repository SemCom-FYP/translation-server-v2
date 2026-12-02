#!/usr/bin/env bash
# Run inside Ubuntu / WSL2, from this folder (the folder must be named
# nemotron_server). Reuses PyTorch from the "seamless" conda environment: .venv can
# see its packages, and everything new goes into .venv, so that environment is not
# changed. Needs no sudo, but needs the system package:  libopus0
#
# It sets up: the Python packages, the NLLB translator (re-using the converted one
# from ../vibevoice_server when that exists), and NeMo-Speech.cpp with the
# Nemotron model (get_nemotron.sh). Supertonic's model downloads itself on first
# start.
set -euo pipefail
cd "$(dirname "$0")"

BASE_PYTHON="${BASE_PYTHON:-$HOME/miniconda3/envs/seamless/bin/python}"
"$BASE_PYTHON" -c "import torch, silero_vad" || {
  echo "Need PyTorch and silero-vad in $BASE_PYTHON. Set BASE_PYTHON to a Python that has them."
  exit 1; }
ldconfig -p | grep -q libopus.so.0 || { echo "Missing libopus0:  sudo apt-get install libopus0"; exit 1; }

export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-180}" PIP_RETRIES="${PIP_RETRIES:-20}"

[ -d .venv ] || "$BASE_PYTHON" -m venv --system-site-packages .venv
. .venv/bin/activate

# Hold PyTorch at the installed version: pip must fail, not download another one.
"$BASE_PYTHON" -c "
import importlib.metadata as m
for n in ('torch', 'torchaudio'):
    try: print(n + '==' + m.version(n))
    except m.PackageNotFoundError: pass" > .torch-constraints.txt
pip install -c .torch-constraints.txt -r requirements.txt "numpy<2"

# The translator. Converting takes a few minutes and a 2.4 GB download.
if [ ! -d models/nllb-ct2 ]; then
  mkdir -p models
  if [ -f ../vibevoice_server/models/nllb-ct2/model.bin ]; then
    ln -s "$(cd ../vibevoice_server/models/nllb-ct2 && pwd)" models/nllb-ct2
    echo "Linked the converted translator from ../vibevoice_server"
  else
    python convert_nllb.py facebook/nllb-200-distilled-600M models/nllb-ct2
  fi
fi

bash get_nemotron.sh
echo "Done. Start with:  ./run_server.sh"
