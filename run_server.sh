#!/usr/bin/env bash
here="$(cd "$(dirname "$0")" && pwd)"
. "$here/.venv/bin/activate"
cd "$here/.."
# The translator (CTranslate2) needs the CUDA 12 libraries. PyTorch's pip packages
# install them inside the environment, where it does not look by itself.
base="$(python -c 'import sys; print(sys.base_prefix)')"
for lib in "$base"/lib/python3*/site-packages/nvidia/*/lib "$here"/.venv/lib/python3*/site-packages/nvidia/*/lib; do
  [ -d "$lib" ] && export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
exec python -m "$(basename "$here").server" "$@"
