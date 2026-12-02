#!/usr/bin/env bash
# Gets what Nemotron needs, unless already there:
#   ~/.local/share/nemo-speech          NeMo-Speech.cpp (prebuilt, CUDA), version below
#   ~/models/nemotron/...q8_0.gguf      the model, 742 MB; resumes if interrupted
# No sudo. The model is checked against the checksum Hugging Face lists for it.
set -euo pipefail

VERSION="${NEMO_SPEECH_VERSION:-0.3.0}"
BIN="$HOME/.local/share/nemo-speech/bin/nemo-speech"
DIR="$HOME/models/nemotron"
FILE=nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
REPO=nvidia/nemotron-3.5-asr-streaming-0.6b

if [ ! -x "$BIN" ]; then
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' EXIT
  # The installer is saved and run, not piped into a shell. It downloads the
  # release archive and checks its SHA-256 before installing.
  curl -fsSL --retry 5 -o "$work/install.sh" \
    https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.sh
  backend=cpu; command -v nvidia-smi >/dev/null 2>&1 && backend=cuda
  sh "$work/install.sh" --version "$VERSION" --backend "$backend" --binary-only --no-modify-path
fi
"$BIN" --version

mkdir -p "$DIR"
cd "$DIR"
read -r size sha < <(python3 - <<'PY'
import json, urllib.request
tree = json.load(urllib.request.urlopen(
    "https://huggingface.co/api/models/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/main", timeout=60))
for item in tree:
    if item["path"].endswith("q8_0.gguf"):
        print(item["size"], item["lfs"]["oid"])
PY
)
[ -n "${sha:-}" ] || { echo "could not read the model's checksum from Hugging Face"; exit 1; }
if ! { [ -f "$FILE" ] && echo "$sha  $FILE" | sha256sum -c --status; }; then
  for i in $(seq 1 40); do
    [ "$(stat -c %s "$FILE" 2>/dev/null || echo 0)" -ge "$size" ] && break
    curl -fL -C - --retry 5 --speed-limit 1000 --speed-time 90 -o "$FILE" \
      "https://huggingface.co/$REPO/resolve/main/$FILE" || echo "interrupted, resuming ($i)"
  done
  echo "$sha  $FILE" | sha256sum -c
fi
echo "Nemotron model OK: $DIR/$FILE"
