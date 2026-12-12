#!/usr/bin/env bash
# Build the four Python 3.11 environments used for speech generation (Stage 2).
# Same script on the Mac (MPS/CPU) and on Kaggle (CUDA). One venv per back-end:
# XTTS (coqui-tts) and Seed-VC pin incompatible transformers/torch versions.
#
#   bash src/fluency/synth/setup_envs.sh            # -> ./envs/{f5,xtts,kokoro,seedvc}, ./third_party/seed-vc
#   FLUENCY_ENVS=/tmp/envs FLUENCY_THIRD_PARTY=/tmp/tp bash src/fluency/synth/setup_envs.sh
set -euo pipefail
ROOT=${FLUENCY_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
ENVS=${FLUENCY_ENVS:-$ROOT/envs}
TP=${FLUENCY_THIRD_PARTY:-$ROOT/third_party}
SEEDVC_COMMIT=51383efd921027683c89e5348211d93ff12ac2a8
command -v uv >/dev/null || python3 -m pip install -q uv
mkdir -p "$ENVS" "$TP"

# Kaggle sets uv to system-Python mode, under which `uv pip install` ignores
# VIRTUAL_ENV and installs into the system Python 3.13. Target each venv's
# interpreter explicitly and check its version.
unset UV_SYSTEM_PYTHON UV_PYTHON VIRTUAL_ENV
mk() {  # mk NAME PACKAGES...
  local name=$1; shift
  [ -x "$ENVS/$name/bin/python" ] || uv venv -q --python 3.11 --python-preference managed "$ENVS/$name"
  uv pip install -q --python "$ENVS/$name/bin/python" "$@"
  local v; v=$("$ENVS/$name/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  [ "$v" = "3.11" ] || { echo "env $name has Python $v, expected 3.11"; exit 1; }
  echo "env $name ready (Python $v)"
}

mk f5 "f5-tts==1.2.0" soundfile
mk xtts "coqui-tts[codec]==0.28.0" "transformers>=4.57,<4.58" torch torchaudio six soundfile spacy  # spacy: XTTS sentence splitting; transformers 5.x breaks XTTS generate
mk kokoro "kokoro==0.9.4" "misaki==0.9.4" soundfile pip \
  "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

if [ ! -d "$TP/seed-vc/.git" ]; then
  git init -q "$TP/seed-vc"
  git -C "$TP/seed-vc" remote add origin https://github.com/Plachtaa/seed-vc.git
  git -C "$TP/seed-vc" fetch -q --depth 1 origin "$SEEDVC_COMMIT"
  git -C "$TP/seed-vc" checkout -q FETCH_HEAD
fi
# Inference subset of seed-vc/requirements.txt at its pinned versions (no GUI/gradio/funasr).
mk seedvc torch==2.4.0 torchaudio==2.4.0 scipy==1.13.1 librosa==0.10.2 "huggingface-hub>=0.28.1,<1" \
  munch==4.0.0 einops==0.8.0 descript-audio-codec==1.0.0 transformers==4.46.3 soundfile numpy==1.26.4 \
  pyyaml hydra-core==1.3.2 accelerate pydub
