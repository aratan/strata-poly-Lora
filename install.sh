#!/bin/sh
# PolyStrata (LoRA/Looped fork): install on Linux or macOS.
# Builds the engine from this source with LoRA and Looped Qwen4 support, downloads
# the model you choose, and leaves it ready to start. It asks the same questions
# as setup.sh and accepts the same options, for example:
#   ./install.sh --family qwen4 --yes
cd "$(dirname "$0")" || exit 1
if [ ! -f setup.sh ]; then
  echo "install.sh: setup.sh not found in $(pwd)" >&2
  exit 1
fi
exec ./setup.sh --build --no-start "$@"
