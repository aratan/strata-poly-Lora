#!/bin/sh
# PolyStrata (LoRA/Looped fork): start the installed model.
# Run ./install.sh once first. Options go to setup.sh (for example --port 8080).
cd "$(dirname "$0")" || exit 1
if [ ! -f setup.sh ]; then
  echo "run.sh: setup.sh not found in $(pwd)" >&2
  exit 1
fi
if [ ! -x terminal/.venv/bin/python ] && [ ! -x .venv/bin/python ] \
   && [ ! -x terminal/python/bin/python3 ] && [ ! -x python/bin/python3 ]; then
  echo "run.sh: PolyStrata is not installed yet. Run ./install.sh first." >&2
  exit 1
fi
exec ./setup.sh "$@"
