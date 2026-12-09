#!/bin/sh
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
release=/data/edge-agent/voice-deploy/edge-voice-bm1688
if [ "$#" -eq 0 ]; then set -- "$here/wake.wav"; fi
export PYTHONPATH="$release/vendor"
exec python3 -B -S -X utf8 "$release/edge_voice.py" --dialog "$release/bin/edge-voice-dialog" --send-wav "$@"
