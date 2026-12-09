#!/bin/sh
set -eu

bundle_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$bundle_dir"

if [ "${1-}" = "--verify" ]; then
    sha256sum -c SHA256SUMS
    exit
fi

if [ "$(uname -m)" != aarch64 ]; then
    echo "This bundle requires Linux ARM64." >&2
    exit 1
fi

if ! python3 -I -S -c 'import sys; sys.exit(sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 10))'; then
    echo "The python3 command must run CPython 3.10 for the bundled ARM64 libraries." >&2
    exit 1
fi

if [ "${1-}" = "--setup" ]; then
    sha256sum -c SHA256SUMS
    exit
fi

if [ ! -x "$bundle_dir/bin/edge-voice-dialog" ]; then
    echo "The ARM64 edge-voice-dialog executable is missing from bin/." >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$bundle_dir/tmp"
export TMPDIR="$bundle_dir/tmp"
export PYTHONPATH="$bundle_dir/vendor"
exec python3 -S -X utf8 "$bundle_dir/edge_voice.py" \
    --config "$bundle_dir/config.yaml" --dialog "$bundle_dir/bin/edge-voice-dialog" "$@"
