#!/bin/sh
# Import the model directory from an existing 0.1.x all-in-one installer.
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: sh $0 EXISTING.run [DESTINATION_MODELS_DIRECTORY]" >&2
    exit 1
fi
source=$1
destination=${2:-/data/edge-agent/voice-deploy/models}
parent=$(dirname -- "$destination")
mkdir -p -- "$parent"
exec 9>"$parent/.models.lock"
flock -x 9
if [ -e "$destination" ] || [ -L "$destination" ]; then
    echo "Model directory already exists: $destination" >&2
    exit 1
fi

bytes=$(head -n 6 -- "$source" | sed -n 's/^archive_bytes=\([0-9]\+\)$/\1/p')
expected=$(head -n 6 -- "$source" | sed -n 's/^archive_sha256=\([0-9a-f]\{64\}\)$/\1/p')
if [ -z "$bytes" ] || [ -z "$expected" ] || [ "$bytes" -le 0 ] || [ "$bytes" -gt "$(stat -c %s -- "$source")" ]; then
    echo "Invalid all-in-one installer: $source" >&2
    exit 1
fi
actual=$(tail -c "$bytes" -- "$source" | sha256sum)
if [ "${actual%% *}" != "$expected" ]; then
    echo "Installation payload SHA-256 mismatch: $source" >&2
    exit 1
fi

stage=$(mktemp -d "$parent/.models.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
tail -c "$bytes" -- "$source" | tar -xf - -C "$stage" --strip-components=1 \
    --no-same-owner --no-same-permissions --wildcards \
    'edge-voice-bm1688/models/*' edge-voice-bm1688/SHA256SUMS
(cd "$stage" && awk '$2 ~ /^models\// {print}' SHA256SUMS | sha256sum --check --quiet)
chmod -R a+rX,go-w -- "$stage/models"
mv -T -- "$stage/models" "$destination"
printf 'Models verified and extracted to %s\n' "$destination"
