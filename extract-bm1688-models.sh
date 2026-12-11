#!/bin/sh
# Import a standalone model archive or a legacy all-in-one installer.
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: sh $0 MODEL_ARCHIVE [DESTINATION_MODELS_DIRECTORY]" >&2
    exit 1
fi
source=$1
[ -f "$source" ] && [ -r "$source" ] || { printf 'Cannot read model archive: %s\n' "$source" >&2; exit 1; }
destination=${2:-/data/edge-agent/voice-deploy/models}
parent=$(dirname -- "$destination")
mkdir -p -- "$parent"
exec 9>"$parent/.models.lock"
flock -x 9
if [ -e "$destination" ] || [ -L "$destination" ]; then
    echo "Model directory already exists: $destination" >&2
    exit 1
fi

stage=$(mktemp -d "$parent/.models.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

extract() {
    tar -xf "$1" -C "$stage" --strip-components=1 --keep-old-files \
        --no-same-owner --no-same-permissions --wildcards "$2/models/*" "$2/SHA256SUMS"
}

if head -c 2 -- "$source" | grep -q '^#!'; then
    bytes=$(head -c 4096 -- "$source" | sed -n '1,6s/^archive_bytes=\([0-9]\+\)$/\1/p')
    expected=$(head -c 4096 -- "$source" | sed -n '1,6s/^archive_sha256=\([0-9a-f]\{64\}\)$/\1/p')
    if [ -z "$bytes" ] || [ -z "$expected" ] || [ "$bytes" -le 0 ] || [ "$bytes" -gt "$(stat -c %s -- "$source")" ]; then
        echo "Invalid all-in-one installer: $source" >&2
        exit 1
    fi
    actual=$(tail -c "$bytes" -- "$source" | sha256sum)
    if [ "${actual%% *}" != "$expected" ]; then
        echo "Installation payload SHA-256 mismatch: $source" >&2
        exit 1
    fi
    tail -c "$bytes" -- "$source" | extract - edge-voice-bm1688
else
    extract "$source" edge-voice-assets
fi

[ -f "$stage/SHA256SUMS" ] && [ ! -L "$stage/SHA256SUMS" ] && [ -d "$stage/models" ] ||
    { echo "Model archive is missing files or checksums" >&2; exit 1; }
if [ -n "$(find "$stage/models" ! -type d ! -type f -print -quit)" ]; then
    echo "Model archive contains an unsupported file type" >&2
    exit 1
fi
awk '
    substr($0, 67) ~ /^models\// {
        name = substr($0, 67)
        if (length($1) != 64 || $1 ~ /[^0-9a-f]/ || substr($0, 65, 2) != "  " ||
            name ~ /(^|\/)\.\.?($|\/)/ || seen[name]++) exit 1
        print
    }
' "$stage/SHA256SUMS" > "$stage/model-sums"
expected_files=$(wc -l < "$stage/model-sums")
actual_files=$(find "$stage/models" -type f -printf . | wc -c)
if [ "$expected_files" -eq 0 ] || [ "$actual_files" -ne "$expected_files" ]; then
    echo "Model checksum manifest does not cover the extracted files" >&2
    exit 1
fi
(cd "$stage" && sha256sum --check --strict --quiet model-sums)
chmod -R a+rX,go-w -- "$stage/models"
mv -T -- "$stage/models" "$destination"
printf 'Models verified and extracted to %s\n' "$destination"
