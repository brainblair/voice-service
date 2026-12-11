#!/bin/sh
# Installer header. make_installer.py appends the checked tar payload.
set -eu

archive_bytes=@ARCHIVE_BYTES@
archive_sha256=@ARCHIVE_SHA256@
unit_name=edge-voice.service
capture_device=
playback_device=
alarm_db=
runtime_archive=
input_mode=

die() { printf '%s\n' "$*" >&2; exit 1; }
verify_payload() {
    actual=$(tail -c "$archive_bytes" -- "$0" | sha256sum)
    [ "${actual%% *}" = "$archive_sha256" ] || die "Installation payload SHA-256 mismatch"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --verify) verify_payload; echo "Installation payload SHA-256 OK"; exit 0 ;;
        --help)
            echo "Usage: sudo sh $0 [--input alsa|wav] [--runtime RUNTIME.tar.gz] [--capture-device ALSA_PCM] [--playback-device PORTAUDIO_DEVICE] [--alarm-db DATABASE]"
            exit 0 ;;
        --capture-device) [ "$#" -ge 2 ] || die "Missing ALSA device"; capture_device=$2; shift 2 ;;
        --playback-device) [ "$#" -ge 2 ] || die "Missing playback device"; playback_device=$2; shift 2 ;;
        --alarm-db) [ "$#" -ge 2 ] || die "Missing alarm database path"; alarm_db=$2; shift 2 ;;
        --runtime) [ "$#" -ge 2 ] || die "Missing runtime archive"; runtime_archive=$2; shift 2 ;;
        --input)
            [ "$#" -ge 2 ] || die "Missing input mode"
            case "$2" in alsa|wav) input_mode=$2 ;; *) die "Input mode must be alsa or wav" ;; esac
            shift 2 ;;
        *) die "Unknown argument: $1" ;;
    esac
done

[ "$(id -u)" = 0 ] || die "Run the installer with sudo"
[ "$(uname -m)" = aarch64 ] || die "This installer requires Linux ARM64"
[ -d /data ] || die "The target data directory /data is missing"
id linaro >/dev/null 2>&1 || die "Service account linaro is missing"
getent group audio >/dev/null || die "Service group audio is missing"
for program in python3 systemctl runuser flock; do
    command -v "$program" >/dev/null || die "Missing target dependency: $program"
done
python3 -I -S -c 'import sys; sys.exit(sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 10))' ||
    die "The python3 command must run CPython 3.10 for the bundled ARM64 libraries"
available=$(df -PB1 /data | awk 'NR == 2 { print $4 }')
[ "$available" -ge "$((archive_bytes + 67108864))" ] || die "Not enough available space on /data"
verify_payload

base=/data/edge-agent/voice-deploy
live=$base/edge-voice-bm1688
unit=/etc/systemd/system/$unit_name
if [ ! -d "$base/models" ]; then
    die "Shared model directory missing: $base/models. Run extract-bm1688-models.sh with your model archive first."
fi
install -d -m 0755 "$base/releases"
exec 9>"$base/.install.lock"
flock -x 9
stage=$(mktemp -d "$base/releases/install.XXXXXXXX")
chmod 0755 "$stage"
release=$stage/edge-voice-bm1688
old_bundle=$stage/previous-bundle
old_unit=$stage/previous.service
switching=0
published=0
unit_changed=0
was_active=0
was_enabled=0
enable_attempted=0
runtime_stage=

rollback_on_error() {
    result=$?
    trap - EXIT
    if [ -n "$runtime_stage" ]; then rm -rf -- "$runtime_stage"; fi
    if [ "$result" -ne 0 ]; then
        if [ "$switching" = 1 ]; then
            systemctl stop "$unit_name" || :
            if [ "$enable_attempted" = 1 ] && [ "$was_enabled" = 0 ]; then
                systemctl disable "$unit_name" || :
            fi
            if [ "$published" = 1 ]; then rm -f -- "$live"; fi
            if [ -e "$old_bundle" ] || [ -L "$old_bundle" ]; then mv -T -- "$old_bundle" "$live"; fi
            if [ "$unit_changed" = 1 ]; then
                rm -f -- "$unit"
                if [ -e "$old_unit" ] || [ -L "$old_unit" ]; then
                    cp -a -- "$old_unit" "$unit"
                fi
            fi
            systemctl daemon-reload || :
            systemctl reset-failed "$unit_name" 2>/dev/null || :
            if [ "$was_active" = 1 ]; then systemctl start "$unit_name" || :; fi
        fi
        printf 'Deployment failed. Files retained at %s\n' "$stage" >&2
    fi
    exit "$result"
}
trap rollback_on_error EXIT

tail -c "$archive_bytes" -- "$0" | tar --extract --file=- --directory="$stage" --no-same-owner --no-same-permissions
[ -d "$release" ] && [ ! -L "$release" ] || die "Missing program directory in archive"
(cd "$release" && sha256sum --check --quiet SHA256SUMS)
(cd "$base" && sha256sum --check --quiet "$release/MODEL-SHA256SUMS") ||
    die "Shared models do not match this program release"

runtime_id=$(cat "$release/runtime-id")
case "$runtime_id" in
    ''|*[!a-zA-Z0-9_-]*) die "Invalid runtime ID: $runtime_id" ;;
esac
runtime=$base/runtime/$runtime_id
if [ ! -d "$runtime" ]; then
    [ -n "$runtime_archive" ] || die "Provide --runtime for the first install of $runtime_id"
    [ -f "$runtime_archive" ] || die "Runtime archive not found: $runtime_archive"
    available=$(df -PB1 /data | awk 'NR == 2 { print $4 }')
    [ "$available" -ge 268435456 ] || die "The first runtime install needs 256 MiB free on /data"
    install -d -m 0755 "$base/runtime"
    runtime_stage=$(mktemp -d "$base/runtime/.extract.XXXXXXXX")
    tar -xzf "$runtime_archive" -C "$runtime_stage" --no-same-owner --no-same-permissions
    [ "$(cat "$runtime_stage/$runtime_id/runtime-id")" = "$runtime_id" ] || die "Incompatible runtime archive"
    (cd "$runtime_stage/$runtime_id" && sha256sum --check --quiet SHA256SUMS)
    [ -r "$runtime_stage/$runtime_id/vendor/yaml/__init__.py" ] || die "Runtime is missing PyYAML"
    mv -T -- "$runtime_stage/$runtime_id" "$runtime"
fi
[ "$(cat "$runtime/runtime-id")" = "$runtime_id" ] || die "Incompatible installed runtime"
ln -s -- "$runtime/vendor" "$release/vendor"
ln -s -- "$base/models" "$release/models"
install -m 0644 "$release/$unit_name" "$stage/$unit_name"
install -d -m 0750 -o linaro -g "$(id -gn linaro)" "$release/config" "$release/tmp" "$base/log" "$base/run"
mv -T -- "$release/config.yaml" "$release/config/config.yaml"
ln -s -- config/config.yaml "$release/config.yaml"
chown "linaro:$(id -gn linaro)" "$release/config.yaml"

previous_config=
if [ -f "$live/config.yaml" ]; then previous_config=$live/config.yaml; fi
runuser -u linaro -- env PYTHONPATH="$release/vendor" python3 -B -S -X utf8 - "$release/config.yaml" "$previous_config" "$capture_device" "$playback_device" "$alarm_db" "$input_mode" <<'PY'
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import yaml

path, previous, capture, playback, database, mode = sys.argv[1:]
config_path = Path(path)
packaged_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
previous_text = Path(previous).read_text(encoding="utf-8") if previous else None
config = yaml.safe_load(previous_text) if previous_text is not None else packaged_config
if config.get("schema_version") != 1:
    sys.exit("Unsupported existing voice config schema")
wake_config = config["models"]["kws"]
packaged_wake_config = packaged_config["models"]["kws"]
old_word = "".join(wake_config["wake_word"].split()).replace("，", "").replace(",", "")
new_default = packaged_wake_config["wake_word"]
migrated = bool(previous and old_word == "你好小检" and new_default != old_word)
if migrated:
    wake_config["wake_word"] = new_default

if previous:
    wake_defaults = {
        "token_threshold": wake_config["threshold"],
        **{key: packaged_wake_config[key] for key in (
            "default_suffix_threshold", "min_all_token_score", "suffix_thresholds",
        )},
    }
    for key, value in wake_defaults.items():
        if key not in wake_config:
            wake_config[key] = value
            migrated = True
    if "echo_cancellation" not in config["playback"]:
        config["playback"]["echo_cancellation"] = packaged_config["playback"]["echo_cancellation"]
        migrated = True
    if "volume" not in config["playback"]:
        config["playback"]["volume"] = packaged_config["playback"]["volume"]
        migrated = True
    for key in ("web_host", "web_port"):
        if key not in config:
            config[key] = packaged_config[key]
            migrated = True
    tts = config["models"]["tts"]
    for key in ("backend", "voice_path", "melotts_bmodel"):
        if key not in tts:
            tts[key] = packaged_config["models"]["tts"][key]
            migrated = True
    for key in ("melotts_endpoint", "melotts_container"):
        if key in tts:
            del tts[key]
            migrated = True
if mode:
    config["capture"]["mode"] = mode
effective_mode = config["capture"].get("mode", "alsa")
if effective_mode == "alsa":
    if shutil.which("arecord") is None:
        sys.exit("Missing target dependency for ALSA capture: arecord")
    from ctypes import CDLL

    bundled_portaudio = config_path.parent / "lib/libportaudio.so.2"
    try:
        CDLL(str(bundled_portaudio))
    except OSError as error:
        sys.exit(f"Cannot load bundled PortAudio runtime: {error}")
if effective_mode == "alsa" and not capture and not previous:
    devices = subprocess.check_output(["arecord", "-l"], text=True, errors="replace",
                                      env={**os.environ, "LC_ALL": "C"})
    choices = [f"plughw:CARD={card},DEV={device}" for card, device in
               re.findall(r"^card \d+: (\S+) .*?, device (\d+):", devices, re.MULTILINE)]
    initial = config["capture"]["device"]
    if initial in choices:
        capture = initial
    elif len(choices) == 1:
        capture = choices[0]
    else:
        sys.exit("Set --capture-device to an ALSA PCM name from arecord -L. " +
                 "Detected capture devices: " + ", ".join(choices or ["none"]))
if capture:
    config["capture"]["device"] = capture
if playback:
    config["playback"]["device"] = playback
if database:
    if not Path(database).is_absolute():
        sys.exit("--alarm-db must be an absolute path on the board")
    config["alarms"]["databases"] = [database]
if capture or playback or database or migrated or mode:
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
elif previous_text is not None:
    config_path.write_text(previous_text, encoding="utf-8")
print("Input mode:", effective_mode, flush=True)
if effective_mode == "alsa":
    print("Capture device:", config["capture"]["device"], flush=True)
print("Wake word:", wake_config["wake_word"], flush=True)
PY

runuser -u linaro -- "$release/bin/edge-voice" --ask "现在有什么告警？"

if ! cmp -s -- "$stage/$unit_name" "$unit" && { [ -e "$unit" ] || [ -L "$unit" ]; }; then
    cp -a -- "$unit" "$old_unit"
fi
case "$(systemctl show -p ActiveState --value "$unit_name")" in
    active|activating|reloading) was_active=1 ;;
esac
if [ "$(systemctl is-enabled "$unit_name" 2>/dev/null || :)" = enabled ]; then was_enabled=1; fi
switching=1
if [ "$was_active" = 1 ]; then systemctl stop "$unit_name"; fi
if [ -e "$live" ] || [ -L "$live" ]; then mv -T -- "$live" "$old_bundle"; fi
ln -s -- "$release" "$live"
published=1
if ! cmp -s -- "$stage/$unit_name" "$unit"; then
    unit_changed=1
    install -m 0644 "$stage/$unit_name" "$unit"
    systemctl daemon-reload
fi
systemctl reset-failed "$unit_name" 2>/dev/null || :
systemctl start "$unit_name"
systemctl is-active --quiet "$unit_name"
if [ "$was_enabled" = 0 ]; then
    enable_attempted=1
    systemctl enable "$unit_name"
fi
printf '%s is running and enabled at boot. Logs: %s/log/edge-voice.log\n' "$unit_name" "$base"
exit 0
