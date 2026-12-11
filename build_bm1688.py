#!/usr/bin/env python3
"""Cross-build the native dialogue executable or Athena library for Ubuntu ARM64."""

import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


APP = Path(__file__).resolve().parent
CORE = APP.parent / "alarm-service"
# Match the shared edge_alarm_core target without changing its build configuration.
CORE_SOURCES = (
    "json.cpp", "config.cpp", "config_io.cpp", "store.cpp", "alarm_push.cpp",
    "alarm_v13.cpp", "collectors.cpp", "alarm_simulator.cpp", "backlog.cpp",
    "status_query.cpp", "reboot.cpp",
)
TARGET = ["-target", "aarch64-linux-gnu.2.35", "-mcpu=cortex_a53", "-O2"]


def check_build(zig, output):
    if output.exists():
        raise FileExistsError(output)
    version = subprocess.check_output([str(zig), "version"], text=True).strip()
    if version != "0.13.0":
        raise ValueError(f"expected Zig 0.13.0, found {version}")


def build(zig, sqlite_dir, output):
    check_build(zig, output)
    header = (sqlite_dir / "sqlite3.h").read_text(encoding="utf-8")
    if not re.search(r"^#define SQLITE_VERSION_NUMBER\s+3037002$", header, re.MULTILINE):
        raise ValueError("expected SQLite amalgamation 3.37.2")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="edge-voice-arm64-", dir=output.parent) as temp:
        sqlite_obj = Path(temp) / "sqlite3.o"
        executable = Path(temp) / "edge-voice-dialog"
        subprocess.run([str(zig), "cc", *TARGET, "-DSQLITE_OMIT_LOAD_EXTENSION", "-DSQLITE_ENABLE_JSON1", "-c",
                        str(sqlite_dir / "sqlite3.c"), "-o", str(sqlite_obj)], check=True)
        subprocess.run([str(zig), "c++", *TARGET, "-std=c++17", "-I", str(CORE), "-I", str(sqlite_dir),
                        str(APP / "dialog.cpp"), *(str(CORE / name) for name in CORE_SOURCES),
                        str(sqlite_obj), "-pthread", "-o", str(executable)], check=True)
        executable.rename(output)


def build_athena(zig, athena_dir, output):
    check_build(zig, output)
    source = athena_dir / "athena_signal"
    kernels = sorted((source / "kernels").rglob("*.c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="edge-voice-aec-arm64-", dir=output.parent) as temp:
        library = Path(temp) / "libathena_aec.so"
        subprocess.run([str(zig), "cc", *TARGET, "-shared", "-fPIC", "-std=gnu99",
                        str(source / "dios_signal_streaming.c"), *(str(path) for path in kernels),
                        "-lm", "-o", str(library)], check=True)
        library.rename(output)


def build_portaudio(zig, source, alsa_headers, output):
    check_build(zig, output)
    if not (alsa_headers / "alsa/asoundlib.h").is_file():
        raise ValueError("--alsa-headers must contain alsa/asoundlib.h")
    common = sorted((source / "src/common").glob("pa_*.c"))
    sources = [*common, source / "src/os/unix/pa_unix_hostapis.c",
               source / "src/os/unix/pa_unix_util.c", source / "src/hostapi/alsa/pa_linux_alsa.c"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="edge-voice-portaudio-arm64-", dir=output.parent) as temp:
        library = Path(temp) / "libportaudio.so.2"
        subprocess.run([str(zig), "cc", *TARGET, "-shared", "-fPIC", "-std=gnu11", "-D_GNU_SOURCE",
                        "-DPA_USE_ALSA", "-DPA_ALSA_DYNAMIC", '-DPA_ALSA_PATHNAME="libasound.so.2"',
                        "-DPA_LITTLE_ENDIAN", "-DHAVE_CLOCK_GETTIME", "-DHAVE_NANOSLEEP",
                        "-I", str(source / "include"), "-I", str(source / "src/common"),
                        "-I", str(source / "src/os/unix"), "-I", str(alsa_headers),
                        *(str(path) for path in sources), "-pthread", "-ldl", "-lm",
                        "-Wl,-z,defs", "-Wl,-soname,libportaudio.so.2", "-o", str(library)], check=True)
        library.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--sqlite-dir", type=Path, help="build the dialogue executable")
    sources.add_argument("--athena-dir", type=Path, help="build the Athena AEC library")
    sources.add_argument("--portaudio-dir", type=Path, help="build the PortAudio 19.7.0 output library")
    parser.add_argument("--alsa-headers", type=Path, help="include directory extracted from Ubuntu Jammy libasound2-dev")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.alsa_headers) != bool(args.portaudio_dir):
        parser.error("--portaudio-dir requires --alsa-headers")
    try:
        if args.portaudio_dir:
            build_portaudio(args.zig.resolve(), args.portaudio_dir.resolve(), args.alsa_headers.resolve(), args.output.resolve())
        elif args.athena_dir:
            build_athena(args.zig.resolve(), args.athena_dir.resolve(), args.output.resolve())
        else:
            build(args.zig.resolve(), args.sqlite_dir.resolve(), args.output.resolve())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"build-bm1688: {error}\n")
