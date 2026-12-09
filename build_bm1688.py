#!/usr/bin/env python3
"""Cross-build the native dialogue executable for Ubuntu 22.04 ARM64."""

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


def build(zig, sqlite_dir, output):
    if output.exists():
        raise FileExistsError(output)
    version = subprocess.check_output([str(zig), "version"], text=True).strip()
    if version != "0.13.0":
        raise ValueError(f"expected Zig 0.13.0, found {version}")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", type=Path, required=True)
    parser.add_argument("--sqlite-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.zig.resolve(), args.sqlite_dir.resolve(), args.output.resolve())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"build-bm1688: {error}\n")
