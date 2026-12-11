#!/usr/bin/env python3
"""Build a single-file BM1688 installer containing an existing release tar."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    header = Path(__file__).with_name("install-bm1688.sh").read_text(encoding="utf-8")
    with tarfile.open(args.archive) as archive:
        for filename in ("config.yaml", "dialog_router.py", "edge-voice.service", "bin/edge-voice", "bin/edge-voice-dialog",
                         "lib/libportaudio.so.2", "MODEL-SHA256SUMS", "runtime-id"):
            archive.getmember(f"edge-voice-bm1688/{filename}")
        unit = archive.extractfile("edge-voice-bm1688/edge-voice.service").read()
        if b"Type=notify" not in unit:
            parser.error("the installer requires a release with readiness notification")
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.archive.open("rb") as source, TemporaryDirectory(dir=args.output.parent) as stage:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        size = source.tell()
        source.seek(0)
        header = header.replace("@ARCHIVE_BYTES@", str(size)).replace("@ARCHIVE_SHA256@", digest.hexdigest())
        temporary = Path(stage) / args.output.name
        with temporary.open("wb") as output:
            output.write(header.encode("utf-8").rstrip(b"\n") + b"\n")
            shutil.copyfileobj(source, output, 1024 * 1024)
        temporary.rename(args.output)
    print(f"{args.output} ({args.output.stat().st_size / (1024 * 1024):.1f} MiB)")


if __name__ == "__main__":
    main()
