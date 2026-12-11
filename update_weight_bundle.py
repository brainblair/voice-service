#!/usr/bin/env python3
"""Add the verified BM1688 MeloTTS weight to the existing weight carrier."""

import argparse
import hashlib
import io
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory


PREFIX = "edge-voice-bm1688/"
MELO = "models/service_tts/models/BM1688/melotts/vits-melo-tts_cv186ah_f16.bmodel"
SUMS = PREFIX + "SHA256SUMS"


def update(source, model, output):
    if output.exists():
        raise FileExistsError(output)
    with source.open("rb") as stream, model.open("rb") as melo, TemporaryDirectory(dir=output.parent) as work:
        head = stream.read(65536)
        size_match = re.search(rb"(?m)^archive_bytes=(\d+)$", head)
        digest_match = re.search(rb"(?m)^archive_sha256=([0-9a-f]{64})$", head)
        if not size_match or not digest_match or melo.read(4) != b"\xee\xaaU\xff":
            raise ValueError("expected a voice installer and a Sophon BModel")
        offset = source.stat().st_size - int(size_match[1])
        if not 0 < offset <= len(head):
            raise ValueError("invalid voice installer payload offset")
        stream.seek(offset)
        if hashlib.file_digest(stream, "sha256").hexdigest().encode("ascii") != digest_match[1]:
            raise ValueError("original installer payload checksum mismatch")
        stream.seek(offset)
        melo.seek(0)
        weight_hash = hashlib.file_digest(melo, "sha256").hexdigest()
        melo.seek(0)
        payload = Path(work) / "payload.tar"
        checksums = None
        with tarfile.open(fileobj=stream, mode="r|") as old, tarfile.open(payload, "w|") as new:
            for member in old:
                if member.name == SUMS:
                    checksums = old.extractfile(member).read().decode("utf-8").splitlines()
                elif member.name != PREFIX + MELO:
                    new.addfile(member, old.extractfile(member) if member.isfile() else None)
            if checksums is None:
                raise ValueError("original installer has no checksum manifest")
            info = tarfile.TarInfo(PREFIX + MELO)
            info.size = model.stat().st_size
            info.mode = 0o644
            new.addfile(info, melo)
            lines = [line for line in checksums if line.split(maxsplit=1)[-1] != MELO]
            manifest = ("\n".join([*lines, f"{weight_hash}  {MELO}"]) + "\n").encode("utf-8")
            info = tarfile.TarInfo(SUMS)
            info.size = len(manifest)
            new.addfile(info, io.BytesIO(manifest))
        with payload.open("rb") as archive:
            checksum = hashlib.file_digest(archive, "sha256").hexdigest().encode("ascii")
            archive.seek(0)
            header = re.sub(rb"(?m)^(archive_bytes=)\d+$", lambda m: m[1] + str(payload.stat().st_size).encode(), head[:offset])
            header = re.sub(rb"(?m)^(archive_sha256=)[0-9a-f]{64}$", lambda m: m[1] + checksum, header)
            staged = Path(work) / output.name
            with staged.open("wb") as installer:
                installer.write(header)
                shutil.copyfileobj(archive, installer, 1024 * 1024)
            staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("melotts_bmodel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    update(args.source, args.melotts_bmodel, args.output)
