#!/usr/bin/env python3
"""Assemble an offline BM1688 voice tarball from the local model projects."""

import argparse
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import tarfile
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


APP = Path(__file__).resolve().parent
KWS = "service_kws_v2"
ASR = "service_asr"
TTS = "service_tts_cutetts_bm1688"
KWS_ASSETS = "speech_sanm_kws_phone-xiaoyun-commands-online"
ASR_ASSETS = "models/CV186AH/x_asr"
TTS_MODELS = "models/CV186AH/cutetts_distill_cv186x_v7_stream"
TTS_TOKENIZER = "models/CuteTTS-distill/tokenizer"
RELEASE = "0.1.16"
RUNTIME = "cpython310-v1"
BACKENDS = {
    KWS: ("model.py",),
    ASR: ("asr/x_asr_model.py", "asr/x_asr_cpu.py"),
    TTS: ("cutetts_model.py", "cutetts_bmodel_runtime.py", "cutetts_pronunciation.py"),
}


def arm64_elf(source):
    with source.open("rb") as stream:
        header = stream.read(20)
    return header[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<H", header, 18)[0] == 183


def model_files(projects):
    selections = {
        KWS: ["nihao_xiaojian_int8_bm1688.bmodel"] + [
            f"{KWS_ASSETS}/{name}" for name in (
                "inference_sanm_6e_320_256_fdim40_t2602_online.yaml",
                "am.mvn.dim40_l3r3", "tokens_2602.txt",
            )
        ],
        ASR: [
            f"{ASR_ASSETS}/{name}" for name in (
                "encoder_front.bmodel", "encoder_back.bmodel", "decoder.bmodel",
                "joiner.bmodel", "tokens.txt", "x_asr_bmrt.so", "cpu/silero_vad.onnx",
            )
        ],
        TTS: [
            f"{TTS_MODELS}/{name}" for name in ("cutetts_cv186x_bf16.bmodel", "metadata.json")
        ] + [
            f"{TTS_TOKENIZER}/{name}" for name in (
                "tokenizer.model", "added_tokens.json", "special_tokens_map.json", "tokenizer_config.json",
            )
        ],
    }
    for project, names in selections.items():
        for name in names:
            yield projects / project / name, f"models/{project}/{name}"


def wheel_files(projects):
    roots = [projects / TTS / "vendor/wheelhouse", projects / ASR / "vendor/x_asr"]
    for package in (APP / "bm1688-requirements.txt").read_text().splitlines():
        name, version = package.lower().replace("-", "_").split("==")
        matches = sorted(path for root in roots for path in root.glob("*.whl")
                         if path.name.lower().startswith(f"{name}-{version}-")
                         and ("aarch64" in path.name or path.name.endswith("-none-any.whl")))
        if len(matches) != 1:
            raise ValueError(f"expected one ARM64 or universal wheel for {package}, found {len(matches)}")
        yield matches[0]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Bundle:
    def __init__(self, archive, prefix):
        self.archive = archive
        self.prefix = prefix
        self.checksums = {}

    def add_stream(self, name, stream, size, executable=False):
        if name in self.checksums:
            raise ValueError(f"duplicate bundle entry: {name}")
        digest = hashlib.sha256()

        class HashingReader:
            def read(self, length):
                data = stream.read(length)
                digest.update(data)
                return data

        info = tarfile.TarInfo(f"{self.prefix}/{name}")
        info.size = size
        info.mode = 0o755 if executable else 0o644
        self.archive.addfile(info, HashingReader())
        self.checksums[name] = digest.hexdigest()

    def add_file(self, source, name, executable=False):
        with source.open("rb") as stream:
            self.add_stream(name, stream, source.stat().st_size, executable)

    def add_text(self, name, text):
        data = text.encode("utf-8")
        self.add_stream(name, io.BytesIO(data), len(data))

    def add_checksums(self):
        self.add_text("SHA256SUMS", "".join(f"{digest}  {name}\n" for name, digest in self.checksums.items()))

    def add_wheel(self, source):
        with ZipFile(source) as wheel:
            for member in wheel.infolist():
                if member.is_dir():
                    continue
                path = PurePosixPath(member.filename)
                if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                        or path.parts[0].endswith(".data") or path.suffix == ".pth"):
                    raise ValueError(f"unsupported wheel entry in {source.name}: {member.filename}")
                with wheel.open(member) as stream:
                    self.add_stream(f"vendor/{path.as_posix()}", stream, member.file_size)

    def add_sophon_runtime(self, source):
        with tarfile.open(source, "r:gz") as runtime:
            for member in runtime:
                path = PurePosixPath(member.name)
                if (not member.isfile() or path.is_absolute() or ".." in path.parts
                        or "__pycache__" in path.parts or path.name == "direct_url.json"):
                    continue
                if not re.fullmatch(r"(sophon|SILK2|logbook|.+\.dist-info)", path.parts[0], re.IGNORECASE):
                    continue
                with runtime.extractfile(member) as stream:
                    self.add_stream(f"vendor/{path.as_posix()}", stream, member.size)


def build_bundle(projects, kind, dialog, launcher, output):
    if output.exists():
        raise FileExistsError(f"bundle output already exists: {output}")
    if kind == "program" and not all(path and arm64_elf(path) for path in (dialog, launcher)):
        raise ValueError("--dialog and --launcher must point to Linux ARM64 ELF executables")
    prefix = {"program": "edge-voice-bm1688", "runtime": RUNTIME, "models": "edge-voice-assets"}[kind]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        temp = stack.enter_context(NamedTemporaryFile(dir=output.parent, suffix=".partial", delete=False))
        temp_path = Path(temp.name)
        stack.callback(temp_path.unlink, missing_ok=True)
        with tarfile.open(fileobj=temp, mode="w|gz" if kind == "runtime" else "w|") as archive:
            bundle = Bundle(archive, prefix)
            if kind == "runtime":
                for wheel in wheel_files(projects):
                    bundle.add_wheel(wheel)
                bundle.add_sophon_runtime(projects / TTS / "vendor/sophon_bm1688.tar.gz")
                bundle.add_text("runtime-id", RUNTIME + "\n")
            elif kind == "models":
                for source, name in model_files(projects):
                    bundle.add_file(source, name)
            else:
                for name in ("edge_voice.py", "dialog_router.py", "bm1688_audio.py", "wav_input.py",
                             "config.yaml", "README.md", "edge-voice.service"):
                    bundle.add_file(APP / name, name)
                for project, files in BACKENDS.items():
                    for name in files:
                        bundle.add_file(projects / project / name, f"backends/{project}/{name}")
                bundle.add_file(launcher, "bin/edge-voice", executable=True)
                bundle.add_file(dialog, "bin/edge-voice-dialog", executable=True)
                bundle.add_text("MODEL-SHA256SUMS", "".join(
                    f"{file_sha256(source)}  {name}\n" for source, name in model_files(projects)
                ))
                bundle.add_text("runtime-id", RUNTIME + "\n")
                bundle.add_text("manifest.json", json.dumps({
                    "schema_version": 1, "version": RELEASE, "target": "linux/arm64",
                    "target_soc": "BM1688", "python": "3.10", "runtime": RUNTIME,
                    "tts": "cutetts", "contains_model_weights": False,
                    "contains_alarm_databases": False,
                }, ensure_ascii=False, indent=2) + "\n")
            bundle.add_checksums()
        temp.close()
        temp_path.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-root", type=Path, required=True)
    parser.add_argument("--kind", choices=("program", "runtime", "models"), default="program")
    parser.add_argument("--dialog", type=Path, help="cross-built ARM64 dialogue executable")
    parser.add_argument("--launcher", type=Path, help="cross-built ARM64 voice launcher")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        build_bundle(args.projects_root, args.kind, args.dialog, args.launcher, args.output)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"package-bm1688: {error}\n")
    print(f"{args.output} ({args.output.stat().st_size / (1024 * 1024):.1f} MiB)")
