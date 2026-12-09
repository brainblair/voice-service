#!/usr/bin/env python3
"""R11/R12 native voice launcher and text demonstration."""

import argparse
from contextlib import closing
from io import TextIOBase
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import yaml
import wav_input
from dialog_router import resolve_dialog


class ServiceLog(TextIOBase):
    encoding = "utf-8"

    def __init__(self, path):
        self.logger = logging.getLogger("edge-voice")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        handler = RotatingFileHandler(path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.logger.addHandler(handler)
        self.pending = ""

    def write(self, text):
        *lines, self.pending = (self.pending + text).split("\n")
        for line in lines:
            if line:
                self.logger.info("%s", line)
        return len(text)

    def flush(self):
        if self.pending:
            self.logger.info("%s", self.pending)
            self.pending = ""


def load_config(path):
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("unsupported schema_version")
    capture = config["capture"]
    if capture.get("mode", "alsa") not in ("alsa", "wav"):
        raise ValueError("capture.mode must be alsa or wav")
    if capture["sample_rate_hz"] != 16000 or capture["format"] != "S16_LE":
        raise ValueError("capture requires 16000 Hz S16_LE")
    if type(capture["channels"]) is not int or not 1 <= capture["channels"] <= 8:
        raise ValueError("capture.channels must be between 1 and 8")
    if type(capture["mic_channel"]) is not int or not 0 <= capture["mic_channel"] < capture["channels"]:
        raise ValueError("capture.mic_channel is outside the configured channels")
    for endpoint in (capture, config["playback"]):
        if not isinstance(endpoint["device"], str) or not endpoint["device"].strip():
            raise ValueError("an ALSA device must be configured")
    timeout = config["conversation"]["listen_timeout_seconds"]
    if type(timeout) not in (int, float) or not 1 <= timeout <= 60:
        raise ValueError("listen_timeout_seconds must be between 1 and 60")
    alarms = config["alarms"]
    databases = alarms["databases"]
    if not isinstance(databases, list) or not databases or not all(isinstance(d, str) and d for d in databases):
        raise ValueError("alarms.databases must contain at least one database path")
    resolved = [str((path.parent / name).resolve()) for name in databases]
    if len(set(resolved)) != len(resolved):
        raise ValueError("alarms.databases contains a duplicate path")
    alarms["databases"] = resolved
    for part in config["models"].values():
        part["project"] = str((path.parent / part["project"]).resolve())
    if not isinstance(alarms.get("rule_titles", {}), dict) or not all(
        isinstance(rule, str) and isinstance(title, str)
        for rule, title in alarms.get("rule_titles", {}).items()
    ):
        raise ValueError("alarms.rule_titles must map strings to strings")
    return config


def answer(dialog, alarms, transcript):
    return resolve_dialog(dialog, alarms, transcript).reply


def write_demo_fixture(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE edge_alarm_event (
                event_id TEXT PRIMARY KEY, status TEXT, rule_id TEXT,
                object_id TEXT, level INTEGER, first_ms INTEGER, category TEXT
            )
        """)
        db.executemany("INSERT INTO edge_alarm_event VALUES (?, ?, ?, ?, ?, ?, 'system_resource')", [
            ("simulation-1", "active", "temperature", "模拟设备", 3, 1000),
            ("simulation-2", "recovered", "disk", "/data", 2, 800),
        ])


def run_demo(dialog, config):
    with TemporaryDirectory(prefix="edge-voice-demo-") as tmp:
        fixture = Path(tmp) / "simulation.sqlite3"
        write_demo_fixture(fixture)
        alarms = {**config["alarms"], "databases": [str(fixture)]}
        deadline = 0.0
        print("模拟模式：输入 :wake 唤醒，输入 :recover 解除模拟告警，输入 :quit 退出。", flush=True)
        for raw in sys.stdin:
            text = raw.strip()
            if text == ":quit":
                break
            if text == ":wake":
                deadline = monotonic() + config["conversation"]["listen_timeout_seconds"]
                print("已唤醒，请提问。", flush=True)
                continue
            if text == ":recover":
                with closing(sqlite3.connect(fixture)) as db, db:
                    db.execute("UPDATE edge_alarm_event SET status='recovered' WHERE status='active'")
                print("模拟告警已解除。", flush=True)
                continue
            if not text:
                continue
            if monotonic() > deadline:
                print("等待唤醒，请输入 :wake。", flush=True)
                continue
            print(f"播报文本：{answer(dialog, alarms, text)}", flush=True)
            deadline = monotonic() + config["conversation"]["listen_timeout_seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dialog", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="simulate KWS/ASR and use a temporary alarm database")
    modes.add_argument("--ask", metavar="QUESTION", help="query configured real alarm databases without audio")
    modes.add_argument("--check-models", action="store_true", help="load the native models without opening ALSA")
    modes.add_argument("--send-wav", metavar="WAKE_WAV", type=Path, help="send a wake WAV to the running service")
    parser.add_argument("--question-wav", type=Path, help="send a question after wake in the same request")
    parser.add_argument("--output", type=Path, help="save the synthesized reply WAV")
    parser.add_argument("--socket", type=Path, default=wav_input.DEFAULT_SOCKET, help="local WAV socket path")
    parser.add_argument("--alarm-db", type=Path, action="append", help="override the configured alarm databases")
    args = parser.parse_args()
    if args.demo and args.alarm_db:
        parser.error("--alarm-db cannot be used with --demo")
    if args.send_wav is None and (args.question_wav or args.output):
        parser.error("--question-wav and --output require --send-wav")
    if args.output and not args.question_wav:
        parser.error("--output requires --question-wav")
    try:
        if args.send_wav is not None:
            return wav_input.send_wav(args.socket, args.send_wav, args.question_wav, args.output)
        log_path = os.getenv("EDGE_VOICE_LOG")
        if log_path and not (args.ask is not None or args.demo or args.check_models):
            sys.stdout = ServiceLog(log_path)
        config = load_config(args.config.resolve())
        dialog = args.dialog.resolve(strict=True)
        if args.alarm_db:
            paths = [str(path.resolve()) for path in args.alarm_db]
            if len(set(paths)) != len(paths):
                raise ValueError("--alarm-db contains a duplicate path")
            config["alarms"]["databases"] = paths
        if args.demo:
            run_demo(dialog, config)
        elif args.ask is not None:
            print(answer(dialog, config["alarms"], args.ask), flush=True)
        else:
            if sys.platform != "linux":
                raise RuntimeError("native audio mode requires Linux ALSA on the BM1688 target")
            from bm1688_audio import load_models, run_audio

            if args.check_models:
                load_models(config)
                print("KWS, X-ASR and TTS models loaded", flush=True)
            else:
                def respond(text):
                    return resolve_dialog(dialog, config["alarms"], text)

                if config["capture"].get("mode", "alsa") == "wav":
                    wav_input.serve(config, respond, args.socket)
                else:
                    run_audio(config, lambda text: respond(text).reply)
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        print(f"edge-voice: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
