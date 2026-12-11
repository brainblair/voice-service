#!/usr/bin/env python3
"""R11/R12 native voice launcher and text demonstration."""

import argparse
from contextlib import closing
from ipaddress import IPv4Address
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
from service_log import ServiceLog
from voice_web import RestartRequested, VoiceControls, voice_panel


MELOTTS_BMODEL = "models/service_tts_melotts/models/BM1688/melotts/vits-melo-tts_cv186ah_f16.bmodel"
RESTART_FOR_SETTINGS = 75


def load_config(path, *, relative_to=None):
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
    if not isinstance(capture["device"], str) or not capture["device"].strip():
        raise ValueError("an ALSA capture device must be configured")
    playback_device = config["playback"].setdefault("device", "default")
    if not isinstance(playback_device, str) or not playback_device.strip():
        raise ValueError("playback.device must name a PortAudio output device or be 'default'")
    volume = config["playback"].setdefault("volume", 0.4)
    if type(volume) not in (int, float) or not 0 <= volume <= 1:
        raise ValueError("playback.volume 必须在 0 到 1 之间")
    host = config.setdefault("web_host", "0.0.0.0")
    if not isinstance(host, str):
        raise ValueError("web_host 必须是 IPv4 地址")
    try:
        IPv4Address(host)
    except ValueError as error:
        raise ValueError("web_host 必须是 IPv4 地址") from error
    port = config.setdefault("web_port", 8765)
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("web_port 必须在 0 到 65535 之间")
    tts = config["models"]["tts"]
    if tts.setdefault("backend", "melotts") not in ("cutetts", "melotts"):
        raise ValueError("TTS 引擎必须是 cutetts 或 melotts")
    if not isinstance(tts.get("voice_path", ""), str):
        raise ValueError("models.tts.voice_path 必须是文件路径")
    melotts = tts.get("melotts_bmodel", MELOTTS_BMODEL)
    if not isinstance(melotts, str) or not melotts.strip():
        raise ValueError("models.tts.melotts_bmodel 必须是 BModel 文件路径")
    echo = config["playback"].setdefault("echo_cancellation", {})
    if not isinstance(echo, dict):
        raise ValueError("playback.echo_cancellation must be a mapping")
    for name, default in {"enabled": True, "reference": "playback", "reference_channel": 1,
                          "reference_delay_ms": 0}.items():
        echo.setdefault(name, default)
    if type(echo["enabled"]) is not bool:
        raise ValueError("playback.echo_cancellation.enabled must be a boolean")
    if echo["reference"] not in ("playback", "capture"):
        raise ValueError("playback.echo_cancellation.reference must be playback or capture")
    delay = echo["reference_delay_ms"]
    if type(delay) is not int or not 0 <= delay <= 500:
        raise ValueError("playback.echo_cancellation.reference_delay_ms must be an integer from 0 to 500")
    if echo["enabled"] and echo["reference"] == "capture" and capture.get("mode", "alsa") == "alsa":
        channel = echo["reference_channel"]
        if type(channel) is not int or not 0 <= channel < capture["channels"] or channel == capture["mic_channel"]:
            raise ValueError("AEC capture reference requires a separate configured input channel")
    timeout = config["conversation"]["listen_timeout_seconds"]
    if type(timeout) not in (int, float) or not 1 <= timeout <= 60:
        raise ValueError("listen_timeout_seconds must be between 1 and 60")
    alarms = config["alarms"]
    databases = alarms["databases"]
    if not isinstance(databases, list) or not databases or not all(isinstance(d, str) and d for d in databases):
        raise ValueError("alarms.databases must contain at least one database path")
    config_dir = path.parent if relative_to is None else relative_to
    melo_path = config_dir / melotts
    if melotts == MELOTTS_BMODEL and not melo_path.is_file():
        # Releases extracted from the legacy installer used the service_tts directory.
        legacy = config_dir / MELOTTS_BMODEL.replace("/service_tts_melotts/", "/service_tts/")
        if legacy.is_file():
            melo_path = legacy
    tts["melotts_bmodel"] = str(melo_path.resolve())
    resolved = [str((config_dir / name).resolve()) for name in databases]
    if len(set(resolved)) != len(resolved):
        raise ValueError("alarms.databases contains a duplicate path")
    alarms["databases"] = resolved
    for part in config["models"].values():
        part["project"] = str((config_dir / part["project"]).resolve())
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
    original_stdout = sys.stdout
    service_log = None
    try:
        if args.send_wav is not None:
            return wav_input.send_wav(args.socket, args.send_wav, args.question_wav, args.output)
        log_path = os.getenv("EDGE_VOICE_LOG")
        if log_path and not (args.ask is not None or args.demo or args.check_models):
            service_log = ServiceLog(log_path)
            sys.stdout = service_log
        config_path = args.config.parent.resolve() / args.config.name
        config = load_config(config_path)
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
                raise RuntimeError("native audio mode requires Linux on the BM1688 target")
            from bm1688_audio import load_models, run_audio

            if args.check_models:
                load_models(config)
                print("KWS, X-ASR and TTS models loaded", flush=True)
            else:
                def respond(text):
                    return resolve_dialog(dialog, config["alarms"], text)

                if config["capture"].get("mode", "alsa") == "wav":
                    wav_input.serve(config, respond, args.socket)
                elif config["web_port"]:
                    controls = VoiceControls(config_path, config, log_path,
                                             lambda staged: load_config(staged, relative_to=config_path.parent))
                    with voice_panel(config["web_port"], controls, host=config["web_host"]):
                        run_audio(config, lambda text: respond(text).reply, controls)
                else:
                    run_audio(config, lambda text: respond(text).reply)
    except RestartRequested:
        print("[Web] Settings saved, restarting edge-voice.service", flush=True)
        return RESTART_FOR_SETTINGS
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        message = f"edge-voice: {exc}"
        print(message, file=sys.stderr, flush=True)
        if service_log is not None:
            print(message, file=service_log, flush=True)
        return 1
    finally:
        if service_log is not None:
            sys.stdout = original_stdout
            service_log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
