"""HTTP management panel for the running voice service."""

from collections import deque
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import yaml

from service_log import LOG_BACKUPS
from wake_config import keyword_token_thresholds, normalize_wake_word


LOG_LIMIT = 150
LOG_MODULES = {
    "kws": ("kws", "service_kws/model"),
    "asr": ("asr", "x-asr", "silero vad"),
    "tts": ("tts", "cutetts", "melotts"),
    "dialog": ("dialog",),
    "audio": ("audio", "voice", "aec", "wav"),
    "web": ("web",),
    "system": (),
}
TAG_MODULES = {tag: module for module, tags in LOG_MODULES.items() for tag in tags}
LOG_TAG = re.compile(r"^(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:,\d{3})? )*\[([^\]]+)\]")


class RestartRequested(Exception):
    """A committed settings change needs a new systemd service process."""


class LogTail:
    def __init__(self):
        self.offset = 0
        self.lines = {module: deque(maxlen=LOG_LIMIT) for module in ("all", *LOG_MODULES)}

    def update(self, stream):
        stream.seek(self.offset)
        while (raw := stream.readline()).endswith(b"\n"):
            self.offset += len(raw)
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            match = LOG_TAG.match(line)
            module = TAG_MODULES.get(match[1].lower(), "system") if match else "system"
            self.lines["all"].append(line)
            self.lines[module].append(line)


class VoiceControls:
    def __init__(self, config_path, config, log_path, validate):
        self.path = config_path
        self.log_path = Path(log_path) if log_path else None
        self.log_lock = Lock()
        self.log_tails = {}
        self.validate = validate
        self.lock = Lock()
        self.configuration = config
        self.instance_id = uuid4().hex
        self.generation = 0
        self.restart_requested = Event()
        self.wake_requested = False
        self.phase = "starting"
        self.backend = None
        self.error = None
        self.wake_vocabulary = None

    def bind_wake_vocabulary(self, characters):
        with self.lock:
            self.wake_vocabulary = frozenset(characters)

    def poll(self):
        with self.lock:
            if self.restart_requested.is_set():
                raise RestartRequested
            wake, self.wake_requested = self.wake_requested, False
            return wake

    def status(self, phase, *, backend=None, error=None):
        with self.lock:
            if self.phase == "restarting":
                return
            self.phase = phase
            if backend is not None:
                self.backend = backend
                self.error = error
            elif error is not None:
                self.error = error

    def state(self):
        with self.lock:
            kws = self.configuration["models"]["kws"]
            tts = self.configuration["models"]["tts"]
            word = normalize_wake_word(kws["wake_word"])
            characters = keyword_token_thresholds(kws, word)
            other_words = kws.get("suffix_thresholds", {}).keys() | kws.get("token_thresholds", {}).keys()
            saved_characters = {}
            for saved in other_words - {word}:
                if not isinstance(saved, str):
                    continue
                try:
                    saved_characters[saved] = keyword_token_thresholds(kws, saved)
                except ValueError:
                    # An invalid inactive entry can be replaced from the panel.
                    continue
            return {"phase": self.phase, "active_backend": self.backend, "error": self.error,
                    "instance_id": self.instance_id, "revision": self.generation, "saved_characters": saved_characters,
                    "settings": {"wake_word": word, "threshold": kws["threshold"],
                                 "token_threshold": kws.get("token_threshold", kws["threshold"]),
                                 "required_hits": kws["required_hits"], "characters": characters,
                                 "volume": self.configuration["playback"]["volume"],
                                 "backend": tts["backend"]}}

    def wake(self):
        with self.lock:
            if self.phase == "starting":
                raise ValueError("服务正在启动")
            if self.phase == "restarting":
                raise ValueError("服务正在重启")
            self.wake_requested = True

    def save(self, settings, *, restart=False):
        expected = {"threshold", "token_threshold", "required_hits", "characters", "volume", "backend"}
        if not isinstance(settings, dict) or settings.keys() - {"wake_word"} != expected:
            raise ValueError("设置字段不完整")
        with self.lock:
            if restart and self.phase in ("starting", "restarting"):
                raise ValueError("请等待服务就绪后再保存")
            original = self.path.read_text(encoding="utf-8")
            raw = yaml.safe_load(original)
            kws = raw["models"]["kws"]
            active_word = normalize_wake_word(self.configuration["models"]["kws"]["wake_word"])
            file_word = normalize_wake_word(kws["wake_word"])
            if file_word != active_word:
                raise ValueError("唤醒词已在配置文件中修改，请重启服务后再在页面编辑")
            word = normalize_wake_word(settings.get("wake_word", active_word))
            if word != active_word:
                if self.wake_vocabulary is None:
                    raise ValueError("唤醒模型正在加载，请稍后再试")
                missing = sorted(set(word) - self.wake_vocabulary)
                if missing:
                    raise ValueError(f"唤醒模型词表不支持这些字：{''.join(missing)}")
            chars = settings["characters"]
            if not isinstance(chars, dict) or any(len(key) != 1 or key not in word for key in chars):
                raise ValueError("单字阈值必须对应当前唤醒词")
            for field in ("threshold", "token_threshold"):
                value = settings[field]
                if type(value) not in (float, int) or not 0 < value <= 1:
                    raise ValueError("唤醒阈值须大于 0 且不超过 1")
                kws[field] = value
            if any(type(value) not in (int, float) or not 0 < value <= 1 for value in chars.values()):
                raise ValueError("单字阈值须大于 0 且不超过 1")
            hits = settings["required_hits"]
            if type(hits) is not int or not 1 <= hits <= 5:
                raise ValueError("连续命中次数须为 1 到 5 的整数")
            kws["wake_word"] = word
            kws["required_hits"] = hits
            kws.setdefault("suffix_thresholds", {}).pop(word, None)
            kws.setdefault("token_thresholds", {})[word] = chars
            raw["playback"]["volume"] = settings["volume"]
            raw["models"]["tts"]["backend"] = settings["backend"]
            validated = self._commit(raw, original)
            self.configuration = validated
            self.generation += 1
            self.error = None
            if restart:
                self.phase = "restarting"
                self.wake_requested = False

    def _commit(self, raw, original):
        path = self.path.resolve(strict=True)
        pending = None
        backup = path.with_name(path.name + ".previous")
        try:
            with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
                pending = Path(stream.name)
                yaml.safe_dump(raw, stream, allow_unicode=True, sort_keys=False)
                stream.flush()
                os.fsync(stream.fileno())
            validated = self.validate(pending)
            if self.path.resolve(strict=True) != path or path.read_text(encoding="utf-8") != original:
                raise ValueError("配置文件已被修改，请刷新后重试")
            with backup.open("w", encoding="utf-8") as stream:
                stream.write(original)
                stream.flush()
                os.fsync(stream.fileno())
            pending.chmod(path.stat().st_mode & 0o777)
            pending.replace(path)
            if os.name == "posix":
                fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            return validated
        finally:
            if pending:
                pending.unlink(missing_ok=True)

    def recent_logs(self, module="all"):
        if module != "all" and module not in LOG_MODULES:
            raise ValueError("未知的日志模块")
        if not self.log_path:
            return []
        with self.log_lock:
            tails = {}
            for index in range(LOG_BACKUPS + 1):
                path = self.log_path.with_name(f"{self.log_path.name}.{index}") if index else self.log_path
                try:
                    with path.open("rb") as stream:
                        stat = os.fstat(stream.fileno())
                        file_id = stat.st_dev, stat.st_ino
                        if file_id in tails:
                            continue
                        tail = self.log_tails.get(file_id)
                        if tail is None or stat.st_size < tail.offset:
                            tail = LogTail()
                        tail.update(stream)
                        tails[file_id] = tail
                except FileNotFoundError:
                    continue
            self.log_tails = tails
            lines = deque(maxlen=LOG_LIMIT)
            for tail in reversed(tails.values()):
                lines.extend(tail.lines[module])
            return list(lines)

    def recent_conversations(self):
        conversations = []
        for line in self.recent_logs("dialog"):
            tag = LOG_TAG.match(line)
            try:
                turn = json.loads(line[tag.end():])
            except json.JSONDecodeError:
                continue
            if not isinstance(turn, dict):
                continue
            question, reply = turn.get("question"), turn.get("reply")
            if isinstance(question, str) and isinstance(reply, str) and question and reply:
                timestamp = "" if line.startswith("[") else line[:19]
                conversations.append({"time": timestamp, "question": question, "reply": reply})
        return conversations


class PanelHandler(BaseHTTPRequestHandler):
    def log_message(self, _format, *args):
        pass

    def respond(self, status, data, content_type="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def trusted_host(self):
        address, port = self.connection.getsockname()
        names = (address, "localhost") if address.startswith("127.") else (address,)
        host = self.headers.get("Host")
        return host in {f"{name}:{port}" for name in names} or (port == 80 and host in names)

    def do_GET(self):
        if not self.trusted_host():
            return self.respond(HTTPStatus.FORBIDDEN, {"error": "请使用板卡 IP 和网页端口打开"})
        if self.path == "/":
            return self.respond(HTTPStatus.OK, self.server.page, "text/html; charset=utf-8")
        if self.path == "/api/state":
            return self.respond(HTTPStatus.OK, self.server.controls.state())
        route = urlsplit(self.path)
        if route.path in ("/api/logs", "/api/conversations"):
            try:
                if route.path == "/api/conversations":
                    return self.respond(HTTPStatus.OK, {"conversations": self.server.controls.recent_conversations()})
                module, = parse_qs(route.query, keep_blank_values=True).get("module", ["all"])
                return self.respond(HTTPStatus.OK, {"lines": self.server.controls.recent_logs(module)})
            except ValueError as error:
                return self.respond(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except OSError as error:
                return self.respond(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})
        return self.respond(HTTPStatus.NOT_FOUND, {"error": "页面不存在"})

    def do_POST(self):
        if not self.trusted_host():
            return self.respond(HTTPStatus.FORBIDDEN, {"error": "请求来源无效"})
        host = self.headers["Host"]
        if self.server.server_port == 80:
            host = host.removesuffix(":80")
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{host}":
            return self.respond(HTTPStatus.FORBIDDEN, {"error": "请求来源无效"})
        if self.headers.get_content_type() != "application/json":
            return self.respond(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "请使用 JSON"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("请求大小无效")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/api/settings":
                controls = self.server.controls
                controls.save(payload, restart=True)
                try:
                    return self.respond(HTTPStatus.OK, controls.state())
                finally:
                    controls.restart_requested.set()
            elif self.path == "/api/wake":
                self.server.controls.wake()
            else:
                return self.respond(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})
            return self.respond(HTTPStatus.OK, self.server.controls.state())
        except (ValueError, TypeError, KeyError, yaml.YAMLError) as error:
            return self.respond(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except OSError as error:
            return self.respond(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})


@contextmanager
def voice_panel(port, controls, *, host="127.0.0.1"):
    with ThreadingHTTPServer((host, port), PanelHandler) as server:
        server.controls = controls
        server.page = Path(__file__).with_name("voice_panel.html").read_bytes()
        thread = Thread(target=server.serve_forever, name="edge-voice-web", daemon=True)
        thread.start()
        print(f"[Web] Control panel listening on {host}:{server.server_port}", flush=True)
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
