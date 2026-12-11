"""Bound the voice service's file logs by both size and age."""

from datetime import datetime, timedelta
from io import TextIOBase
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
from stat import S_IMODE
import sys
from tempfile import mkstemp
from threading import Event, Thread


LOG_RETENTION = timedelta(days=7)
LOG_CLEANUP_INTERVAL = 3600
LOG_BACKUPS = 3
LOG_TIMESTAMP = re.compile(rb"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} ")


class VoiceLogHandler(RotatingFileHandler):
    def __init__(self, path):
        super().__init__(path, maxBytes=2 * 1024 * 1024, backupCount=LOG_BACKUPS, encoding="utf-8")
        self.setFormatter(logging.Formatter("%(asctime)s %(message)s"))

    def prune(self, now=None):
        boundary = (now or datetime.now()) - LOG_RETENTION
        cutoff = boundary.strftime("%Y-%m-%d %H:%M:%S,%f")[:-3].encode("ascii")
        base = Path(self.baseFilename)
        with self.lock:
            self.flush()
            for index in range(self.backupCount + 1):
                path = self.rotation_filename(f"{base}.{index}") if index else base
                self._prune_file(Path(path), cutoff, active=index == 0)

    def _prune_file(self, path, cutoff, *, active):
        try:
            original = path.read_bytes()
        except FileNotFoundError:
            return
        retained = bytearray()
        keep_entry = False
        for line in original.splitlines(keepends=True):
            if LOG_TIMESTAMP.match(line):
                keep_entry = line[:23] >= cutoff
            if keep_entry:
                retained.extend(line)
        if not retained and not active:
            path.unlink()
        elif retained != original:
            descriptor, name = mkstemp(dir=path.parent, prefix=f".{path.name}.")
            temporary = Path(name)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(retained)
                temporary.chmod(S_IMODE(path.stat().st_mode))
                if active and self.stream:
                    self.stream.close()
                    self.stream = None
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


class ServiceLog(TextIOBase):
    encoding = "utf-8"

    def __init__(self, path):
        self.logger = logging.getLogger("edge-voice")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.handler = VoiceLogHandler(path)
        self.logger.addHandler(self.handler)
        self.pending = ""
        self.stop_cleanup = Event()
        self.clean_expired_logs()
        self.cleaner = Thread(target=self.clean_periodically, name="edge-voice-log-cleanup", daemon=True)
        self.cleaner.start()

    def clean_expired_logs(self):
        try:
            self.handler.prune()
        except OSError as error:
            print(f"edge-voice: log cleanup failed: {error}", file=sys.stderr, flush=True)

    def clean_periodically(self):
        while not self.stop_cleanup.wait(LOG_CLEANUP_INTERVAL):
            self.clean_expired_logs()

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

    def close(self):
        if self.closed or not hasattr(self, "cleaner"):
            return
        self.stop_cleanup.set()
        if self.cleaner.is_alive():
            self.cleaner.join()
        super().close()
        self.logger.removeHandler(self.handler)
        self.handler.close()
