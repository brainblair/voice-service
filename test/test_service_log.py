"""Check that file rotation and age-based cleanup can coexist."""

from datetime import datetime
from io import StringIO
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import service_log
import edge_voice


class ServiceLogTest(unittest.TestCase):
    def test_service_failure_is_visible_in_both_file_and_stderr(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "edge-voice.log"
            error = StringIO()
            with (patch.dict(os.environ, {"EDGE_VOICE_LOG": str(path)}),
                  patch("sys.argv", ["edge-voice", "--dialog", "edge-voice-dialog"]),
                  patch("sys.stderr", error),
                  patch.object(edge_voice, "load_config", side_effect=RuntimeError("ALSA playback timed out"))):
                self.assertEqual(1, edge_voice.main())

            message = "edge-voice: ALSA playback timed out"
            self.assertIn(message, path.read_text(encoding="utf-8"))
            self.assertIn(message, error.getvalue())

    def test_prune_keeps_recent_records_and_reopens_the_current_log(self):
        now = datetime(2026, 12, 11, 12)
        old = b"2026-12-04 11:59:59,999 expired\n"
        recent = b"2026-12-04 12:00:00,000 on the boundary\n"
        newer = b"2026-12-07 00:00:00,000 within the week\n"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "edge-voice.log"
            path.write_bytes(old + recent + newer)
            expired = path.with_suffix(".log.1")
            expired.write_bytes(old)
            mixed = path.with_suffix(".log.2")
            mixed.write_bytes(old + recent)
            unrelated = path.with_name("other-service.log")
            unrelated.write_bytes(old)
            handler = service_log.VoiceLogHandler(path)
            try:
                handler.prune(now)
                self.assertEqual(recent + newer, path.read_bytes())
                self.assertFalse(expired.exists())
                self.assertEqual(recent, mixed.read_bytes())
                self.assertEqual(old, unrelated.read_bytes())

                record = logging.LogRecord("edge-voice", logging.INFO, __file__, 1, "appended", (), None)
                handler.handle(record)
                self.assertTrue(path.read_bytes().splitlines()[-1].endswith(b" appended"))
            finally:
                handler.close()

    def test_cleanup_runs_when_no_new_log_is_written(self):
        cleaned = Event()
        calls = []

        def prune():
            calls.append(None)
            if len(calls) == 2:
                cleaned.set()

        with (TemporaryDirectory() as directory,
              patch.object(service_log.VoiceLogHandler, "prune", side_effect=prune),
              patch.object(service_log, "LOG_CLEANUP_INTERVAL", 0.01)):
            with service_log.ServiceLog(Path(directory) / "edge-voice.log") as output:
                self.assertTrue(cleaned.wait(2))
            self.assertFalse(output.cleaner.is_alive())


if __name__ == "__main__":
    unittest.main()
