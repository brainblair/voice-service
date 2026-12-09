"""Regression for R11/R12 activity states and the refusal wording."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from dialog_router import resolve_dialog


BINARY = Path(sys.argv.pop(1))


class VoiceDialogTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "voice.sqlite3"
        self.missing = Path(tmp.name) / "missing.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE edge_alarm_event(event_id, status, rule_id, object_id, level, first_ms, category)")
            db.executemany("INSERT INTO edge_alarm_event VALUES (?, ?, ?, ?, ?, ?, 'system_resource')", [
                ("e1", "active", "water.leak", "设备一", 3, 100),
                ("e2", "active", "temperature", "设备二", 1, 200),
                ("e3", "recovered", "disk", "设备三", 2, 300),
                ("e4", "observed", "restart", "设备四", 2, 400),
            ])

    def ask(self, text, *paths):
        request = {
            "text": text,
            "databases": [str(path) for path in paths],
            "rule_titles": {"water.leak": "漏水告警", "temperature": "温度越限", "disk": "磁盘越限"},
        }
        result = subprocess.run([BINARY], input=json.dumps(request) + "\n", capture_output=True,
                                encoding="utf-8", check=True)
        return result.stdout.strip()

    def test_active_only_order_and_recovery(self):
        spoken = self.ask("请问，现在还有哪些报警？", self.path)
        self.assertIn("有2条活动告警", spoken)
        self.assertIn("漏水告警", spoken)
        self.assertLess(spoken.index("漏水告警"), spoken.index("温度越限"))
        self.assertNotIn("设备三", spoken)
        self.assertNotIn("设备四", spoken)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE edge_alarm_event SET status='recovered' WHERE status='active'")
        self.assertEqual("当前无活动告警", self.ask("查询当前告警", self.path))

    def test_other_questions_have_exact_fixed_answer(self):
        for question in ("昨天有什么告警？", "已经解除哪些报警？", "告警是什么意思？", "现在气温多少？"):
            with self.subTest(question=question):
                self.assertEqual("未知", self.ask(question, self.missing))

    def test_unavailable_source_is_not_reported_as_normal(self):
        self.assertEqual("当前告警状态暂时无法确认", self.ask("现在有告警吗", self.missing))
        self.assertFalse(self.missing.exists())
        spoken = self.ask("当前有告警吗", self.path, self.missing)
        self.assertIn("部分告警状态暂时无法确认", spoken)
        self.assertIn("漏水告警", spoken)

    def test_alarm_intent_survives_an_unavailable_database(self):
        result = resolve_dialog(BINARY, {"databases": [str(self.missing)]}, "请问，系统有几条报警？")
        self.assertEqual("current_alarms", result.intent)
        self.assertEqual("当前告警状态暂时无法确认", result.reply)
        self.assertFalse(self.missing.exists())

    def test_unknown_intent_is_structured_and_preserves_the_existing_reply(self):
        result = resolve_dialog(BINARY, {"databases": []}, "你叫什么名字？")
        self.assertEqual("unknown", result.intent)
        self.assertEqual("未知", result.reply)


if __name__ == "__main__":
    unittest.main()
