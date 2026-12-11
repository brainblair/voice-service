from pathlib import Path
import json
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_voice import load_config, MELOTTS_BMODEL
from voice_web import RestartRequested, VoiceControls, voice_panel


class VoiceWebTest(unittest.TestCase):
    def test_melotts_is_default_and_explicit_cutetts_is_preserved(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            shutil.copyfile(Path(__file__).resolve().parents[1] / "config.yaml", path)
            self.assertEqual("melotts", load_config(path)["models"]["tts"]["backend"])
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            del config["models"]["tts"]["backend"]
            path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
            self.assertEqual("melotts", load_config(path)["models"]["tts"]["backend"])
            config["models"]["tts"]["backend"] = "cutetts"
            path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
            self.assertEqual("cutetts", load_config(path)["models"]["tts"]["backend"])

    def test_melotts_resolves_extracted_bmodel_and_legacy_location(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.yaml"
            shutil.copyfile(Path(__file__).resolve().parents[1] / "config.yaml", path)
            legacy = root / MELOTTS_BMODEL.replace("/service_tts_melotts/", "/service_tts/")
            legacy.parent.mkdir(parents=True)
            legacy.touch()
            self.assertEqual(str(legacy.resolve()), load_config(path)["models"]["tts"]["melotts_bmodel"])
            native = root / MELOTTS_BMODEL
            native.parent.mkdir(parents=True)
            native.touch()
            self.assertEqual(str(native.resolve()), load_config(path)["models"]["tts"]["melotts_bmodel"])

    def test_panel_saves_thresholds_volume_backend_and_queues_wake(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.yaml"
            shutil.copyfile(Path(__file__).resolve().parents[1] / "config.yaml", path)
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            config["models"]["kws"].update(wake_word="你好小亚", suffix_thresholds={"你好小亚": {"亚": 0.03}})
            config["models"]["tts"]["backend"] = "cutetts"
            path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
            log = root / "edge-voice.log"
            log.write_text("voice service ready\n", encoding="utf-8")
            controls = VoiceControls(path, load_config(path), log, load_config)
            controls.bind_wake_vocabulary("你好小亚信")
            controls.status("waiting", backend="cutetts")
            with voice_panel(0, controls, host=load_config(path)["web_host"]) as server:
                self.assertEqual("0.0.0.0", server.server_address[0])
                address = f"http://127.0.0.1:{server.server_port}"

                def query(route, body=None, **headers):
                    request = Request(address + route, data=None if body is None else json.dumps(body).encode(),
                                      headers={"Content-Type": "application/json", **headers})
                    with urlopen(request, timeout=3) as response:
                        return response.read()

                self.assertIn("手动唤醒", query("/").decode())
                with self.assertRaises(HTTPError) as wrong_host:
                    query("/", Host=f"unrelated.example:{server.server_port}")
                self.assertEqual(403, wrong_host.exception.code)
                with self.assertRaises(HTTPError) as wrong_origin:
                    query("/api/wake", {}, Origin="http://unrelated.example")
                self.assertEqual(403, wrong_origin.exception.code)
                self.assertFalse(controls.poll())
                query("/api/wake", {}, Origin=address)
                self.assertTrue(controls.poll())
                self.assertFalse(controls.poll())
                self.assertEqual({"lines": ["voice service ready"]}, json.loads(query("/api/logs")))
                state = json.loads(query("/api/state"))
                self.assertEqual("cutetts", state["active_backend"])
                self.assertEqual(0.4, state["settings"]["volume"])
                settings = {"threshold": 0.8, "token_threshold": 0.7, "required_hits": 3,
                            "wake_word": " 你好，小信 ", "characters": {"信": 0.05},
                            "volume": 0.55, "backend": "melotts"}
                with self.assertRaises(HTTPError) as invalid:
                    query("/api/settings", {**settings, "wake_word": "你好小雨", "characters": {}})
                self.assertEqual(400, invalid.exception.code)
                self.assertIn("雨", json.load(invalid.exception)["error"])
                self.assertFalse(controls.restart_requested.is_set())
                self.assertEqual("你好小亚", load_config(path)["models"]["kws"]["wake_word"])

                saved = json.loads(query("/api/settings", settings, Origin=address))
                self.assertEqual("restarting", saved["phase"])
                self.assertEqual(state["instance_id"], saved["instance_id"])
                self.assertEqual("melotts", saved["settings"]["backend"])
                self.assertEqual("cutetts", saved["active_backend"])
                self.assertEqual("你好小信", saved["settings"]["wake_word"])
                self.assertEqual({"信": 0.05}, saved["settings"]["characters"])
                self.assertEqual({"亚": 0.03}, saved["saved_characters"]["你好小亚"])
                self.assertTrue(path.with_name(path.name + ".previous").is_file())
                new_config = load_config(path)
                self.assertEqual(0.55, new_config["playback"]["volume"])
                self.assertEqual("你好小信", new_config["models"]["kws"]["wake_word"])
                self.assertTrue(controls.restart_requested.wait(1))
                with self.assertRaises(RestartRequested):
                    controls.poll()
                with self.assertRaises(HTTPError) as duplicate:
                    query("/api/settings", settings)
                self.assertEqual(400, duplicate.exception.code)
                restarted = VoiceControls(path, new_config, log, load_config).state()
                self.assertNotEqual(saved["instance_id"], restarted["instance_id"])
                self.assertEqual("melotts", restarted["settings"]["backend"])

    def test_legacy_config_without_volume_defaults_to_40_percent(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            config = yaml.safe_load(Path(__file__).resolve().parents[1].joinpath("config.yaml").read_text(encoding="utf-8"))
            del config["playback"]["volume"]
            path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
            self.assertEqual(0.4, load_config(path)["playback"]["volume"])

    def test_filter_reads_rotated_files_and_new_lines(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "edge-voice.log"
            rotated = log.with_name(log.name + ".1")
            asr = "2026-12-11 13:20:00,010 [ASR] X-ASR loaded"
            tts = "2026-12-11 13:20:00,020 2026-12-11 13:20:00 [CuteTTS] model loaded"
            kws = "[KWS] Window 你=0.01"
            rotated.write_text(asr + "\n" + tts + "\n", encoding="utf-8")
            log.write_text((kws + "\n") * 180, encoding="utf-8")
            controls = VoiceControls(None, None, log, None)
            with voice_panel(0, controls) as server:
                address = f"http://127.0.0.1:{server.server_port}/api/logs"

                def lines(module):
                    with urlopen(f"{address}?module={module}", timeout=3) as response:
                        return json.load(response)["lines"]

                self.assertEqual([kws] * 150, lines("all"))
                self.assertEqual([kws] * 150, lines("kws"))
                self.assertEqual([asr], lines("asr"))
                self.assertEqual([tts], lines("tts"))
                self.assertEqual([], lines("audio"))
                with self.assertRaises(HTTPError) as invalid:
                    lines("invalid")
                self.assertEqual(400, invalid.exception.code)
                rotated.rename(log.with_name(log.name + ".2"))
                log.rename(rotated)
                updated_asr = '[ASR] 识别结果 "现在有什么告警"'
                log.write_text(updated_asr + "\n", encoding="utf-8")
                self.assertEqual([asr, updated_asr], lines("asr"))
                with log.open("a", encoding="utf-8") as stream:
                    stream.write("[Audio] Capture started\n")
                self.assertEqual(["[Audio] Capture started"], lines("audio"))

    def test_conversation_view_pairs_questions_and_replies_in_log_order(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "edge-voice.log"
            log.with_name(log.name + ".1").write_text(
                '2026-12-11 14:18:00,010 [Dialog] {"question":"现在有什么告警","reply":"没有活动告警。"}\n',
                encoding="utf-8",
            )
            log.write_text(
                '[ASR] 识别结果 "孤立的问题"\n'
                '[Dialog] {"question":"不完整"}\n'
                '[Dialog] damaged line\n'
                '2026-12-11 14:19:00,020 [Dialog] {"question":"今天天气怎么样","reply":"未知"}\n',
                encoding="utf-8",
            )
            controls = VoiceControls(None, None, log, None)
            with voice_panel(0, controls) as server:
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/conversations", timeout=3) as response:
                    expected = [
                        {"time": "2026-12-11 14:18:00", "question": "现在有什么告警", "reply": "没有活动告警。"},
                        {"time": "2026-12-11 14:19:00", "question": "今天天气怎么样", "reply": "未知"},
                    ]
                    self.assertEqual({"conversations": expected}, json.load(response))

    def test_save_follows_installed_config_link_and_keeps_model_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stored = root / "config" / "config.yaml"
            stored.parent.mkdir()
            shutil.copyfile(Path(__file__).resolve().parents[1] / "config.yaml", stored)
            path = root / "config.yaml"
            try:
                path.symlink_to(stored.relative_to(root))
            except OSError as error:
                if getattr(error, "winerror", None) == 1314:
                    self.skipTest("creating Windows symlinks requires Developer Mode")
                raise
            config = load_config(path)
            controls = VoiceControls(path, config, None, lambda pending: load_config(pending, relative_to=root))
            settings = controls.state()["settings"]
            controls.save({**settings, "volume": 0.3})
            self.assertTrue(path.is_symlink())
            self.assertTrue(stored.with_name("config.yaml.previous").is_file())
            self.assertEqual(0.3, load_config(path)["playback"]["volume"])
            self.assertEqual(config["models"]["kws"]["project"], controls.configuration["models"]["kws"]["project"])


if __name__ == "__main__":
    unittest.main()
