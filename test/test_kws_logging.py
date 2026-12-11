"""Exercise automatic KWS window logging without audio hardware or a TPU."""

from base64 import b64encode
from contextlib import contextmanager, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bm1688_audio as audio
import wav_input


class WakeModel:
    required_audio_samples = 15600

    def __init__(self, hit_windows=(1,)):
        self.debug = {}
        self.hit_windows = hit_windows

    def reset(self):
        self.calls = 0

    def get_last_debug_result(self):
        return self.debug

    def __call__(self, window, is_final):
        self.calls += 1
        if self.calls in self.hit_windows:
            tokens = [{"token": character, "prob": prob}
                      for character, prob in zip("你好小亚", (0.99, 1.0, 0.999, 0.063))]
            self.debug = {"best_candidate": {"score": 0.99, "tokens": tokens}}
            return "你好小亚", 0.99
        if self.calls == 3:
            self.debug = {"reject_reason": "token_threshold", "token_peak_probs": {"亚": 0.02}}
        return "", 0.0


class KwsLoggingTest(unittest.TestCase):
    wake_config = {"wake_word": "你好小亚", "threshold": 0.75, "required_hits": 2}

    def window_logs(self, logs):
        prefix = "[KWS] Window "
        return [line[len(prefix):] for line in logs.splitlines() if line.startswith(prefix)]

    def test_wav_logs_each_decision_without_reusing_old_model_scores(self):
        wav = BytesIO()
        with wave.open(wav, "wb") as clip:
            clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            clip.writeframes(bytes(64000))
        request = {"wake": b64encode(wav.getvalue()).decode("ascii")}
        config = {"models": {"kws": self.wake_config}}
        with redirect_stdout(StringIO()) as output:
            result = wav_input.infer(request, config, (WakeModel(), None, None, None), None, audio)
        self.assertFalse(result["awake"])
        self.assertEqual(1, result["max_hits"])
        self.assertNotIn("kws_windows", result)
        self.assertEqual(0.063, result["candidate_tokens"][-1]["prob"])
        windows = self.window_logs(output.getvalue())
        self.assertEqual(11, len(windows))
        self.assertEqual("你=0.99 好=1 小=0.999 亚=0.063", windows[0])
        self.assertEqual("你=-- 好=-- 小=-- 亚=--", windows[1])
        self.assertEqual("你=-- 好=-- 小=-- 亚=0.02", windows[2])

    def test_shared_live_loop_logs_until_the_second_consecutive_hit(self):
        frame = audio.np.zeros(audio.FRAME_SAMPLES, dtype=audio.np.float32)
        source = iter([frame] * 6)
        with redirect_stdout(StringIO()) as output:
            audio.wait_for_wake(source.__next__, WakeModel((1, 2)), self.wake_config)
        windows = self.window_logs(output.getvalue())
        self.assertEqual(["你=0.99 好=1 小=0.999 亚=0.063"] * 2, windows)

    def test_alsa_keeps_running_kws_and_sends_only_post_rewake_question_to_asr(self):
        frames = [audio.np.full(audio.FRAME_SAMPLES, i, dtype=audio.np.float32) for i in range(1, 20)]
        read_frame = iter(frames).__next__
        wake = WakeModel((1, 2, 3, 4))
        recognizer = Mock()
        vad = Mock()
        speaker = object()
        capture_sources = iter((lambda: frames[0], read_frame))
        startup_events = []
        capture_active = False
        config = {"capture": {"mode": "alsa"}, "models": {"kws": self.wake_config},
                  "conversation": {"listen_timeout_seconds": 8}, "playback": {"device": "test-speaker"}}

        @contextmanager
        def capture(_config):
            nonlocal capture_active
            capture_active = True
            try:
                yield next(capture_sources)
            finally:
                capture_active = False

        def announce(*_args):
            self.assertFalse(capture_active)
            startup_events.append("announcement")

        def notify_ready():
            self.assertTrue(capture_active)
            startup_events.append("ready")

        def run_vad(chunks, cache):
            cache["frames"] = cache.get("frames", 0) + 1
            return [{"value": [[0, 1200]] if cache["frames"] == 6 else []}], None

        # Stop once the normal ALSA path hands the recording to X-ASR.
        recognizer.inference.side_effect = KeyboardInterrupt
        vad.inference.side_effect = run_vad
        with (patch.object(audio, "load_models", return_value=(wake, recognizer, vad, speaker)),
              patch.object(audio, "capture_audio", capture), patch.object(audio, "notify_ready", notify_ready),
              patch.object(audio, "play", side_effect=announce) as play,
              redirect_stdout(StringIO()) as output):
            with self.assertRaises(KeyboardInterrupt):
                audio.run_audio(config, Mock())
        play.assert_called_once_with("准备完成", speaker, "test-speaker")
        self.assertEqual(["announcement", "ready"], startup_events)
        recognizer.inference.assert_called_once()
        audio.np.testing.assert_array_equal(recognizer.inference.call_args.args[0][0], audio.np.concatenate(frames[13:]))
        self.assertEqual(6, len(self.window_logs(output.getvalue())))


if __name__ == "__main__":
    unittest.main()
