"""Check VAD boundaries and repeated wake handling before X-ASR."""

from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bm1688_audio as audio
from portaudio_player import PlaybackTimeout


class QuestionVad:
    def inference(self, frames, cache):
        frame_index = cache.get("frame", 0) + 1
        cache["frame"] = frame_index
        if frame_index == 2:
            return [{"value": [[250, -1]]}], None
        if frame_index == 6:
            return [{"value": [[-1, 800]]}], None
        return [{"value": []}], None


class QuestionAudioTest(unittest.TestCase):
    def test_preserves_up_to_one_frame_after_vad_endpoint(self):
        samples = audio.np.arange(6 * audio.FRAME_SAMPLES, dtype=audio.np.float32)
        blocks = iter(samples.reshape(-1, audio.FRAME_SAMPLES))
        recording = audio.record_question(blocks.__next__, QuestionVad(), 8)
        expected = samples[audio.RATE // 4:audio.RATE]
        audio.np.testing.assert_array_equal(recording.audio, expected)

    def test_rewake_ends_the_recording_before_acknowledgement(self):
        first_frame = audio.np.zeros(audio.FRAME_SAMPLES, dtype=audio.np.float32)
        wake_frame = audio.np.ones(audio.FRAME_SAMPLES, dtype=audio.np.float32)
        read_frame = Mock(side_effect=[first_frame, wake_frame])
        detect_wake = Mock(side_effect=[False, True])
        vad = Mock()
        vad.inference.return_value = [{"value": []}], None

        recording = audio.record_question(read_frame, vad, 8, detect_wake=detect_wake)

        self.assertTrue(recording.wake_detected)
        self.assertIsNone(recording.audio)
        self.assertEqual(2, read_frame.call_count)
        vad.inference.assert_called_once()
        self.assertIs(first_frame, vad.inference.call_args.args[0][0])

    def test_reply_playback_timeout_accepts_the_next_question_in_same_process(self):
        pcm = audio.np.zeros(audio.FRAME_SAMPLES, dtype=audio.np.int16)
        recording = audio.QuestionRecording(audio=pcm)

        @contextmanager
        def capture(_config):
            yield lambda: pcm

        for aec in (True, False):
            with self.subTest(aec=aec):
                config = {
                    "capture": {},
                    "playback": {"device": "dac", "volume": 1, "echo_cancellation": {"enabled": aec}},
                    "models": {"kws": {}, "tts": {"backend": "melotts"}},
                    "conversation": {"listen_timeout_seconds": 8},
                }
                output = StringIO()
                answer = Mock(return_value="reply")
                with (patch.object(audio, "load_models", return_value=(Mock(), Mock(), Mock(), Mock())) as load,
                      patch.object(audio, "capture_audio", capture), patch.object(audio, "notify_ready") as ready,
                      patch.object(audio, "load_wake_prompt", return_value=pcm),
                      patch.object(audio, "synthesize_pcm", return_value=pcm),
                      patch.object(audio, "WakeDetector") as detector,
                      patch.object(audio, "record_question", side_effect=[recording, recording, KeyboardInterrupt]),
                      patch.object(audio, "recognize_question", side_effect=["first", "second"]),
                      patch.object(audio, "InterruptiblePlayback") as player,
                      patch.object(audio, "PortAudioPlayer") as speaker, redirect_stdout(output)):
                    detector.return_value.accept.return_value = True
                    play = player.return_value.play if aec else speaker.return_value.play
                    play.side_effect = [False, False, PlaybackTimeout("stalled output"), False]
                    with self.assertRaises(KeyboardInterrupt):
                        audio.run_audio(config, answer)

                load.assert_called_once()
                ready.assert_called_once()
                self.assertEqual(["first", "second"], [call.args[0] for call in answer.call_args_list])
                self.assertEqual(4, play.call_count)
                self.assertIn("Playback failed; resuming listening: stalled output", output.getvalue())
                self.assertEqual(3, output.getvalue().count("[TTS] Playback completed"))


if __name__ == "__main__":
    unittest.main()
