"""Check VAD boundaries and repeated wake handling before X-ASR."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bm1688_audio as audio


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
        speech = audio.record_question(blocks.__next__, QuestionVad(), 8)
        expected = samples[audio.RATE // 4:audio.RATE]
        audio.np.testing.assert_array_equal(speech, expected)

    def test_rewake_resets_the_idle_timeout_and_discards_previous_frames(self):
        clock = 0
        frames = audio.np.arange(5 * audio.FRAME_SAMPLES, dtype=audio.np.float32)
        frames = frames.reshape(-1, audio.FRAME_SAMPLES)
        vad_turns = []

        def read_frame():
            nonlocal clock
            clock += 1
            return frames[clock - 1]

        def run_vad(chunks, cache):
            cache["frames"] = cache.get("frames", 0) + 1
            vad_turns.append((chunks[0][0], cache["frames"]))
            return [{"value": [[0, 600]] if clock == 5 else []}], None

        vad = Mock()
        vad.inference.side_effect = run_vad
        with patch.object(audio, "monotonic", lambda: clock):
            speech = audio.record_question(read_frame, vad, 4, detect_wake=lambda _frame: clock == 2)
        self.assertEqual([(frames[i, 0], count) for i, count in ((0, 1), (2, 1), (3, 2), (4, 3))], vad_turns)
        audio.np.testing.assert_array_equal(speech, frames[2:].reshape(-1))


if __name__ == "__main__":
    unittest.main()
