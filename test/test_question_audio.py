"""Check that the question sent to X-ASR keeps the buffered speech tail."""

from pathlib import Path
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
