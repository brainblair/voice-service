"""Check VAD boundaries and repeated wake handling before X-ASR."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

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


if __name__ == "__main__":
    unittest.main()
