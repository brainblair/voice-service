"""Verify the playback reference and interruption without sound hardware."""

from contextlib import contextmanager
import errno
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aec_audio as audio


class AecPlaybackTest(unittest.TestCase):
    def test_reference_and_wake_during_portaudio_playback(self):
        for source in ("capture", "playback"):
            for interrupted in (False, True):
                with self.subTest(source=source, interrupted=interrupted):
                    self.check_playback(source, interrupted)

    def test_capture_stall_releases_microphone_and_finishes_playback(self):
        self.check_playback("playback", interrupted=False, stalled=True)

    def check_playback(self, source, interrupted, *, stalled=False):
        events = []
        references = []
        mic = Mock()
        mic.delay.return_value = 4
        output = Mock()
        output.active.side_effect = [True, True, False]
        output.rendered.side_effect = [audio.AEC_FRAME + 4, 2 * audio.AEC_FRAME + 4]

        def read(frame, *, keep_reading):
            if stalled:
                raise audio.CaptureTimeout("partial microphone frame")
            frame[:, 0] = 1200
            frame[:, 1] = 2400
            return True

        mic.read.side_effect = read

        @contextmanager
        def open_pcm(_library, _device, *, rate, channels):
            self.assertEqual(16000, rate)
            self.assertEqual(2, channels)
            try:
                yield mic
            finally:
                events.append("close capture")

        @contextmanager
        def athena_stream():
            def clean(mic_frame, ref_frame, result):
                self.assertTrue((mic_frame == 1200).all())
                references.append(ref_frame.copy())
                result[:] = 8192

            yield clean

        @contextmanager
        def playback_stream(samples):
            self.assertIs(pcm, samples)
            try:
                yield output
            finally:
                events.append("close playback")

        player = Mock()
        player.stream.side_effect = playback_stream
        detect_wake = Mock(return_value=interrupted)
        capture = {"device": "adc", "channels": 2, "mic_channel": 0}
        echo = {"reference": source, "reference_channel": 1, "reference_delay_ms": 0}
        pcm = audio.np.arange(4800, dtype=audio.np.int16)
        log = StringIO()
        with (patch.object(audio, "alsa_library"), patch.object(audio, "open_pcm", open_pcm),
              patch.object(audio, "AthenaEchoCanceller") as athena, patch.object(audio, "sleep"),
              patch("sys.stdout", log)):
            athena.return_value.stream.side_effect = athena_stream
            pipeline = audio.InterruptiblePlayback(capture, echo, audio.AEC_FRAME * 2, player)
            self.assertEqual(interrupted, pipeline.play(pcm, detect_wake))

        if stalled:
            self.assertEqual(["close capture", "close playback"], events)
            self.assertEqual(3, output.active.call_count)
            self.assertIn("continuing current playback: partial microphone frame", log.getvalue())
            detect_wake.assert_not_called()
            return
        self.assertEqual(["close playback", "close capture"], events)
        self.assertEqual(2 if interrupted else 3, output.active.call_count)
        detect_wake.assert_called_once()
        self.assertTrue((detect_wake.call_args.args[0] == 0.25).all())
        if source == "capture":
            self.assertTrue((audio.np.concatenate(references) == 2400).all())
        else:
            audio.np.testing.assert_array_equal(audio.np.concatenate(references), pcm[:2 * audio.AEC_FRAME])

    def test_capture_timeout_reports_partial_frame_and_poll_result(self):
        library = Mock()
        library.snd_pcm_open.return_value = 0
        library.snd_pcm_set_params.return_value = 0
        library.snd_pcm_state.return_value = 3
        library.snd_pcm_readi.side_effect = [32, -errno.EAGAIN]
        library.snd_pcm_wait.return_value = 0
        frame = audio.np.zeros((audio.AEC_FRAME, 1), dtype=audio.np.int16)

        with (audio.open_pcm(library, "adc", rate=audio.RATE, channels=1) as mic,
              patch.object(audio, "monotonic", side_effect=[0, 0, 0.01, 3.1])):
            with self.assertRaisesRegex(audio.CaptureTimeout, "ALSA capture timed out on adc") as failure:
                mic.read(frame)

        message = str(failure.exception)
        for field in ("elapsed_s=3.100", f"received_frames=32/{audio.AEC_FRAME}", "wait_calls=1",
                      f"last_read={-errno.EAGAIN}", "last_wait=0", "capture_state=3"):
            self.assertIn(field, message)

    def test_partial_capture_stops_waiting_as_soon_as_the_speaker_finishes(self):
        library = Mock()
        library.snd_pcm_open.return_value = 0
        library.snd_pcm_set_params.return_value = 0
        library.snd_pcm_state.return_value = 3
        library.snd_pcm_readi.side_effect = [64, -errno.EAGAIN]
        library.snd_pcm_wait.return_value = 0
        active = Mock(side_effect=[True, True, False])
        frame = audio.np.zeros((audio.AEC_FRAME, 1), dtype=audio.np.int16)

        with (audio.open_pcm(library, "adc", rate=audio.RATE, channels=1) as mic,
              patch.object(audio, "monotonic", side_effect=[0, 0, 0.01])):
            self.assertFalse(mic.read(frame, keep_reading=active))

        library.snd_pcm_wait.assert_called_once_with(mic.handle, 40)
        self.assertEqual(2, library.snd_pcm_readi.call_count)


if __name__ == "__main__":
    unittest.main()
