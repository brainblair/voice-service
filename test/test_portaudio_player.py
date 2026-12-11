"""Exercise the local PortAudio adapter without opening a physical speaker."""

import ctypes as ct
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import portaudio_player as audio


class PortAudioPlayerTest(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
        self.lib.Pa_Initialize.return_value = 0
        self.lib.Pa_GetDeviceCount.return_value = 2
        self.lib.Pa_GetDeviceInfo.side_effect = [
            ct.pointer(audio.DeviceInfo(name=b"microphone (hw:0,0)", input_channels=1)),
            ct.pointer(audio.DeviceInfo(name=b"speaker (hw:1,0)", output_channels=2,
                                        sample_rate=44100, low_output_latency=0.02)),
        ]
        self.lib.Pa_OpenStream.return_value = 0
        self.lib.Pa_GetStreamInfo.return_value = ct.pointer(audio.StreamInfo(sample_rate=16000))
        self.lib.Pa_StartStream.return_value = 0
        self.lib.Pa_IsStreamActive.return_value = 1
        self.pcm = audio.np.array([100, -200, 300], dtype=audio.np.int16)

    def test_opens_legacy_device_as_stereo_and_finishes_after_last_buffer(self):
        with (patch.object(audio, "portaudio_library", return_value=self.lib),
              patch("sys.stdout", new_callable=StringIO) as log):
            player = audio.PortAudioPlayer("plughw:1,0", 16000)
            with player.stream(self.pcm) as stream:
                _, _, params, rate, _, _, callback, _ = self.lib.Pa_OpenStream.call_args.args
                params = ct.cast(params, ct.POINTER(audio.OutputParameters)).contents
                self.assertEqual((1, 2, audio.PA_INT16, 16000), (params.device, params.channels, params.format, rate))
                samples = (ct.c_int16 * 4)()
                timing = audio.CallbackTime(current_time=10.0, output_dac_time=10.01)
                with patch.object(audio, "monotonic", return_value=40):
                    self.assertEqual(audio.PA_CONTINUE, callback(None, ct.addressof(samples), 2, ct.byref(timing), 0, None))
                self.assertEqual([100, 100, -200, -200], list(samples))
                with patch.object(audio, "monotonic", return_value=40.0100625):
                    self.assertEqual(1, stream.rendered(16000))
                result = callback(None, ct.addressof(samples), 2, ct.byref(timing), audio.PA_OUTPUT_UNDERFLOW, None)
                self.assertEqual(audio.PA_COMPLETE, result)
                self.assertEqual([300, 300, 0, 0], list(samples))
                self.assertTrue(stream.active())
                self.lib.Pa_IsStreamActive.return_value = 0
                self.assertFalse(stream.active())

        self.lib.Pa_CloseStream.assert_called_once()
        self.lib.Pa_Terminate.assert_called_once()
        self.assertIn("rate_hz=16000 submitted_frames=3/3 underruns=1", log.getvalue())

    def test_accepts_bare_card_and_device_numbers(self):
        with patch.object(audio, "portaudio_library", return_value=self.lib):
            player = audio.PortAudioPlayer("1,0", 16000)
            self.assertEqual(1, player.output_device()[0])

    def test_loads_the_shared_library_from_the_release_directory(self):
        bundled = Path(audio.__file__).resolve().parent / "lib/libportaudio.so.2"
        with (patch.object(audio.Path, "is_file", return_value=True),
              patch.object(audio.ct, "CDLL", return_value=self.lib) as load):
            self.assertIs(self.lib, audio.portaudio_library())
            load.assert_called_once_with(str(bundled))

    def test_default_output_keeps_pcm_rate_and_uses_mono_when_required(self):
        self.lib.Pa_GetDefaultOutputDevice.return_value = 1
        self.lib.Pa_GetDeviceInfo.side_effect = None
        self.lib.Pa_GetDeviceInfo.return_value = ct.pointer(
            audio.DeviceInfo(name=b"default speaker", output_channels=1, sample_rate=48000),
        )
        with patch.object(audio, "portaudio_library", return_value=self.lib):
            player = audio.PortAudioPlayer("default", 16000)
            with player.stream(self.pcm) as stream:
                _, _, params, rate, *_ = self.lib.Pa_OpenStream.call_args.args
                params = ct.cast(params, ct.POINTER(audio.OutputParameters)).contents
                self.assertEqual((1, 1, 16000), (params.device, params.channels, rate))
                audio.np.testing.assert_array_equal(stream.pcm, self.pcm)
                self.assertEqual(2, stream.frame_bytes)

    def test_device_rate_mismatch_closes_stream_without_starting(self):
        self.lib.Pa_GetStreamInfo.return_value = ct.pointer(audio.StreamInfo(sample_rate=44100))
        with patch.object(audio, "portaudio_library", return_value=self.lib):
            player = audio.PortAudioPlayer("hw:1,0", 16000)
            with self.assertRaisesRegex(audio.PlaybackError, "opened at 44100 Hz; required 16000 Hz"):
                player.play(self.pcm)
        self.lib.Pa_StartStream.assert_not_called()
        self.lib.Pa_CloseStream.assert_called_once()
        self.lib.Pa_Terminate.assert_called_once()

    def test_timeout_releases_stream_and_reports_pending_audio(self):
        with (patch.object(audio, "portaudio_library", return_value=self.lib),
              patch.object(audio, "monotonic", side_effect=[0, 11])):
            player = audio.PortAudioPlayer("hw:1,0", 16000)
            with self.assertRaisesRegex(audio.PlaybackTimeout, "phase=write submitted_frames=0/3"):
                player.play(self.pcm)
        self.lib.Pa_CloseStream.assert_called_once()
        self.lib.Pa_Terminate.assert_called_once()

    def test_missing_device_lists_outputs_without_opening_a_different_one(self):
        with patch.object(audio, "portaudio_library", return_value=self.lib):
            player = audio.PortAudioPlayer("hw:4,0", 16000)
            with self.assertRaisesRegex(audio.PlaybackError, r"available: speaker \(hw:1,0\)"):
                player.play(self.pcm)
        self.lib.Pa_OpenStream.assert_not_called()
        self.lib.Pa_Terminate.assert_called_once()
