"""Local PortAudio output, using the same PCM and device selection as AudioPlayer."""

from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import re
from time import monotonic, sleep

import numpy as np


class PlaybackError(RuntimeError):
    pass


class PlaybackTimeout(PlaybackError):
    pass


class DeviceInfo(ct.Structure):
    _fields_ = [("version", ct.c_int), ("name", ct.c_char_p), ("host_api", ct.c_int),
                ("input_channels", ct.c_int), ("output_channels", ct.c_int),
                ("low_input_latency", ct.c_double), ("low_output_latency", ct.c_double),
                ("high_input_latency", ct.c_double), ("high_output_latency", ct.c_double),
                ("sample_rate", ct.c_double)]


class OutputParameters(ct.Structure):
    _fields_ = [("device", ct.c_int), ("channels", ct.c_int), ("format", ct.c_ulong),
                ("latency", ct.c_double), ("host_info", ct.c_void_p)]


class StreamInfo(ct.Structure):
    _fields_ = [("version", ct.c_int), ("input_latency", ct.c_double),
                ("output_latency", ct.c_double), ("sample_rate", ct.c_double)]


class CallbackTime(ct.Structure):
    _fields_ = [("input_adc_time", ct.c_double), ("current_time", ct.c_double),
                ("output_dac_time", ct.c_double)]


StreamCallback = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_ulong,
                              ct.POINTER(CallbackTime), ct.c_ulong, ct.c_void_p)
PA_INT16 = 0x00000008
PA_CONTINUE = 0
PA_COMPLETE = 1
PA_OUTPUT_UNDERFLOW = 0x00000004


def portaudio_library():
    bundled = Path(__file__).resolve().parent / "lib/libportaudio.so.2"
    path = str(bundled) if bundled.is_file() else bundled.name
    try:
        library = ct.CDLL(path)
    except OSError as error:
        raise PlaybackError(f"Cannot load PortAudio from {path}: {error}") from error
    pointer = ct.c_void_p
    signatures = {
        "Initialize": (ct.c_int,), "Terminate": (ct.c_int,),
        "GetDeviceCount": (ct.c_int,), "GetDefaultOutputDevice": (ct.c_int,),
        "GetDeviceInfo": (ct.POINTER(DeviceInfo), ct.c_int),
        "GetErrorText": (ct.c_char_p, ct.c_int),
        "OpenStream": (ct.c_int, ct.POINTER(pointer), pointer, ct.POINTER(OutputParameters),
                       ct.c_double, ct.c_ulong, ct.c_ulong, StreamCallback, pointer),
        "GetStreamInfo": (ct.POINTER(StreamInfo), pointer),
        "StartStream": (ct.c_int, pointer), "IsStreamActive": (ct.c_int, pointer),
        "CloseStream": (ct.c_int, pointer),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(library, "Pa_" + name)
        function.restype = result
        function.argtypes = arguments
    return library


class PortAudioPlayer:
    def __init__(self, device, source_rate):
        self.device = device.strip()
        if self.device.startswith("plughw:"):
            self.device = self.device.removeprefix("plug")
        elif re.fullmatch(r"[0-9]+,[0-9]+", self.device):
            self.device = f"hw:{self.device}"
        self.source_rate = source_rate
        self.library = portaudio_library()

    def check(self, result, operation):
        if result < 0:
            detail = self.library.Pa_GetErrorText(result).decode(errors="replace")
            raise PlaybackError(f"PortAudio {operation} on {self.device}: {detail}")
        return result

    def output_device(self):
        if self.device == "default":
            index = self.library.Pa_GetDefaultOutputDevice()
            if index < 0:
                raise PlaybackError("PortAudio has no default output device")
            return index, self.library.Pa_GetDeviceInfo(index).contents
        count = self.check(self.library.Pa_GetDeviceCount(), "list devices")
        outputs = []
        for index in range(count):
            info = self.library.Pa_GetDeviceInfo(index).contents
            if info.output_channels > 0:
                name = info.name.decode(errors="replace")
                if name == self.device or name.endswith(f"({self.device})"):
                    return index, info
                outputs.append(name)
        raise PlaybackError(f"PortAudio output {self.device!r} not found; available: {', '.join(outputs) or 'none'}")

    @contextmanager
    def stream(self, pcm):
        self.check(self.library.Pa_Initialize(), "initialize")
        try:
            index, info = self.output_device()
            # Keep the DAC at the PCM and microphone rate so they can share the board's audio clock.
            rate = self.source_rate
            channels = min(2, info.output_channels)
            if channels == 2:
                pcm = np.repeat(pcm[:, None], 2, axis=1)
            output = OutputParameters(index, channels, PA_INT16, info.low_output_latency, None)
            playback = OutputStream(self, np.ascontiguousarray(pcm, dtype=np.int16), rate, channels)
            callback = StreamCallback(playback.fill_output)
            self.check(self.library.Pa_OpenStream(ct.byref(playback.handle), None, ct.byref(output),
                                                  rate, 0, 0, callback, None), f"open output at {rate} Hz")
            actual_rate = None
            try:
                stream_info = self.library.Pa_GetStreamInfo(playback.handle)
                if not stream_info:
                    raise PlaybackError(f"Cannot read PortAudio output parameters on {self.device}")
                actual_rate = stream_info.contents.sample_rate
                if abs(actual_rate - rate) >= 1:
                    raise PlaybackError(f"PortAudio output on {self.device} opened at {actual_rate:g} Hz; required {rate} Hz")
                self.check(self.library.Pa_StartStream(playback.handle), "start output")
                yield playback
            finally:
                # Closing an active stream discards its pending buffers on wake or timeout.
                self.library.Pa_CloseStream(playback.handle)
                if actual_rate is not None:
                    print(f"[Audio] PortAudio output device={self.device} rate_hz={actual_rate:g} "
                          f"submitted_frames={playback.submitted}/{len(playback.pcm)} "
                          f"underruns={playback.underruns}", flush=True)
        finally:
            self.library.Pa_Terminate()

    def play(self, pcm):
        if len(pcm):
            with self.stream(pcm) as output:
                while output.active():
                    sleep(0.01)


class OutputStream:
    def __init__(self, player, pcm, rate, channels):
        self.player = player
        self.pcm = pcm
        self.rate = rate
        self.frame_bytes = channels * 2
        self.handle = ct.c_void_p()
        self.submitted = 0
        self.underruns = 0
        self.output_time = None
        self.deadline = monotonic() + max(10, len(pcm) / rate + 5)

    def fill_output(self, _input, output, frames, timing, flags, _user_data):
        start = self.submitted
        count = min(frames, len(self.pcm) - start)
        if flags & PA_OUTPUT_UNDERFLOW:
            self.underruns += 1
        clock = timing.contents
        self.output_time = (start, monotonic() + clock.output_dac_time - clock.current_time)
        byte_count = count * self.frame_bytes
        ct.memmove(output, self.pcm.ctypes.data + start * self.frame_bytes, byte_count)
        if count < frames:
            ct.memset(output + byte_count, 0, (frames - count) * self.frame_bytes)
        self.submitted += count
        return PA_COMPLETE if self.submitted == len(self.pcm) else PA_CONTINUE

    def rendered(self, rate):
        timing = self.output_time
        if timing is None:
            return 0
        start, dac_start = timing
        return max(0, round((start / self.rate + monotonic() - dac_start) * rate))

    def active(self):
        active = self.player.check(self.player.library.Pa_IsStreamActive(self.handle), "poll output")
        if active and monotonic() >= self.deadline:
            phase = "write" if self.submitted < len(self.pcm) else "finish"
            raise PlaybackTimeout(f"PortAudio output timed out on {self.player.device} phase={phase} "
                                  f"submitted_frames={self.submitted}/{len(self.pcm)} underruns={self.underruns}")
        if not active and self.submitted < len(self.pcm):
            raise PlaybackError(f"PortAudio output stopped early on {self.player.device} "
                                f"submitted_frames={self.submitted}/{len(self.pcm)}")
        return bool(active)
