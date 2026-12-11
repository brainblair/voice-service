"""Send Athena-cleaned microphone frames to KWS during PortAudio playback."""

from contextlib import contextmanager, ExitStack
import ctypes as ct
import errno
from pathlib import Path
from time import monotonic, sleep

import numpy as np


RATE = 16000
AEC_FRAME = 128
PCM_PREPARED = 2
PCM_NONBLOCK = 1
PCM_INTERLEAVED = 3


class CaptureTimeout(RuntimeError):
    pass


def alsa_library():
    library = ct.CDLL("libasound.so.2")
    pointer, integer = ct.c_void_p, ct.c_int
    signatures = {
        "open": (integer, ct.POINTER(pointer), ct.c_char_p, integer, integer),
        "set_params": (integer, pointer, integer, integer, ct.c_uint, ct.c_uint, integer, ct.c_uint),
        "format_value": (integer, ct.c_char_p),
        "state": (integer, pointer),
        "start": (integer, pointer),
        "readi": (ct.c_long, pointer, pointer, ct.c_ulong),
        "delay": (integer, pointer, ct.POINTER(ct.c_long)),
        "wait": (integer, pointer, integer),
        "recover": (integer, pointer, integer, integer),
        "drop": (integer, pointer),
        "close": (integer, pointer),
    }
    for name, (result, *arguments) in signatures.items():
        function = getattr(library, "snd_pcm_" + name)
        function.restype = result
        function.argtypes = arguments
    library.snd_strerror.restype = ct.c_char_p
    library.snd_strerror.argtypes = (integer,)
    return library


class AlsaPcm:
    def __init__(self, library, device, *, rate, channels):
        self.library = library
        self.device = device
        self.handle = ct.c_void_p()
        self.check(library.snd_pcm_open(ct.byref(self.handle), device.encode(), 1, PCM_NONBLOCK))
        try:
            sample_format = library.snd_pcm_format_value(b"S16_LE")
            self.check(library.snd_pcm_set_params(self.handle, sample_format, PCM_INTERLEAVED,
                                                  channels, rate, 1, 120000))
        except BaseException:
            self.close()
            raise

    def check(self, result):
        if result < 0:
            message = self.library.snd_strerror(result).decode(errors="replace")
            raise RuntimeError(f"ALSA PCM {self.device}: {message}")
        return result

    def close(self):
        self.library.snd_pcm_drop(self.handle)
        self.library.snd_pcm_close(self.handle)

    def state(self):
        return self.library.snd_pcm_state(self.handle)

    def start(self):
        if self.state() == PCM_PREPARED:
            self.check(self.library.snd_pcm_start(self.handle))

    def read(self, samples, *, keep_reading=None):
        self.start()
        started = monotonic()
        end = started + 3
        received = 0
        waits = 0
        last_read = None
        last_wait = None
        while received < len(samples):
            if keep_reading is not None and not keep_reading():
                return False
            now = monotonic()
            remaining_ms = int((end - now) * 1000)
            if remaining_ms <= 0:
                raise CaptureTimeout(
                    f"ALSA capture timed out on {self.device} elapsed_s={now - started:.3f} "
                    f"received_frames={received}/{len(samples)} wait_calls={waits} "
                    f"last_read={last_read} last_wait={last_wait} capture_state={self.state()}"
                )
            result = self.library.snd_pcm_readi(self.handle, samples[received:].ctypes.data,
                                                len(samples) - received)
            last_read = result
            if result in (0, -errno.EAGAIN):
                wait_ms = min(remaining_ms, 40) if keep_reading is not None else remaining_ms
                ready = self.library.snd_pcm_wait(self.handle, wait_ms)
                waits += 1
                last_wait = ready
                if ready < 0:
                    self.check(self.library.snd_pcm_recover(self.handle, ready, 1))
                    self.start()
            elif result < 0:
                self.check(self.library.snd_pcm_recover(self.handle, result, 1))
                self.start()
            else:
                received += result
        return True

    def delay(self):
        frames = ct.c_long()
        result = self.library.snd_pcm_delay(self.handle, ct.byref(frames))
        if result in (-errno.EPIPE, -errno.ESTRPIPE):
            self.check(self.library.snd_pcm_recover(self.handle, result, 1))
            return 0
        self.check(result)
        return max(0, frames.value)


@contextmanager
def open_pcm(library, device, *, rate, channels):
    stream = AlsaPcm(library, device, rate=rate, channels=channels)
    try:
        yield stream
    finally:
        stream.close()


class AthenaEchoCanceller:
    def __init__(self, library_path):
        self.library = ct.CDLL(str(library_path))
        self.library.athena_stream_init.argtypes = (ct.POINTER(ct.c_int), ct.c_int, ct.c_int)
        self.library.athena_stream_init.restype = ct.c_void_p
        self.library.athena_stream_process.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p)
        self.library.athena_stream_process.restype = ct.c_int
        self.library.athena_stream_uninit.argtypes = (ct.c_void_p,)
        self.library.athena_stream_uninit.restype = None

    @contextmanager
    def stream(self):
        # Reuse the Athena C kernels without pulling in the microphone server.
        switches = (ct.c_int * 6)(1, 0, 0, 0, 0, 0)
        handle = self.library.athena_stream_init(switches, 1, 1)
        if not handle:
            raise RuntimeError("Athena AEC initialization failed")

        def clean(mic, reference, output):
            mic = np.ascontiguousarray(mic, dtype=np.int16)
            reference = np.ascontiguousarray(reference, dtype=np.int16)
            result = self.library.athena_stream_process(handle, mic.ctypes.data,
                                                        reference.ctypes.data, output.ctypes.data)
            if result:
                raise RuntimeError(f"Athena AEC failed with code {result}")

        try:
            yield clean
        finally:
            self.library.athena_stream_uninit(handle)


def reference_frame(reference, end):
    """Return one capture-sized slice of the playback reference, padding at the edges."""
    start = end - AEC_FRAME
    available_start = max(0, start)
    available_end = min(end, len(reference))
    result = np.zeros(AEC_FRAME, dtype=np.int16)
    if available_end > available_start:
        result[available_start - start:available_end - start] = reference[available_start:available_end]
    return result


class InterruptiblePlayback:
    def __init__(self, capture, echo, kws_samples, player):
        self.capture = capture
        self.config = echo
        self.kws_samples = kws_samples
        self.player = player
        self.alsa = alsa_library()
        self.athena = AthenaEchoCanceller(Path(__file__).resolve().parent / "lib/libathena_aec.so")

    def play(self, pcm, detect_wake):
        if not len(pcm):
            return False
        channels = self.capture["channels"]
        from_output = self.config["reference"] == "playback"
        reference_delay = self.config["reference_delay_ms"] * RATE // 1000 if from_output else 0
        capture_frame = np.empty((AEC_FRAME, channels), dtype=np.int16)
        wake_frame = np.empty(self.kws_samples, dtype=np.int16)
        filled = 0
        with ExitStack() as capture_streams:
            mic = capture_streams.enter_context(open_pcm(self.alsa, self.capture["device"], rate=RATE, channels=channels))
            clean = capture_streams.enter_context(self.athena.stream())
            mic.start()
            with self.player.stream(pcm) as output:
                while output.active():
                    try:
                        if not mic.read(capture_frame, keep_reading=output.active):
                            break
                    except CaptureTimeout as error:
                        print(f"[Audio] AEC capture stalled; continuing current playback: {error}", flush=True)
                        capture_streams.close()
                        while output.active():
                            sleep(0.01)
                        break
                    if from_output:
                        capture_end = output.rendered(RATE) - mic.delay() - reference_delay
                        ref = reference_frame(pcm, capture_end)
                    else:
                        ref = capture_frame[:, self.config["reference_channel"]]
                    clean(capture_frame[:, self.capture["mic_channel"]], ref,
                          wake_frame[filled:filled + AEC_FRAME])
                    filled += AEC_FRAME
                    if filled == len(wake_frame):
                        filled = 0
                        if detect_wake(wake_frame.astype(np.float32) / 32768.0):
                            return True
        return False
