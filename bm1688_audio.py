"""Connect the BM1688 models to microphone capture and local PortAudio output."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
from math import gcd
import os
from pathlib import Path
import selectors
import socket
import subprocess
import sys
from time import monotonic
import wave

import numpy as np

from aec_audio import InterruptiblePlayback, RATE
from portaudio_player import PlaybackError, PortAudioPlayer
from wake_config import keyword_token_thresholds, normalize_wake_word


FRAME_SAMPLES = RATE // 5
KWS_WINDOW_SAMPLES = 2 * RATE
WAKE_PROMPTS = Path(__file__).resolve().with_name("prompts")


def apply_kws_thresholds(wake, kws):
    wake.set_threshold(kws["threshold"], kws.get("token_threshold", kws["threshold"]))
    if "default_suffix_threshold" in kws:
        wake.default_token_threshold = kws["default_suffix_threshold"]
    if "min_all_token_score" in kws:
        wake.min_all_token_score = kws["min_all_token_score"]
    word = kws["wake_word"]
    wake.keyword_token_thresholds[word] = keyword_token_thresholds(kws, word)


def load_models(config, *, on_tts_error=None):
    kws, asr, tts = (config["models"][part] for part in ("kws", "asr", "tts"))
    roots = [Path(part["project"]).resolve(strict=True) for part in (kws, asr, tts)]
    kws_model = (roots[0] / kws["bmodel"]).resolve(strict=True)
    kws_assets = (roots[0] / kws["assets"]).resolve(strict=True)
    asr_assets = (roots[1] / asr["assets"]).resolve(strict=True)
    vad_model = (asr_assets / "cpu/silero_vad.onnx").resolve(strict=True)
    packaged_backends = Path(__file__).resolve().with_name("backends")
    backend_paths = (packaged_backends / "service_asr", packaged_backends / "service_tts_cutetts_bm1688")
    sys.path[:0] = [str(path if path.is_dir() else root) for path, root in zip(backend_paths, roots[1:])]

    from backends.service_kws_v2.model import SanmKWSOnlineBModel
    from asr.x_asr_model import XAsr
    from asr.x_asr_cpu import SileroVadCpu

    threshold = kws["threshold"]
    token_threshold = kws.get("token_threshold", threshold)
    thresholds = {"threshold": threshold, "token_threshold": token_threshold}
    for name in ("default_suffix_threshold", "min_all_token_score"):
        if name in kws:
            thresholds[name] = kws[name]
    for name, value in thresholds.items():
        if type(value) not in (int, float) or not 0 < value <= 1:
            raise ValueError(f"models.kws.{name} must be a number in (0, 1]")
    hits = kws["required_hits"]
    if type(hits) is not int or not 1 <= hits <= 5:
        raise ValueError("models.kws.required_hits must be an integer from 1 to 5")
    word = normalize_wake_word(kws["wake_word"])
    wake = SanmKWSOnlineBModel(kws_assets, str(kws_model), threshold=threshold, logger_level="WARNING")
    if wake.get_status() != 1:
        raise RuntimeError("KWS model could not be initialized")
    missing = sorted(set(word) - wake.token_to_id.keys())
    if missing:
        raise ValueError(f"KWS vocabulary does not contain: {''.join(missing)}")
    wake.set_keywords([word])
    kws["wake_word"] = word
    apply_kws_thresholds(wake, kws)
    print("[ASR] Loading X-ASR and Silero VAD", flush=True)
    recognizer = XAsr(model_dir=asr_assets)
    vad = SileroVadCpu(vad_model)
    print("[ASR] X-ASR and Silero VAD loaded", flush=True)
    try:
        speaker = load_speaker(tts)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        if on_tts_error is None or tts["backend"] != "melotts":
            raise
        on_tts_error(error)
        speaker = load_speaker({**tts, "backend": "cutetts"})
    return wake, recognizer, vad, speaker


def load_speaker(tts):
    backend = tts["backend"]
    print(f"[TTS] Loading {backend}", flush=True)
    if backend == "cutetts":
        from cutetts_model import CuteTTS

        root = Path(tts["project"])
        tts_model = (root / tts["bmodel"]).resolve(strict=True)
        metadata = (root / tts["metadata"]).resolve(strict=True)
        assets = (root / tts["assets"]).resolve(strict=True)
        voice_path = tts.get("voice_path")
        voice = {}
        if voice_path:
            path = (root / voice_path).resolve()
            if not path.is_file():
                print(f"[TTS] Voice file missing, using default voice: {path}", flush=True)
            elif path.suffix.lower() not in (".npz", ".wav"):
                raise ValueError("CuteTTS 音色文件须为 .npz 或 .wav")
            else:
                voice["voice_profile" if path.suffix.lower() == ".npz" else "reference_audio"] = path
        speaker = CuteTTS(tts_model, metadata, assets, mode="voice_clone" if voice else "tts",
                          supported_langs=["ZH_MIX_EN"], **voice)
    elif backend == "melotts":
        from melotts_native import MeloTTS

        speaker = MeloTTS(Path(tts["melotts_bmodel"]).resolve(strict=True))
    else:
        raise ValueError(f"Unsupported TTS backend: {backend}")
    print(f"[TTS] {backend} loaded", flush=True)
    return speaker


@contextmanager
def capture_audio(config):
    device = config["device"]
    channels = config["channels"]
    frame_bytes = 2 * FRAME_SAMPLES * channels
    command = ["arecord", "-q", "-D", device, "-t", "raw", "-f", "S16_LE",
               "-r", str(RATE), "-c", str(channels)]
    recorder = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(recorder.stdout, selectors.EVENT_READ)

            def next_frame():
                data = bytearray()
                deadline = monotonic() + 3
                while len(data) < frame_bytes:
                    if not selector.select(max(0, deadline - monotonic())):
                        raise RuntimeError(f"ALSA capture timed out on {device}")
                    sample = os.read(recorder.stdout.fileno(), frame_bytes - len(data))
                    if not sample:
                        raise RuntimeError(f"ALSA capture stopped on {device}")
                    data.extend(sample)
                samples = np.frombuffer(data, dtype="<i2").reshape(-1, channels)
                return samples[:, config["mic_channel"]].astype(np.float32) / 32768.0

            yield next_frame
    finally:
        recorder.stdout.close()
        if recorder.poll() is None:
            recorder.terminate()
            try:
                recorder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                recorder.kill()
                recorder.wait()


class WakeDetector:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.window = np.empty(0, dtype=np.float32)
        self.hits = 0
        self.model.reset()
        self.last_debug = self.model.get_last_debug_result()

    def accept(self, frame, *, observe=None):
        self.window = np.concatenate((self.window, frame))[-KWS_WINDOW_SAMPLES:]
        if len(self.window) < getattr(self.model, "required_audio_samples", FRAME_SAMPLES):
            return False
        word, confidence = self.model(self.window, is_final=True)
        if word != self.config["wake_word"] or confidence < self.config["threshold"]:
            self.hits = 0
        else:
            self.hits += 1
        current_debug = self.model.get_last_debug_result()
        debug = current_debug if current_debug is not self.last_debug else {}
        self.last_debug = current_debug
        candidate = debug.get("best_candidate") or {}
        tokens = candidate.get("tokens")
        if tokens:
            scores = [(item["token"], item["prob"]) for item in tokens]
        else:
            peaks = debug.get("token_peak_probs", {})
            scores = [(character, peaks.get(character)) for character in self.config["wake_word"]]
        values = " ".join(f"{character}={score:.6g}" if score is not None else f"{character}=--"
                          for character, score in scores)
        print(f"[KWS] Window {values}", flush=True)
        if observe is not None:
            observe(self.hits, debug)
        if self.hits < self.config["required_hits"]:
            return False
        # Overlapping windows must start afresh after consuming a wake word.
        self.window = np.empty(0, dtype=np.float32)
        self.hits = 0
        return True

    def wait(self, read_frame, *, observe=None):
        while not self.accept(read_frame(), observe=observe):
            pass


def wait_for_wake(read_frame, model, config, *, observe=None):
    WakeDetector(model, config).wait(read_frame, observe=observe)


@dataclass(frozen=True)
class QuestionRecording:
    audio: np.ndarray | None = None
    wake_detected: bool = False


def record_question(read_frame, vad, idle_seconds, *, detect_wake=None):
    deadline = monotonic() + idle_seconds
    cache = {}
    chunks = []
    speech_start = 0
    while monotonic() < deadline:
        chunk = read_frame()
        if detect_wake is not None and detect_wake(chunk):
            return QuestionRecording(wake_detected=True)
        chunks.append(chunk)
        events, _ = vad.inference([chunk], cache=cache)
        for start_ms, end_ms in events[0]["value"]:
            if end_ms == -1:
                # Speech started before the idle deadline. Give it time to finish.
                speech_start = max(0, start_ms * RATE // 1000)
                deadline = monotonic() + 12
                continue
            # The model returns absolute offsets from the start of this recording.
            audio = np.concatenate(chunks)
            start = max(0, start_ms * RATE // 1000) if start_ms >= 0 else speech_start
            # Keep already buffered audio beyond the endpoint to preserve quiet final sounds.
            end = end_ms * RATE // 1000 + FRAME_SAMPLES
            return QuestionRecording(audio=audio[start:end])
    return QuestionRecording()


def recognize_question(recognizer, audio):
    results, _ = recognizer.inference([audio])
    transcript = results[0]["text"].strip() if results else ""
    print(f"[ASR] 识别结果 {json.dumps(transcript, ensure_ascii=False)}", flush=True)
    return transcript


def log_dialog(question, reply):
    turn = {"question": question, "reply": reply}
    print(f"[Dialog] {json.dumps(turn, ensure_ascii=False)}", flush=True)


def synthesize_pcm(text, speaker):
    chunks = speaker.inference(text, "ZH_MIX_EN")
    if not chunks:
        raise RuntimeError("TTS returned no audio")
    audio = np.concatenate(chunks).reshape(-1)
    source_rate = speaker.get_output_fs()
    if source_rate != RATE:
        from scipy.signal import resample_poly

        factor = gcd(source_rate, RATE)
        audio = resample_poly(audio, RATE // factor, source_rate // factor)
    return np.rint(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")


def load_wake_prompt(speaker, backend, tts):
    if backend != "cutetts" or not tts.get("voice_path"):
        path = WAKE_PROMPTS / f"{backend}-wo-zai.wav"
        try:
            with wave.open(str(path), "rb") as wav:
                rate = wav.getframerate()
                frames = wav.getnframes()
                if (wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (1, 2, "NONE"):
                    raise ValueError("expected mono 16-bit PCM")
                if rate != RATE or not 0 < frames <= RATE * 10:
                    raise ValueError("invalid wake prompt sample rate or duration")
                samples = wav.readframes(frames)
                if len(samples) != frames * 2:
                    raise ValueError("incomplete wake prompt samples")
            print(f"[TTS] Loaded {backend} wake WAV at {rate} Hz", flush=True)
            return np.frombuffer(samples, dtype="<i2")
        except (OSError, EOFError, ValueError, wave.Error) as error:
            print(f"[TTS] {backend} wake WAV unavailable, synthesizing: {error}", flush=True)
    return synthesize_pcm("我在。", speaker)


def notify_ready():
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        if address.startswith("@"):
            address = "\0" + address[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
            notify.sendto(b"READY=1", address)


def run_audio(config, answer, controls=None):
    startup_error = None

    def use_default_tts(error):
        nonlocal startup_error
        startup_error = str(error)
        print(f"[TTS] {error}; using CuteTTS", flush=True)

    if controls is None:
        wake, recognizer, vad, speaker = load_models(config)
    else:
        wake, recognizer, vad, speaker = load_models(config, on_tts_error=use_default_tts)
        controls.bind_wake_vocabulary(wake.token_to_id)
    capture_config = config["capture"]
    playback_device = config["playback"]["device"]
    wake_config = config["models"]["kws"]
    idle_seconds = config["conversation"]["listen_timeout_seconds"]
    tts = config["models"]["tts"]
    backend = "cutetts" if startup_error else tts["backend"]
    volume = config["playback"]["volume"]
    player = PortAudioPlayer(playback_device, RATE)
    echo = config["playback"].get("echo_cancellation", {})
    interruptible = InterruptiblePlayback(capture_config, echo, FRAME_SAMPLES, player) if echo.get("enabled") else None

    def detect_wake(frame, detector):
        manual_wake = controls is not None and controls.poll()
        return manual_wake or detector.accept(frame)

    def play_and_listen(pcm, *, required=False):
        if controls is not None:
            controls.status("playing")
        if volume != 1.0:
            pcm = np.rint(pcm.astype(np.float32) * volume).astype("<i2")
        print(f"[Audio] Playback started backend={backend} driver=PortAudio device={playback_device} "
              f"frames={len(pcm)} duration_s={len(pcm) / RATE:.3f} aec={interruptible is not None}", flush=True)
        interrupted = False
        try:
            if interruptible is None:
                player.play(pcm)
            else:
                detector = WakeDetector(wake, wake_config)
                interrupted = interruptible.play(pcm, lambda frame: detect_wake(frame, detector))
        except PlaybackError as error:
            if required:
                raise
            print(f"[Audio] Playback failed; resuming listening: {error}", flush=True)
            return False
        if interrupted:
            print("[Voice] Playback interrupted by wake word", flush=True)
        else:
            print("[TTS] Playback completed", flush=True)
        return interrupted

    listening = False
    ready = False
    print("[Audio] Opening ALSA capture", flush=True)
    with capture_audio(capture_config) as read_frame:
        read_frame()
    wake_acknowledgement = load_wake_prompt(speaker, backend, tts)
    if controls is not None:
        controls.status("starting", backend=backend, error=startup_error)
    print("[TTS] Playing startup announcement", flush=True)
    pending_wake = play_and_listen(synthesize_pcm("准备完成。", speaker), required=True)

    while True:
        if ready and pending_wake:
            print("[TTS] Playing wake acknowledgement", flush=True)
            pending_wake = play_and_listen(wake_acknowledgement)
            listening = True
            continue
        with capture_audio(capture_config) as read_frame:
            if not ready:
                read_frame()
                notify_ready()
                ready = True
                print("Voice service ready; waiting for wake word", flush=True)
                if pending_wake:
                    continue
            detector = WakeDetector(wake, wake_config)
            while True:
                if controls is not None:
                    controls.status("listening" if listening else "waiting")
                if not listening:
                    while not detect_wake(read_frame(), detector):
                        pass
                    recording = QuestionRecording(wake_detected=True)
                    break
                recording = record_question(read_frame, vad, idle_seconds,
                                            detect_wake=lambda frame: detect_wake(frame, detector))
                if recording.wake_detected or recording.audio is not None:
                    break
                listening = False
        listening = True
        if recording.wake_detected:
            pending_wake = True
            continue
        if controls is not None:
            controls.status("answering")
        transcript = recognize_question(recognizer, recording.audio)
        if transcript:
            text = answer(transcript)
            print("[TTS] Synthesizing and playing answer", flush=True)
            pcm = synthesize_pcm(text, speaker)
            log_dialog(transcript, text)
            pending_wake = play_and_listen(pcm)
