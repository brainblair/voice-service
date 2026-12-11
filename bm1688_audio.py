"""Connect the existing BM1688 model implementations to native ALSA audio."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import selectors
import socket
import subprocess
import sys
from time import monotonic

import numpy as np


RATE = 16000
FRAME_SAMPLES = RATE // 5
KWS_WINDOW_SAMPLES = 2 * RATE


def load_models(config):
    kws, asr, tts = (config["models"][part] for part in ("kws", "asr", "tts"))
    roots = [Path(part["project"]).resolve(strict=True) for part in (kws, asr, tts)]
    kws_model = (roots[0] / kws["bmodel"]).resolve(strict=True)
    kws_assets = (roots[0] / kws["assets"]).resolve(strict=True)
    asr_assets = (roots[1] / asr["assets"]).resolve(strict=True)
    vad_model = (asr_assets / "cpu/silero_vad.onnx").resolve(strict=True)
    tts_model = (roots[2] / tts["bmodel"]).resolve(strict=True)
    packaged_backends = Path(__file__).resolve().with_name("backends")
    if packaged_backends.is_dir():
        sys.path[:0] = [str(packaged_backends / name) for name in ("service_kws_v2", "service_asr", "service_tts_cutetts_bm1688")]
        if tts.get("backend", "melotts") == "melotts":
            sys.path.append(str(roots[2]))
    else:
        sys.path[:0] = [str(root) for root in roots]

    from model import DEFAULT_KEYWORD, SanmKWSOnlineBModel
    from asr.x_asr_model import XAsr
    from asr.x_asr_cpu import SileroVadCpu

    threshold = kws["threshold"]
    token_threshold = kws.get("token_threshold", threshold)
    default_suffix_threshold = kws.get("default_suffix_threshold")
    min_all_token_score = kws.get("min_all_token_score")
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
    raw_word = kws["wake_word"]
    word = "".join(raw_word.split()).replace("，", "").replace(",", "") if isinstance(raw_word, str) else ""
    if not word:
        raise ValueError("models.kws.wake_word must be configured")
    wake = SanmKWSOnlineBModel(kws_assets, str(kws_model), threshold=threshold, logger_level="WARNING")
    if wake.get_status() != 1:
        raise RuntimeError("KWS model could not be initialized")
    missing = sorted(set(word) - wake.token_to_id.keys())
    if missing:
        raise ValueError(f"KWS vocabulary does not contain: {''.join(missing)}")
    wake.set_keywords([word])
    kws["wake_word"] = word
    wake.set_threshold(threshold, token_threshold)
    if default_suffix_threshold is not None:
        wake.default_token_threshold = default_suffix_threshold
    if min_all_token_score is not None:
        wake.min_all_token_score = min_all_token_score
    suffix_thresholds = kws.get("suffix_thresholds", {})
    if not isinstance(suffix_thresholds, dict):
        raise ValueError("models.kws.suffix_thresholds must map wake words to per-character thresholds")
    overrides = suffix_thresholds.get(word, {})
    if not isinstance(overrides, dict):
        raise ValueError(f"KWS suffix thresholds for {word} must be a mapping")
    if overrides:
        if not word.startswith("你好") or word in (DEFAULT_KEYWORD, "你好米特"):
            raise ValueError(f"KWS suffix threshold overrides are unsupported for {word}")
        for character, minimum in overrides.items():
            if (not isinstance(character, str) or len(character) != 1 or character not in word[2:]
                    or character in "你好" or type(minimum) not in (int, float) or not 0 < minimum <= 1):
                raise ValueError(f"Invalid KWS suffix threshold for {character!r} in {word}")
        wake.token_thresholds.update(overrides)
    print("[ASR] Loading X-ASR and Silero VAD", flush=True)
    recognizer = XAsr(model_dir=asr_assets)
    vad = SileroVadCpu(vad_model)
    print("[ASR] X-ASR and Silero VAD loaded", flush=True)
    backend = tts.get("backend", "melotts")
    print(f"[TTS] Loading {backend}", flush=True)
    if backend == "cutetts":
        from cutetts_model import CuteTTS

        metadata = (roots[2] / tts["metadata"]).resolve(strict=True)
        assets = (roots[2] / tts["assets"]).resolve(strict=True)
        speaker = CuteTTS(tts_model, metadata, assets, mode="tts", supported_langs=["ZH_MIX_EN"])
    elif backend == "melotts":
        nltk_assets = (roots[2] / "models/melotts_nltk_data").resolve(strict=True)
        os.environ.setdefault("NLTK_DATA", str(nltk_assets))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from melotts.melotts_model import MeloTTS

        speaker = MeloTTS(str(tts_model), supported_langs=["ZH_MIX_EN"], core_ids="0")
    else:
        raise ValueError(f"Unsupported TTS backend: {backend}")
    print(f"[TTS] {backend} loaded", flush=True)
    return wake, recognizer, vad, speaker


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
        model.reset()
        self.last_debug = model.get_last_debug_result()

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


def synthesize_pcm(text, speaker):
    chunks = speaker.inference(text, "ZH_MIX_EN")
    if not chunks:
        raise RuntimeError("TTS returned no audio")
    audio = np.concatenate(chunks).reshape(-1)
    return np.rint(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")


def play_pcm(pcm, sample_rate, device):
    subprocess.run(
        ["aplay", "-q", "-D", device, "-t", "raw", "-f", "S16_LE",
         "-r", str(sample_rate), "-c", "1"],
        input=pcm.tobytes(), timeout=max(10, len(pcm) / sample_rate + 5), check=True,
    )


def play(text, speaker, device):
    play_pcm(synthesize_pcm(text, speaker), speaker.get_output_fs(), device)


def notify_ready():
    address = os.environ.get("NOTIFY_SOCKET")
    if address:
        if address.startswith("@"):
            address = "\0" + address[1:]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
            notify.sendto(b"READY=1", address)


def run_audio(config, answer):
    wake, recognizer, vad, speaker = load_models(config)
    capture_config = config["capture"]
    playback_device = config["playback"]["device"]
    wake_config = config["models"]["kws"]
    idle_seconds = config["conversation"]["listen_timeout_seconds"]
    listening = False
    ready = False
    print("Opening ALSA capture", flush=True)
    with capture_audio(capture_config) as read_frame:
        read_frame()
    wake_acknowledgement = synthesize_pcm("我在", speaker)
    print("[TTS] Playing startup announcement", flush=True)
    play("准备完成", speaker, playback_device)

    while True:
        with capture_audio(capture_config) as read_frame:
            if not ready:
                read_frame()
                notify_ready()
                ready = True
                print("Voice service ready; waiting for wake word", flush=True)
            detector = WakeDetector(wake, wake_config)
            while True:
                if not listening:
                    detector.wait(read_frame)
                    recording = QuestionRecording(wake_detected=True)
                    break
                recording = record_question(read_frame, vad, idle_seconds, detect_wake=detector.accept)
                if recording.wake_detected or recording.audio is not None:
                    break
                listening = False
        listening = True
        if recording.wake_detected:
            print("[TTS] Playing wake acknowledgement", flush=True)
            play_pcm(wake_acknowledgement, speaker.get_output_fs(), playback_device)
            continue
        results, _ = recognizer.inference([recording.audio])
        transcript = results[0]["text"].strip()
        print(f"[ASR] Recognition completed, text present: {bool(transcript)}", flush=True)
        if transcript:
            # The capture process closes before playback, so its audio is not fed back to ASR.
            text = answer(transcript)
            print("[TTS] Synthesizing and playing answer", flush=True)
            play(text, speaker, playback_device)
            print("[TTS] Playback completed", flush=True)
