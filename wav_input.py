"""Local WAV input for a running edge-voice service without audio hardware."""

from base64 import b64decode, b64encode
from io import BytesIO
import json
from pathlib import Path
import socket
import subprocess
import wave


DEFAULT_SOCKET = Path("/data/edge-agent/voice-deploy/run/voice.sock")
MAX_WAV = 384 * 1024
MAX_REQUEST = 2 * ((MAX_WAV + 2) // 3 * 4) + 1024
MAX_RESPONSE = 16 * 1024 * 1024


def receive(stream, limit):
    line = stream.readline(limit + 1)
    if not line.endswith(b"\n") or len(line) > limit:
        raise ValueError("Incomplete or oversized WAV socket message")
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("Expected a WAV socket object")
    return data


def send(connection, data, limit):
    packet = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
    if len(packet) > limit:
        raise ValueError("WAV socket message exceeds the size limit")
    connection.sendall(packet)


def wav_frames(audio, encoded, trailing_frames):
    if not isinstance(encoded, str):
        raise ValueError("Expected base64 WAV audio")
    payload = b64decode(encoded, validate=True)
    if len(payload) > MAX_WAV:
        raise ValueError("WAV file exceeds the size limit")
    with wave.open(BytesIO(payload), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, audio.RATE):
            raise ValueError("Expected a mono 16 kHz 16-bit PCM WAV")
        count = wav.getnframes()
        if not 0 < count <= 10 * audio.RATE:
            raise ValueError("Expected a nonempty WAV of at most 10 seconds")
        pcm = wav.readframes(count)
    if len(pcm) != 2 * count:
        raise ValueError("Incomplete WAV samples")
    samples = audio.np.frombuffer(pcm, dtype="<i2")
    size = audio.FRAME_SAMPLES
    samples = audio.np.pad(samples, (size, -len(samples) % size + trailing_frames * size))
    chunks = (samples.astype(audio.np.float32) / 32768.0).reshape((-1, size))
    return iter(chunks).__next__


def infer(request, config, models, answer, audio):
    wake, recognizer, vad, speaker = models
    wake_config = config["models"]["kws"]
    read_wake = wav_frames(audio, request.get("wake"), trailing_frames=4)
    question = request.get("question")
    read_question = wav_frames(audio, question, trailing_frames=10) if question is not None else None
    response = {"awake": False, "wake_word": wake_config["wake_word"], "max_hits": 0,
                "required_hits": wake_config["required_hits"]}
    best_score = -1.0

    def observe(hits, debug):
        nonlocal best_score
        response["max_hits"] = max(response["max_hits"], hits)
        candidate = debug.get("best_candidate") or {}
        tokens = candidate.get("tokens") or []
        score = sum(token["prob"] for token in tokens)
        if tokens and score > best_score:
            best_score = score
            response["candidate_tokens"] = tokens
            response["candidate_score"] = candidate["score"]
            response["candidate_rejection"] = debug.get("reject_reason", "")

    try:
        audio.wait_for_wake(read_wake, wake, wake_config, observe=observe)
    except StopIteration:
        return response
    response["awake"] = True
    if read_question is None:
        return response

    try:
        speech = audio.record_question(read_question, vad, config["conversation"]["listen_timeout_seconds"]).audio
    except StopIteration:
        speech = None
    if speech is None or not speech.size:
        raise RuntimeError("No complete speech segment found in the question WAV")
    results, _ = recognizer.inference([speech])
    transcript = results[0]["text"].strip() if results else ""
    if not transcript:
        raise RuntimeError("ASR returned no text for the question WAV")
    result = answer(transcript)
    pcm = audio.synthesize_pcm(result.reply, speaker)
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(speaker.get_output_fs())
        wav.writeframes(pcm.tobytes())
    response.update(transcript=transcript, intent=result.intent, reply=result.reply,
                    reply_wav=b64encode(output.getvalue()).decode("ascii"))
    print("[TTS] Reply WAV synthesized", flush=True)
    return response


def serve(config, answer, path):
    from fcntl import LOCK_EX, LOCK_NB, flock
    import bm1688_audio as audio

    with path.with_name(path.name + ".lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        models = audio.load_models(config)
        if path.is_socket():
            path.unlink()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(path))
            try:
                path.chmod(0o600)
                server.listen(4)
                print(f"[WAV] Listening at {path}", flush=True)
                audio.notify_ready()
                while True:
                    connection, _ = server.accept()
                    with connection, connection.makefile("rb") as stream:
                        connection.settimeout(5)
                        try:
                            request = receive(stream, MAX_REQUEST)
                            response = infer(request, config, models, answer, audio)
                            send(connection, response, MAX_RESPONSE)
                        except (EOFError, ValueError, OSError, RuntimeError, wave.Error, subprocess.SubprocessError) as error:
                            print(f"[WAV] Request failed: {error}", flush=True)
                            try:
                                send(connection, {"error": str(error)}, MAX_RESPONSE)
                            except OSError:
                                pass
            finally:
                path.unlink(missing_ok=True)


def encode_wav(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_WAV + 1)
    if len(data) > MAX_WAV:
        raise ValueError(f"{path}: WAV file exceeds the size limit")
    return b64encode(data).decode("ascii")


def send_wav(path, wake, question, output):
    if output and output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    request = {"wake": encode_wav(wake)}
    if question:
        request["question"] = encode_wav(question)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(120)
        connection.connect(str(path))
        send(connection, request, MAX_REQUEST)
        with connection.makefile("rb") as stream:
            response = receive(stream, MAX_RESPONSE)
    if "error" in response:
        raise RuntimeError(response["error"])
    reply_wav = response.pop("reply_wav", None)
    if reply_wav and output:
        with output.open("xb") as stream:
            stream.write(b64decode(reply_wav, validate=True))
        response["output"] = str(output)
    print(json.dumps(response, ensure_ascii=False, indent=2), flush=True)
    return 0 if response.get("awake") else 1
