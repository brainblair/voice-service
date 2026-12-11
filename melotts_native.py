"""Run the BM1688 MeloTTS VITS graph with the local Mandarin/English frontend."""

import json
from pathlib import Path
import re
import sys

import numpy as np


FRONTEND = Path(__file__).resolve().with_name("backends") / "service_tts_melotts"
GRAPH_INPUTS = ("x", "x_lengths", "tones", "sid", "noise_scale", "length_scale", "noise_scale_w")
LANGUAGE = "ZH_MIX_EN"
NUMBERS = re.compile(r"\d+(?:\.\d+)?")
ENGLISH_RUN = re.compile(r"([A-Za-z]+(?:[ '\u2019][A-Za-z]+)*)")
PUNCTUATION_END = re.compile(r"[，。！？；、,.!?;…]+\s*")


class MeloText:
    def __init__(self):
        vendor = str(FRONTEND / "vendor")
        if vendor not in sys.path:
            sys.path.insert(0, vendor)

        import cn2an
        import jieba
        import nltk

        data = str(FRONTEND / "nltk_data")
        resources = ("corpora/cmudict.zip", "taggers/averaged_perceptron_tagger.zip")
        for resource in resources:
            if not (Path(data) / resource).is_file():
                raise FileNotFoundError(f"MeloTTS language data missing: {resource}")
        if data not in nltk.data.path:
            nltk.data.path.insert(0, data)

        from g2p_en import G2p
        from backends.service_tts_melotts.split_utils import split_sentence
        from backends.service_tts_melotts.text.chinese import _g2p, replace_punctuation
        from backends.service_tts_melotts.text.symbols import language_tone_start_map

        self.english = G2p()
        self.mandarin = _g2p
        self.mandarin_punctuation = replace_punctuation
        self.num_to_chinese = cn2an.an2cn
        self.english_tone = language_tone_start_map["EN"]
        self.split_sentence = split_sentence
        self.tokenize = jieba.tokenize

    def sentences(self, text):
        text = NUMBERS.sub(lambda match: self.num_to_chinese(match[0]), text)
        return self.split_sentence(text, language_str=LANGUAGE)

    def phonemes(self, sentence):
        phones, tones = [], []
        for i, segment in enumerate(ENGLISH_RUN.split(sentence)):
            if not segment.strip():
                continue
            if i % 2 == 0:
                part, pitch, _ = self.mandarin([self.mandarin_punctuation(segment)])
                phones.extend(part)
                tones.extend(pitch)
                continue
            # Spell alarm acronyms such as GPS and PPS letter by letter.
            english = re.sub(r"\b[A-Z]{2,}\b", lambda match: " ".join(match[0]), segment)
            for phone in self.english(english):
                if not phone.strip():
                    continue
                base, stress = (phone[:-1], int(phone[-1]) + 1) if phone[-1:].isdigit() else (phone, 0)
                phones.append("V" if base.upper() == "V" else base.lower())
                tones.append(self.english_tone + stress)
        return phones, tones

    def chunks(self, sentence, max_phones):
        phones, tones = self.phonemes(sentence)
        if not phones:
            return
        if len(phones) <= max_phones:
            yield phones, tones
            return
        if len(sentence) < 2:
            raise ValueError("MeloTTS cannot fit one character in the model input")

        midpoint = len(sentence) / 2
        punctuation = [match.end() for match in PUNCTUATION_END.finditer(sentence)
                       if midpoint / 2 <= match.end() <= midpoint * 1.5]
        word_ends = [end for _, _, end in self.tokenize(sentence) if 0 < end < len(sentence)]
        split_at = min(punctuation or word_ends or [len(sentence) // 2],
                       key=lambda position: abs(position - midpoint))
        yield from self.chunks(sentence[:split_at].strip(), max_phones)
        yield from self.chunks(sentence[split_at:].strip(), max_phones)


class MeloTTS:
    def __init__(self, bmodel):
        from sophon import sail

        config = json.loads((FRONTEND / "ZH_config.json").read_text(encoding="utf-8"))
        self.symbols = {phone: index for index, phone in enumerate(config["symbols"])}
        self.sample_rate = config["data"]["sampling_rate"]
        self.speaker_id = config["data"]["spk2id"]["ZH"]
        self.add_blank = config["data"]["add_blank"]
        self.text = MeloText()
        self.engine = sail.Engine(str(bmodel), 0, sail.IOMode.SYSIO)
        self.graph = self.engine.get_graph_names()[0]
        if set(self.engine.get_input_names(self.graph)) != set(GRAPH_INPUTS):
            raise ValueError("MeloTTS requires the seven-input BM1688 VITS BModel")
        self.output, = self.engine.get_output_names(self.graph)
        width = self.engine.get_input_shape(self.graph, "x")[-1]
        self.max_phones = (width - 5) // 2 if self.add_blank else width - 2
        if self.max_phones < 1:
            raise ValueError("MeloTTS model has an invalid input shape")

    def get_output_fs(self):
        return self.sample_rate

    def _infer_chunk(self, phones, tones):
        ids = [self.symbols["_"], *(self.symbols.get(phone, self.symbols["UNK"]) for phone in phones), self.symbols["_"]]
        tones = [0, *tones, 0]
        if self.add_blank:
            blank_ids, blank_tones = [0] * (2 * len(ids) + 1), [0] * (2 * len(tones) + 1)
            blank_ids[1::2], blank_tones[1::2] = ids, tones
            ids, tones = blank_ids, blank_tones
        inputs = {
            "x": np.asarray([ids], dtype=np.int32),
            "x_lengths": np.asarray([len(ids)], dtype=np.int32),
            "tones": np.asarray([tones], dtype=np.int32),
            "sid": np.asarray([self.speaker_id], dtype=np.int32),
            "noise_scale": np.asarray([0.6], dtype=np.float32),
            "length_scale": np.asarray([1.0], dtype=np.float32),
            "noise_scale_w": np.asarray([0.8], dtype=np.float32),
        }
        waveform = self.engine.process(self.graph, inputs, [0])[self.output]
        audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if not audio.size or not np.isfinite(audio).all():
            raise RuntimeError("MeloTTS returned invalid audio")
        peak = np.max(np.abs(audio))
        return audio / peak if peak else audio

    def inference(self, text, language):
        if language != LANGUAGE:
            raise ValueError(f"MeloTTS language must be {LANGUAGE}")
        audio = []
        for sentence in self.text.sentences(text):
            for phones, tones in self.text.chunks(sentence, self.max_phones):
                audio.append(self._infer_chunk(phones, tones))
                audio.append(np.zeros(self.sample_rate // 20, dtype=np.float32))
        return audio
