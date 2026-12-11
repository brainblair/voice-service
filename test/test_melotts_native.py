from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bm1688_audio
import melotts_native


class MeloTtsNativeTest(unittest.TestCase):
    def test_speaker_uses_bmodel_path_and_sail_audio_contract(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bmodel = root / "melotts.bmodel"
            bmodel.touch()
            config = {"symbols": ["_", "n", "i", "UNK"], "data": {
                "sampling_rate": 44100, "spk2id": {"ZH": 1}, "add_blank": True,
            }}
            (root / "ZH_config.json").write_text(json.dumps(config), encoding="utf-8")
            sail = Mock()
            engine = sail.Engine.return_value
            engine.get_graph_names.return_value = ["vits"]
            engine.get_input_names.return_value = list(melotts_native.GRAPH_INPUTS)
            engine.get_output_names.return_value = ["y_Tanh"]
            engine.get_input_shape.return_value = [1, 9]
            engine.process.return_value = {"y_Tanh": np.asarray([[[-0.1, 0.2]]], dtype=np.float32)}
            with (patch.dict(sys.modules, {"sophon": Mock(sail=sail)}),
                  patch.object(melotts_native, "FRONTEND", root),
                  patch.object(melotts_native, "MeloText") as frontend):
                frontend.return_value.sentences.return_value = ["你好"]
                frontend.return_value.chunks.return_value = [(["n", "i"], [3, 3]), (["n"], [3])]
                speaker = bm1688_audio.load_speaker({"backend": "melotts", "melotts_bmodel": str(bmodel)})
                chunks = speaker.inference("你好", melotts_native.LANGUAGE)

            sail.Engine.assert_called_once_with(str(bmodel.resolve()), 0, sail.IOMode.SYSIO)
            self.assertEqual(44100, speaker.get_output_fs())
            self.assertEqual(2, engine.process.call_count)
            graph, inputs, cores = engine.process.call_args_list[0].args
            self.assertEqual(("vits", [0]), (graph, cores))
            self.assertEqual(set(melotts_native.GRAPH_INPUTS), inputs.keys())
            np.testing.assert_array_equal(inputs["x"], [[0, 0, 0, 1, 0, 2, 0, 0, 0]])
            np.testing.assert_array_equal(inputs["x_lengths"], [9])
            self.assertEqual(np.int32, inputs["tones"].dtype)
            self.assertEqual(np.float32, inputs["length_scale"].dtype)
            self.assertEqual(2, len(chunks))
            np.testing.assert_array_equal(np.concatenate(chunks), [-0.5, 1.0, -0.5, 1.0])

    def test_tts_resamples_both_native_rates_without_changing_pitch_or_length(self):
        speaker = Mock()
        for rate in (44100, 24000):
            with self.subTest(rate=rate):
                speaker.get_output_fs.return_value = rate
                time = np.arange(rate) / rate
                samples = 0.25 * np.sin(2 * np.pi * 1000 * time) + 0.25 * np.sin(2 * np.pi * 10000 * time)
                speaker.inference.return_value = [samples[:rate // 2], samples[rate // 2:]]
                pcm = bm1688_audio.synthesize_pcm("你好", speaker)
                self.assertEqual(16000, len(pcm))
                self.assertEqual(np.int16, pcm.dtype)
                spectrum = np.abs(np.fft.rfft(pcm))
                self.assertEqual(1000, int(np.argmax(spectrum)))
                self.assertLess(spectrum[6000], 0.01 * spectrum[1000])

    def test_long_input_keeps_word_phonemes_together(self):
        frontend = melotts_native.MeloText.__new__(melotts_native.MeloText)
        phonemes = {"确": ["q", "ue"], "认": ["r", "en"], "设": ["sh", "e"], "备": ["b", "ei"]}
        def encode(sentence):
            phones = [phone for char in sentence for phone in phonemes[char]]
            return phones, [4] * len(phones)
        frontend.phonemes = encode
        frontend.tokenize = lambda sentence: [(sentence[:2], 0, 2), (sentence[2:], 2, len(sentence))]

        chunks = list(frontend.chunks("确认设备", 5))
        self.assertEqual([encode("确认"), encode("设备")], chunks)
