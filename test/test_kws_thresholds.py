"""Exercise KWS per-character gates with synthetic CTC probabilities."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bm1688_audio import keyword_token_thresholds

with patch.dict(sys.modules, {name: Mock() for name in (
    "sophon", "sophon.sail", "SILK2", "SILK2.Tools", "SILK2.Tools.logger",
    "soundfile", "scipy", "scipy.fft", "scipy.signal",
)}):
    from backends.service_kws_v2.model import SanmKWSOnlineBModel


class KwsThresholdsTest(unittest.TestCase):
    def decode(self, word, probabilities, config):
        model = SanmKWSOnlineBModel.__new__(SanmKWSOnlineBModel)
        model.logger = Mock()
        model.blank_id = 0
        model.vocab = dict(enumerate(("<blank>", "你", "好", "小", "亚", "信")))
        model.token_to_id = {token: index for index, token in model.vocab.items()}
        model.set_keywords([word])
        model.set_threshold(0.75, 0.75)
        model.default_token_threshold = 0.50
        model.min_all_token_score = 0.10
        model.token_thresholds = {}
        model.optional_token_floors = {}
        model.keyword_token_thresholds = {word: keyword_token_thresholds(config, word)}
        ctc = np.zeros((len(word), len(model.vocab)))
        for index, (character, probability) in enumerate(zip(word, probabilities)):
            ctc[index, model.token_to_id[character]] = probability
            ctc[index, model.blank_id] = 1 - probability
        decoded, _ = model._postprocess(ctc)
        return decoded, model.get_last_debug_result()

    def test_user_selected_character_threshold_controls_acceptance(self):
        word = "你好小信"
        probabilities = (0.98, 0.97, 0.96, 0.06)
        self.assertEqual("", self.decode(word, probabilities, {})[0])
        config = {"token_thresholds": {word: {"信": 0.05}}}
        decoded, debug = self.decode(word, probabilities, config)
        self.assertEqual(word, decoded)
        self.assertEqual(0.05, debug["best_candidate"]["tokens"][-1]["threshold"])
        config["token_thresholds"][word]["信"] = 0.08
        self.assertEqual("", self.decode(word, probabilities, config)[0])

    def test_legacy_and_new_thresholds_apply_to_the_active_wake_word(self):
        word = "你好小亚"
        config = {"suffix_thresholds": {word: {"亚": 0.02}},
                  "token_thresholds": {"你好小信": {"信": 0.9}}}
        probabilities = (0.99, 1.0, 0.99, 0.05)
        self.assertEqual(word, self.decode(word, probabilities, config)[0])
        config["token_thresholds"][word] = {"亚": 0.06}
        self.assertEqual("", self.decode(word, probabilities, config)[0])

    def test_prefix_and_single_character_overrides_preserve_whole_word_floor(self):
        word = "你好小信"
        config = {"token_thresholds": {word: {"你": 0.65}, "信": {"信": 0.60}}}
        self.assertEqual(word, self.decode(word, (0.70, 0.98, 0.90, 0.90), config)[0])
        self.assertEqual("信", self.decode("信", (0.80,), config)[0])
        self.assertEqual("", self.decode("信", (0.70,), config)[0])

    def test_override_must_be_a_character_in_the_configured_word(self):
        for character, threshold in (("亚", 0.1), ("小信", 0.1), ("信", 0), ("信", True)):
            with self.subTest(character=character, threshold=threshold):
                with self.assertRaisesRegex(ValueError, "Invalid KWS threshold"):
                    keyword_token_thresholds({"token_thresholds": {"你好小信": {character: threshold}}}, "你好小信")


if __name__ == "__main__":
    unittest.main()
