import unittest
from unittest.mock import patch

from formacad.eval import intent_contrasts as contrasts, language


class IntentContrasts(unittest.TestCase):
    def test_representation_collisions(self):
        contrasts.validate()
        cases = contrasts.conditions()
        self.assertEqual(contrasts.ceiling(cases["explicit"]), 1)
        self.assertEqual(contrasts.ceiling(cases["last_turn_only"]), 0.5)
        self.assertEqual(language.vocabulary(cases["last_turn_only"])["unknown"], 0)
        self.assertEqual(language.vocabulary(cases["unknown_verb"])["unknown"], 2)
        self.assertEqual(contrasts.ceiling((("plug", "plug"), ("unblock",))), 2 / 3)

    def test_requires_opt_in_before_loading_weights(self):
        with patch.object(language, "verified_weights", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                contrasts.evaluate(None)

    def test_subsets_use_actual_prompts_and_keep_both_fits(self):
        from pathlib import Path
        import torch

        batch = dict(ids=list(range(10300000, 10300096)), planes=torch.zeros(96, 2, 1, 1))

        def predict(obs, tokens):
            return torch.zeros(96, 5), torch.zeros(96, 9)

        with (
            patch.object(language, "verified_weights"),
            patch.object(language.observation_cache, "read", return_value=batch),
            patch.object(language.torch, "load", return_value={"hashes": {"cache": "same"}}),
            patch.object(language, "digest", return_value="same"),
            patch.object(language.feedback_encoder, "load"),
            patch.object(language, "adapter", return_value=(predict, range(96))),
            patch.object(language.fluted, "design", return_value=dict(channels=2, through=1)),
        ):
            result = contrasts.evaluate(Path("."), legacy_registered_features=True)["conditions"]
        self.assertEqual(result["explicit"]["unknown"], 0)
        self.assertEqual(result["unknown_verb"]["token_oov"], 1 / 3)
        self.assertEqual(result["last_turn_only"]["attempted"], 384)
        self.assertEqual(result["last_turn_only"]["raw_intent_correct"], 192)
