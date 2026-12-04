import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from cadbench.language import choose, decide, inspect_prompt, main, original, verify_variant
from cadbench.language_eval import blind, summary, verified
from cadbench.hybrid_native import graph_digest
from cadbench.hybrid_geometry import compile_graph


class LanguageTests(unittest.TestCase):
    def test_calibration_and_denominator(self):
        low = dict(confidence=0.52, issues=[], exact=False)
        high = dict(confidence=0.89, issues=[], exact=True)
        blocked = dict(high, issues=["unknown"])
        policy = choose([low] * 20 + [high] * 40 + [blocked] * 30)
        self.assertEqual(policy["threshold"], 0.6)
        self.assertFalse(decide(blocked, policy)["accept"])
        self.assertTrue(decide(high, policy)["accept"])
        self.assertIsNone(choose([high] * 39)["threshold"])
        self.assertFalse(decide(high, {"threshold": None})["accept"])
        rows = [dict(tokens=None, v2={"accept": flag}, matches=None) for flag in [True, False]]
        self.assertEqual(summary(rows)["wrong_accepted"], 1)

    def test_invalid_input_and_no_export(self):
        self.assertTrue(inspect_prompt(None, "unknown size")["issues"])
        with (
            TemporaryDirectory() as d,
            patch("cadbench.language.load_policy", return_value=(None, {"threshold": 0.8})),
            patch("cadbench.language.export_request") as export,
        ):
            out = Path(d) / "wrong"
            with (
                patch("sys.argv", ["language", "predict", "unknown size", "--output", str(out)]),
                self.assertRaises(SystemExit) as caught,
            ):
                main()
            self.assertEqual(caught.exception.code, 2)
            export.assert_not_called()
            self.assertFalse(out.exists())

    def test_source_identity_and_edit_required(self):
        r = original()[0]
        variant = dict(r, permutation=list(range(len(r["values"]))))
        verify_variant(r, variant)
        with self.assertRaises(ValueError):
            verify_variant(r, dict(variant, edits=[]))
        e = dict(
            ok=True,
            graph_sha256=graph_digest(compile_graph(r["tokens"], r["values"])),
            checks=[{"edit": v} for v in [{}, *r["edits"]]],
        )
        verified(r, {r["id"]: e})
        e["checks"].pop()
        with self.assertRaises(ValueError):
            verified(r, {r["id"]: e})

    def test_frozen_challenge(self):
        records = list(blind())
        self.assertEqual(sum(r["tokens"] is not None for r in records), 40)
        self.assertEqual(sum(r["tokens"] is None for r in records), 16)

    def test_known_terms_can_pass_but_unfamiliar_and_negated_requests_stop(self):
        import numpy as np
        from cadbench.hybrid_model import OPS

        class Fixed:
            vocab = set("disk diameter thickness not".split())

            def scores(self, texts):
                a = np.zeros((4, len(OPS)))
                b = np.zeros((9, 3))
                a[:, 0] = 15
                a[0, OPS.index("disk")] = 30
                b[:, 0] = 15
                b[0, 1] = b[1, 2] = 30
                return [(a, b)]

        base = "Disk diameter 80 mm thickness 10 mm"
        for suffix, expected in [
            ("", True),
            (" not", False),
            (" angled", False),
            (" mysterious", False),
        ]:
            pred = inspect_prompt(Fixed(), base + suffix)
            self.assertEqual(decide(pred, {"threshold": 0.9})["accept"], expected)
            self.assertIn("?", pred["question"])
        low = decide(inspect_prompt(Fixed(), base), {"threshold": 1.0})
        self.assertFalse(low["accept"])
        self.assertIn(low["question"], low["issues"])
