import unittest
from unittest.mock import patch

from cadbench import unified, unified_replay


class ReplayTests(unittest.TestCase):
    def test_clause_labels_and_order(self):
        with patch.object(unified_replay, "COUNT", 64):
            rows = list(unified_replay.replay())
            self.assertEqual(rows, list(unified_replay.replay()))
        self.assertEqual(len(rows), 256)
        kinds = unified.HEADS["kind"]
        relative = rows[64:192]
        self.assertEqual({kinds[t[0]] for _, _, t in relative[::2]}, {"plate", "hole"})
        for i in range(0, len(relative), 2):
            self.assertEqual({kinds[t[0]] for _, _, t in relative[i : i + 2]}, {"plate", "hole"})
        self.assertTrue(any("#" in words for words, _, _ in rows[192:]))
        self.assertTrue(any("rightangle" in words for words, _, _ in rows[192:]))
        for words, roles, tags in rows:
            kind = kinds[tags[0]]
            expected = unified.fields(kind, "rightangle" in words)
            self.assertCountEqual([unified.ROLES[i] for i in roles if i != -100], expected)
            self.assertEqual([i != -100 for i in roles], [w in ("@", "#") for w in words])
            self.assertEqual(tags[1:] == [-100] * 3, kind == "plate")

    def test_reject_nontraining_before_tokenization(self):
        with self.assertRaisesRegex(ValueError, "training"):
            list(unified_replay._single([dict(split="train"), dict(split="validation")]))
        with patch.object(unified_replay.relative_plus, "variant", return_value=dict(split="test")):
            with self.assertRaisesRegex(ValueError, "training"):
                next(unified_replay._relative())
