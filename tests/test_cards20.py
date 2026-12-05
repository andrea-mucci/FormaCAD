import unittest
from cadbench import cards20 as c


class Cards(unittest.TestCase):
    def batch(self, split):
        return dict(
            schema=c.SCHEMA,
            author="fixture",
            consent=True,
            split=split,
            responses=[dict(id=x["id"], text="test fixture") for x in c.cards(split)],
        )

    def test_scope_and_separation(self):
        train, test = self.batch("train"), self.batch("test")
        self.assertEqual(len(c.validate([train])), 6)
        with self.assertRaises(ValueError):
            c.validate([train, test])
        test["author"] = "other"
        rows = c.validate([train, test])
        self.assertEqual(len({r["id"] for r in rows}), 12)
        self.assertTrue(all(r["review_required"] for r in rows))
        for batches in [[train, train], [dict(train, consent=False)], [dict(train, split="test")]]:
            with self.assertRaises(ValueError):
                c.validate(batches)

    def test_edits_and_recovery(self):
        for split in ("train", "test"):
            old = c._pairs(split, legacy=True)
            pairs = c.cards(split)
            self.assertEqual(len({(c.operation(r["before"]), r["target"]) for r in pairs}), 6)
            for i, (a, b) in enumerate(zip(old, pairs, strict=True)):
                self.assertEqual(a["id"] == b["id"], i >= 3)
                self.assertEqual(b["before"]["outer"], b["after"]["outer"])
                self.assertNotEqual(c.operation(b["before"]), c.operation(b["after"]))
                self.assertEqual(c.operation(b["after"]), b["target"])
            batch = self.batch(split)
            batch["responses"] = [
                dict(id=r["id"], text=f"original answer {i}")
                for i, r in reversed(list(enumerate(old)))
            ]
            with self.assertRaises(ValueError):
                c.validate([batch])
            with self.assertRaises(ValueError):
                c.render(split, batch, [1])
            page = c.render(split, batch, [4, 5])
            self.assertIn("original answer 3", page)
            self.assertIn("original answer 4", page)
            self.assertNotIn("original answer 5", page)
            self.assertNotIn("original answer 0", page)
