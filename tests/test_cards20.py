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
