import json
from pathlib import Path
import tempfile
import unittest

import torch

from cadbench import cards20, language21 as lang, language21_eval as ev, language21_train as train


def forced(kind=None):
    model = lang.network()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        if kind is not None:
            model[-1].bias[lang.LABELS.index(kind)] = 12
    return model.eval()


def fixture():
    r = cards20.cards("train")[0]
    return dict(
        **r,
        split="train",
        decision="accepted",
        review_required=False,
        eligible_for_exact_edit=True,
        human_authored=True,
        consent_local_only=True,
        author="fixture",
        text="Example for schema tests.",
        source_operation=cards20.operation(r["before"]),
    )


class Language(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.recipes = {cards20.operation(r["before"]): r["before"] for r in cards20.cards("test")}

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_review_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            row = fixture()

            def read(*rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return train.reviewed(path)

            self.assertEqual(read(row), [row])
            for change in [
                dict(split="test"),
                dict(consent_local_only=False),
                dict(target="through"),
                dict(decision="held"),
                dict(review_required=True),
                dict(human_authored=False),
                dict(after=row["before"]),
                dict(id="0" * 64),
            ]:
                with self.assertRaises(ValueError):
                    read(dict(row, **change))
            with self.assertRaises(ValueError):
                read(row, row)

    def test_holdout(self):
        r = fixture()
        other = dict(r, id="b", text="different example")
        rows = [r, dict(r, author="another"), dict(r, id="c", text=r["text"].upper()), other]
        self.assertEqual(ev.holdout(rows, r), [other])

    def test_abstain(self):
        base = self.recipes["through"]
        for text in [
            "",
            "either seal or open",
            "do not plug it",
            "add a floor 2 mm high",
            "make a pocket and a tube",
            "rotate the part",
        ]:
            self.assertEqual(lang.route(forced("solid"), base, text)["action"], "ask")
        for kind in [None, "ask", "through"]:
            self.assertEqual(lang.route(forced(kind), base, "plug this")["action"], "ask")

    def test_dimension_question_and_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.recipes["solid"]
            model = forced("cavity")
            a = Path(tmp) / "question"
            result = lang.execute(model, base, "create a blind recess", a)
            self.assertEqual(result["action"], "ask")
            self.assertFalse((a / "part.step").exists())
            b = Path(tmp) / "result"
            result = lang.execute(model, base, "create a blind recess", b, opening_scale=0.61)
            self.assertTrue(result["checks"]["step_reopened"])
            recipe = json.loads((b / "recipe.json").read_text())
            self.assertEqual(recipe["outer"], base["outer"])
            self.assertEqual(cards20.operation(recipe), "cavity")
            with self.assertRaises(ValueError):
                lang.route(model, base, "create a blind recess", 1.1)

    def test_continue_concentric_cut(self):
        base = self.recipes["cavity"]
        d = lang.route(forced("through"), base, "pierce both ends")
        result = lang.revise(base, d)
        self.assertEqual(cards20.operation(result), "through")
        self.assertAlmostEqual(lang.edit20.learned_ratio(result), lang.edit20.learned_ratio(base))

    def test_synthetic_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            train.train(None, folder)
            model = lang.load(folder / "model.pt")
            d = lang.route(model, self.recipes["through"], "make it solid")
            self.assertEqual((d["action"], d["target"]), ("propose", "solid"))
            score = ev.synthetic(model)
            self.assertEqual(score["clear"]["attempts"], 24)
            self.assertEqual(score["ambiguous"], 12)

    def test_review_uses_card_identity(self):
        from cadbench.language21_review import accept

        cards = cards20.cards("train")
        batch = dict(
            schema=cards20.SCHEMA,
            split="train",
            author="fixture",
            consent=True,
            responses=[dict(id=r["id"], text="fixture only") for r in reversed(cards)],
        )
        raw = json.dumps(batch).encode()
        rows = accept(raw, [2, 1])
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in cards[:2]])
        for bad in ([0], [7], [2, 2], []):
            with self.assertRaises(ValueError):
                accept(raw, bad)
        with self.assertRaises(ValueError):
            accept(json.dumps(dict(batch, split="test")).encode(), [1])
