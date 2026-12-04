import json
from pathlib import Path
import unittest

import torch

from cadbench import corpus9, model9, model9_train, pointers9, study9
from cadbench import human7_joint as joint

OUT = Path(__file__).resolve().parents[1] / "results/gen9"


class Study(unittest.TestCase):
    def test_transfer_padding_and_isolation(self):
        net, vocab = model9.load()
        rows = ["a hole", "a longer line about the hole through the plate"]
        classifier = study9.Classifier(net, True).eval()
        with torch.inference_mode():
            a = classifier(*joint.encode(rows[:1], vocab))[0]
            b = classifier(*joint.encode(rows, vocab))[0]
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "Training split"):
            joint.fit(net, vocab, [dict(split="test")], 1, True, classifier=study9.Classifier)

    def test_removed_terms_do_not_modify_checkpoint(self):
        net, _ = model9.load()
        for component, prefix in (("content", "query."), ("proximity", "bias.")):
            before = {k: v.clone() for k, v in net.state_dict().items()}
            trial = study9.ablate(net, component)
            changed = [k for k, v in trial.state_dict().items() if not torch.equal(v, before[k])]
            self.assertTrue(changed)
            self.assertTrue(all(k.startswith(prefix) for k in changed))
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in net.state_dict().items()))

    def test_audit_and_diagnostic(self):
        row = next(model9_train.public_rows())
        self.assertIsInstance(corpus9.encoded(row), bool)
        with self.assertRaises(ValueError):
            corpus9.encoded(row | dict(spans={}))
        net, vocab = model9.load()
        counts = pointers9.measure([row], net, vocab)
        self.assertEqual(
            counts["owner"],
            sum(len(model9.w.FIELDS[f["kind"]]) for f in row["request"]["features"]),
        )
        self.assertEqual(counts["source"], len(row["request"].get("relations", {})))

    def test_published_comparisons(self):
        def load(name):
            return json.loads((OUT / (name + ".json")).read_text())

        study = load("study")
        human = load("human")
        self.assertEqual(study["train"], human["train"])
        self.assertEqual(study["test"], sum(g["n"] for g in human["totals"].values()))
        self.assertEqual(len(study["transfer"]), 6)
        for run in study["transfer"]:
            if not run["update"]:
                self.assertEqual(run["after"], study["original"])
            self.assertEqual(len(run["after"]["outcomes"]), len(load("wording9")["rows"]))
        self.assertEqual(load("pointers"), pointers9.run())
