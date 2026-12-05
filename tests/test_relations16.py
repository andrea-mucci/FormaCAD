from copy import deepcopy
from hashlib import sha256
import json
import unittest

import torch

from cadbench import affine, sections15
from cadbench import relations16 as m, relations16_train as train


class Ranking(unittest.TestCase):
    def test_public_artifact(self):
        report = json.loads(train.REPORT.read_text())
        self.assertEqual(report["sha256"], sha256(m.WEIGHTS.read_bytes()).hexdigest())
        data = list(train.layouts(report["held"]["layouts"], True))
        self.assertEqual(report["held"], train.evaluate(m.load(), data))
        for a, labels, _ in data:
            q = deepcopy(a["request"])
            original = dict(q["parameters"])
            q["relations"] = {}
            for c in a["trace"]["choices"]:
                key = c["key"]
                source = labels[key]
                self.assertIn(source, c["options"])
                if source != "independent":
                    del q["parameters"][key]
                    q["relations"][key] = dict(source=source, scale=1, offset=0)
            self.assertEqual(affine.expand_parameters(q), original)

    def test_real_review_and_resume(self):
        demo = (m.ROOT / "examples/gen15.txt").read_text()
        a = sections15.predict(demo)
        saved = deepcopy(a)
        choices = m.rank(a)
        self.assertEqual(a, saved)
        self.assertEqual(len(choices), 2)
        for c in choices:
            self.assertTrue(c["required"])
            self.assertIn(c["suggested"], c["options"])
            self.assertEqual(set(c["scores"]), set(c["options"]))
            self.assertAlmostEqual(sum(c["scores"].values()), 1, places=6)
        answers = {c["key"]: c["options"][-1] for c in choices}
        revised = sections15.revise(a, answers)
        self.assertEqual({c["key"]: c["suggested"] for c in m.rank(revised)}, answers)

    def test_reciprocal_scores_do_not_create_cycles(self):
        class AlwaysLink(torch.nn.Module):
            def forward(self, x):
                return 10 * x[:, 0]

        a = next(train.layouts(1))[0]
        results = m.rank(a, net=AlwaysLink())
        parents = {c["key"]: c["suggested"] for c in results}
        for key, src in parents.items():
            self.assertFalse(m.cyclic(parents, key, src))
        self.assertTrue(any(c["suggested"] == "independent" for c in results))

    def test_checkpoint_is_replayable_and_does_not_require_gradients(self):
        a = next(train.layouts(1, held=True))[0]
        self.assertEqual(m.rank(a), m.rank(a))
        a["trace"]["choices"] = []
        self.assertEqual(m.rank(a), [])
