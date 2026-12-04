import random
import unittest
from cadbench import relative, relative_plus
from cadbench.relative_plus_eval import targets


class ExpandedRelativeTests(unittest.TestCase):
    def test_seeded_roles_and_guarded_graphs(self):
        rng = random.Random(17)
        patterns = set()
        for i in range(80):
            r = relative_plus.variant(rng, "train", i)
            words, mentions = relative.parse(r["prompt"])
            self.assertEqual(words, r["words"])
            self.assertEqual(
                dict(zip(r["bindings"], [v for _, v in mentions])), r["request"]["parameters"]
            )
            relative.compile_graph(r["request"])
            patterns.add(r["request"]["pattern"]["mirror"])
        self.assertEqual(patterns, set(relative.CHOICES["mirror"]))

    def test_locked_author_set(self):
        old, fresh = targets()
        self.assertEqual(len(old), 72)
        self.assertEqual(len(fresh), 16)
        for r in fresh:
            _, mentions = relative.parse(r["prompt"])
            self.assertEqual(
                dict(zip(r["bindings"], [v for _, v in mentions])), r["request"]["parameters"]
            )
            relative.compile_graph(r["request"])
