"""Check contextual targets independently of the model and the sampler's ranking code."""

from collections import Counter
import re
import unittest

from cadbench.context_data import COUNTS, RELATIONS, data
from cadbench.unified_geometry import compile_graph


def select(relation, bosses, p):
    if relation == "earliest":
        return min(bosses)
    if relation == "latest":
        return max(bosses)
    key = {
        "leftmost": "x",
        "rightmost": "x",
        "widest": "diameter",
        "narrowest": "diameter",
        "tallest": "height",
        "shortest": "height",
    }[relation]
    values = {p[f[key]]: i for i, f in bosses.items()}
    if len(values) == 0:
        raise ValueError("No candidate")
    return values[(min if relation in ("leftmost", "narrowest", "shortest") else max)(values)]


class ContextDataTests(unittest.TestCase):
    def test_targets_and_splits(self):
        seen = set()
        templates = {}
        counts = Counter()
        for split in COUNTS:
            for r in data(split):
                counts[split] += 1
                self.assertNotIn(r["prompt"], seen)
                seen.add(r["prompt"])
                template = re.sub(r"[+-]?\d+(?:\.\d+)? (?:mm|cm)", "@", r["prompt"])
                self.assertEqual(templates.setdefault(template, split), split)
                request = r["request"]
                p = request["parameters"]
                bosses = {}
                clauses = r["prompt"].split(". ")
                for i, (clause, f) in enumerate(
                    zip(clauses[1:], request["features"], strict=True), 1
                ):
                    if f["kind"] == "boss":
                        bosses[i] = f
                    if "parent" not in f:
                        continue
                    (relation,) = set(re.findall("[a-z]+", clause)) & set(RELATIONS)
                    self.assertEqual(f["parent"], select(relation, bosses, p))
                    if relation not in ("earliest", "latest"):
                        # Even after a ranking reversal, the graph must follow the original feature.
                        self.assertTrue(
                            any(
                                select(relation, bosses, p | e) != f["parent"]
                                for e in request["edits"]
                            )
                        )
                    held_phrase = " as support" in clause or "on top of the" in clause
                    self.assertEqual(held_phrase, r["group"] == "wording")
                self.assertEqual(len(bosses) == 4, r["group"] == "length")
        self.assertEqual(counts, COUNTS)

    def test_contrasts_keep_cut_instructions_and_change_required_parent(self):
        rows = list(data("context"))
        self.assertEqual(Counter(r["relation"] for r in rows), {k: 8 for k in RELATIONS})
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a["pair"], b["pair"])
            i = next(i for i, f in enumerate(a["request"]["features"]) if "parent" in f)
            self.assertEqual(a["prompt"].split(". ")[i + 1 :], b["prompt"].split(". ")[i + 1 :])
            self.assertNotEqual(
                a["request"]["features"][i]["parent"], b["request"]["features"][i]["parent"]
            )
            for row in (a, b):
                graph = compile_graph(row["request"])
                self.assertEqual(graph["metadata"]["frame_features"], row["request"]["features"])
