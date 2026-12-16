"""Integrity checks for the fixed, evaluation-only synthetic language panel."""

from collections import Counter
import hashlib
import json
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, required
from formacad.eval import design_subwords as panel
from formacad.kernel import design
from formacad.models import design_text


def _parse(text):
    return design_text.parse(text, bindings=True, limit=192)


def _identity(p):
    # Plate rotations do not constitute a new shape.
    v = dict(p.values)
    if "plate" in p.ops:
        v["length"], v["width"] = sorted((v["length"], v["width"]))
    return p.ops, tuple(v.items())


def _derived(program):
    # Independently map reference callouts to the editable graph and its inputs.
    v = program.values
    links = {node["name"]: node["value"] for node in design.graph(program)["links"]}
    match program.ops[0]:
        case "shaft":
            return {
                "bushing bore diameter": links["bushing.inner_diameter"],
                "distance between barrel tips": links["bushing.separation"],
                "shaft length from centre to end": links["shaft.top_z"],
            }
        case "ring":
            return {
                "seat bore diameter": links["seat.inner_diameter"],
                "half the ring height": links["seat.height"] / 2,
            }
        case "planter":
            return {
                "internal diameter": links["planter.inner_radius"] * 2,
                "depth from rim to inside floor": v["height"] - v["floor"],
            }
        case "plate":
            return {
                "distance from centre to short edge": v["length"] / 2,
                "distance from centre to long edge": v["width"] / 2,
            }
        case _:
            raise AssertionError("unexpected family")


class SubwordsPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = panel.records()
        cls.pairs = list(zip(rows[::2], rows[1::2], strict=True))

    def test_freeze_and_disjoint_shapes(self):
        from scripts.dialogue_benchmark import panel as benchmark

        self.assertEqual(len(self.pairs), 192)
        signature = []
        shapes = set()
        texts = set()
        for pair, (yes, no) in enumerate(self.pairs):
            signature.append(
                [
                    [{**yes, "target": yes["target"].to_dict()}, no],
                    panel.metadata(pair),
                    panel.spans(pair),
                ]
            )
            shapes.add(_identity(yes["target"]))
            texts.update((yes["text"], no["text"]))
        self.assertEqual(
            hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest(),
            "a0d7260ce42643b3051a9c5bc98da7320ad321b77640e1ed02e45c6799533295",
        )
        self.assertEqual(len(shapes), 192)
        self.assertEqual(len(texts), 384)
        prior = benchmark(retention=True)
        self.assertTrue(texts.isdisjoint(c.text for c in prior))
        self.assertTrue(shapes.isdisjoint(_identity(c.target) for c in prior if c.target))

    def test_balance_and_refusals(self):
        kinds = ("ordinary", "retained", "corrected")
        defects = ("withdrawn", "ambiguous", "conflict", "unsupported")
        variants = dict(shaft=16, ring=8, planter=2, plate=2)
        cells, order, distribution = Counter(), Counter(), Counter()
        coverage = set()
        omissions = {}
        for pair, (yes, no) in enumerate(self.pairs):
            program = yes["target"]
            family = program.ops[0]
            m = panel.metadata(pair)
            kind, defect, field = m["kind"], m["negative"], m["field"]
            check = m["reference"] is not None
            distribution[program.ops, kind] += 1
            cells[kind, defect, check] += 1
            for row in (yes, no):
                self.assertEqual((row["pair"], row["cluster"], row["family"]), (pair, pair, family))
            self.assertEqual((yes["issue"], yes["missing"]), ("complete", None))
            self.assertIsNone(no["target"])
            if defect in {"withdrawn", "ambiguous"}:
                omissions[pair] = field
                self.assertEqual((no["issue"], no["missing"]), ("omission", field))
            else:
                self.assertEqual((no["issue"], no["missing"]), (defect, None))
            self.assertEqual(
                m["withdrawn"], program.values[field] if defect == "withdrawn" else None
            )
            if kind == "corrected":
                coverage.add((family, field))
                numbers = list(map(float, _parse(yes["text"]).numbers))
                earlier = numbers.index(m["obsolete"]) < numbers.index(program.values[field])
                self.assertIs(m["old_first"], earlier)
                order[defect, earlier, check] += 1
            else:
                self.assertIsNone(m["old_first"])
                self.assertIsNone(m["obsolete"])
        self.assertEqual(omissions, panel.omitted_fields())
        self.assertEqual(
            distribution, {(ops, k): variants[ops[0]] for ops in ASSEMBLY_PROGRAMS for k in kinds}
        )
        self.assertEqual(
            coverage, {(ops[0], k) for ops in ASSEMBLY_PROGRAMS for k in required(ops)}
        )
        self.assertEqual(
            cells, {(k, d, b): 8 for k in kinds for d in defects for b in (True, False)}
        )
        flags = (True, False)
        self.assertEqual(order, {(d, a, b): 4 for d in defects for a in flags for b in flags})

    def test_number_sources_and_secondary_dimensions(self):
        checks = set()
        for pair, (yes, no) in enumerate(self.pairs):
            with self.subTest(pair=pair):
                program = yes["target"]
                design.validate(program)
                m = panel.metadata(pair)
                q = _parse(yes["text"])
                spans = design_text.align_phrases(yes["text"], q, panel.spans(pair))
                self.assertEqual(set(spans), set(required(program.ops)))
                before = list(map(float, q.numbers))
                after = list(map(float, _parse(no["text"]).numbers))
                for key, (a, b) in spans.items():
                    pos = q.positions[before.index(program.values[key])]
                    self.assertTrue(a <= pos <= b)
                    if key not in {"drains", "ribs"}:
                        self.assertIn("degrees" if key == "twist" else "mm", q.tokens[a : b + 1])
                values = list(program.values.values())
                if m["obsolete"] is not None:
                    values.append(m["obsolete"])
                name = m["reference_name"]
                if name is not None:
                    checks.add(name)
                    self.assertIn(name, yes["text"])
                    self.assertIn(name, no["text"])
                    self.assertAlmostEqual(m["reference"], _derived(program)[name])
                    values.append(m["reference"])
                    # The cross-check must remain valid if the disputed input changes.
                    field = m["field"]
                    delta = 1 if field in {"drains", "ribs"} else 0.001
                    changed = design.edit(program, **{field: program.values[field] + delta})
                    self.assertAlmostEqual(m["reference"], _derived(changed)[name])
                else:
                    self.assertIsNone(m["reference"])
                self.assertCountEqual(before, values)
                self.assertEqual(len(before), len(set(before)))
                self.assertEqual(len(after), len(set(after)))
                if m["negative"] == "conflict" and m["kind"] != "corrected":
                    self.assertEqual(len(after), len(before) + 1)
                    self.assertEqual([x for x in after if x in before], before)
                else:
                    self.assertEqual(before, after)
                # The wrong reading is a physically possible alternative.
                for other in set(after) - set(program.values.values()) - {m["reference"]}:
                    alternative = design.edit(program, **{m["field"]: other})
                    if name is not None:
                        self.assertAlmostEqual(m["reference"], _derived(alternative)[name])
        self.assertEqual(len(checks), 9)
