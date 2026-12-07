import hashlib
import json
import unittest
from collections import Counter

from formacad.data.dialogs import cases, rules
from formacad.inspect.review_edit import propose


class DialogPanel(unittest.TestCase):
    def test_frozen_disjoint_panels(self):
        seen_text, seen_width, seen_groups = set(), set(), set()
        for split, designs, digest in (
            ("train", 128, "367c5b31f130b501fa206f5e3b0f31ec103a107a9aaaef851a4a4ecd0d40d986"),
            ("validation", 24, "3387593a8cf6c30432e92d96f7f75a01bf6511dd3d0032d0e255062db4f9e578"),
            ("test", 48, "197de609d1fdd1a8fdfc7d980fc17359ce33bf871ec41b7029418736a9d59088"),
        ):
            rows = cases(split)
            self.assertEqual(len(rows), designs * 8)
            self.assertEqual(
                hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), digest
            )
            texts = {tuple(row["turns"]) for row in rows}
            self.assertFalse(seen_text & texts)
            seen_text.update(texts)
            for start in range(0, len(rows), 8):
                group = rows[start : start + 8]
                first = group[0]
                width = first["program"]["width"]
                self.assertNotIn(width, seen_width)
                seen_width.add(width)
                self.assertNotIn(first["group"], seen_groups)
                seen_groups.add(first["group"])
                self.assertEqual(
                    Counter(row["label"] for row in group),
                    Counter(
                        [
                            "width+",
                            "width-",
                            "height+",
                            "height-",
                            "diameter+",
                            "diameter-",
                            "ask",
                            "ask",
                        ]
                    ),
                )
                for index in (0, 4):
                    left, right = group[index : index + 2]
                    self.assertEqual(left["turns"][1], right["turns"][1])
                    self.assertEqual(left["label"][:-1], right["label"][:-1])
                    self.assertNotEqual(left["label"], right["label"])
                for row in group:
                    for key in ("group", "program", "amount"):
                        self.assertEqual(row[key], first[key])
                    if split == "train":
                        self.assertEqual(rules(row["turns"]), row["label"])
                    if row["label"] == "ask":
                        self.assertEqual(rules(row["turns"]), "ask")
                        continue
                    field = row["label"][:-1]
                    old = row["program"][field]
                    change = row["amount"] * (1 if row["label"][-1] == "+" else -1)
                    preview = propose(
                        row["program"], dict(field=field, from_mm=old, to_mm=old + change)
                    )
                    self.assertFalse(preview["approved"])

    def test_rule_abstains_outside_grammar(self):
        for turns in (
            [],
            ["yes"],
            ["do not grow width", "yes"],
            ["grow width", "maybe"],
            ["grow width", "instead, shrink height or width"],
        ):
            self.assertEqual(rules(turns), "ask")
