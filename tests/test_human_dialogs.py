import json
from pathlib import Path
import tempfile
import unittest

from formacad.data import dialogs, human_dialogs as panel
from formacad.inspect.review_edit import propose


def replace(path, **changes):
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **changes)))


class HumanDialogs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "panel"
        panel.prepare(self.root)

    def fill(self):
        replace(self.root / "curator.json", **dict.fromkeys(panel.CURATOR, True))
        for index in range(panel.WRITERS):
            path = self.root / f"writer-{index + 1}.json"
            tasks = json.loads(path.read_text())["tasks"]
            for i, task in enumerate(tasks):
                task["turns"] = [f"fixture {i}", "ok"]
            replace(
                path,
                tasks=tasks,
                authored_independently_without_assistance=True,
                consent_local_evaluation=True,
            )

    def review(self):
        panel.blind(self.root)
        path = self.root / "readback.json"
        items = json.loads(path.read_text())["items"]
        for item in items:
            self.assertEqual(set(item), {"key", "program", "amount", "turns", "answer"})
            item["answer"] = "ask"
        replace(path, items=items, independent_and_blind=True, consent_local_evaluation=True)

    def test_full_denominator_and_disjoint_designs(self):
        self.fill()
        self.review()
        rows, stats = panel.checked(self.root)
        self.assertEqual(rows, panel.load(self.root))
        self.assertEqual(stats, dict(writers=8, dialogues=48, reader_disagreements=32))
        widths = {row["program"]["width"] for row in rows}
        self.assertEqual(len(widths), 8)
        for split in ("train", "validation", "test"):
            self.assertFalse(
                widths.intersection(x["program"]["width"] for x in dialogs.cases(split))
            )
        for row in rows:
            label = row["label"]
            if label != "ask":
                field = label[:-1]
                old = row["program"][field]
                delta = row["amount"] if label[-1] == "+" else -row["amount"]
                propose(row["program"], dict(field=field, from_mm=old, to_mm=old + delta))

    def test_attestations_and_binding(self):
        with self.assertRaises(ValueError):
            panel.blind(self.root)
        self.fill()
        with self.assertRaises(ValueError):
            panel.load(self.root)
        self.review()
        path = self.root / "writer-1.json"
        original = path.read_text()
        for changes in (dict(consent_local_evaluation=1), dict(split="train"), dict(amount_mm=9)):
            replace(path, **changes)
            with self.assertRaises(ValueError):
                panel.load(self.root)
            path.write_text(original)
        for i, text in (
            (1, "different reply"),
            (2, " "),
            (2, "é" * 257),
            (2, "changed after review"),
        ):
            tasks = json.loads(original)["tasks"]
            tasks[i]["turns"][1] = text
            replace(path, tasks=tasks)
            with self.assertRaises(ValueError):
                panel.load(self.root)
        with self.assertRaises(FileExistsError):
            panel.prepare(self.root)
