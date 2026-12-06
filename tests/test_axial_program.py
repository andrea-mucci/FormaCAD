import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from formacad.data import axial_examples as examples
from formacad.kernel import axial_program as program


class AxialProgramTests(unittest.TestCase):
    def test_brep_round_trip_and_linked_edits(self):
        with TemporaryDirectory() as temp:
            seen = set()
            for i in range(4):
                target = examples.recipe("train", i)
                seen.add((target["solid"], target["through"]))
                before = json.loads(json.dumps(target))
                edited = program.edit(
                    target,
                    width=target["width"] + 4,
                    height=target["height"] + 3,
                    center=[14, -12, 5],
                )
                self.assertEqual(target, before)
                if edited["through"]:
                    self.assertEqual(edited["height"], edited["depth"])
                else:
                    self.assertEqual(edited["depth"], before["depth"])
                if edited["solid"] == "cylinder":
                    self.assertEqual(edited["length"], edited["width"])
                folder = Path(temp) / str(i)
                report = program.export(edited, folder)
                self.assertEqual(report["stage"], "STEP round-trip")
                self.assertEqual(report["measured"]["genus"], int(edited["through"]))
                self.assertEqual(json.loads((folder / "program.json").read_text()), edited)
                self.assertTrue((folder / "part.step").is_file())
                with self.assertRaises(FileExistsError):
                    program.export(edited, folder)
            self.assertEqual(len(seen), 4)

    def test_reject_inconsistent_or_nonphysical_program(self):
        target = dict(
            solid="cylinder",
            through=True,
            width=40,
            length=40,
            height=20,
            depth=20,
            diameter=8,
            center=[1, 2, -7],
        )
        for change in (
            dict(length=39),
            dict(depth=19),
            dict(diameter=40),
            dict(center=[0, 0, np.inf]),
            dict(extra=1),
            dict(through=False),
            dict(through=1),
            dict(width=True),
            dict(solid="sphere"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                program.validate({**target, **change})
        blind = program.edit(target, through=False, depth=8)
        self.assertFalse(program.measure(program.build(blind))["through"])

    def test_frozen_partitions_and_normalized_duplicates(self):
        seen = set()
        streams = set()
        for split, count in examples.COUNTS.items():
            for i in range(count):
                target = examples.recipe(split, i)
                key = examples.identity(target)
                self.assertNotIn(key, seen)
                seen.add(key)
                stream = examples.seed(split, i)
                self.assertNotIn(stream, streams)
                streams.add(stream)
                self.assertNotEqual(target["center"][2] - target["height"] / 2, 0)
                duplicate = dict(target, center=[0, 0, 0])
                for k in program.DIMENSIONS:
                    duplicate[k] *= 2
                duplicate["width"], duplicate["length"] = duplicate["length"], duplicate["width"]
                self.assertEqual(examples.identity(duplicate), key)
        self.assertEqual(len(seen), 736)
        for args in (("train", -1), ("test", 128), ("unknown", 0)):
            with self.assertRaises(ValueError):
                examples.recipe(*args)

    def test_release_replay_and_corruption(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "private"
            counts = dict.fromkeys(examples.COUNTS, 4)
            self.assertEqual(examples.create(root, counts=counts), counts)
            self.assertEqual(examples.verify(root), counts)
            target, obs = examples.load(root, "test", 0)
            again, repeat = examples.generate("test", 0)
            self.assertEqual(target, again)
            self.assertEqual(set(obs), set(examples.SHAPES))
            for name in obs:
                np.testing.assert_array_equal(obs[name], repeat[name])
            with self.assertRaises(FileExistsError):
                examples.create(root, counts=counts)
            path = root / "train" / "0.npz"
            path.write_bytes(path.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                examples.verify(root)

    def test_reject_checkout_and_unbalanced_release(self):
        with self.assertRaises(ValueError):
            examples.create(Path(__file__).parent)
        with TemporaryDirectory() as temp, self.assertRaises(ValueError):
            (Path(temp) / ".git").mkdir()
            examples.create(Path(temp) / "release", counts=dict.fromkeys(examples.COUNTS, 4))
        with TemporaryDirectory() as temp, self.assertRaises(ValueError):
            examples.create(Path(temp) / "bad", counts=dict.fromkeys(examples.COUNTS, 3))
