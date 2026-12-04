import json
import unittest

import torch

from cadbench import ops2


PLATE = "Plate width 120 mm, depth 90 mm, thickness 10 mm."
BOSS = "Round boss, diameter 12 mm, height 8 mm, x 20 mm from center, y 10 mm from center."


class Operations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        cls.parser = ops2.load()

    def test_checkpoint(self):
        report = json.loads((ops2.OUT / "training.json").read_text())
        self.assertEqual(ops2.digest(ops2.WEIGHTS), report["checkpoint_sha256"])
        self.assertEqual(
            sum(p.numel() for p in self.parser.model.parameters()), report["trainable"]
        )

    @torch.inference_mode()
    def test_causal_teacher_forcing(self):
        net = self.parser.model
        x = torch.randn(1, 3, ops2.IN)
        y = torch.ones(1, 3, ops2.L, dtype=torch.long)
        before = net(x, y)
        x[:, 2] += 4
        y[:, 1, 5:] = 2
        after = net(x, y)
        torch.testing.assert_close(before[0], after[0])
        torch.testing.assert_close(before[1, :6], after[1, :6])
        self.assertFalse(torch.equal(before[1, 6:], after[1, 6:]))
        ctx = net.context(x, y)
        y[:, 0] = 3
        changed = net.context(x, y)
        torch.testing.assert_close(ctx[:, 0], changed[:, 0])
        self.assertFalse(torch.equal(ctx[:, 1], changed[:, 1]))

    def test_stock_last_and_serializable_replay(self):
        a = self.parser.inspect(BOSS + " " + PLATE)
        self.assertEqual(a["program_order"], [1, 0])
        self.assertEqual(a["bindings"][0]["parameter"], "f1_diameter")
        b = json.loads(json.dumps(a))
        self.assertEqual(ops2.execute(b["program"], b["program_inputs"])["request"], a["request"])
        b["program"][1].append("end")
        with self.assertRaisesRegex(ValueError, "terminator"):
            ops2.execute(b["program"], b["program_inputs"])
        b["program"][1].pop()
        b["program"][1][5] = "arg=angle"
        with self.assertRaisesRegex(ValueError, "units"):
            ops2.execute(b["program"], b["program_inputs"])

    def test_alias_and_nominal_parent(self):
        a = self.parser.inspect(
            PLATE
            + " "
            + BOSS
            + " Round boss, repeat previous diameter, height 6 mm, x -20 mm from center, y 10 mm from center."
        )
        fs = a["request"]["features"]
        p = a["request"]["parameters"]
        self.assertEqual(fs[1]["diameter"], fs[0]["diameter"])
        self.assertEqual(ops2.parent_index("leftmost", fs, p), 2)
        with self.assertRaisesRegex(ValueError, "More than one boss"):
            ops2.parent_index("widest", fs, p)

    def test_invalid_beam_and_scoring(self):
        with self.assertRaisesRegex(ValueError, "beam"):
            self.parser.inspect(PLATE + " " + BOSS, limit=0)
        with self.assertRaisesRegex(ValueError, "weight"):
            ops2.load(prior_weight=0, decoder_weight=0)

    def test_training_records_reconstruct_every_operation_family(self):
        from itertools import islice
        from cadbench import context_data, frame_data, general_data, unified_data

        kinds = set()
        for source in (
            unified_data.data(),
            general_data.data(),
            frame_data.data(),
            context_data.data("train"),
        ):
            for row in islice(source, 32):
                clauses = ops2.g.parse(row["prompt"])
                labels = ops2.label(row, clauses).tolist()
                records = [[ops2.TOKENS[t] for t in record if t] for record in labels]
                a = ops2.execute(records, [m for _, m in clauses])
                self.assertEqual(a["request"], dict(row["request"], edits=[]))
                self.assertEqual([b["parameter"] for b in a["bindings"]], row["bindings"])
                kinds.update(record[0].split("=")[1] for record in records)
        self.assertEqual(kinds, set(ops2.f.HEADS["kind"]))
