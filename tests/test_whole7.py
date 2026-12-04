"""Check multi-feature prediction, explicit vetoes and the scale comparison."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cadbench import whole7 as w, whole7_data as data, whole7_train as train
from cadbench.affine import expand_parameters

PROMPT = (
    "Plate 100 x 60 x 6 mm. Drill a hole at x -25 mm, y 5 mm, diameter 8 mm. "
    "Cut a rectangular window at x 20 mm, y same as feature 1, length 14 mm, width 10 mm."
)


class MultiFeature(unittest.TestCase):
    def test_generate_replay_edit(self):
        for path in (w.SMALL, w.WEIGHTS):
            a = w.predict(PROMPT, path)
            self.assertEqual(a["trace"]["operations"], ["plate", "hole", "rectangle"])
            request = w.replay(json.loads(json.dumps(a)))
            self.assertEqual(request, a["request"])
            self.assertNotIn("f2_y", request["parameters"])
            self.assertEqual(expand_parameters(request, dict(f1_y=-4))["f2_y"], -4)
            self.assertEqual({b["parameter"] for b in a["bindings"]}, set(request["parameters"]))

    def test_explicit_chained_links(self):
        text = (
            PROMPT.replace("same as", "opposite of")
            + " Boss x 0 mm y same as feature 2 diameter same as feature 1 height 4 mm."
        )
        trace = w.alignment(*w.tokens(text))
        request = w.lower(trace)["request"]
        p = expand_parameters(request, dict(f1_y=7, f1_diameter=6))
        self.assertEqual((p["f2_y"], p["f3_y"], p["f3_diameter"]), (-7, -7, 6))
        data.supervise(text, request)
        request["parameters"]["f1_y"] = 4
        with self.assertRaises(ValueError):
            data.supervise(text, request)

    def test_measures_are_copied(self):
        text = PROMPT.replace("-25 mm", "-1 in").replace("8 mm", "0.75 cm")
        self.assertEqual(w.tokens(text)[0], w.tokens(PROMPT)[0])
        p = w.predict(text)["request"]["parameters"]
        self.assertEqual((p["f1_x"], p["f1_diameter"]), (-25.4, 7.5))

    def test_unsupported_abstain(self):
        for old, new in [
            ("Drill", "Do not drill"),
            ("Cut", "Raise"),
            ("y same", "y maybe same"),
            ("feature 1", "feature 2"),
            ("feature 1", "feature 3"),
            ("5 mm", "5"),
            ("width 10 mm", "width 10 mm or 14 mm"),
            ("length", "width"),
            ("width 10 mm", "width same as feature 1"),
            ("x 20 mm", "x from left 20 mm"),
        ]:
            text = PROMPT.replace(old, new)
            with self.subTest(new=new):
                with self.assertRaises(ValueError):
                    w.predict(text)
                with self.assertRaises(ValueError):
                    w.lower(w.alignment(*w.tokens(text)))

    def test_guard_never_substitutes_evidence(self):
        words, values = w.tokens(PROMPT)
        trace = w.generate(words, values)
        for key, value in (("owner", 1), ("link", "opposite1"), ("field", "x")):
            wrong = deepcopy(trace)
            wrong["arguments"][-3][key] = value
            with self.assertRaises(ValueError):
                w.checked(words, values, wrong)
        with self.assertRaises(ValueError):
            w.checked(words, values, trace | dict(minimum_score=0.1))

    def test_future_operations_are_masked(self):
        model, vocab = w.load()
        x = torch.tensor([[vocab[t] for t in w.tokens(PROMPT)[0]]])
        with torch.inference_mode():
            h = model.encode(x)

            def prefix(k):
                return model.decode(h, x.eq(0), torch.tensor([[0, 2, k]]))[0, :2]

            torch.testing.assert_close(prefix(3), prefix(4))

    def test_epoch_recovery(self):
        rows = list(data.evaluation())[:9]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        with TemporaryDirectory() as tmp, patch.object(data, "training", return_value=rows):
            root = Path(tmp)
            state = root / "state.pt"
            path = root / "model.pt"
            train.train(root / "reference.pt", small=True, epochs=3)
            save = train.save_atomic

            def interrupt(obj, target):
                save(obj, target)
                raise InterruptedError

            with (
                patch.object(train, "save_atomic", side_effect=interrupt),
                self.assertRaises(InterruptedError),
            ):
                train.train(path, small=True, epochs=3, state=state)
            self.assertFalse(path.exists())
            with self.assertRaises(FileExistsError):
                train.train(path, small=True, epochs=3, state=state)
            with self.assertRaises(ValueError):
                train.train(path, small=True, epochs=4, state=state, resume=True)
            with (
                patch.object(data, "training", return_value=rows[::-1]),
                self.assertRaises(ValueError),
            ):
                train.train(path, small=True, epochs=3, state=state, resume=True)
            train.train(path, small=True, epochs=3, state=state, resume=True)
            expected = torch.load(root / "reference.pt", weights_only=True)
            actual = torch.load(path, weights_only=True)
            torch.testing.assert_close(expected.pop("state"), actual.pop("state"), rtol=0, atol=0)
            self.assertEqual(expected, actual)

    def test_published_comparison(self):
        path = Path(__file__).resolve().parents[1] / "results/gen7/whole7.json"
        report = json.loads(path.read_text())
        for key, path in (("small", w.SMALL), ("large", w.WEIGHTS)):
            m = report["models"][key]
            self.assertEqual(m["sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(m["parameters"], sum(p.numel() for p in w.load(path)[0].parameters()))
            self.assertEqual(m["extra"], 0)
        self.assertGreater(report["models"]["large"]["parameters"], 1_000_000)
        self.assertEqual(len(report["rows"]), 128)
        for r in report["rows"]:
            order = tuple(f["kind"] for f in r["request"]["features"])
            self.assertEqual(order in data.HELD, r["suite"] == "orders")
            self.assertTrue(r["geometry"]["nominal"] and r["geometry"]["edited"])
            self.assertTrue(r["models"]["rules"]["exact"])
            for result in r["models"].values():
                if result["accepted"]:
                    self.assertTrue(result["raw"] and result["exact"])
