import ast
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from formacad.assist import client, evidence, loop
from formacad.assist.__main__ import write
from formacad.bench import run, score
from formacad.fdl.schema import Failure, loads, validate
from tests.test_m1_cases import draft as fixture, geometric


def draft():
    doc = fixture()
    doc["checks"] = geometric()["checks"]
    return doc


class Design(unittest.TestCase):
    request = "Cylinder diameter 18 mm, height 6 mm."

    def test_offsets_and_units(self):
        text = "Ø18.0mm. Shift +.2 cm; −5 µm at 45°. 3×6 mm."
        result = evidence.extract(text)
        self.assertEqual(
            [text[n["start"] : n["end"]] for n in result["numbers"]],
            ["18.0mm", "+.2 cm", "−5 µm", "45°", "3", "6 mm"],
        )
        self.assertEqual([n["sentence"] for n in result["numbers"]], [1, 2, 3, 3, 4, 4])
        doc = draft()
        evidence.coverage("Obscure name 1.8 cm 6mm", doc)
        for text in ("18 cm 6mm", "18 mm 7mm", "18mm 6mm 4"):
            with self.assertRaises(Failure):
                evidence.coverage(text, doc)
        doc["unused"] = [dict(id=3, reason="asset number")]
        evidence.coverage("18mm 6mm 4", doc)
        doc["parts"][0]["features"][0]["diameter"] = 18
        with self.assertRaises(Failure):
            evidence.coverage("18mm 6mm 4", doc)

    def test_strict_contract(self):
        for text in ('{"x":1,"x":1}', "garbage"):
            with self.assertRaises(Failure):
                loads(text)
        for bad in (dict(approved=True), dict(questions=[{}]), dict(ports=[{"id": 2}])):
            with self.assertRaises(Failure):
                validate(draft() | bad)
        doc = draft()
        doc["parts"][0]["features"].append(dict(id="snippet", op="code"))
        state = loop.draft(self.request, json.dumps(doc))
        self.assertTrue(state["code"])
        self.assertFalse(state["design"])
        self.assertEqual(
            set(state["errors"][0]), {"requirement", "expected", "feature", "hint", "measured"}
        )

    def test_design_and_repair(self):
        target = draft()
        target["checks"].append(dict(id="span", metric="x", expected=18))
        damaged = copy.deepcopy(target)
        damaged["parts"][0]["features"][0]["diameter"] = "span*2"
        replies = iter((damaged, target))
        seen = []

        def ask(text, messages):
            seen.append(json.dumps(messages))
            return json.dumps(next(replies)), dict(cost=0.1)

        result = loop.solve(ask, self.request)
        self.assertEqual(len(result), 2)
        self.assertIn("36.0", seen[-1])
        self.assertFalse(result[0]["passed"])
        self.assertTrue(result[1]["passed"])
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(write(Path(directory), result))
            self.assertIn("design.step", os.listdir(directory))
            self.assertFalse(result[1]["approved"])

    def test_hidden_check_and_ceiling(self):
        row = geometric() | dict(
            id="r", author="x", kind="part", object_type="cylinder", unseen=False
        )
        row["checks"][0].update(id="secret", expected=6)

        def answer(text, messages):
            self.assertNotIn("secret", json.dumps(messages))
            return json.dumps(draft()), dict(cost=0.005)

        result = run.route_scores(row, answer, "B")
        for arm in ("B1", "B2"):
            self.assertTrue(result[arm]["wrong_pass"])
            self.assertEqual(result[arm]["attempts"], 1)
        self.assertEqual(len(loop.solve(lambda *_: ("!", {}), self.request)), 4)

    def test_question_hold(self):
        q = dict(ask="Basis?", changes="Bore", unsafe_default="interference")
        doc = draft() | dict(parts=[], questions=[q])
        result = loop.solve(lambda *_: (json.dumps(doc), {}), self.request)
        self.assertEqual(len(result), 1)
        self.assertFalse(result[0]["design"])
        doc["questions"] = [q] * 3
        with self.assertRaises(Failure):
            validate(doc)

    def test_revisions(self):
        doc = draft()
        changed = copy.deepcopy(doc)
        changed["params"]["rise"]["value"] = "7"
        changed["checks"][2]["expected"] = 7
        changed["unused"] = [dict(id=2, reason="superseded")]
        changed["requirements"][0]["numbers"] = [1, 3]
        changed["bindings"] = {"1": "span", "3": "rise"}
        text = self.request + " Increase to 7 mm."
        state = loop.draft(text, json.dumps(changed), previous=doc)
        self.assertTrue(state["passed"])
        self.assertEqual(state["document"]["history"][0]["changed"], ["rise"])


class Gates(unittest.TestCase):
    def test_price_and_consent(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, FORMACAD_M1_HOME=tmp, GEMINI_API_KEY="test-only"),
            patch.object(client, "_post") as post,
        ):
            api = client.Client("google")
            path = Path(tmp) / "consent.json"
            path.write_text("{}")
            with self.assertRaises(client.Blocked):
                api.begin("untrusted", "B", None)
            post.assert_not_called()
            path.write_text(
                json.dumps({client.digest("fresh"): {"scope": "cli", "vendors": ["google"]}})
            )
            api.begin("fresh", "B", None)
            post.return_value = {
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 120},
            }
            api.complete()
            self.assertGreaterEqual(json.loads(post.call_args.args[1])["max_tokens"], 8000)
            ledger = Path(tmp) / "ledger.jsonl"
            self.assertNotIn("test-only", ledger.read_text())
            with ledger.open("a") as f:
                f.write('{"state":"settled","cost":"21.999"}\n')
            with self.assertRaises(client.Blocked):
                api.complete()
            self.assertEqual(post.call_count, 1)

    def test_paired(self):
        sample = [dict(id=str(n), author=str(n % 3), solvable=True, success=True) for n in range(6)]
        other = [r | dict(success=False) for r in sample]
        self.assertEqual(score.paired(sample, other, 50)["ci95"], [100, 100])
        self.assertIsNone(score.paired(sample[:1], other[:1])["ci95"])
        with self.assertRaises(ValueError):
            score.paired(sample, other[:-1])

    def test_architecture(self):
        root = Path(__file__).resolve().parents[1]
        packages = ("assist", "bench", "compile", "fdl", "verify")
        paths = [p for name in packages for p in (root / "formacad" / name).rglob("*.py")]
        paths.append(root / "formacad/inspect/sandbox.py")
        self.assertLess(len(paths), 25)
        self.assertLess(sum(len(p.read_text().splitlines()) for p in paths), 6000)
        edges = {}
        for path in paths:
            name = ".".join(path.relative_to(root).with_suffix("").parts)
            links = edges[name] = set()
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    links.update(alias.name for alias in node.names)
                if isinstance(node, ast.ImportFrom):
                    prefix = name.split(".")[: -node.level] if node.level else []
                    key = ".".join(prefix + ([node.module] if node.module else []))
                    links.add(key)
                    links.update(key + "." + a.name for a in node.names)
            for imp in links:
                self.assertFalse(
                    imp.startswith(("formacad.fcl", "cadbench", "archive")), (name, imp)
                )

        def depth(name, chain):
            self.assertNotIn(name, chain)
            return 1 + max((depth(i, chain + [name]) for i in edges[name] if i in edges), default=0)

        self.assertLess(max(depth(name, []) for name in edges), 8)


class FairComparison(unittest.TestCase):
    def test_scoped_consent_and_model_reservation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, FORMACAD_M1_HOME=tmp, GEMINI_API_KEY="test-only"),
        ):
            doc = {client.digest("fresh"): dict(scope="sealed", vendors=["google"])}
            (Path(tmp) / "consent.json").write_text(json.dumps(doc))
            api = client.Client("google")
            with self.assertRaises(client.Blocked):
                api.begin("fresh", "B", None)
            api.reserve("sealed", "B", Path(tmp))
            with self.assertRaises(client.Blocked):
                api.begin("fresh", "B", {"unrelated": "untrusted"})
            api.begin("fresh", "B", None)
            with self.assertRaises(client.Blocked):
                api.begin("fresh", "B", None)
            with self.assertRaises(FileExistsError):
                client.Client("google").reserve("sealed", "B", Path(tmp))

    def test_budget_stop_preserves_partial(self):
        row = geometric() | dict(
            id="r", author="x", kind="part", object_type="cylinder", unseen=False
        )

        def client_stub(_, messages):
            if len(messages) == 2:
                return "garbage", {"seq": 5, "cost": 0.1}
            raise client.Blocked

        with self.assertRaises(client.Blocked) as exc:
            run.route_scores(row, client_stub, "B")
        result = score.score(row, exc.exception.histories)
        self.assertEqual(result["cost"], 0.1)
        self.assertEqual(result["ledger"], [5])
        self.assertFalse(result["success"])

    def test_forecast(self):
        from formacad.verify.requirements import forecast

        self.assertTrue(forecast(fixture()["checks"]))
        self.assertFalse(forecast(draft()["checks"]))

    def test_route_then_cost(self):
        def panel(n, cost):
            return [
                dict(
                    id=str(i),
                    author="a",
                    solvable=i < 45,
                    success=i < n,
                    kind="part",
                    passed=i < n,
                    wrong_pass=False,
                    checks={},
                    missed={},
                    unseen=False,
                    object_type="cylinder",
                    seconds=1,
                    cost=cost,
                    questions=0,
                    code_requested=False,
                    failure="misread",
                )
                for i in range(60)
            ]

        top = dict(B2=panel(31, 1), D=panel(30, 2))
        low = dict(B2=panel(27, 0.01), D=panel(29, 0.001))
        self.assertEqual(score.decision({"top": top, "low": low})["model"], "top")
        low["D"] = panel(30, 0.01)
        self.assertIsNone(score.decision({"top": top, "low": low})["model"])
        low["D"] = panel(32, 0.01)
        self.assertEqual(score.decision({"top": top, "low": low})["route"], "D")
