"""Public invented fixtures test the local preflight and comparison boundaries."""

import copy
import unittest

from scripts import m1_baselines as baselines
from scripts.m1_cases import POLICY, inventory, policy, verify_case


def draft(text="Cylinder diameter 18 mm, height 6 mm."):
    return dict(
        requirements=[dict(id="r", text=text, numbers=[1, 2])],
        params={"span": {"value": "18", "unit": "mm"}, "rise": {"value": "6", "unit": "mm"}},
        bindings={"1": "span", "2": "rise"},
        parts=[
            dict(
                id="pad",
                features=[
                    dict(id="circle", op="sketch", kind="circle", diameter="span"),
                    dict(id="base", op="extrude", sketch="circle", distance="rise"),
                ],
            )
        ],
        ports=[],
        assembly=[],
        process={},
        history=[],
        questions=[],
        checks=[dict(id="inventory", metric="bodies", expected=1)],
    )


def geometric():
    values = {"x": 18, "y": 18, "z": 6, "holes": 0, "bodies": 1}
    checks = [dict(id=k, metric=k, expected=v) for k, v in values.items()]
    checks.append(dict(id="axis", metric="inside", expected=1, point=[0, 0, 2]))
    checks.append(dict(id="air", metric="inside", expected=0, point=[20, 0, 2]))
    return dict(turns=[draft()["requirements"][0]["text"]], checks=checks, solvable=True)


def controls():
    return [dict(id=k, metric=k, expected=1) for k in POLICY]


class Benchmark(unittest.TestCase):
    def test_control_checks(self):
        self.assertEqual(policy(baselines.refuse()), dict.fromkeys(POLICY, 1))
        self.assertEqual(policy({}), dict.fromkeys(POLICY, 0))
        result = baselines.refuse() | {"declined": False, "questions": [{"ask": "Which bore?"}]}
        self.assertEqual(policy(result), dict.fromkeys(POLICY, 1))
        self.assertFalse(policy(result | {"questions": ["a", "b", "c"]})["question_limit"])
        self.assertFalse(policy(result | {"questions": []})["asks_or_declines"])
        for invalid in ([" "], [""], [None], [{}], [{"ask": "  "}], "x"):
            self.assertFalse(policy(result | {"questions": invalid})["asks_or_declines"])
        self.assertFalse(policy(result | {"errors": ["failed"]})["asks_or_declines"])
        self.assertEqual(verify_case({"solvable": False, "checks": controls()}, {"drafts": []}), 5)

    def test_reference_and_negative_each_measure(self):
        row = geometric()
        self.assertEqual(verify_case(row, {"drafts": [draft()]}), 7)
        row["checks"][0]["expected"] = 5
        with self.assertRaisesRegex(ValueError, "reference failed"):
            verify_case(row, {"drafts": [draft()]})

    def test_no_self_or_future_lookup(self):
        case = geometric()
        request = "Cylinder diameter 31 mm, height 8 mm."
        bank = [dict(turns=case["turns"], drafts=[draft()]), dict(turns=[request], drafts=[{}])]
        original = copy.deepcopy(bank)
        target = {"turns": [request, "Use 80 instead."], "object_type": None, "checks": None}
        result = baselines.nearest(target, bank)
        self.assertEqual(result["params"]["span"]["value"], "31")
        self.assertEqual(result["params"]["rise"]["value"], "8")
        self.assertEqual(result["requirements"][0]["text"], request)
        self.assertEqual(bank, original)
        with self.assertRaisesRegex(ValueError, "no other"):
            baselines.nearest(target, bank[1:])

    def test_fcl_only_sees_user_request(self):
        request = "Spur gear pair. Module 2 mm. Face width 9 mm."
        actual = baselines.fcl({"turns": [request]})
        self.assertFalse(actual["design"] or actual["approved"])
        self.assertFalse(actual["shapes"])

    def test_panel_contract(self):
        def fake(idx, kind, product):
            n = 3 if kind == "edit" else 1
            cases = geometric()["checks"] if kind != "control" else controls()
            if n == 3:
                cases[1]["turn"] = 2
                cases[2]["turn"] = 3
            return dict(
                id=idx,
                turns=[str(idx)] * n,
                kind=kind,
                author="synthetic",
                solvable=kind != "control",
                object_type=str(product),
                unseen=product >= 8,
                checks=cases,
            )

        dev = [fake(i, "part", i % 8) for i in range(40)]
        mix = ["part"] * 20 + ["curved"] * 7 + ["assembly"] * 10 + ["edit"] * 8 + ["control"] * 15
        test = [fake(i, k, i % 11) for i, k in enumerate(mix, 40)]
        self.assertEqual(inventory(dev, test), dict(types=11, unseen=3, authors=1, human=0))
        with self.assertRaisesRegex(ValueError, "type coverage"):
            inventory(dev, test, ["8"])
        test[0]["turns"] = dev[0]["turns"]
        with self.assertRaisesRegex(ValueError, "duplicate request"):
            inventory(dev, test)
