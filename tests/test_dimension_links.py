import unittest
from cadbench.context_links import cases
from cadbench.dimension_links import bind, with_links
from cadbench.unified_geometry import compile_graph
from cadbench.design import resolve


def proposal():
    r = next(cases())["target"]
    f = r["features"][-1]
    f.update(diameter="f4_diameter", recess="f4_recess")
    r["parameters"].update(f4_diameter=6, f4_recess=12)
    r["edits"] = []
    return dict(request=r, questions=[], bindings=[dict(parameter="f4_diameter")])


class Example:
    @with_links
    def inspect(self, prompt):
        return proposal() | dict(prompt=prompt)


class Links(unittest.TestCase):
    def test_suffix(self):
        case = next(cases())
        a = Example().inspect(case["prompt"])
        self.assertEqual(a["request"], case["target"] | dict(edits=[]))
        self.assertEqual(a["bindings"][0]["parameter"], "f2_diameter")
        self.assertEqual(len(a["questions"]), 2)
        self.assertEqual(a["prompt"], case["prompt"])
        self.assertEqual(Example().inspect("ordinary")["request"], proposal()["request"])

    def test_invalid(self):
        for rule in [
            "4 diameter to feature 3 diameter",
            "1 height to feature 1 height",
            "1 height to parent diameter",
            "4 recess to feature 5 height",
            "4 parent to feature 1 mirror",
            "4 diameter to plate width",
            "4 diameter to feature 2 diameter then double it",
        ]:
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                bind(proposal(), ["Link feature " + rule])

    def test_plate_and_guard(self):
        a = proposal()
        a["request"]["parameters"]["thickness"] = 12
        r = bind(a, ["Link feature 4 recess to plate thickness"])["request"]
        self.assertEqual(r["features"][-1]["recess"], "thickness")
        self.assertIn("f4_recess", a["request"]["parameters"])
        graph = compile_graph(r)
        resolve(graph, dict(thickness=15))
        with self.assertRaises(ValueError):
            resolve(graph, dict(f1_diameter=10))
