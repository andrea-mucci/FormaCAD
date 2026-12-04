import runpy
from pathlib import Path
import unittest

from cadbench.synthetic_parts import program, prompt

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/bind-dimensions.py"))


class BindingTests(unittest.TestCase):
    def test_learn_repeated_dimensions_and_reject_unseen_wording(self):
        rows = []
        for w, d, h, m in [(40, 32, 15, 3), (60, 44, 18, 4)]:
            params = dict(w=w, d=d, h=h, m=m)
            rows.append(
                dict(
                    family="bridge",
                    task="design",
                    parameters=params,
                    prompt=prompt("bridge", params),
                    completion=program("bridge", params),
                )
            )
        rules = api["learn"](rows)
        params = dict(w=70, d=36, h=20, m=5)
        q = prompt("bridge", params)
        values, template = api["bind"](q, rules)
        self.assertEqual(api["replace"](template, values), program("bridge", params))
        self.assertIsNone(api["bind"](q.replace("5 mm roof", "6 mm roof"), rules))
        self.assertIsNone(api["bind"]("unseen", rules))
        edit = (
            q
            + "\nStarting program:\n"
            + program("bridge", params)
            + "\nSet m to 5.5 mm and preserve the remaining relationships."
        )
        self.assertEqual(api["bind"](edit, rules)[0]["m"], "5.5")
        self.assertIsNone(api["bind"](edit.replace("w = 70", "w = 71"), rules))
        self.assertIsNone(api["replace"](template + "w = 8\n", values))
        self.assertIsNone(api["replace"](template, dict(values, unused="1")))
