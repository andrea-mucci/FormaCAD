"""No execution fallback. The probe checks file reads, networking and process creation."""

import unittest
from unittest.mock import patch

from formacad.inspect import sandbox


class CodeWorker(unittest.TestCase):
    def test_import_guard_before_launch(self):
        for code in (
            "from os import path",
            "import socket",
            "import cadquery, sys",
            "import subprocess",
            "from .math import sin",
            'open("secret")',
            "import math\nprint(math.__dict__)",
        ):
            with self.subTest(code=code), patch.object(sandbox, "launch") as launch:
                with self.assertRaises(ValueError):
                    sandbox.cad_shapes(code, {})
                launch.assert_not_called()

    def test_no_fallback(self):
        with patch.object(sandbox, "launch", side_effect=RuntimeError) as launch:
            with self.assertRaisesRegex(RuntimeError, "isolation unavailable"):
                sandbox.cad_shapes("result=cq.Workplane().box(1,2,3)", {})
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(launch.call_args.kwargs["timeout"], 60)

    def test_live_probe_and_solid(self):
        if not sandbox.cad_ready():
            self.skipTest("route D must stay disabled here")
        shape = sandbox.cad_shapes(
            "import cadquery as cq\nimport math\nresult=cq.Workplane().box(10,20,p['h']).faces('>Z').workplane().hole(2)",
            {"h": 3},
        )
        self.assertAlmostEqual(shape["main"].Volume(), 600 - 3 * 3.141592653589793)
