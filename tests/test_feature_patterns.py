import ast
from pathlib import Path
import runpy
import tempfile
import unittest
from xml.etree import ElementTree as ET
import zipfile

from cadbench import advanced, design, import_cq, import_fc
from cadbench.feature_pilot import prepare
from cadbench.phase1 import read_shape


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name) / "fixtures"
        cls.specs = prepare(cls.root)

    def test_original_native_patterns_and_finishes(self):
        for i, spec in enumerate(self.specs[2:]):
            with self.subTest(source=spec["source"]):
                graph = import_fc.extract(self.root / spec["source"], self.root / f"saved-{i}.brep")
                for patch in [dict(reference=spec["reference"]), *spec["edits"]]:
                    solid, _ = design.build(graph, patch.get("set"))
                    self.assertTrue(
                        design.compare_shapes(read_shape(self.root / patch["reference"]), solid)[
                            "ok"
                        ]
                    )

    def test_first_hollow_pad_is_not_a_pocket_seed(self):
        from cadbench import feature_patterns as patterns

        with zipfile.ZipFile(self.root / "LinearPattern.FCStd") as src:
            tree = ET.fromstring(src.read("Document.xml"))
        props = {
            p.get("name"): p
            for p in tree.findall(".//Object[@name='LinearPattern']/Properties/Property")
        }
        seed = props["Originals"].find("LinkList")[0].get("value")
        nodes = [dict(id="void", op="cylinder"), dict(id="pad", op="cut", b="void")]
        with self.assertRaisesRegex(ValueError, "stock before the seed"):
            patterns.extend(
                "LinearPattern",
                patterns.LINEAR,
                props,
                seed,
                [dict(op="pad")],
                {},
                nodes,
                "pad",
                None,
                {},
                lambda *_: False,
                [],
            )

    def test_pattern_rejects_unverified_modes(self):
        with zipfile.ZipFile(self.root / "LinearPattern.FCStd") as src:
            members = {n: src.read(n) for n in src.namelist()}
        tree = ET.fromstring(members["Document.xml"])
        tree.find(
            ".//Object[@name='LinearPattern']/Properties/Property[@name='Occurrences2']/Integer"
        ).set("value", "3")
        members["Document.xml"] = ET.tostring(tree)
        with zipfile.ZipFile(self.root / "bad.FCStd", "w") as out:
            for name, data in members.items():
                out.writestr(name, data)
        with self.assertRaises(ValueError):
            import_fc.extract(self.root / "bad.FCStd", self.root / "bad.brep")

    def test_trusted_generated_program_and_roundtrip(self):
        # Execute only the compiler output for the two locally authored test graphs.
        for spec in self.specs[:2]:
            graph = import_cq.extract(self.root / spec["source"])
            for patch in [dict(reference=spec["reference"]), *spec["edits"]]:
                solid, code = design.build(graph, patch.get("set"))
                path = self.root / "emitted.py"
                path.write_text(code)
                actual = runpy.run_path(str(path))["result"].val()
                self.assertTrue(
                    design.compare_shapes(read_shape(self.root / patch["reference"]), actual)["ok"]
                )
                self.assertTrue(design.compare_shapes(solid, actual)["ok"])
                with self.assertRaises(ValueError):
                    advanced.read_emitted(ast.parse(code + "print(42)\n"))

    def test_invalid_profiles_and_snapshot_scope(self):
        graph = import_cq.extract(self.root / "ring.py")
        graph["metadata"]["history_scope"] = "profile_snapshot"
        _, code = design.resolve(graph)
        self.assertEqual(
            advanced.read_emitted(ast.parse(code))["metadata"]["history_scope"], "profile_snapshot"
        )
        with self.assertRaises(ValueError):
            design.resolve(graph, {"sweep": 361})
        graph["nodes"][0]["loops"][0][-1] = [42, 42]
        with self.assertRaisesRegex(ValueError, "open profile"):
            design.resolve(graph)
