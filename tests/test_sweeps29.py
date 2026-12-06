import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import generate29, organic16, preview29, sweeps29, view29
from cadbench.organic16_mesh import targets


class Organic(unittest.TestCase):
    def test_partition_and_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index"
            sweeps29.dataset(path, 2, 2)
            rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual([r["genus"] for r in rows], [1, 0, 1, 0])
            self.assertEqual([r["recipe"]["waves"] > 3 for r in rows], [False, False, True, True])
            self.assertEqual(len({r["mesh"]["normalized_sha256"] for r in rows}), 4)
            recipe = rows[0]["recipe"]
            with self.assertRaises(ValueError):
                sweeps29.mesh(dict(recipe, thickness_ratio=-1))
            small = sweeps29.mesh(dict(recipe, radius_mm=10))
            np.testing.assert_allclose(2 * small, sweeps29.mesh(dict(recipe, radius_mm=20)))

    def test_failed_preview_does_not_publish_rejected_step(self):
        arrays = targets(sweeps29.mesh(sweeps29.recipe(1, True)))[1]

        def baseline(a, w, folder, **kwargs):
            folder.mkdir()
            organic16.write(folder / "decision.json", dict(candidate=None, genus={}))
            return None, None, ()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(generate29.generate28, "generate", baseline),
            patch.object(generate29.field29, "refine", side_effect=ValueError("disconnected")),
        ):
            dest = Path(tmp) / "out"
            result = generate29.generate(arrays, [], dest)
            self.assertFalse(result["preview"]["exported"])
            self.assertEqual(result["action"], "request_more_observations")
            self.assertEqual([p.name for p in dest.iterdir()], ["decision.json"])
            with self.assertRaises(ValueError):
                generate29.generate(arrays, [], dest)

    def test_preview_refuses_changed_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "bounded").mkdir()
            (path / "bounded/index.jsonl").write_text("changed")
            organic16.write(path / "manifest.json", dict(index="old"))
            with self.assertRaisesRegex(ValueError, "changed evaluation cohort"):
                preview29.screen(path, path, path / "out")
            self.assertFalse((path / "out").exists())

    def test_viewer_escapes_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "viewer.html"
            view29.render([dict(name="</script><script>")], path)
            html = path.read_text()
            self.assertEqual(html.count("</script>"), 1)
            self.assertNotIn("/*data*/", html)
            self.assertIn("function raster", html)
