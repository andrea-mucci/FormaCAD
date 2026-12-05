import json
from pathlib import Path
import tempfile
import unittest
from cadbench import catalog17, gallery17, organic16
from cadbench.organic16_demo import fixture, pod


class Gallery(unittest.TestCase):
    def test_offline_render_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = fixture(root, "demo", pod(3), "train")
            row["project_title"] = "</script><script>invalid()</script>"
            manifest = root / "inventory.jsonl"
            manifest.write_text(json.dumps(row) + "\n")
            data = root / "data"
            organic16.build(manifest, data, samples=64)
            folder = root / "catalog"
            catalog17.build([(data, manifest)], folder)
            page = root / "index.html"
            self.assertEqual(gallery17.render(folder, page), 1)
            html = page.read_text()
            self.assertNotIn(row["project_title"], html)
            self.assertNotIn("/*DATA*/", html)
            self.assertIn("pear tall twisted", html)
            next(data.rglob("*.npz")).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed arrays"):
                gallery17.render(folder, root / "bad.html")


class Spans(unittest.TestCase):
    def test_projected_axes_and_scale(self):
        import numpy as np
        from cadbench.spans17 import proportions

        masks = np.zeros((3, 12, 12), dtype=bool)
        masks[0, :8, :4] = True
        masks[1, :2, :8] = True
        masks[2, :4, :2] = True
        cloud, view = proportions(np.array([[1, 1, 1], [7, 13, 25]]), masks)
        np.testing.assert_allclose(cloud, [0.25, 0.5, 1])
        np.testing.assert_allclose(view, cloud)
        masks[0] = False
        with self.assertRaises(ValueError):
            proportions(np.eye(3), masks)
