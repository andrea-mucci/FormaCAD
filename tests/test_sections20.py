import base64
import unittest
import numpy as np
from cadbench.sections20 import spans


class Sections(unittest.TestCase):
    def test_two_walls_and_empty(self):
        faces = []
        for x in [1, 2, 4, 5]:
            faces.extend([[[x, 0, 0], [x, 2, 0], [x, 0, 1]], [[x, 2, 0], [x, 2, 1], [x, 0, 1]]])
        ys = np.array([0.45, 1.45, 2.45, 3.45, 4.45, 5.45])
        raw = spans(np.array(faces), 0.4, 0, ys, 1)
        rows = np.frombuffer(base64.b64decode(raw), dtype="<u2").reshape(-1, 3)
        np.testing.assert_array_equal(rows, [[5, 1, 2], [5, 4, 5], [4, 1, 2], [4, 4, 5]])
        self.assertEqual(spans(np.empty((0, 3, 3)), 0.4, 0, ys, 1), "")
