import unittest

import numpy as np

from formacad.data import opposing, recapture
from formacad.eval.retake_stress import ARMS, perturb


class RetakeStress(unittest.TestCase):
    def setUp(self):
        base = dict(center_mm=np.zeros(3), pitch_mm=np.array(1.0))
        for prefix in recapture.VIEWS:
            base[prefix + "mask"] = np.ones((3, 64, 64), bool)
            base[prefix + "depth_mm"] = np.ones((3, 64, 64))
            base[prefix + "mask"][2, :, 9] = False
            base[prefix + "depth_mm"][2, :, 9] = 0
        repeat = np.broadcast_to(np.arange(1.0, 65.0), (64, 64)).copy()
        repeat[:, 15] = 0
        self.views = [base] + [
            recapture.replace_view(base, prefix, repeat, repeat > 0) for prefix in recapture.VIEWS
        ]

    def test_no_request_never_uses_repeat(self):
        for arm in ARMS:
            self.assertIs(perturb(self.views, 0, arm), self.views[0])
        with self.assertRaises(ValueError):
            perturb(self.views, 3, "ideal")

    def test_intersection_and_zero_padded_shift_are_local_and_nonmutating(self):
        before = list(map(opposing.camera_digest, self.views))
        for action, prefix in enumerate(recapture.VIEWS, 1):
            self.assertIs(perturb(self.views, action, "ideal"), self.views[action])
            self.assertIs(perturb(self.views, action, "initial"), self.views[0])
            for arm in ARMS[2:]:
                obs = perturb(self.views, action, arm)
                opposing.validate_observation(obs)
                for key, value in obs.items():
                    if key not in (prefix + "depth_mm", prefix + "mask"):
                        np.testing.assert_array_equal(value, self.views[0][key])
                    else:
                        np.testing.assert_array_equal(value[:2], self.views[0][key][:2])
                        image = value[2]
                        source = self.views[action][key][2]
                        if arm == "persistent":
                            expected = source.copy()
                            expected[:, 9] = 0
                            np.testing.assert_array_equal(image, expected)
                        else:
                            shift = 1 if arm == "shift_one" else 2
                            self.assertFalse(image[:, :shift].any())
                            np.testing.assert_array_equal(image[:, shift:], source[:, :-shift])
        self.assertEqual(before, list(map(opposing.camera_digest, self.views)))
