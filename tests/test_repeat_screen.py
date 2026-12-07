import hashlib
import json
import unittest

import numpy as np

from formacad.inspect.alignment import repeat_screen
from formacad.eval import repeat_motion


class RepeatScreen(unittest.TestCase):
    def test_frozen_motion_panel_and_depth_shift(self):
        programs = repeat_motion.panel()
        self.assertEqual(len(programs), 96)
        digest = hashlib.sha256(json.dumps(programs, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, repeat_motion.FROZEN)
        for index in (0, 4):
            outcomes = repeat_motion.screen(programs[index], index)
            self.assertFalse(outcomes["depth_one"][1])
            self.assertFalse(outcomes["persistent"][1])

    def test_reject_stale_other_camera_and_coherent_gap(self):
        mask = np.ones((3, 64, 64), bool)
        obs = dict(
            center_mm=np.zeros(3),
            pitch_mm=np.array(1.0),
            mask=mask,
            negative_mask=mask,
            depth_mm=mask.astype(float),
            negative_depth_mm=-mask.astype(float),
        )
        with self.assertRaises(ValueError):
            repeat_screen(obs, obs, 1)
        updated = dict(obs, depth_mm=obs["depth_mm"].copy(), mask=mask.copy())
        updated["depth_mm"][2] += 0.1
        self.assertEqual(repeat_screen(obs, updated, 1)["decision"], "review")
        shifted = updated["depth_mm"].copy()
        shifted[2] += 1
        self.assertEqual(
            repeat_screen(obs, dict(updated, depth_mm=shifted), 1)["decision"], "repeat_or_realign"
        )
        for action in (0, 2):
            with self.assertRaises(ValueError):
                repeat_screen(obs, updated, action)
        with self.assertRaises(ValueError):
            repeat_screen(obs, dict(updated, pitch_mm=np.array(2.0)), 1)
        updated["mask"][2, :, 10] = False
        updated["depth_mm"][2, :, 10] = 0
        result = repeat_screen(obs, updated, 1)
        self.assertEqual(result["decision"], "repeat_or_realign")
        self.assertFalse(result["approved"])
