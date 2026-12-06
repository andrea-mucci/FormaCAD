from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import segment31, segment31_train, segment32


class IsolatedStudy(unittest.TestCase):
    def test_separate_license_gate(self):
        rights = dict(
            license="GPL-3.0", local_training="allow", redistribution="deny", weight_release="deny"
        )
        row = dict(
            status="reviewed",
            split="train",
            intended_use="training",
            creator_id="github-prusa3d",
            parent_asset_ids=[],
            rights=rights,
        )
        self.assertTrue(segment32.permitted(row))
        self.assertFalse(segment31_train.permitted(row))
        for change in (
            dict(split="test"),
            dict(intended_use="evaluation_only"),
            dict(creator_id="another"),
            dict(status="pending"),
            dict(parent_asset_ids=["parent"]),
            *(
                dict(rights=rights | {key: value})
                for key, value in (
                    ("license", "CC0 1.0"),
                    ("local_training", "deny"),
                    ("weight_release", "allow"),
                    ("redistribution", "allow"),
                )
            ),
        ):
            self.assertFalse(segment32.permitted(row | change))

    def test_verify_both_roles_and_protect_evaluation_before_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, test, train, out = [Path(tmp) / key for key in ("old", "test", "train", "out")]
            for root in (old, test, train):
                (root / "bounded").mkdir(parents=True)
                (root / "bounded/index.jsonl").write_text(root.name)
            history = [old / "bounded"]
            with (
                patch.object(
                    segment32.intake32, "verify", side_effect=[1, ValueError("overlap")]
                ) as verify,
                patch.object(segment32, "training") as training,
            ):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    segment32.run(train, test, history, out, Path(tmp))
                training.assert_not_called()
                self.assertFalse(out.exists())
                self.assertEqual(
                    verify.call_args_list[0].args, (test, "evaluation_only", history, Path(tmp))
                )
                self.assertEqual(
                    verify.call_args_list[1].args,
                    (train, "training", [*history, test / "bounded"], Path(tmp)),
                )

            x = np.random.default_rng(32).random((64, segment31.WIDTH), dtype=np.float32)
            with (
                patch.object(segment32.intake32, "verify", return_value=1),
                patch.object(
                    segment32, "training", return_value=(["synthetic"], (x, x[:, 4] > 0.5))
                ),
                patch.object(segment31_train, "evaluate") as evaluate,
            ):
                segment32.run(train, test, history, out, Path(tmp))
                self.assertEqual(evaluate.call_args.args[1], [test])
            checkpoint = out / "model.pt"
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            self.assertEqual(state["weight_release"], "deny")
            self.assertEqual(state["parameters"], 2401)
            segment31.load(checkpoint, root=test)
            for other in (old, train):
                with self.assertRaises(ValueError):
                    segment31.load(checkpoint, root=other)
