import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from cadbench import demo23, organic16_mesh, segment31, segment35 as s


def record(train):
    return dict(
        status="reviewed",
        split="train" if train else "test",
        intended_use="training" if train else "evaluation_only",
        parent_asset_ids=[],
        rights=dict(
            license="CC BY-SA 4.0",
            local_training="allow",
            local_evaluation="allow",
            redistribution="deny",
            weight_release="deny",
        ),
    )


class Transfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.a, self.b, self.test, self.train, self.out, self.policy = [
            base / k for k in ("a", "b", "test", "train", "out", "policy")
        ]
        for root in (self.a, self.b, self.test, self.train):
            (root / "bounded").mkdir(parents=True)
            (root / "bounded/index.jsonl").write_text(root.name)
        self.policy.write_text("{}")
        self.history = [p / "bounded" for p in (self.a, self.test, self.b)]
        self.evaluation = [(self.test, base / "reviews")]
        previous = s.intake32.indexes([self.b / "bounded", self.a / "bounded"])
        (self.test / "screening.json").write_text(json.dumps(dict(protected_indexes=previous)))

    def test_rights_and_roles(self):
        for train in (True, False):
            row = record(train)
            self.assertTrue(s.permitted(row, train=train))
            self.assertFalse(s.permitted(row, train=not train))
            for change in (
                dict(status="pending"),
                dict(split="validation"),
                dict(intended_use="other"),
                dict(parent_asset_ids=["parent"]),
                *(
                    dict(rights=row["rights"] | {k: v})
                    for k, v in (
                        ("license", "CC BY 4.0"),
                        ("redistribution", "allow"),
                        ("weight_release", "allow"),
                        ("local_training" if train else "local_evaluation", "deny"),
                    )
                ),
            ):
                self.assertFalse(s.permitted(row | change, train=train))

    def test_unprotected_or_repeated_evaluation(self):
        for history, tests in (
            (self.history[:1], self.evaluation),
            (self.history, self.evaluation * 2),
        ):
            with self.assertRaisesRegex(ValueError, "exclusions"):
                s.replay(self.train, history, self.a, {}, tests)

    def test_replay_reorders_history_and_stops_before_training(self):
        with (
            patch.object(s.intake33, "run", side_effect=ValueError("changed evidence")) as replay,
            patch.object(s.intake32, "verify", return_value=1) as verify,
            patch.object(s.study, "fit") as fit,
        ):
            with self.assertRaisesRegex(ValueError, "changed evidence"):
                s.run(self.train, self.history, self.a, self.policy, self.evaluation, self.out)
            self.assertEqual(replay.call_args.args[2], [self.b / "bounded", self.a / "bounded"])
            self.assertTrue(replay.call_args.kwargs["verify"])
            self.assertEqual(verify.call_args.args[2], self.history)
            fit.assert_not_called()
            self.assertFalse(self.out.exists())

    def test_private_checkpoint_with_synthetic_meshes(self):
        meshes = {self.train: demo23.fixture("cup"), self.test: demo23.fixture("fork")}

        def rows(root):
            fp = organic16_mesh.inspect(meshes[root])[0]["normalized_sha256"]
            return [(record(root == self.train) | dict(project_id=root.name), fp)]

        with (
            patch.object(s.intake33, "run", return_value=1),
            patch.object(s.intake32, "verify", return_value=1),
            patch.object(s.pairs33, "records", side_effect=rows),
            patch.object(s.study.benchmark23, "release", side_effect=lambda root, **kw: rows(root)),
            patch.object(s.learn18_data, "triangles", side_effect=lambda root, row: meshes[root]),
        ):
            result = s.run(self.train, self.history, self.a, self.policy, self.evaluation, self.out)
        self.assertEqual(result["projects"], 1)
        path = self.out / "model.pt"
        meta = torch.load(path, weights_only=True, map_location="cpu")
        self.assertTrue(meta["private"] and meta["retrospective"])
        self.assertEqual(meta["weight_release"], "deny")
        self.assertEqual(meta["training_meshes"], [rows(self.train)[0][1]])
        segment31.load(path, root=self.test)
        with self.assertRaises(ValueError):
            segment31.load(path, root=self.train)
