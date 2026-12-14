"""The paired experiment has no label-dependent routing or second attempts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import replication_panel as panel, replication_study as study
from scripts import report_replication as report


def routing(*, legacy="pass", supported="pass", s1=0.1, **optional):
    return dict(
        inspection=dict(
            verifiers={"offset": legacy},
            supported_verifiers={"offset": supported},
            checks=dict(s1=s1, radial=2.0),
        ),
        confidence=0.8,
        other=0.0,
        uncertain=[],
        mandatory=False,
        **optional,
    )


class Replication(unittest.TestCase):
    def test_worker_schedule_without_starting_training(self):
        from scripts import replication_train

        with patch.dict("os.environ", {"RUNPOD_POD_ID": ""}):
            with self.assertRaisesRegex(ValueError, "RunPod"):
                replication_train.schedule(None, None, 6101, 3)
        with patch.dict("os.environ", {"RUNPOD_POD_ID": "test"}):
            plan = replication_train.schedule(None, None, 6102, 3)
            self.assertEqual((plan.arm, plan.count, plan.presentations), ("T1", 192000, 2400000))
            self.assertTrue(plan.defects)
            self.assertIsNone(plan.continuation)
            with self.assertRaises(ValueError):
                replication_train.schedule(None, None, 6100, 3)

    def test_domain_separation_and_pairs(self):
        names = {p for split in panel.GROUPS for p, _ in panel.plan(split)}
        self.assertEqual(set(report.PANELS), names)
        self.assertEqual(tuple(int(k[-4:]) for k in study.LABELS), report.ALL)
        keys = {tuple(panel.seed(p, i)) for group in panel.GROUPS for p, i in panel.plan(group)}
        self.assertEqual(len(keys), 1000 + 160 + 120 + 100)
        self.assertEqual(sum(panel.SIZE.values()), 1780)
        for i in range(100):
            self.assertEqual(len({tuple(panel.seed(p, i)) for p in panel.SHIFT}), 1)
        with self.assertRaises(ValueError):
            panel.seed("mouth", 160)
        with self.assertRaises(ValueError):
            next(panel.generate(("test", "near"), 0))

    def test_common_rules(self):
        verified, returned = study.decisions(routing(legacy="refused"), False)
        self.assertEqual(verified, dict(legacy=False, supported=True, guard=True))
        self.assertEqual(verified, returned)
        for signals in (
            routing(s1=0.31),
            routing(unsupported=True),
            dict(routing(), uncertain=["tiny_step"]),
            dict(routing(), confidence=0.49),
        ):
            verified, returned = study.decisions(signals, False)
            self.assertTrue(all(verified.values()))
            self.assertFalse(any(returned.values()))
        self.assertEqual(
            study.decisions(routing(), True)[1], dict(legacy=True, supported=True, guard=False)
        )
        self.assertEqual(
            study.decisions(routing(supported="refused"), False)[1],
            dict(legacy=True, supported=False, guard=False),
        )

    def test_no_oracle_routing(self):
        expected = study.decisions(routing(), False)
        self.assertEqual(
            expected,
            study.decisions(routing(complete=0, geometry_v3=0, truth="none", group="mouth"), False),
        )

    @patch.object(study.common, "cool")
    def test_interrupt_counts_and_no_retry(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attempt.json"
            seen = []

            def task(interrupted):
                seen.append(interrupted)
                if not interrupted:
                    raise RuntimeError("interruption")
                return study.failed("interrupted")

            with self.assertRaises(RuntimeError):
                study.attempt(path, {"sha": "first"}, task)
            with self.assertRaises(ValueError):
                study.attempt(path, {"sha": "second"}, task)
            study.attempt(path, {"sha": "first"}, task)
            study.attempt(path, {"sha": "first"}, task)
            self.assertEqual(seen, [False, True])
            stored = study.common.read_unique(path)
            self.assertEqual(stored["failure"], "interrupted")
            self.assertFalse(any(stored["returned"].values()))
            path.with_suffix(".claim").unlink()
            with self.assertRaises(ValueError):
                study.attempt(path, {"sha": "first"}, task)

    def test_scorer_crash_cannot_hide_false_return(self):
        positive = dict.fromkeys(study.MODES, True)
        proposal = dict(proposal=[], base=dict(code=[]), verified=positive, returned=positive)
        with patch.object(study.deadline, "bounded", side_effect=[proposal, TimeoutError()]):
            result = study.compute({}, [], [], None)
        self.assertEqual(result["failure"], "TimeoutError")
        self.assertEqual(result["returned"], positive)
        self.assertEqual(result["geometry_v3"], 0)

    def test_unmatched_failure_retains_all_reference_operations(self):
        truth = [["box", 80, 72, 24], ["through", "top", 0, 0, 5], ["move", 0, 0, 0]]
        item = study.resolution.opening_scores(truth, None, None, 1, None)
        self.assertEqual(item["bins"]["4-6"]["n"], 1)
        self.assertEqual(item["bins"]["4-6"]["final_right"], 0)


if __name__ == "__main__":
    unittest.main()
