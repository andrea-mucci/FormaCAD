import copy
import unittest

from scripts import check_compositions as study


def stall(raw, obs, writer):
    import time

    time.sleep(60)


class CompositionEvidence(unittest.TestCase):
    def test_native_timeout_preserves_raw_but_refuses(self):
        from scripts.retry_stalled_fit import bounded

        original = study.challenge(0)
        result, info = bounded(original, {}, seconds=0.01, target=stall)
        self.assertEqual(result, original)
        self.assertEqual(info["failure"], "NativeTimeout")
        self.assertFalse(info["accepted"] or info["fit_accepted"])

    def test_fixed_panel_counts_and_paired_resolutions(self):
        keys = [key for job in study.plan() for key in study.names(*job)]
        self.assertEqual(len(set(keys)), 2000 + 2 * (2000 + 320 + 264 + 192))
        for i in range(11):
            code = study.challenge(24 * i)
            self.assertEqual(study.grade(code, code, None)["complete"], 1)

    def test_marginal_credit_cannot_replace_associated_exact_match(self):
        code = study.challenge(6 * 24)
        code[2][0] = "point"
        other = copy.deepcopy(code)
        other[1][1], other[2][1] = other[2][1], other[1][1]
        self.assertTrue(all(study.diagnostics(code, other).values()))
        self.assertFalse(study.grade(code, other, None)["exact"])
        self.assertFalse(any(study.diagnostics(code, None).values()))
        self.assertFalse(study.grade(code, None, None)["complete"])

    def test_refused_success_remains_in_denominator_and_fit_losses_are_visible(self):
        success = dict(executable=1, exact=1, complete=1)
        failed = dict(executable=1, exact=1, complete=0)
        row = dict(
            panel="fresh",
            group="all",
            stock="box",
            resolution=128,
            fit=dict(accepted=False, fit_accepted=True),
        )
        rows = study.summarize([dict(row, scores=dict(e=success, f=f)) for f in (success, failed)])
        result = rows["fresh-128/box"]
        self.assertEqual(
            [result[k] for k in ("n", "lost", "gained", "f_complete", "returned")], [2, 1, 0, 1, 0]
        )

    def test_absolute_gates_and_strict_stop_boundaries(self):
        base = {k: dict(n=192, d_complete=150) for k in ("anchor10-64", "mixed10-64")}
        rows = {k: dict(n=192, e_complete=142, f_complete=141) for k in base}
        rows.update(
            {
                "held-128/" + k: dict(n=64, e_exact=45, e_complete=22, f_complete=23)
                for k in study.HELD
            }
        )
        rows.update(
            {
                "audit-128/" + k: dict(n=24, e_exact=12 if i < 8 else 11)
                for i, k in enumerate(study.AUDIT)
            }
        )
        rows["train-128"] = dict(n=2000, e_exact=1900)
        fresh = rows["fresh-128"] = dict(
            n=2000, e_exact=1700, e_complete=900, f_complete=1000, accepted=1400, returned=1330
        )
        result = study.gates(base, rows)
        self.assertTrue(all(result[k] for k in "abcde"))
        self.assertFalse(result["gap_over_ten_points"])
        self.assertEqual(result["declines"], sorted(base))
        fresh.update(e_exact=1399, returned=1329)
        rows["train-128"]["e_exact"] = 1599
        rows["held-128/" + study.HELD[0]]["e_exact"] = 44
        rows["audit-128/" + study.AUDIT[0]]["e_exact"] = 11
        rows["anchor10-64"]["f_complete"] = 140
        result = study.gates(base, rows)
        self.assertFalse(any(result[k] for k in "abcde"))
        self.assertTrue(result["underfit"])
        rows["train-128"]["e_exact"] = 1600
        self.assertFalse(study.gates(base, rows)["underfit"])
