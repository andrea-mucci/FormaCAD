import unittest

from cadbench.blind5 import score


class StressScoring(unittest.TestCase):
    def test_question_requires_both_editable_requests(self):
        refs = [{"pitch": 23}, {"pitch": -23}]
        question = dict(required=True, options=[dict(id=1), dict(id=2)])
        a = dict(
            request=refs[0],
            candidates=[dict(id=i, request=r) for i, r in enumerate(refs, 1)],
            clarification=question,
        )
        self.assertTrue(score("ask", refs, a)["ok"])
        self.assertFalse(score("explicit", refs[:1], a)["ok"])
        question["options"].pop()
        self.assertFalse(score("ask", refs, a)["ok"])
        self.assertFalse(score("reject", [], a)["ok"])

    def test_abstaining_is_only_enough_for_impossible_requests(self):
        a = dict(error="Cannot build")
        for task in ("ask", "reject", "explicit"):
            self.assertEqual(score(task, [], a)["ok"], task == "reject")
