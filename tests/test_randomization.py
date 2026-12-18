"""The quota plan covers every holder/outlet pair for both arms."""

import unittest
from collections import Counter
from envs.peg_insertion.expert.collect import make_plan


class PlanTest(unittest.TestCase):
    def test_balanced_reproducible_plan(self):
        a = make_plan(100, 42)
        self.assertEqual(a, make_plan(100, 42))
        self.assertEqual(Counter(x["arm"] for x in a), {"LeftArm": 50, "RightArm": 50})
        counts = Counter((x["arm"], x["holder_slot"], x["outlet"]) for x in a)
        self.assertEqual(len(counts), 16)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
