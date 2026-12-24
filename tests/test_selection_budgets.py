"""Selection decisions under matched absolute timing limits."""
import unittest

import numpy as np
import pandas as pd

from experiments.selection_budgets import _independent, _schedule


class BudgetTests(unittest.TestCase):
    def test_validation_does_not_adjust_cap_or_reselect(self):
        # A quarter of 12 is 3. The second plan passes exactly at selection.
        # Validation reverses the order and doubles the daily reference.
        rows = _schedule(np.array([[True, True, True]]), np.array([4, 6, 8]),
                         np.array([4., 3., 12.]), 2, np.array([0]), np.array([2., 4., 24.]))
        row = next(r for r in rows if r["ratio"] == 0.25)
        self.assertEqual(row["joint_only"], 1)
        self.assertEqual(row["held_joint_pass"], 0)
        self.assertEqual(row["confirmed_joint_only"], 0)

    def test_unknown_union_is_not_a_failed_union(self):
        rows = _schedule(np.array([[True, True], [False, True]]), np.array([3, 5]),
                         np.array([1., 8.]), 1, np.array([-1, 1]))
        row = next(r for r in rows if r["ratio"] == 0.25)
        self.assertEqual(row["joint_feasible"], 1)
        self.assertEqual(row["union_known"], 1)
        self.assertEqual(row["joint_only"], 0)
        self.assertEqual(row["neither"], 1)
        self.assertIsNone(row["mean_saving_pct"])

    def test_separate_costs_before_rollup(self):
        plans = pd.DataFrame({"class": ["a", "a", "b", "b"], "rank": ["a", "b", "a", "b"]},
                             index=["a__a", "a__b", "b__a", "b__b"])
        costs = {"table_bytes": {"a": 8, "b": 10},
                 "model_bytes": {"class": {"a": 3, "b": 2}, "rank": {"a": 6, "b": 1}}}
        quality = np.array([[True, True, True, True], [False, False, True, True]])
        union = _independent(plans, quality, costs)
        self.assertEqual(plans.index[union].tolist(), ["a__b", "b__b"])
