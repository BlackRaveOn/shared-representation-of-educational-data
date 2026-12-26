"""Calibration for time to answer and time to complete an update."""
import unittest

import pandas as pd

from experiments import objective_results, objectives, routing


def calibration():
    rows = []
    for seed, size in enumerate((1, 4, 64, 512, 2048)):
        # (answer, completion). The pooled array scan answers in 4 seconds.
        times = {
            'parent_array': (4, 18),
            'split_array': (1, 18),
            'mask_array': (5, 18),
            'hybrid_array': (6, 18),
            'mask_j': (1, 6) if size == 1 else (8, 9),
            'split_j': (2, 2) if size == 1 else (9, 10),
            'hybrid_min': (3.5, 8),
            'split_sql': (7, 7),
        }
        for variant in objectives.CALIBRATE:
            answer, total = times.get(variant, (10, 20))
            rows.append(dict(seed=seed, messages=size, variant=variant,
                             seconds=answer, total_seconds=total))
    return pd.DataFrame(rows).assign(dataset='MoocRadar', phase='calibration', warmup=False)


class ObjectiveTests(unittest.TestCase):
    def test_control_keeps_parent_scan_timings_separate(self):
        data = calibration().assign(single_pass_parent=True)
        rules = objectives.select(data)
        data.loc[data.variant == 'parent_array', ['seconds', 'total_seconds']] = 40
        changed = objectives.select(data)
        self.assertNotEqual(rules['answer_parent_static'], changed['answer_parent_static'])
        for name, rule in rules.items():
            if rule['layout'] != 'parent':
                self.assertEqual(changed[name], rule)
        pair = [rules['answer_parent_static'], rules['answer_split_static']]
        self.assertTrue(objective_results._agreement(*pair, [1], 'answer')['same_execution'])
        self.assertFalse(objective_results._agreement(*pair, [1], 'answer',
                                                      single_pass=True)['same_execution'])

    def test_deadlines_choose_different_layouts_and_plans(self):
        data = calibration()
        rules = objectives.select(data)
        best = objectives.winners(data, rules)

        # Mask takes 1 + 4*4 = 17 to answer, narrowly beating fixed Hybrid (17.5).
        self.assertEqual(best['answer']['static_detail'], 'answer_hybrid_static')
        self.assertEqual(rules['answer_hybrid_static']['fixed'], 'min')
        self.assertEqual(best['answer']['adaptive_detail'], 'answer_mask_adaptive')
        self.assertEqual(rules['answer_mask_adaptive']['plans'], ['j'] + ['array'] * 4)

        # SQL completes in 7 only on Split. Pooling completion times would hide this.
        self.assertEqual(best['total']['static_detail'], 'total_split_static')
        self.assertEqual(rules['total_split_static']['fixed'], 'sql')
        self.assertEqual(best['total']['adaptive_detail'], 'total_split_adaptive')
        self.assertEqual(rules['total_split_adaptive']['plans'], ['j'] + ['sql'] * 4)

    def test_rejects_leakage_and_unpaired_journals(self):
        data = calibration()
        rules = objectives.select(data)
        for field, value in [('phase', 'test'), ('warmup', True), ('seed', 99)]:
            invalid = data.copy()
            invalid.loc[0, field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    objectives.select(invalid)
                with self.assertRaises(ValueError):
                    objectives.winners(invalid, rules)

    def test_slow_pairs_preserve_workload_weights(self):
        names = {'static_detail': 'fixed', 'adaptive_detail': 'adaptive'}
        choices = {'Moodle': {'winners': {goal: names for goal in objectives.TIMERS}}}
        rows = []
        for i, case in enumerate(routing.CASES):
            for k in range(2):
                slow = (i, k) == (0, 0)
                for variant in names.values():
                    ms = 10 if i == 0 else 4
                    if slow:
                        ms = 101 if variant == 'adaptive' else 1
                    rows.append(dict(dataset='Moodle', case=case, session=0, round=k, seed=2*i+k,
                                     variant=variant, seconds=ms/1000, total_seconds=ms/1000))
        data = pd.DataFrame(rows)
        full, check = objective_results.latency_summary(data, choices)[:2]
        self.assertEqual(full['pairs'], 12)
        self.assertEqual(check['pairs'], 11)
        self.assertAlmostEqual(check['fixed_mean_ms'], 5.0)
        self.assertAlmostEqual(check['adaptive_mean_ms'], 5.0)
        self.assertAlmostEqual(check['fixed_p95_ms'], 7.0)
        self.assertAlmostEqual(check['adaptive_median_ms'], 4.0)
        with self.assertRaises(ValueError):
            objective_results.latency_summary(data.iloc[1:], choices)
