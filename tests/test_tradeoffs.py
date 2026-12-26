"""Paired deadline comparisons and one-time calibration accounting."""
import unittest

import pandas as pd

from experiments import routing, tradeoffs


class TradeoffTests(unittest.TestCase):
    def test_same_policies_at_both_deadlines_and_no_refit_by_workload(self):
        labels = {'static_parent': 'p', 'adaptive_parent': 'pa',
                  'static_detail': 'd', 'adaptive_detail': 'da'}
        rules = {key: {'layout': 'parent' if key.startswith('p') else 'mask'}
                 for key in labels.values()}
        choices = {'study': {'winners': {'total': labels}, 'rules': rules}}
        trials = []
        for case in routing.CASES:
            fixed_size = case in routing.SIZES
            times = {'p': (1, 6), 'pa': (2, 4), 'd': (1, 5),
                     'da': (3, 3) if fixed_size else (3, 5)}
            for name, (answer, total) in times.items():
                trials.append(dict(dataset='study', case=case, session=0, round=0,
                                   variant=name, seconds=answer, total_seconds=total))
        config = dict(seed=1, resamples=20, primary_block_length=1)
        rows = tradeoffs._comparisons(pd.DataFrame(trials), choices, config)
        effects = {(r['workload'], r['endpoint']): r['reduction_percent']
                   for r in rows if r['comparison'] == 'detail_adaptive'}
        self.assertAlmostEqual(effects['mix', 'answer'], -50)
        self.assertAlmostEqual(effects['fixed_sizes', 'total'], 25)
        self.assertAlmostEqual(effects['mass', 'total'], -25)
        self.assertAlmostEqual(effects['mix', 'total'], 25 / 3)

    def test_payback_counts_completion_once_and_preserves_uncertainty(self):
        common = dict(dataset='study', phase='calibration', warmup=False, seconds=.3)
        trials = [dict(common, layout='parent', total_seconds=1.),
                  dict(common, layout='mask', total_seconds=2.),
                  dict(common, layout='split', total_seconds=.5),
                  dict(common, layout='mask', warmup=True, total_seconds=10.),
                  dict(common, phase='build'), dict(common, phase='test')]
        mix = dict(dataset='study', workload='mix', comparison='detail_adaptive',
                   endpoint='total', objective='total', baseline_mean_ms=12.,
                   variant_mean_ms=9., ci95_reduction_percent=[-1., 40.])
        result, = tradeoffs._calibration(trials, [mix, dict(mix, endpoint='answer')])
        self.assertEqual(result['extra_seconds'], 2.5)
        self.assertEqual(result['break_even_batches'], 834)
        self.assertFalse(result['positive_interval'])
        for time in (12., 13.):
            result, = tradeoffs._calibration(trials, [dict(mix, variant_mean_ms=time)])
            self.assertIsNone(result['break_even_batches'])
