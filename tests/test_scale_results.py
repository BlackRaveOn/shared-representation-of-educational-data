import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import routing, scale_results as sr
from experiments.routing_results import contrast


def trials():
    rows = []
    for session in range(2):
        for r in range(6):
            for i, case in enumerate(routing.CASES):
                for j, variant in enumerate(sr.TEST):
                    plan = 'mask_lookup' if variant == 'selected' else variant
                    seconds = .001 * (2 + (r * (i + 1) + j + session) % 7)
                    rows.append(dict(session=session, round=r, case=case, variant=variant,
                                     order=j, plan=plan, seed=100 * session + 10 * r + i,
                                     messages=routing.SIZES.get(case, 2100), seconds=seconds,
                                     total_seconds=seconds + .001 * (i + j),
                                     lookups=int(plan.endswith('lookup')), queries=1))
    return pd.DataFrame(rows).assign(dataset='Moodle', factor=3)


class ResidentReplayTests(unittest.TestCase):
    def test_round_pairing_matches_common_bootstrap(self):
        frame = trials().sample(frac=1, random_state=8)
        config = dict(resamples=500, seed=22, primary_block_length=2,
                      sensitivity_block_lengths=[1, 2, 4])
        design = dict(sessions={'test': 2}, rounds={'test': 6}, uncertainty=config, budget_percent=10)
        sizes = {str(f): dict(events=3000*f, groups=300*f, parent_bytes=3600*f, mask_bytes=360*f)
                 for f in (1, 3)}
        with TemporaryDirectory() as path, patch.object(sr, 'verify', return_value=(frame, frame, {}, design)):
            (Path(path)/'sizes.json').write_text(json.dumps({'Moodle': sizes}))
            report = sr.summarize(path)
        scan = next(x for x in report['means'] if x['variant'] == 'parent_scan')
        self.assertEqual(scan['mean_history_values'], 9000)
        short = frame[(frame.messages <= 1024) & frame.variant.eq('parent_lookup')]
        bulk = frame[(frame.messages > 1024) & frame.variant.eq('parent_scan')]
        expected_ms = 1000 * pd.concat([short, bulk]).total_seconds.mean()
        self.assertAlmostEqual(report['threshold'][0]['threshold_ms'], expected_ms)
        summary = next(x for x in report['means'] if x['case'] == 'mix' and x['variant'] == 'selected')
        selected = frame[frame.variant == 'selected']
        self.assertAlmostEqual(summary['completion_p95_ms'], 1000 * selected.total_seconds.quantile(.95))
        for case, timer, endpoint in [('one', 'seconds', 'answer'), ('mix', 'total_seconds', 'total')]:
            data = (frame.groupby(['session', 'round', 'variant'], as_index=False)[timer].mean()
                    if case == 'mix' else frame[frame.case == case])
            expected = contrast(data, 'parent_scan', 'selected', config, timer)
            observed = next(x for x in report['comparisons'] if x['case'] == case
                            and x['endpoint'] == endpoint and x['baseline'] == 'parent_scan')
            self.assertEqual(observed['n_pairs'], 12)
            self.assertAlmostEqual(observed['reduction_percent'], expected['reduction_percent'])
            for block, limits in expected['intervals_by_block_length'].items():
                np.testing.assert_allclose(observed['intervals_by_block_length'][block],
                                           limits['ci95_reduction_percent'], atol=1e-10)

    def test_rejects_bad_pairing_and_comparator_changes(self):
        frame = trials()
        design = dict(sessions={'test': 2}, rounds={'test': 6}, cases=routing.CASES, warmups=0)
        sr._check_grid(frame, 'test', design)
        for key, value in [('seed', 1111), ('order', 2), ('plan', 'mask_scan'), ('case', 'four')]:
            malformed = frame.copy()
            malformed.loc[0, key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                sr._check_grid(malformed, 'test', design)
        frame.loc[frame.variant == 'selected', ['lookups', 'queries']] = 0
        with self.assertRaisesRegex(ValueError, 'different lookups'):
            sr._check_grid(frame, 'test', design)
