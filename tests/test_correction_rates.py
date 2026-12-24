"""Checks for correction journals, independent reconstruction, and paired replay."""
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments import correction_rates as rates, maintenance, maintenance_algorithms as alg
from experiments.runtime import sha


def model(coef, intercept=0.):
    return {'coef': coef, 'intercept': intercept, 'scale': [1.] * len(coef),
            'mean': [0.] * len(coef)}


class CorrectionRateTests(unittest.TestCase):
    def test_bounds_equal_the_set_of_attainable_counts(self):
        # Histories with the same stored sum and revealed bits are indistinguishable.
        n = 5
        histories = list(product((0, 1), repeat=n))
        for m in range(n + 1):
            for seen in range(m + 1):
                possible = {}
                for bits in histories:
                    key = (sum(bits), bits[:seen])
                    possible.setdefault(key, set()).add(sum(bits[m:]))
                for replacements in product((0, 1), repeat=m):
                    journal = dict(eid=np.arange(m), gid=np.zeros(m, dtype=int),
                                   new=np.asarray(replacements, dtype=int))
                    for (total, prefix), remaining in possible.items():
                        q = dict(N=np.array([n]), S=np.array([total]))
                        state = alg.state(q, journal)
                        reader = SimpleNamespace(read=lambda ids: {i: prefix[i] for i in ids})
                        alg.refine(q, journal, state, np.arange(seen), reader)
                        lo, hi = alg.bounds(q, state)
                        attainable = {sum(replacements) + count for count in remaining}
                        self.assertEqual(set(range(lo[0], hi[0] + 1)), attainable)

    def test_journal_nesting_and_no_op_replacements(self):
        raw = pd.DataFrame({'eid': np.arange(1000), 'qid': 0, 'course_id': 'C', 'bid': 1})
        low = rates._journal(raw, .05, rates.SEEDS[0]).set_index('eid')
        high = rates._journal(raw, .2, rates.SEEDS[0]).set_index('eid')
        self.assertTrue(low.index.is_unique and 0 < len(low) < len(high))
        pd.testing.assert_frame_equal(low, high.loc[low.index])
        self.assertEqual(set(high['new']), {0, 1})
        self.assertFalse(rates._journal(raw, .2, rates.SEEDS[1]).set_index('eid').equals(high))

    def test_corrected_cohort_retains_unserved_history(self):
        # The unserved course member contributes to the target's success rate.
        cut = pd.Timestamp(maintenance.CUT)
        past = cut - pd.Timedelta(days=1)
        history = pd.DataFrame(
            [('u', 'c', i % 6, past, i % 2) for i in range(12)] +
            [('other', 'c', 0, past, 1), ('u', 'c', 0, cut, 0)],
            columns=['user_id', 'course_id', 'exercise_id', 'ts', 'is_correct'])
        history['eid'] = np.arange(len(history))
        models = {'classifier': model([0., 0., 0., 0., 0., 1.]),
                  'ranker': model([1., 0., 0.])}
        base = maintenance.prepare_case(history, models, calibration=True)
        corrected, stats = rates._corrected(
            base, history.loc[history.ts < cut].set_index('eid'), models, 1., rates.SEEDS[0])
        journal = corrected['journal']
        self.assertEqual(len(journal), 12)
        self.assertLess(stats['changed'], len(journal))
        self.assertEqual(corrected['updated_monitor'][0, 1], journal['new'].sum())
        successes = journal.loc[journal.bid == 0, 'new'].sum() + 1
        self.assertAlmostEqual(corrected['updated']['d28_NS']['p'][0],
                               1 / (1 + np.exp(-(successes + 1) / 5)))
        self.assertEqual(stats['both_certified'], 1)

    def test_replay_rejects_missing_pairs_even_with_valid_file_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            path = out / 'timings.jsonl'
            path.write_text(json.dumps({'factor': 1, 'contract': 'D', 'session': 0,
                                        'round': 0, 'variant': 'BB'}) + '\n')
            (out / 'run_complete.json').write_text(json.dumps(
                dict(module='maintenance', smoke=False, complete=True, timings_sha256=sha(path))))
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                rates.summarize(out)
