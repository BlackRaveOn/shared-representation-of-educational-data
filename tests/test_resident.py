"""Replicated group boundaries, exact updates and calibration decisions."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments import adaptive, resident


def window():
    groups = np.repeat(np.arange(10) * 7 + 2, [64, 65] + [2] * 8)
    events = 100 + np.arange(len(groups)) * 3
    bits = np.zeros(len(groups), dtype=np.uint8)
    bits[[63, 128, 129, 130]] = 1
    return adaptive.Window('fixture', events[::-1], groups[::-1], bits[::-1],
                           events % 2, groups[::-1], int(events.max()) + 1, {})


class ResidentTests(unittest.TestCase):
    def test_replica_offsets_and_last_mask_bit(self):
        bits, state, cluster = resident.prepare(window(), 2)
        np.testing.assert_array_equal(np.flatnonzero(bits), [63, 128, 129, 130, 208, 273, 274, 275])
        np.testing.assert_array_equal(state.start[[0, 1, 2, 10, 11]], [0, 64, 129, 145, 209])
        np.testing.assert_array_equal(cluster[[63, 64, 128, 129]], [0, 1, 1, 2])
        np.testing.assert_array_equal(state.keys, [0, 10])
        np.testing.assert_array_equal(state.words, np.array([1 << 63] * 2, dtype=np.uint64))

    def test_only_unresolved_outcomes_are_fetched(self):
        bits, state, _ = resident.prepare(window(), 2)
        ids = np.array([0, 63, 64, 129, 208], dtype=np.uint32)
        changes = ids, 1 - bits[ids]
        for plan in resident.PLANS:
            with self.subTest(plan=plan), patch.object(resident, 'scan', return_value=bits.copy()) as scan, \
                    patch.object(resident, 'lookup', side_effect=lambda c, t, i: bits[i]) as lookup:
                counts, words, stats = resident.trial(None, 'history', state, changes, plan, {})
                np.testing.assert_array_equal(counts, [1, 2, 1] + [0]*7 + [0, 1, 2] + [0]*7)
                if plan.startswith('mask'):
                    np.testing.assert_array_equal(words, [1, 0])
                else:
                    self.assertIsNone(words)
                if plan.endswith('scan'):
                    scan.assert_called_once()
                    lookup.assert_not_called()
                else:
                    scan.assert_not_called()
                    lookup.assert_called_once()
                    expected = [64] if plan == 'mask_lookup' else [0, 63, 64, 208]
                    np.testing.assert_array_equal(lookup.call_args.args[2], expected)
                    self.assertEqual(stats['lookups'], len(expected))

    def test_fully_replaced_group_and_mask_hit_need_no_query(self):
        bits, state, _ = resident.prepare(window(), 1)
        ids = np.arange(63, 129, dtype=np.uint32)
        with patch.object(resident, 'lookup', side_effect=AssertionError('unexpected lookup')):
            counts, words, stats = resident.trial(None, 'history', state, (ids, 1 - bits[ids]),
                                                  'selected', {'2': 'mask_lookup'})
        np.testing.assert_array_equal(counts, [0, 64, 2] + [0]*7)
        np.testing.assert_array_equal(words, [0])
        self.assertEqual(stats['queries'], 0)

    def test_calibration_keeps_one_layout_and_falls_back_to_parent_on_ties(self):
        rows = [dict(phase='calibration', warmup=False, variant=v, messages=m, total_seconds=2.)
                for v in resident.PLANS for m in (1, 8, 128, 1024, 1025)]
        tied = resident.select(rows)
        self.assertEqual(tied['layout'], 'parent')
        self.assertEqual(set(tied['plans'].values()), {'parent_scan'})
        for r in rows:
            if r['variant'] == 'mask_lookup' and r['messages'] == 1:
                r['total_seconds'] = 1.
            if r['variant'] == 'parent_scan' and r['messages'] == 1025:
                r['total_seconds'] = 1.5
        winner = resident.select(rows)
        self.assertEqual(winner['layout'], 'mask')
        self.assertEqual(winner['plans']['0'], 'mask_lookup')
        self.assertEqual(winner['plans']['4'], 'mask_scan')
        with self.assertRaises(ValueError):
            resident.select(rows[:-1])
        with self.assertRaises(ValueError):
            resident.select(rows + [dict(rows[0], phase='test')])
