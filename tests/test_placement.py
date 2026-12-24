"""Feasibility and allocation of equal-size records on fixed windows."""
from itertools import product
import unittest

import numpy as np

from experiments import adaptive as ad, placement as pl


def window(*groups):
    rows = [(g, i, int(b)) for g, ids, bits in groups for i, b in zip(ids, bits)]
    group, event, bit = np.array(rows[::-1], dtype=np.int64).T
    return ad.Window('fixture', event, group, bit, event % 3, group, int(event.max())+1, {})


def cost(bits):
    if len(set(bits)) == 1:
        return 0.
    n = len(bits)
    return sum(min(k, n-k) * .05**k * .95**(n-k)
               for k in map(sum, product((0, 1), repeat=n)))


class PlacementTests(unittest.TestCase):
    def test_collisions_force_splits_and_high_bits_are_preserved(self):
        data = window((11, [1, 2, 65, 66], '0011'), (6, [0, 31, 32, 63], '1011'),
                      (2**31-1, [7, 2**32-1], '01'), (9, [8, 10], '11'))
        base, extra = pl.encode(data, 'hybrid', 100)
        pl.validate(data, data.bit, (base, extra))
        self.assertEqual(len(extra), 36)
        splits, masks = pl.unpack(extra)
        np.testing.assert_array_equal(splits, [[11, 2, 0]])
        np.testing.assert_array_equal(masks, [[6, 1, 2**31+1], [2**31-1, 0, 2**31]])
        self.assertEqual(pl.encode(data, 'mask', 100)[1], extra[:12] + extra[-12:])

    def test_unchanged_placement_can_be_refreshed_to_a_homogeneous_state(self):
        data = window((5, [3, 67, 68], '001'), (2, [10, 11], '01'))
        base, extra = pl.encode(data, 'hybrid', 100)
        cleared = np.zeros_like(data.bit)
        fresh = ad.totals(data.group, cleared).astype(ad.WORD).tobytes()
        with self.assertRaises(AssertionError):
            pl.validate(data, cleared, (fresh, extra))
        records = np.frombuffer(extra, ad.WORD).reshape(-1, 3).copy()
        records[0, 1:] = 0
        pl.validate(data, cleared, (fresh, records.tobytes()))
        records[1, 1] += 1
        with self.assertRaises(AssertionError):
            pl.validate(data, cleared, (fresh, records.tobytes()))

    def test_budget_and_tie_break_against_exhaustive_placement(self):
        groups = [(21, [0, 1, 2, 3], '0011'), (7, [4, 5, 6, 7], '0101'),
                  (11, [10, 12, 14, 74, 76], '01100'), (19, [11, 13, 75], '001')]
        data = window(*groups)
        costs = {}
        for g, ids, bits in groups:
            k = (len(bits)+1)//2
            costs[g] = {'parent': cost(bits), 'split': cost(bits[:k]) + cost(bits[k:])}
            if len(set(i % 64 for i in ids)) == len(ids):
                costs[g]['mask'] = 0.
        for budget in (0, 24, 25, 50, 75, 100):
            base, extra = pl.encode(data, 'hybrid', budget)
            self.assertLessEqual(100 * len(extra), budget * len(base))
            splits, masks = pl.unpack(extra)
            chosen = {g: 'split' for g in splits[:, 0]}
            chosen.update({g: 'mask' for g in masks[:, 0]})
            if budget == 25:
                self.assertEqual(chosen, {7: 'mask'})
            best = min(sum(c[choice] for c, choice in zip(costs.values(), plan))
                       for plan in product(*costs.values())
                       if plan.count('parent') >= len(groups) - budget * len(groups)//100)
            actual = sum(c[chosen.get(g, 'parent')] for g, c in costs.items())
            self.assertAlmostEqual(actual, best)

    def test_out_of_range_keys_cannot_be_truncated(self):
        with self.assertRaises(ValueError):
            pl.encode(window((2**31, [0, 1], '01')), 'mask', 100)
        with self.assertRaises(ValueError):
            pl.encode(window((9, [0, 2**32], '01')), 'split', 100)
