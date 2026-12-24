"""Exact updates when either side of the correction set can be read."""
from itertools import combinations, product
import unittest

import numpy as np

from experiments import adaptive as ad, smaller_side as ss


def window(*groups):
    bits = np.array([int(b) for g in groups for b in g])
    parent = np.repeat([7, 23][:len(groups)], list(map(len, groups)))
    event = 3 * np.arange(len(bits))
    return ad.Window('fixture', event, parent, bits, event % 5, parent, int(event[-1]) + 1, {})


class History:
    def __init__(self, data):
        self.data = data
        self.bits = dict(zip(data.event, data.bit))
        self.fetched = []

    def read(self, ids):
        self.fetched.extend(ids)
        return {i: self.bits[i] for i in ids}

    def complement(self, ids, excluded, parents, low, high):
        data = self.data
        remaining = ~np.isin(data.event, excluded)
        sums = []
        for g, lo, hi in zip(parents, low, high):
            keep = remaining & (data.group == g) & (lo <= data.event) & (data.event <= hi)
            sums.append(sum(self.read(data.event[keep]).values()))
        return self.read(ids), np.array(sums, dtype=int)


def minimum_reads(worlds, touched):
    """Find the smallest set of observations that distinguishes all different totals."""
    outcomes = [sum(x[i] for i in touched) for x in worlds]
    n = len(worlds[0])
    for k in range(n + 1):
        for query in combinations(range(n), k):
            observations = [tuple(x[i] for i in query) for x in worlds]
            if len(set(observations)) == len(set(zip(observations, outcomes))):
                return k


class SmallerSideTests(unittest.TestCase):
    def resolve(self, data, touched, method='base'):
        mask = np.isin(data.event, touched)
        corrected = data.bit.copy()
        corrected[mask] = 1 - corrected[mask]
        changes = data.event[mask], data.group[mask], data.day[mask], corrected[mask]
        history = History(data)
        payload = ad.build(data, method, cost=ss.expected)
        counts, fresh, _ = ad.resolve(payload, method, changes, history, smaller=True)
        target = [corrected[data.group == g].sum() for g in np.unique(data.group)]
        np.testing.assert_array_equal(counts, target)
        ad.validate(data, method, corrected, fresh)
        return sorted(history.fetched)

    def test_three_of_four_reads_one_and_ties_use_changed_ids(self):
        data = window('1010')
        self.assertEqual(self.resolve(data, [0, 3, 9]), [6])
        self.assertEqual(self.resolve(data, [0, 3]), [0, 3])
        self.assertEqual(self.resolve(data, []), [])
        self.assertEqual(self.resolve(data, data.event), [])
        self.assertEqual(self.resolve(window('0000', '1111'), [0, 3, 6, 12]), [])

    def test_sparse_keys_and_independent_choices_in_each_half(self):
        # The split is after ID 9. The second parent remains unsplit.
        data = window('0110010', '1100')
        for journal, reads in [([0, 3, 6, 12, 21], [9, 12, 21]),
                               ([0, 12, 15, 21, 24, 27], [0, 18, 30]),
                               ([3, 6, 9, 12, 18], [0, 15])]:
            self.assertEqual(self.resolve(data, journal, 'mixed50'), reads)

    def test_minimum_reads_and_expectation_by_enumeration(self):
        for n in range(1, 6):
            for successes in range(n + 1):
                worlds = [x for x in product((0, 1), repeat=n) if sum(x) == successes]
                data = window('1' * successes + '0' * (n - successes))
                costs = []
                for k in range(n + 1):
                    for touched in combinations(range(n), k):
                        minimum = minimum_reads(worlds, touched)
                        self.assertEqual(len(self.resolve(data, data.event[list(touched)])), minimum)
                        costs.append((k, minimum))
                for p in (0., .05, .5, .8, 1.):
                    mean = sum(r * p**k * (1 - p)**(n - k) for k, r in costs)
                    self.assertAlmostEqual(ss.expected(n, successes, p), mean)

    def test_replanning_changes_the_best_single_split(self):
        # At p=.05 the two savings change from .104975 and .100373
        # to .104025 and .106281 when the complement becomes available.
        data = window('0010', '01100')
        for cost, group in [(ad.expected, 7), (ss.expected, 23)]:
            _, extra = ad.build(data, 'gain50', cost=cost)
            selected = np.frombuffer(extra, ad.WORD).reshape(-1, 3)[:, 0]
            np.testing.assert_array_equal(selected, [group])
