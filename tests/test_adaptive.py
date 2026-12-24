"""Exact binary count maintenance on small, fully enumerable windows."""
from itertools import combinations, product
import unittest

import numpy as np

from experiments import adaptive as ad


def window():
    # Interleaved groups, sparse event IDs and an odd-sized first group.
    event = np.array([66, 29, 3, 0, 5, 11, 1, 21, 8, 30])
    group = np.array([10, 40, 54, 10, 54, 97, 40, 54, 10, 54])
    bit = np.array([1, 0, 0, 0, 1, 1, 1, 1, 0, 0])
    return ad.Window('fixture', event, group, bit, event % 3, group, 73, {})


class History:
    def __init__(self, data):
        self.bits = dict(zip(data.event, data.bit))
        self.fetched = []

    def read(self, ids):
        self.fetched.extend(ids)
        return {i: self.bits[i] for i in ids}


def cost(bits, p):
    """Enumerate journals, checking ambiguity against all compatible histories."""
    worlds = [x for x in product((0, 1), repeat=len(bits)) if sum(x) == sum(bits)]
    result = 0.
    for mask in product((0, 1), repeat=len(bits)):
        possible = {sum(y for y, m in zip(x, mask) if m) for x in worlds}
        if len(possible) > 1:
            m = sum(mask)
            result += m * p**m * (1 - p)**(len(bits) - m)
    return result


class AdaptiveTests(unittest.TestCase):
    def test_expectation_against_possible_histories(self):
        for n in range(1, 6):
            for s in range(n + 1):
                bits = [1] * s + [0] * (n - s)
                for p in (0., .05, .5, 1.):
                    self.assertAlmostEqual(ad.expected(n, s, p), cost(bits, p))

    def test_shared_cluster_gate_changes_read_expectation(self):
        # A common gate opens with probability 1/2, then each event is
        # included independently with probability 1/2. Each marginal is 1/4.
        data = window()
        observed = 0.
        for gate, first, second in product((0, 1), repeat=3):
            mask = (data.group == 40) & bool(gate) & np.where(data.event == 1, first, second).astype(bool)
            changes = data.event[mask], data.group[mask], data.day[mask], data.bit[mask]
            history = History(data)
            ad.resolve(ad.build(data, 'base'), 'base', changes, history)
            observed += len(history.fetched) / 8
        self.assertAlmostEqual(observed, 2 * (.25 - .125))
        self.assertLess(observed, ad.expected(2, 1, .25))

    def test_gain_minimizes_reads_at_fixed_byte_budget(self):
        data = window()
        groups = {}
        for i in np.argsort(data.event):
            groups.setdefault(data.group[i], []).append(data.bit[i])

        def loss(choice):
            total = 0.
            for g, bits in groups.items():
                k = (len(bits) + 1) // 2
                halves = (bits[:k], bits[k:]) if g in choice else (bits,)
                total += sum(cost(h, ad.PRIOR) for h in halves)
            return total

        for budget, limit in [(5, 0), (30, 1), (50, 2)]:
            base, extra = ad.build(data, f'gain{budget}')
            chosen = np.frombuffer(extra, dtype='<u4').reshape(-1, 3)[:, 0]
            self.assertEqual(len(base), 48)
            self.assertEqual(len(extra), 12 * limit)
            candidates = [g for g in groups if len(groups[g]) > 1]
            best = min(loss(c) for k in range(limit + 1) for c in combinations(candidates, k))
            self.assertAlmostEqual(loss(chosen), best)

    def test_refreshed_state_handles_empty_partial_and_full_replacements(self):
        for method in ad.METHODS:
            data = window()
            payload = ad.build(data, method)
            if method == 'bitmap':
                self.assertEqual(len(payload[1]), 10)
            for journal in ({}, {0: 1, 1: 1, 29: 1, 5: 1, 11: 0}, {8: 1, 29: 0},
                            {int(i): 0 for i in data.event}):
                mask = np.isin(data.event, list(journal))
                new = np.array([journal[i] for i in data.event[mask]], dtype=int)
                changes = data.event[mask], data.group[mask], data.day[mask], new
                history = History(data)
                counts, refreshed, _ = ad.resolve(payload, method, changes, history)
                if not journal:
                    self.assertEqual(payload, refreshed)
                if method == 'bitmap' or not journal or mask.all():
                    self.assertEqual(history.fetched, [])
                if len(journal) == 5 and method == 'gain50':
                    self.assertEqual(history.fetched, [5])
                data.bit[mask] = new
                oracle = [data.bit[data.group == g].sum() for g in np.unique(data.group)]
                np.testing.assert_array_equal(counts, oracle)
                ad.validate(data, method, data.bit, refreshed)
                payload = refreshed
