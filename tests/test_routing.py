"""Batch routing and successive corrections without a database."""
import unittest

import numpy as np
import pandas as pd

from experiments import adaptive, placement, routing


class RoutingTests(unittest.TestCase):
    def test_one_layout_for_the_observed_mix_of_batch_sizes(self):
        sizes = [1, 8, 128, 1024, 1025]
        costs = {
            'parent_j':   [2, 3, 3, 3, 3],
            'parent_min': [8, 2, 2, 2, 2],
            'split_j':    [6, 1, 1, 8, 8],
            'split_min':  [9, 9, 9, 9, 9],
            'mask_j':     [1, 8, 8, 8, 8],
            'mask_min':   [9, 5, 4, 8, 8],
            'hybrid_j':   [5, 4, 3, 8, 8],
            'hybrid_min': [8, 8, 8, 8, 8],
            'array':      [9, 9, 9, 1, 7],
            'sql':        [9, 9, 9, 5, 1],
        }
        rows = [(v, size, t) for v, times in costs.items() for size, t in zip(sizes, times)]
        uniform = pd.DataFrame(rows, columns=['variant', 'messages', 'seconds'])
        self.assertEqual(routing.select(uniform.copy())['joint']['layout'], 'parent')

        # With eight singleton batches, Mask costs 19, Parent 22, and the best
        # static plan 28. Switching to Split for the two middle buckets is illegal.
        sample = pd.concat([uniform] + [uniform[uniform.messages == 1]] * 7, ignore_index=True)
        decisions = routing.select(sample)
        self.assertEqual(decisions['static']['layout'], 'parent')
        self.assertEqual(decisions['static']['plans'], ['j'] * 5)
        self.assertEqual(decisions['joint']['layout'], 'mask')
        self.assertEqual(decisions['joint']['plans'], ['j', 'min', 'min', 'array', 'sql'])

    def test_successive_updates_to_a_mask_and_a_colliding_group(self):
        for smaller in (False, True):
            event = np.array([0, 31, 32, 63, 1, 2, 3, 4, 5, 65])
            group = np.repeat([7, 80], [4, 6])
            bit = np.array([0, 1, 1, 0, 0, 1, 1, 0, 0, 0])
            data = adaptive.Window('fixture', event, group, bit, event % 3, group, 66, {})
            payload = placement.encode(data, 'hybrid', budget=100)
            splits, masks = placement.unpack(payload[1])
            self.assertEqual((splits[0, 0], masks[0, 0]), (80, 7))
            for journal, expected in [
                ({}, []),
                ({31: 1}, []),
                ({63: 1, 1: 1, 2: 0}, [3] if smaller else [1, 2]),
                ({63: 0, 0: 1, 2: 1, 3: 0}, [1] if smaller else [2, 3]),
                (dict.fromkeys(event, 1), []),
            ]:
                reader = History(data)
                take = np.isin(event, list(journal))
                new = np.array([journal[i] for i in event[take]], dtype=int)
                changes = event[take], group[take], data.day[take], new
                counts, payload, _ = routing.selective(payload, changes, reader, smaller)
                bit[take] = new
                self.assertEqual(sorted(reader.fetched), expected)
                np.testing.assert_array_equal(counts, [bit[:4].sum(), bit[4:].sum()])
                placement.validate(data, bit, payload)


class History:
    def __init__(self, data):
        self.data = data
        self.fetched = []

    def read(self, ids):
        self.fetched.extend(ids)
        return {i: self.data.bit[self.data.event == i].item() for i in ids}

    def complement(self, ids, excluded, parents, low, high):
        e = self.data.event
        sums = []
        for g, lo, hi in zip(parents, low, high):
            keep = (self.data.group == g) & (lo <= e) & (e <= hi) & ~np.isin(e, excluded)
            sums.append(sum(self.read(e[keep]).values()))
        return self.read(ids), np.array(sums, dtype=int)
