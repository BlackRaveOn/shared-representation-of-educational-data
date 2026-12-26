import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments import routing as rt


class SinglePassTests(unittest.TestCase):
    def test_scans_rebuild_sparse_groups_without_a_snapshot(self):
        source = np.array([(1, 0, 0), (6, 8, 1), (12, 0, 1), (14, 3, 0), (23, 8, 1)],
                          dtype=[('eid', '<u8'), ('gid', '<u4'), ('is_correct', 'u1')])
        for indices in ([4, 1, 0], [3], [3, 0, 4, 1, 2]):
            corrected = source.copy()
            corrected['is_correct'][indices] ^= 1
            expected = rt.ad.totals(corrected['gid'], corrected['is_correct'])
            changes = (source['eid'][indices], source['gid'][indices].astype(np.int64),
                       np.zeros(len(indices)), corrected['is_correct'][indices])
            rest = np.delete(source, indices)
            sql = np.array([(g, (rest['gid'] == g).sum(), rest['is_correct'][rest['gid'] == g].sum())
                            for g in np.unique(rest['gid'])[::-1]],
                           dtype=[('gid', '<u4'), ('n', '<u8'), ('s', '<u8')])
            for plan, rows in [('sql', sql), ('array', source)]:
                with self.subTest(plan=plan, indices=indices), patch.object(rt.ad, 'fetch',
                        side_effect=AssertionError('unexpected snapshot read')):
                    client = Mock()
                    client.query_np.return_value = rows
                    counts, state, metrics = rt.trial(client, 'db', 'parent_' + plan, {}, changes,
                                                      single_pass=True)
                    np.testing.assert_array_equal(counts, expected[:, 2])
                    self.assertEqual(state, (expected.astype(rt.ad.WORD).tobytes(), b''))
                    self.assertEqual(metrics['snapshot_reads'], 0)
                    client.query_np.assert_called_once()
