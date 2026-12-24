"""Compare exact batch reads on the journal side and the smaller side of each group."""
from contextlib import closing
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import binom

from . import adaptive as ad, runtime
from .maintenance_algorithms import Reader
from .run import execution_environment

# Names distinguish how a layout was planned from how its counts are corrected.
PLANS = {
    'parent_j': ('base', False), 'mixed10_j': ('mixed10', False),
    'gain10_j': ('gain10', False), 'parent_min': ('base', True),
    'mixed10_min': ('mixed10', True), 'fixed10_min': ('gain10', True),
    'gain10_min': ('gain10', True), 'bitmap': ('bitmap', False)
}


def expected(n, s, p=ad.PRIOR):
    """Mean of min(M,n-M) for mixed cells, M ~ Binomial(n,p)."""
    sizes, inverse = np.unique(n, return_inverse=True)
    k = np.arange(sizes.max()+1)
    weights = binom.pmf(k, sizes[:, None], p)
    costs = (weights * np.minimum(k, sizes[:, None] - k)).sum(axis=1)
    mixed = (np.asarray(s) > 0) & (np.asarray(s) < n)
    return np.where(mixed, costs[inverse].reshape(np.shape(n)), 0.)[()]


def encode(data, name):
    method, _ = PLANS[name]
    return ad.build(data, method, cost=expected if name == 'gain10_min' else ad.expected)


def numbers(values):
    return ','.join(map(str, map(int, values)))


class MembershipReader(Reader):
    """Use source membership and stored cut points, without an in-memory roster."""

    def complement(self, ids, excluded, parents, low, high):
        direct = self.read(ids) if len(ids) else {}
        whole = (low == 0) & (high == np.iinfo(ad.WORD).max)
        left = high < np.iinfo(ad.WORD).max
        right = low > 0
        predicates = []
        if whole.any():
            predicates.append(f'gid IN ({numbers(parents[whole])})')
        for side, op, cuts in [(left, '<=', high[left]), (right, '>', low[right]-1)]:
            if side.any():
                groups = numbers(parents[side])
                cut = f'transform(gid,[{groups}],[{numbers(cuts)}],toUInt64(0))'
                predicates.append(f'(gid IN ({groups}) AND eid {op} {cut})')
        where = ' OR '.join(predicates)
        query = (f'SELECT gid,eid,is_correct FROM {self.table} WHERE ({where}) '
                 f'AND eid NOT IN ({numbers(excluded)})')
        result = self.client.query(query, settings={'log_queries': 1, 'log_comment': 'analytics_maintenance'})
        self.queries += 1
        self.engine_rows += int(result.summary.get('read_rows', 0))
        self.engine_bytes += int(result.summary.get('read_bytes', 0))
        self.values += len(result.result_rows)
        # One parent can have two requested intervals; classify by its left endpoint.
        order = np.lexsort((low, parents))
        starts = (parents[order].astype(np.uint64) << np.uint64(32)) | low[order].astype(np.uint64)
        rows = np.asarray(result.result_rows, dtype=np.uint64).reshape(-1, 3)
        keys = (rows[:, 0] << np.uint64(32)) | rows[:, 1]
        slots = order[np.searchsorted(starts, keys, side='right') - 1]
        assert np.all((parents[slots] == rows[:, 0]) & (rows[:, 1] <= high[slots])
                      & (low[slots] <= rows[:, 1]))
        sums = np.bincount(slots, weights=rows[:, 2], minlength=len(parents))
        return direct, sums.astype(np.int64)


def check_reads(data, layout, payload, changes, smaller, observed):
    """Independent check using the source rows, outside the response timer."""
    if layout == 'bitmap':
        assert observed == 0
        return
    cuts = np.full(data.group.max()+1, -1, dtype=int)
    if payload[1]:
        gid, end, _ = np.frombuffer(payload[1], ad.WORD).reshape(-1, 3).T
        cuts[gid] = end
    group = 2*data.group + (data.event <= cuts[data.group])
    touched = np.isin(data.event, changes[0])
    _, n, s = ad.totals(group, data.bit).T
    m = ad.totals(group, touched)[:, 2]
    need = np.minimum(m, n-m) if smaller else np.where(m == n, 0, m)
    assert observed == need[(s > 0) & (s < n)].sum()


def run(out, moodle_zip, connection_file=None, *, reference='measurements', history_path=None, smoke=False):
    """Replay the same journals across eight plans with a common membership column."""
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    log = runtime.Journal(out, 'smaller_side')
    with runtime.failure_record(log), execution_environment(connection_file), runtime.numeric_context():
        datasets = [ad.mooc(reference, history_path), ad.moodle(moodle_zip)]
        design = dict(smoke=smoke, plans=PLANS, prior=ad.PRIOR, rates=ad.RATES, scenarios=ad.SCENARIOS,
                      seeds=ad.SEEDS, order_seed=ad.ORDER_SEED, build_rounds=1 if smoke else 6,
                      build_warmups=1, rounds=1 if smoke else 20, warmups=1 if smoke else 3,
                      inputs={d.name: d.inputs for d in datasets},
                      uncertainty=json.loads((runtime.ROOT/'protocol.json').read_text())['uncertainty'])
        log.save('design.json', design)
        with closing(runtime.connect()) as client:
            info = runtime.environment(client)
            log.save('settings.json', {k: info[k] for k in ('server_version','query_settings','python',
                                                           'packages','python_numeric_threads')})
            storage = {}
            for d in datasets:
                assert len(np.unique(d.event)) == len(d.bit) and 0 <= d.event.min() <= d.event.max() < 2**32
                assert 0 <= d.group.min() <= d.group.max() < 2**32 and np.isin(d.bit, [0, 1]).all()
                with ad.database(client, d, membership=True) as db:
                    size = client.query("SELECT sum(bytes_on_disk) FROM system.parts "
                                        f"WHERE active AND database='{db}' AND table='history'").first_row[0]
                    layouts = ad.prepare(client, db, d, log, smoke, methods=tuple(PLANS), encoder=encode)
                    assert layouts['parent_j'] == layouts['parent_min']
                    assert layouts['gain10_j'] == layouts['fixed10_min']
                    assert layouts['mixed10_j'] == layouts['mixed10_min']
                    def split_keys(name):
                        return set(np.frombuffer(layouts[name][1], ad.WORD).reshape(-1, 3)[:, 0])
                    fixed, revised = split_keys('fixed10_min'), split_keys('gain10_min')
                    storage[d.name] = dict(source_bytes=size, fixed=len(fixed), revised=len(revised),
                                           common=len(fixed & revised))
                    ad.measure(client, db, d, log, layouts, smoke, plans=PLANS, lookup=MembershipReader,
                               check=check_reads)
            log.save('storage.json', storage)
        count = 2 * len(PLANS) * (3 if smoke else 6 + 3*20*len(ad.SCENARIOS)*len(ad.RATES))
        log.finish(dict(smoke=smoke, expected_measured_rows=count, mismatches=0))
    return out


def summarize(path='measurements/smaller_side'):
    """Compare paired responses, counting each logical read once per journal."""
    comparisons = [('parent_min', 'gain10_min'), ('mixed10_min', 'gain10_min'),
                   ('parent_min', 'gain10_j'), ('parent_min', 'fixed10_min'),
                   ('parent_j', 'parent_min'), ('fixed10_min', 'gain10_min')]
    result = ad.summarize_trials(path, 'smaller_side', tuple(PLANS), 'parent_j', comparisons)
    counts = pd.DataFrame(result['journals']).pivot(
        index=['dataset', 'scenario', 'rate', 'seed'], columns='variant', values='reads')
    if not (counts.parent_min.le(counts.parent_j).all()
            and counts.mixed10_min.le(counts.mixed10_j).all()
            and counts.fixed10_min.le(counts.gain10_j).all()
            and counts[['mixed10_min', 'fixed10_min', 'gain10_min']].le(counts.parent_min, axis=0).all().all()):
        raise ValueError('The smaller side or a subdivision increased the number of reads')
    result['membership'] = json.loads((Path(path)/'storage.json').read_text())
    return result
