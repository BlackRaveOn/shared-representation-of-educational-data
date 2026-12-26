"""Calibrate resident counts or masks against a full ordered history scan."""
from bisect import bisect_left
from contextlib import closing, contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np
from clickhouse_connect.driver.external import ExternalData

from . import adaptive, routing, runtime
from .run import execution_environment

PLANS = ('parent_scan', 'parent_lookup', 'mask_scan', 'mask_lookup')
FACTORS = {'MoocRadar': [1, 10, 100, 1000], 'Moodle': [1, 3, 30, 300]}
SEED = 341777


def select(rows):
    """Choose one layout for the window and a plan per size bin from calibration only."""
    costs = {v: [[] for _ in range(len(routing.BINS)+1)] for v in PLANS}
    for r in rows:
        if r['phase'] != 'calibration' or r['warmup']:
            raise ValueError('Only measured calibration journals are eligible')
        costs[r['variant']][bisect_left(routing.BINS, r['messages'])].append(r['total_seconds'])
    sizes = {tuple(map(len, bins)) for bins in costs.values()}
    if len(sizes) != 1 or 0 in next(iter(sizes)):
        raise ValueError('Incomplete calibration grid')
    scores, options = {}, {}
    for layout in ('parent', 'mask'):
        variants = [v for v in PLANS if v.startswith(layout)]
        plans = {}
        sums = []
        for i in range(len(routing.BINS)+1):
            best = min(variants, key=lambda v: math.fsum(costs[v][i]))
            plans[str(i)] = best
            sums.append(math.fsum(costs[best][i]))
        scores[layout] = math.fsum(sums) / sum(map(len, costs[variants[0]]))
        options[layout] = plans
    layout = min(scores, key=scores.get)
    return dict(layout=layout, plans=options[layout], scores=scores)


@dataclass
class State:
    start: np.ndarray
    n: np.ndarray
    sums: np.ndarray
    keys: np.ndarray
    words: np.ndarray


def prepare(data, factor):
    # Within each replica local event IDs follow (group, original event ID).
    order = np.lexsort((data.event, data.group))
    _, n = np.unique(data.group, return_counts=True)
    bits = data.bit[order].astype(np.uint8)
    starts = n.cumsum()-n
    sums = np.add.reduceat(bits, starts, dtype=np.uint32)
    gain = adaptive.expected(n, sums.astype(np.int64))
    rank = np.lexsort((np.arange(len(n)), -gain))
    eligible = rank[(n[rank] <= 64) & (gain[rank] > 0)]
    # Identical replica budgets and tie-breaking keep the retained groups fixed.
    chosen = np.sort(eligible[:len(n)//10])
    sizes = np.tile(n.astype(np.uint32), factor)
    start = sizes.cumsum(dtype=np.uint32) - sizes
    keys = (chosen + len(n)*np.arange(factor)[:, None]).ravel().astype(np.uint32)
    groups = np.repeat(np.arange(len(n)), n)
    packed = np.zeros(len(n), dtype=np.uint64)
    slots = ((np.arange(len(bits))-starts[groups]) % 64).astype(np.uint64)
    np.bitwise_or.at(packed, groups, bits.astype(np.uint64) << slots)
    state = State(start, sizes, np.tile(sums, factor), keys, np.tile(packed[chosen], factor))
    _, cluster = np.unique(data.cluster[order], return_inverse=True)
    return np.tile(bits, factor), state, cluster


@contextmanager
def history(client, bits):
    db = 'analytics_resident_' + uuid.uuid4().hex[:12]
    client.command(f'CREATE DATABASE {db} ENGINE=Atomic')
    table = db + '.history'
    try:
        client.command(f'CREATE TABLE {table} (eid UInt32, y UInt8) ENGINE=MergeTree '
                       'ORDER BY eid SETTINGS index_granularity=512')
        for lo in range(0, len(bits), 500000):
            block = bits[lo:lo+500000]
            client.insert(table, [np.arange(lo, lo+len(block), dtype=np.uint32), block],
                          column_names=['eid','y'], column_oriented=True)
        client.command(f'OPTIMIZE TABLE {table} FINAL')
        assert np.array_equal(scan(client, table), bits)
        yield table
    finally:
        client.command(f'DROP DATABASE {db} SYNC')


def scan(client, table):
    return client.query_np(f'SELECT y FROM {table} ORDER BY eid').reshape(-1).copy()


def lookup(client, table, ids):
    updates = ExternalData(file_name='updates', data=ids.astype('<u4', copy=False).tobytes(),
                           fmt='RowBinary', structure='id UInt32')
    return client.query_np(f'SELECT y FROM {table} WHERE eid IN (SELECT id FROM updates) '
                           'ORDER BY eid', external_data=updates).reshape(-1)


def locate(state, ids):
    group = np.searchsorted(state.start, ids, side='right') - 1
    place = np.searchsorted(state.keys, group).clip(max=len(state.keys)-1)
    hit = state.keys[place] == group
    shift = (ids[hit] - state.start[group[hit]]).astype(np.uint64)
    position = place[hit]
    old = ((state.words[position] >> shift) & np.uint64(1)).astype(np.int32)
    return group, hit, position, shift, old


def trial(client, table, state, journal, variant, rules):
    ids, new = journal
    t = perf_counter()
    plan = rules[str(bisect_left(routing.BINS, len(ids)))] if variant == 'selected' else variant
    detail = plan.startswith('mask')
    lookups = 0
    if plan.endswith('scan'):
        values = scan(client, table)
        values[ids] = new
        counts = np.add.reduceat(values, state.start, dtype=np.uint32)
        queries = 1
        stamp = perf_counter()
        if detail:
            group, hit, pos, shift, old = locate(state, ids)
    else:
        if detail:
            group, hit, pos, shift, old = locate(state, ids)
        else:
            group = np.searchsorted(state.start, ids, side='right') - 1
        # The journal is sorted, so grouping only touched keys needs no sort.
        first = np.r_[0, np.flatnonzero(group[:-1] != group[1:])+1]
        keys = group[first]
        m = np.diff(np.r_[first, len(ids)]).astype(np.uint32)
        n, s = state.n[keys], state.sums[keys]
        removed = np.where(m == n, s, np.where(s == n, m, 0)).astype(np.uint32)
        unresolved = (s > 0) & (s < n) & (m < n)
        needed = np.repeat(unresolved, m.astype(np.int64))
        previous = np.zeros(len(ids), dtype=np.uint8)
        if detail:
            previous[hit] = old
            needed &= ~hit
        lookups = int(needed.sum())
        queries = int(lookups > 0)
        if queries:
            previous[needed] = lookup(client, table, ids[needed])
        removed[unresolved] = np.add.reduceat(previous, first, dtype=np.uint32)[unresolved]
        counts = state.sums.copy()
        counts[keys] = s - removed + np.add.reduceat(new, first, dtype=np.uint32)
        stamp = perf_counter()
    words = None
    if detail:
        words = state.words.copy()
        changes = (new[hit] ^ old).astype(np.uint64) << shift
        np.bitwise_xor.at(words, pos, changes)
    finish = perf_counter()
    return counts, words, dict(variant=variant, plan=plan, seconds=stamp-t,
                              total_seconds=finish-t, lookups=lookups, queries=queries)


def journal(bits, cluster, factor, case, seed, singleton=None):
    rng = np.random.default_rng(seed)
    if case == 'one':
        ids = np.array([singleton])
    elif case in routing.SIZES:
        ids = np.sort(rng.choice(len(bits), size=routing.SIZES[case], replace=False))
    elif case == 'independent':
        ids = np.flatnonzero(rng.random(len(bits)) < .2)
    else:
        active = rng.random((factor, cluster.max()+1)) < np.sqrt(.2)
        chosen = active[:, cluster].reshape(-1) & (rng.random(len(bits)) < np.sqrt(.2))
        ids = np.flatnonzero(chosen)
    return ids.astype(np.uint32), rng.integers(0, 2, len(ids), dtype=np.uint8)


def oracle(bits, state, changes):
    corrected = bits.copy()
    corrected[changes[0]] = changes[1]
    totals = np.add.reduceat(corrected, state.start, dtype=np.uint32)
    words = np.zeros(len(state.keys), dtype=np.uint64)
    for k in range(int(state.n[state.keys].max())):
        active = state.n[state.keys] > k
        pos = state.start[state.keys[active]] + k
        words[active] |= corrected[pos].astype(np.uint64) << np.uint64(k)
    return totals, words


def measure(client, table, log, design, data, factor, window, phase, rules, singles):
    bits, state, cluster = window
    variants = PLANS if phase == 'calibration' else PLANS + ('selected',)
    rounds, warm = design['rounds'][phase], design['warmups']
    rows = []
    for session in range(design['sessions'][phase]):
        base = SEED + (1000000 if data.name == 'Moodle' else 0) + factor*500 + 100*(phase=='test')
        rng = np.random.default_rng([base, session])
        schedules = {c: runtime.variant_orders(variants, rounds, warm, rng.integers(2**32))
                     for c in routing.CASES}
        for k in range(-warm, rounds):
            for i in rng.permutation(len(routing.CASES)):
                case = routing.CASES[i]
                seed = int(base*1000 + session*100 + 10*i + k+warm)
                changes = journal(bits, cluster, factor, case, seed, next(singles) if case=='one' else None)
                expected_s, expected_words = oracle(bits, state, changes)
                batch = []
                for order, v in enumerate(schedules[case][k]):
                    counts, words, metrics = trial(client, table, state, changes, v, rules)
                    assert np.array_equal(counts, expected_s)
                    assert words is None or np.array_equal(words, expected_words)
                    batch.append(dict(dataset=data.name, factor=factor, phase=phase, session=session,
                                      case=case, seed=seed, round=k, warmup=k<0, order=order,
                                      messages=len(changes[0]), **metrics))
                log.pair(batch)
                if k >= 0:
                    rows.extend(batch)
            if k in (0, rounds-1):
                print(data.name, factor, phase, session+1, k+1, log.rows, flush=True)
    return rows


def run(out, moodle_zip, connection_file=None, *, reference='measurements', history_path=None, smoke=False):
    """Use separate calibration and test journals on read-only replicated histories."""
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    log = runtime.Journal(out, 'resident')
    with runtime.failure_record(log), execution_environment(connection_file), runtime.numeric_context():
        data = [adaptive.mooc(reference, history_path), adaptive.moodle(moodle_zip)]
        design = dict(smoke=smoke, cases=routing.CASES, seed=SEED, bins=routing.BINS,
                      factors={d.name:[1] for d in data} if smoke else FACTORS,
                      rounds=dict(calibration=1, test=1) if smoke else dict(calibration=4, test=8),
                      sessions=dict(calibration=1, test=1 if smoke else 3), warmups=1,
                      inputs={d.name:d.inputs for d in data}, budget_percent=10,
                      uncertainty=dict(seed=342001, resamples=10000, primary_block_length=2,
                                       sensitivity_block_lengths=[1, 2, 4]))
        log.save('design.json', design)
        choices, sizes = {}, {}
        with closing(runtime.connect()) as client:
            info = runtime.environment(client)
            log.save('settings.json', {k: info[k] for k in ('server_version','query_settings','python',
                                                           'packages','python_numeric_threads')})
            for d in data:
                choices[d.name], sizes[d.name] = {}, {}
                for factor in design['factors'][d.name]:
                    window = prepare(d, factor)
                    bits, state, cluster = window
                    assert len(bits) < 2**32 and len(state.keys) and 10*len(state.keys)<=len(state.n)
                    sizes[d.name][str(factor)] = dict(events=len(bits), groups=len(state.n),
                         parent_bytes=state.n.nbytes+state.start.nbytes+state.sums.nbytes,
                         mask_bytes=state.keys.nbytes+state.words.nbytes)
                    log.save('sizes.json',sizes)
                    singles = iter(np.random.default_rng(SEED+factor).choice(len(bits), 32, replace=False))
                    with history(client, bits) as table:
                        args = client, table, log, design, d, factor, window
                        cal = measure(*args, 'calibration', {}, singles)
                        rule = select(cal)
                        choices[d.name][str(factor)] = rule
                        log.save('choices.json', choices)
                        print(d.name, factor, rule, flush=True)
                        measure(*args, 'test', rule['plans'], singles)
        trials = sum(design['sessions'][p]*design['rounds'][p]*n for p,n in [('calibration',4),('test',5)])
        windows = sum(map(len, design['factors'].values()))
        log.finish(dict(smoke=smoke, expected_measured_rows=trials*windows*len(routing.CASES), mismatches=0))
    return out
