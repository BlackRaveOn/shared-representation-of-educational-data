"""Choose one persistent layout and a size-dependent plan for exact count updates."""
from bisect import bisect_left
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from clickhouse_connect.driver.external import ExternalData

from . import adaptive as ad, placement, runtime
from .run import execution_environment
from .smaller_side import MembershipReader

LAYOUTS = ('parent', 'split', 'mask', 'hybrid')
BINS = (1, 8, 128, 1024)
PLANS = ('j', 'min', 'array', 'sql')
CASES = ('one', 'four', 'sixty_four', 'five_twelve', 'independent', 'clustered')
SIZES = dict(zip(CASES[:4], (1, 4, 64, 512)))
CALIBRATE = tuple(f'{layout}_{p}' for layout in LAYOUTS for p in PLANS[:2]) + PLANS[2:]
EVALUATE = ('joint', 'static', 'parent_route', 'split_route', 'mask_route', 'hybrid_route',
            'parent_min', 'split_min', 'mask_j', 'array', 'sql', 'bitmap')
SEEDS = {'calibration': (217101, 217102, 217103), 'test': (218101, 218102, 218103, 218104)}
ROUNDS = {'calibration': 20, 'test': 36}
WARMUPS = 3
PERMUTATION = 217000


def select(calibration):
    """Minimize the observed mix-weighted response time with one layout per window."""
    data = calibration.copy()
    data['bucket'] = np.searchsorted(BINS, data.messages)
    counts = data.groupby(['bucket', 'variant']).size().unstack().reindex(columns=CALIBRATE)
    if (len(counts) != len(BINS)+1 or counts.isna().any().any()
            or counts.nunique(axis=1).ne(1).any() or not (data.seconds > 0).all()):
        raise ValueError('Need paired positive calibration timings in every size bin')
    sums = data.groupby(['bucket', 'variant']).seconds.sum().unstack()
    rules, costs = {}, {}
    for layout in LAYOUTS:
        frame = sums[[layout+'_j', layout+'_min', 'array', 'sql']].copy()
        frame.columns = PLANS
        rules[layout+'_route'] = dict(layout=layout, plans=frame.idxmin(axis=1).tolist())
        costs[layout] = frame.min(axis=1).sum()
    rules['joint'] = rules[min(costs, key=costs.get)+'_route']
    fixed = sums[list(CALIBRATE)].sum().idxmin()
    layout, plan = fixed.split('_') if '_' in fixed else ('parent', fixed)
    rules['static'] = dict(layout=layout, plans=[plan]*len(sums))
    return rules


def dispatch(variant, rules, messages):
    if variant in rules:
        rule = rules[variant]
        if 'fixed' in rule:
            return rule['layout'], rule['fixed']
        return rule['layout'], rule['plans'][bisect_left(BINS, messages)]
    if variant in ('array', 'sql'):
        return 'parent', variant
    if variant == 'bitmap':
        return 'bitmap', 'bitmap'
    return tuple(variant.split('_'))


def mask_values(masks, eid, gid):
    keys, lo, hi = masks.T
    words = lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))
    pos = np.searchsorted(keys, gid).clip(max=len(keys)-1)
    hit = keys[pos] == gid
    shift = (eid[hit] % 64).astype(np.uint64)
    old = ((words[pos[hit]] >> shift) & np.uint64(1)).astype(np.int64)
    return hit, old, words, pos[hit], shift


def refresh(payload, changes, counts, left, masks, match):
    raw, extra = payload
    parent = np.frombuffer(raw, ad.WORD).reshape(-1, 3).copy()
    parent[:, 2] = counts
    records = np.frombuffer(extra, ad.WORD).reshape(-1, 3).copy()
    tagged = records[:, 0] >= placement.MASK_TAG
    records[~tagged, 2] = left
    if len(masks):
        hit, old, words, where, shift = match
        flips = (old ^ changes[3][hit]).astype(np.uint64) << shift
        np.bitwise_xor.at(words, where, flips)
        records[tagged, 1] = words & np.uint64(0xffffffff)
        records[tagged, 2] = words >> np.uint64(32)
    return parent.tobytes(), records.tobytes()


def selective(payload, changes, reader, smaller):
    """Mask hits resolve locally. Treat the two halves of a split as separate cells."""
    raw, extra = payload
    splits, masks = placement.unpack(extra)
    keys, n, s = np.frombuffer(raw, ad.WORD).reshape(-1, 3).astype(np.int64).T
    eid, gid, _, new = changes
    at = np.searchsorted(keys, gid)
    if len(splits):
        groups, cuts, sums = splits.T
        pos = np.searchsorted(keys, groups)
        children = np.arange(len(keys), len(keys)+len(pos))
        limit = np.full(len(keys), -1, dtype=np.int64)
        limit[pos] = cuts
        remap = np.arange(len(keys))
        remap[pos] = children
        at = np.where(eid <= limit[at], remap[at], at)
        sizes = (n[pos]+1)//2
        n[pos] -= sizes
        s[pos] -= sums
        n, s = np.r_[n, sizes], np.r_[s, sums]
    m = np.bincount(at, minlength=len(s))
    unresolved = (s > 0) & (s < n) & (m < n)
    removed = np.where(m == n, s, np.where(s == n, m, 0))
    match = None
    if len(masks):
        match = mask_values(masks, eid, gid)
        hit, old = match[:2]
        masked = np.searchsorted(keys, masks[:, 0])
        unresolved[masked] = False
        removed[masked] = 0
        np.add.at(removed, at[hit], old)
    direct = unresolved[at]
    if direct.any():
        reverse = unresolved & (2*m > n) if smaller else None
        if smaller and reverse.any():
            direct &= ~reverse[at]
            parents = keys
            low = np.zeros_like(n)
            high = np.full_like(n, np.iinfo(ad.WORD).max)
            if len(splits):
                parents = np.r_[keys, groups]
                low[pos] = cuts + 1
                high[children] = cuts
            values, kept = reader.complement(eid[direct], eid[reverse[at]], parents[reverse],
                                              low[reverse], high[reverse])
            removed[reverse] = s[reverse] - kept
        else:
            values = reader.read(eid[direct])
        old = np.fromiter((values[i] for i in eid[direct]), np.int64)
        np.add.at(removed, at[direct], old)
    updated = s - removed
    np.add.at(updated, at, new)
    parent = updated[:len(keys)]
    left = updated[len(keys):]
    if len(splits):
        parent[pos] += left
    stamp = perf_counter()
    return parent, refresh(payload, changes, parent, left, masks, match), stamp


def full_counts(client, table, changes, plan):
    """Return all counts in group-key order without fetching a prepared snapshot."""
    eid, gid, _, new = changes
    if plan == 'array':
        raw = client.query_np(f'SELECT eid,gid,is_correct FROM {table} ORDER BY eid')
        bits = raw['is_correct'].copy()
        bits[np.searchsorted(raw['eid'], eid)] = new
        groups = raw['gid']
        return np.bincount(groups, weights=bits)[np.flatnonzero(np.bincount(groups))].astype(np.int64)
    updates = ExternalData(file_name='updates', data=eid.astype('<u8', copy=False).tobytes(),
                           fmt='RowBinary', structure='id UInt64')
    rows = client.query_np(f'SELECT gid,sum(is_correct) AS s FROM {table} '
                           'WHERE eid NOT IN (SELECT id FROM updates) GROUP BY gid', external_data=updates)
    present = rows['gid'] if len(rows) else np.array([], dtype=np.uint32)
    size = 1 + max(int(gid.max(initial=0)), int(present.max(initial=0)))
    counts = np.bincount(gid, weights=new, minlength=size).astype(np.int64)
    if len(rows):
        counts[present] += rows['s'].astype(np.int64)
    return counts[np.union1d(gid, present)]


def scan_parent(client, table, changes, plan):
    """Recover keys, sizes and corrected counts from history and the journal alone."""
    eid, gid, _, new = changes
    if plan == 'array':
        raw = client.query_np(f'SELECT eid,gid,is_correct FROM {table} ORDER BY eid')
        bits = raw['is_correct'].copy()
        bits[np.searchsorted(raw['eid'], eid)] = new
        sizes = np.bincount(raw['gid'])
        sums = np.bincount(raw['gid'], weights=bits)
    elif plan == 'sql':
        updates = ExternalData(file_name='updates', data=eid.astype('<u8', copy=False).tobytes(),
                               fmt='RowBinary', structure='id UInt64')
        rows = client.query_np(f'SELECT gid,count() AS n,sum(is_correct) AS s FROM {table} '
                               'WHERE eid NOT IN (SELECT id FROM updates) GROUP BY gid',
                               external_data=updates)
        length = 1 + max(int(gid.max(initial=0)), int(rows['gid'].max()) if len(rows) else 0)
        # A group replaced in full has no row in the SQL result.
        sizes = np.bincount(gid, minlength=length)
        sums = np.bincount(gid, weights=new, minlength=length)
        if len(rows):
            sizes[rows['gid']] += rows['n'].astype(np.int64)
            sums[rows['gid']] += rows['s']
    else:
        raise ValueError(plan)
    keys = np.flatnonzero(sizes)
    counts = sums[keys].astype(np.int64)
    stamp = perf_counter()
    state = np.column_stack((keys, sizes[keys], counts)).astype(ad.WORD).tobytes()
    return counts, (state, b''), stamp


def complete_scan(client, db, layout, changes, counts, reader):
    """After the response, reconstruct the fixed extension too, charging its lookups."""
    payload = ad.fetch(client, db, layout)
    splits, masks = placement.unpack(payload[1])
    eid, gid, _, new = changes
    left = splits[:, 2].copy()
    if len(splits):
        at = np.searchsorted(splits[:, 0], gid).clip(max=len(splits)-1)
        needed = (splits[at, 0] == gid) & (eid <= splits[at, 1])
        if needed.any():
            values = reader.read(eid[needed])
            old = np.fromiter((values[i] for i in eid[needed]), np.int64)
            np.add.at(left, at[needed], new[needed]-old)
    match = mask_values(masks, eid, gid) if len(masks) else None
    return refresh(payload, changes, counts, left, masks, match)


def singleton_schedule(data, smoke):
    # Disjoint singleton IDs; a second draw of the same ID could duplicate a journal.
    keys = [seed*10000 + k + WARMUPS + (1000 if smoke else 0)
            for phase in SEEDS for seed in SEEDS[phase]
            for k in range(-WARMUPS, ROUNDS[phase])]
    positions = np.random.default_rng(PERMUTATION+int(smoke)).permutation(len(data.event))
    return dict(zip(keys, positions[:len(keys), None]))


def draw(data, case, seed):
    if case not in SIZES:
        return ad.journal(data, .2, case, seed)
    rng = np.random.default_rng(seed)
    take = rng.choice(len(data.event), size=SIZES[case], replace=False)
    return (data.event[take], data.group[take], data.day[take], rng.integers(0, 2, len(take))), take


def encode(data, name):
    return ad.build(data, 'bitmap') if name == 'bitmap' else placement.encode(data, name)


def trial(client, db, variant, rules, changes, *, single_pass=False):
    reader = MembershipReader(client, db+'.history')
    t = perf_counter()
    layout, plan = dispatch(variant, rules, len(changes[0]))
    scan = plan in ('array', 'sql')
    if scan and layout == 'parent' and single_pass:
        counts, fresh, stamp = scan_parent(client, db+'.history', changes, plan)
        history_queries, returned = 1, None
    elif scan:
        counts = full_counts(client, db+'.history', changes, plan)
        stamp = perf_counter()
        fresh = complete_scan(client, db, layout, changes, counts, reader)
        history_queries, returned = 1, None
    else:
        payload = ad.fetch(client, db, layout)
        if plan == 'bitmap':
            counts, fresh, stamp = ad.resolve(payload, 'bitmap', changes, reader)
        else:
            counts, fresh, stamp = selective(payload, changes, reader, plan == 'min')
        history_queries, returned = reader.queries, reader.values
    finished = perf_counter()
    metrics = dict(variant=variant, layout=layout, plan=plan, seconds=stamp-t,
                   total_seconds=finished-t, history_queries=history_queries,
                   retrieved_values=returned)
    if single_pass:
        metrics['single_pass_parent'] = True
        metrics['snapshot_reads'] = int(not (scan and layout == 'parent'))
    return counts, fresh, metrics


def measure(client, db, data, log, phase, rules, smoke, singles, choices, *, single_pass=False):
    seeds = SEEDS[phase][:1] if smoke else SEEDS[phase]
    rounds, warm = (1, 1) if smoke else (ROUNDS[phase], WARMUPS)
    collected = []
    for session, base_seed in enumerate(seeds):
        rng = np.random.default_rng([PERMUTATION, base_seed])
        schedules = {case: runtime.variant_orders(choices, rounds, warm, rng.integers(2**32))
                     for case in CASES}
        for k in range(-warm, rounds):
            for i in rng.permutation(len(CASES)):
                case = CASES[i]
                seed = int(base_seed*10000 + 100*i + k + WARMUPS + (1000 if smoke else 0))
                if case == 'one':
                    take = singles[seed]
                    new = np.random.default_rng(seed).integers(0, 2, 1)
                    changes = data.event[take], data.group[take], data.day[take], new
                else:
                    changes, take = draw(data, case, seed)
                corrected = data.bit.copy()
                corrected[take] = changes[3]
                oracle = ad.totals(data.group, corrected)[:, 2]
                rows, outputs = [], {}
                for order, variant in enumerate(schedules[case][k]):
                    answer, fresh, metrics = trial(client, db, variant, rules, changes, single_pass=single_pass)
                    assert np.array_equal(answer, oracle)
                    layout = metrics['layout']
                    if layout in outputs:
                        assert outputs[layout] == fresh
                    else:
                        outputs[layout] = fresh
                    rows.append(dict(dataset=data.name, phase=phase, session=session, case=case,
                                     seed=seed, round=k, warmup=k < 0, order=order,
                                     messages=len(changes[0]), **metrics))
                for layout, fresh in outputs.items():
                    if layout == 'bitmap':
                        ad.validate(data, 'bitmap', corrected, fresh)
                    else:
                        placement.validate(data, corrected, fresh)
                log.pair(rows)
                if k >= 0 and phase == 'calibration':
                    collected.extend(rows)
            if (k+1) % 10 == 0:
                print(data.name, phase, session+1, k+1, 'rows', log.rows, flush=True)
    return collected


def run(out, moodle_zip, connection_file=None, *, reference='measurements', history_path=None, smoke=False,
        compare_objectives=False, single_pass=False):
    """Fit once per dataset, save the rule, and only then generate evaluation journals."""
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    if single_pass and not compare_objectives:
        raise ValueError('The single-pass control requires the complete layout-by-plan grid')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if compare_objectives:
        from . import objectives
        candidates, policies = objectives.CALIBRATE, objectives.EVALUATE
    else:
        candidates, policies = CALIBRATE, EVALUATE
    log = runtime.Journal(out, 'objectives' if compare_objectives else 'routing')
    with runtime.failure_record(log), execution_environment(connection_file), runtime.numeric_context():
        datasets = [ad.mooc(reference, history_path), ad.moodle(moodle_zip)]
        design = dict(smoke=smoke, budget_percent=10, prior=ad.PRIOR, bins=BINS, cases=CASES,
                      fixed_sizes=SIZES, replacement_probability=.2, layout_options=LAYOUTS,
                      calibration=candidates, test=policies, seeds=SEEDS, order_seed=PERMUTATION,
                      warmups=1 if smoke else WARMUPS, rounds=ROUNDS, builds=1 if smoke else 6,
                      inputs={d.name: d.inputs for d in datasets},
                      uncertainty=json.loads((runtime.ROOT/'protocol.json').read_text())['uncertainty'])
        if compare_objectives:
            design.update(timers=objectives.TIMERS, scan_pooling='answer only',
                          detailed_layouts=LAYOUTS[1:], plan_order=PLANS,
                          workload_weights='equal', policies=objectives.POLICIES)
        if single_pass:
            design.update(single_pass_parent=True, scan_pooling='answer only, detailed layouts')
        log.save('design.json', design)
        with closing(runtime.connect()) as client:
            info = runtime.environment(client)
            log.save('settings.json', {k: info[k] for k in ('server_version','query_settings','python',
                                                           'packages','python_numeric_threads')})
            for data in datasets:
                assert len(np.unique(data.event)) == len(data.bit) and np.isin(data.bit, [0, 1]).all()
                with ad.database(client, data, membership=True) as db:
                    payloads = ad.prepare(client, db, data, log, smoke,
                                          methods=LAYOUTS+('bitmap',), encoder=encode)
                    storage = {}
                    for layout in LAYOUTS:
                        raw, extra = payloads[layout]
                        assert 10*len(extra) <= len(raw)
                        placement.validate(data, data.bit, (raw, extra))
                        splits, masks = placement.unpack(extra)
                        storage[layout] = dict(splits=len(splits), masks=len(masks))
                    singles = singleton_schedule(data, smoke)
                    rows = measure(client, db, data, log, 'calibration', {}, smoke, singles, candidates,
                                   single_pass=single_pass)
                    calibration = pd.DataFrame(rows)
                    rules = (objectives.select if compare_objectives else select)(calibration)
                    metadata = dict(storage=storage, rules=rules)
                    if compare_objectives:
                        metadata['winners'] = objectives.winners(calibration, rules)
                    log.save(data.name+'.json', metadata)
                    print(data.name, metadata.get('winners', rules), flush=True)
                    measure(client, db, data, log, 'test', rules, smoke, singles, policies,
                            single_pass=single_pass)
        builds = 5 * design['builds']
        workload = sum((1 if smoke else len(SEEDS[p])*ROUNDS[p])*len(methods)
                       for p, methods in [('calibration', candidates), ('test', policies)])
        expected = len(datasets) * (builds+len(CASES)*workload)
        log.finish(dict(smoke=smoke, expected_measured_rows=expected, mismatches=0))
    return out

