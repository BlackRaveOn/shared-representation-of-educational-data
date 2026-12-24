"""State placement for exact maintenance of binary counts on fixed windows."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import hashlib
import json
import uuid

import numpy as np
import pandas as pd

from . import correction_rates as cr, maintenance_algorithms as alg, runtime
from .run import execution_environment
from .summarize import paired_summary

RATES = (.001, .01, .05, .1, .2)
SEEDS = (113001, 113002, 113003)
BUDGETS = (5, 10, 20, 30, 50)
POLICIES = ('largest', 'mixed', 'gain')
SCENARIOS = ('independent', 'clustered')
ORDER_SEED = 113011
PRIOR = .05
WORD = np.dtype('<u4')
METHODS = ('base', 'daily', 'bitmap') + tuple(f'{p}{b}' for b in BUDGETS for p in POLICIES)


@dataclass
class Window:
    name: str
    event: np.ndarray
    group: np.ndarray
    bit: np.ndarray
    day: np.ndarray
    cluster: np.ndarray
    domain: int
    inputs: dict
    context: tuple = ()


def mooc(reference='measurements', history_path=None):
    history, base, models, hashes = cr._inputs(reference, history_path)
    raw, q = base['raw'], base['q']
    day = (raw.ts - (pd.Timestamp(cr.m.CUT) - pd.Timedelta(days=28))).dt.days
    gid = q['baseoff'][raw.qid.to_numpy()] + raw.bid.to_numpy()
    return Window('MoocRadar', raw.eid.to_numpy(), gid, raw.is_correct.to_numpy(),
                  day.to_numpy(), q['ci'][gid], len(history), hashes, (q, models))


def moodle(archive):
    """Quiz submission flag, not a grade. Preserve duplicate-looking source rows."""
    with ZipFile(archive) as z:
        name, = [k for k in z.namelist() if Path(k).name == 'Records_2025 P1.csv']
        source = z.read(name)
    digest = hashlib.sha256(source).hexdigest()
    if digest != '9024f63c8c423f073087d0478d8b16305717fb265a00f66a2eca2eb51acffa51':
        raise ValueError('Unexpected Moodle 2025 P1 file')
    who = 'Nombre completo del usuario'
    d = pd.read_csv(BytesIO(source), dtype=str, usecols=[who, 'Fecha', 'Hora', 'Componente', 'Nombre evento'])
    ts = pd.to_datetime(d.Fecha.str.strip() + ' ' + d.Hora.str.strip(), format='%Y-%m-%d %H:%M:%S')
    day = (ts.dt.normalize() - ts.min().normalize()).dt.days
    take = (day < 56) & d.Componente.eq('Cuestionario')
    group = d[take].groupby([who, day[take] // 28], sort=True).ngroup().to_numpy()
    event = np.flatnonzero(take)
    y = d.loc[take, 'Nombre evento'].eq('Intento enviado').to_numpy(dtype=int)
    assert (len(y), y.sum(), len(np.unique(group))) == (36428, 3206, 2382)
    return Window('Moodle', event, group, y, day[take].to_numpy(), day[take].to_numpy(),
                  len(d), {'records_sha256': digest})


def expected(n, s, p=PRIOR):
    """Previous values fetched for groups unresolved by the stored totals."""
    return ((s > 0) & (s < n)) * n * (p - p ** n)


def totals(group, bit):
    ids, inverse, n = np.unique(group, return_inverse=True, return_counts=True)
    s = np.bincount(inverse, weights=bit).astype(np.int64)
    return np.column_stack((ids, n, s))


def build(data, method, cost=expected):
    """Encode the base and optional extension; group and event keys are charged."""
    group, bit = data.group, data.bit
    base = totals(group, bit)
    gid, n, s = base.T
    extension = b''
    if method == 'bitmap':
        bits = np.zeros(data.domain, dtype=np.uint8)
        bits[data.event] = bit
        extension = np.packbits(bits, bitorder='little').tobytes()
    elif method == 'daily':
        # The day key also identifies its parent; no duplicated parent table.
        base = totals(64 * group + data.day, bit)
    elif method != 'base':
        order = np.lexsort((data.event, group))
        left = (n + 1) // 2
        ends = np.cumsum(n) - n + left - 1
        prefix = bit[order].cumsum()
        successes = prefix[ends] - np.r_[0, prefix[np.cumsum(n)[:-1] - 1]]
        if method.startswith('gain'):
            scores = cost(n, s) - cost(left, successes) - cost(n-left, s-successes)
            policy = 'gain'
        elif method.startswith('mixed'):
            scores, policy = n * ((s > 0) & (s < n)), 'mixed'
        else:
            scores, policy = n, 'largest'
        capacity = len(n) * int(method[len(policy):]) // 100
        selected = np.lexsort((gid, -scores))
        selected = np.sort(selected[(scores[selected] > 0) & (n[selected] > 1)][:capacity])
        cuts = np.column_stack((gid[selected], data.event[order[ends[selected]]], successes[selected]))
        extension = cuts.astype(WORD).tobytes()
    return base.astype(WORD).tobytes(), extension


def journal(data, rate, scenario, seed):
    rng = np.random.default_rng(seed)
    if scenario == 'independent':
        mask = rng.random(len(data.event)) < rate
    else:
        _, inverse = np.unique(data.cluster, return_inverse=True)
        a = rng.random(inverse.max()+1)[inverse]
        mask = (a < np.sqrt(rate)) & (rng.random(len(a)) < np.sqrt(rate))
    new = rng.integers(0, 2, len(mask))[mask]
    return (data.event[mask], data.group[mask], data.day[mask], new), mask

def resolve(payload, method, changes, reader, *, smaller=False):
    """Return exact counts and the refreshed binary payload, without publishing it."""
    base, extension = payload
    key, n, s = np.frombuffer(base, WORD).reshape(-1, 3).astype(np.int64).T
    eid, gid, day, new = changes
    daily = method == 'daily'
    at = np.searchsorted(key, 64 * gid + day if daily else gid)
    if method == 'bitmap':
        bits = np.unpackbits(np.frombuffer(extension, np.uint8), bitorder='little')
        updated = s.copy()
        np.add.at(updated, at, new - bits[eid])
        parent = updated
    else:
        split = method not in ('base', 'daily')
        if split:
            groups, boundary, ls = np.frombuffer(extension, WORD).reshape(-1, 3).astype(np.int64).T
            pos = np.searchsorted(key, groups)
            limit = np.full(len(key), -1, dtype=np.int64)
            limit[pos] = boundary
            child = np.arange(len(key), len(key) + len(groups))
            remap = np.arange(len(key))
            remap[pos] = child
            at = np.where(eid <= limit[at], remap[at], at)
            left = (n[pos] + 1) // 2
            n[pos] -= left
            s[pos] -= ls
            n, s = np.r_[n, left], np.r_[s, ls]
        m = np.bincount(at, minlength=len(s))
        unknown = ((m < n) & (s > 0) & (s < n))[at]
        # All touched: the previous contribution is the entire stored count.
        removed = np.where(m == n, s, np.where(s == n, m, 0))
        if unknown.any():
            use_rest = (2 * m > n) & (m < n) & (s > 0) & (s < n) if smaller else None
            if smaller and use_rest.any():
                if daily:
                    raise ValueError('The complement lookup requires parent or half-group keys')
                reverse = use_rest[at]
                unknown &= ~reverse
                ids = eid[unknown]
                parents = key.copy()
                low = np.zeros_like(n)
                high = np.full_like(n, np.iinfo(WORD).max)
                if split:
                    parents = np.r_[parents, groups]
                    low[pos] = boundary + 1
                    high[child] = boundary
                values, kept = reader.complement(ids, eid[reverse], parents[use_rest],
                                                 low[use_rest], high[use_rest])
                removed[use_rest] = s[use_rest] - kept
            else:
                ids = eid[unknown]
                values = reader.read(ids)
            np.add.at(removed, at[unknown], np.fromiter((values[i] for i in ids), np.int64))
        updated = s - removed
        np.add.at(updated, at, new)
        if split:
            parent = updated[:len(key)].copy()
            parent[pos] += updated[child]
        elif daily:
            parent = np.add.reduceat(updated, np.unique(key // 64, return_index=True)[1])
        else:
            parent = updated
    response_end = perf_counter()
    if method == 'bitmap':
        bits[eid] = new
        extension = np.packbits(bits, bitorder='little').tobytes()
    elif method != 'base' and not daily:
        extension = np.column_stack((groups, boundary, updated[child])).astype(WORD).tobytes()
    fresh = np.frombuffer(base, WORD).reshape(-1, 3).copy()
    fresh[:, 2] = updated if daily else parent
    return parent, (fresh.tobytes(), extension), response_end


def validate(data, method, corrected, refreshed):
    """Independent check of all persisted counts, including the fixed split boundaries."""
    raw, extension = refreshed
    key = data.group * 64 + data.day if method == 'daily' else data.group
    np.testing.assert_array_equal(np.frombuffer(raw, WORD).reshape(-1, 3), totals(key, corrected))
    if method == 'bitmap':
        bits = np.unpackbits(np.frombuffer(extension, np.uint8), bitorder='little')
        np.testing.assert_array_equal(bits[data.event], corrected)
    elif extension:
        groups, cuts, sums = np.frombuffer(extension, WORD).reshape(-1, 3).T
        limit = np.full(data.group.max()+1, -1, dtype=np.int64)
        limit[groups] = cuts
        select = data.event <= limit[data.group]
        freq = np.bincount(data.group[select], minlength=len(limit))
        np.testing.assert_array_equal(freq[groups], (np.bincount(data.group)[groups]+1)//2)
        direct = np.bincount(data.group[select], weights=corrected[select], minlength=len(limit))
        np.testing.assert_array_equal(direct[groups], sums)


@contextmanager
def database(client, data, *, membership=False):
    """A private database contains only the event lookup and binary snapshots."""
    db = 'analytics_detail_' + uuid.uuid4().hex[:12]
    client.command(f'CREATE DATABASE {db} ENGINE=Atomic')
    try:
        table = db + '.history'
        extra = ', gid UInt32' if membership else ''
        client.command(f'CREATE TABLE {table} (eid UInt64, is_correct UInt8{extra}) '
                       'ENGINE=MergeTree ORDER BY eid SETTINGS index_granularity=512')
        source = pd.DataFrame({'eid': data.event.astype(np.uint64),
                               'is_correct': data.bit.astype(np.uint8)})
        if membership:
            source['gid'] = data.group.astype(np.uint32)
        client.insert_df(table, source)
        rows = client.query(f'SELECT * FROM {table} ORDER BY eid').result_rows
        np.testing.assert_array_equal(rows, source.sort_values('eid').to_numpy())
        yield db
    finally:
        client.command(f'DROP DATABASE {db} SYNC')


def fetch(client, db, method):
    return client.query(f'SELECT base, extra FROM {db}.{method}',
                        column_formats={'base': 'bytes', 'extra': 'bytes'}).first_row


def prepare(client, db, data, log, smoke, *, methods=METHODS, encoder=build):
    """Measure serialization, table creation and insertion from resident events."""
    builds = 1 if smoke else 6
    layouts = {}
    base_length = 12 * len(np.unique(data.group))
    for k, sequence in runtime.variant_orders(methods, builds, 1, ORDER_SEED).items():
        rows = []
        for i, method in enumerate(sequence):
            table = f'{db}.{method}'
            if k >= 0:
                client.command(f'DROP TABLE {table} SYNC')
            start = perf_counter()
            payload = encoder(data, method)
            client.command(f'CREATE TABLE {table} (base String CODEC(ZSTD(3)), extra String CODEC(ZSTD(3))) '
                           'ENGINE=MergeTree ORDER BY tuple() SETTINGS min_rows_for_wide_part=0,'
                           'min_bytes_for_wide_part=0')
            client.insert(table, [list(payload)], column_names=['base', 'extra'])
            elapsed = perf_counter() - start
            assert fetch(client, db, method) == payload
            disk, parts = client.query(f"SELECT sum(bytes_on_disk),count() FROM system.parts "
                                       f"WHERE active AND database='{db}' AND table='{method}'").first_row
            assert disk > 0 and parts == 1
            size = sum(map(len, payload))
            if method not in ('base', 'daily', 'bitmap') and any(c.isdigit() for c in method):
                assert size <= base_length * (1 + int(''.join(filter(str.isdigit, method)))/100) + 1e-8
            rows.append(dict(dataset=data.name, phase='build', round=k, order=i, variant=method,
                             warmup=k < 0, seconds=elapsed, payload_bytes=size, disk_bytes=disk))
            layouts[method] = payload
        log.pair(rows)
    return layouts


def measure(client, db, data, log, layouts, smoke, *, plans=None, lookup=alg.Reader, check=None):
    if plans is None:
        plans = {name: (name, False) for name in layouts}
    rounds, warm = (1, 1) if smoke else (20, 3)
    for session, seed in enumerate(SEEDS[:1] if smoke else SEEDS):
        rng = np.random.default_rng([ORDER_SEED, session])
        cells = [(scenario, p) for scenario in SCENARIOS for p in (RATES[-1:] if smoke else RATES)]
        jobs = {}
        for cell in cells:
            scenario, p = cell
            changes, touched = journal(data, p, scenario, seed)
            corrected = data.bit.copy()
            corrected[touched] = changes[3]
            oracle = totals(data.group, corrected)[:, 2]
            schedule = runtime.variant_orders(tuple(plans), rounds, warm, rng.integers(2**32))
            jobs[cell] = changes, corrected, oracle, schedule
        verified = {}
        for k in range(-warm, rounds):
            rng.shuffle(cells)
            for cell in cells:
                changes, corrected, oracle, schedule = jobs[cell]
                scenario, p = cell
                rows = []
                for i, method in enumerate(schedule[k]):
                    layout, smaller = plans[method]
                    reader = lookup(client, db + '.history')
                    start = perf_counter()
                    payload = fetch(client, db, method)
                    counts, fresh, stamp = resolve(payload, layout, changes, reader, smaller=smaller)
                    elapsed = perf_counter() - start
                    assert np.array_equal(counts, oracle) and payload == layouts[method]
                    key = (method, cell)
                    if key not in verified:
                        validate(data, layout, corrected, fresh)
                        if check:
                            check(data, layout, payload, changes, smaller, reader.values)
                        verified[key] = fresh
                    assert fresh == verified[key]
                    rows.append(dict(dataset=data.name, phase='response', snapshot=data.name,
                                     round=k, order=i, session=session, seed=seed, rate=p,
                                     scenario=scenario, variant=method, warmup=k < 0,
                                     seconds=stamp-start, total_seconds=elapsed, messages=len(changes[0]),
                                     reads=reader.values, queries=reader.queries,
                                     engine_rows=reader.engine_rows, engine_bytes=reader.engine_bytes))
                log.pair(rows)
            if (k+1) % 5 == 0:
                print(data.name, 'session', session+1, 'round', k+1, 'rows', log.rows, flush=True)


def run(out, moodle_zip, connection_file=None, *, reference='measurements', history_path=None, smoke=False):
    """Run both native snapshot workloads sequentially on local ClickHouse."""
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    log = runtime.Journal(out, 'adaptive')
    with runtime.failure_record(log), execution_environment(connection_file), runtime.numeric_context():
        datasets = [mooc(reference, history_path), moodle(moodle_zip)]
        for d in datasets:
            assert len(np.unique(d.event)) == len(d.bit) and 0 <= d.event.min() <= d.event.max() < d.domain
            assert d.domain < 2**32 and 64*d.group.max()+63 < 2**32
            assert d.group.min() >= 0 and 0 <= d.day.min() <= d.day.max() < 64
            assert np.isin(d.bit, [0, 1]).all()
        design = dict(smoke=smoke, budgets=BUDGETS, methods=METHODS, prior=PRIOR, rates=RATES,
                      scenarios=SCENARIOS, seeds=SEEDS, order_seed=ORDER_SEED,
                      build_rounds=1 if smoke else 6, build_warmups=1,
                      rounds=1 if smoke else 20, warmups=1 if smoke else 3,
                      inputs={d.name: dict(events=len(d.bit), groups=len(np.unique(d.group)),
                                           domain=d.domain, positives=int(d.bit.sum()), **d.inputs)
                              for d in datasets},
                      uncertainty=json.loads((runtime.ROOT/'protocol.json').read_text())['uncertainty'])
        log.save('design.json', design)
        with closing(runtime.connect()) as client:
            info = runtime.environment(client)
            log.save('settings.json', {k: info[k] for k in ('server_version','query_settings','python',
                                                           'packages','python_numeric_threads')})
            for d in datasets:
                with database(client, d) as db:
                    layouts = prepare(client, db, d, log, smoke)
                    measure(client, db, d, log, layouts, smoke)
        if not smoke:
            log.save('decisions.json', audit(datasets[0]))
        expected = 2 * len(METHODS) * (3 if smoke else 6 + 3*20*len(SCENARIOS)*len(RATES))
        log.finish(dict(smoke=smoke, expected_measured_rows=expected, mismatches=0))
    return out


def summarize(path='measurements/adaptive'):
    """Validate all matched rounds before returning journal counts, builds and timing contrasts."""
    return summarize_trials(path, 'adaptive', METHODS, 'base', [('base','gain10'), ('mixed10','gain10')])


def summarize_trials(path, module, methods, parent, comparisons):
    folder = Path(path)
    design = json.loads((folder/'design.json').read_text())
    complete = json.loads((folder/'run_complete.json').read_text())
    file = folder/'timings.jsonl'
    if (complete['module'] != module or not complete['complete'] or complete['smoke']
            or complete['mismatches'] or complete['timings_sha256'] != runtime.sha(file)):
        raise ValueError('Need an intact, complete adaptive measurement series')
    frame = pd.DataFrame(json.loads(line) for line in file.read_text().splitlines())
    builds = frame[frame.phase == 'build']
    trials = frame[frame.phase == 'response']
    datasets = ['MoocRadar', 'Moodle']
    expected = pd.MultiIndex.from_product([datasets, SCENARIOS, RATES, range(3), range(-3, 20), methods],
                    names=['dataset','scenario','rate','session','round','variant'])
    construction = pd.MultiIndex.from_product([datasets, range(-1, 6), methods],
                    names=['dataset','round','variant'])
    for part, grid in [(builds, construction), (trials, expected)]:
        if len(part) != len(grid) or len(grid.difference(part.set_index(grid.names).index)):
            raise ValueError('Missing or duplicated measurements')
    if (len(frame) != len(expected)+len(construction) or not frame.warmup.eq(frame['round'] < 0).all()
            or not trials.session.map(dict(enumerate(SEEDS))).eq(trials.seed).all()
            or not trials.total_seconds.ge(trials.seconds).all()):
        raise ValueError('Unexpected trial labels, seeds or timing boundaries')
    builds = builds[~builds.warmup]
    trials = trials[~trials.warmup]
    keys = ['dataset','scenario','rate']
    if (trials.groupby(keys+['session']).messages.nunique().ne(1).any()
            or trials.groupby(keys+['session','variant']).reads.nunique().ne(1).any()):
        raise ValueError('Inconsistent workloads')
    size = builds.groupby(['dataset','variant'], as_index=False).agg(
        payload_bytes=('payload_bytes','mean'), disk_bytes=('disk_bytes','mean'),
        build_ms=('seconds',lambda x: 1000*x.mean()))
    journals = trials.groupby(keys+['seed','variant'],as_index=False)[['messages','reads','queries']].first()
    wide = journals.pivot(index=keys+['seed'],columns='variant',values='reads')
    if not (wide.bitmap.eq(0).all() and wide.le(wide[parent], axis=0).all().all()):
        raise ValueError('Unexpected reads after refinement')
    counts = journals.groupby(keys+['variant'], as_index=False)[['messages','reads','queries']].sum()
    times = trials.groupby(keys+['variant'],as_index=False).agg(
        response_ms=('seconds',lambda x: 1000*x.mean()), total_ms=('total_seconds',lambda x: 1000*x.mean()),
        engine_rows=('engine_rows','mean'), engine_bytes=('engine_bytes','mean'))
    means = counts.merge(times, on=keys+['variant'],validate='one_to_one')
    contrasts = []
    for group, part in trials.groupby(keys):
        for baseline, candidate in comparisons:
            contrast = paired_summary(part, baseline, candidate, design['uncertainty'], module)
            contrasts.append(dict(zip(keys,group), **contrast))
    return dict(storage=size.to_dict('records'), means=means.to_dict('records'),
                journals=journals.to_dict('records'), contrasts=contrasts)


def audit(data):
    """Check all MoocRadar decision certificates without timing or reading old bits at inference."""
    q, models = data.context
    result = []
    for method in METHODS:
        base, extra = build(data, method)
        if method == 'daily':
            cells = data.group*64 + data.day
        elif method in ('base','bitmap'):
            cells = data.group
        else:
            group, limit, _ = np.frombuffer(extra, WORD).reshape(-1, 3).T
            cuts = np.full(len(q['N']), -1, dtype=int)
            cuts[group] = limit
            cells = data.group*2 + (data.event <= cuts[data.group])
        _, first, at, n = np.unique(cells, return_index=True, return_inverse=True, return_counts=True)
        s = np.bincount(at, weights=data.bit).astype(int)

        def roll(values):
            return np.bincount(data.group[first], weights=values, minlength=len(q['N'])).astype(int)

        np.testing.assert_array_equal(roll(s), q['S'])
        for scenario in SCENARIOS:
            for seed in SEEDS:
                for rate in RATES:
                    (_, _, _, new), touched = journal(data, rate, scenario, seed)
                    m = np.bincount(at[touched], minlength=len(n))
                    delta = np.bincount(at[touched], weights=new, minlength=len(n))
                    corrected = data.bit.copy()
                    corrected[touched] = new
                    exact = np.bincount(data.group, weights=corrected, minlength=len(q['N']))
                    if method == 'bitmap':
                        bits = np.unpackbits(np.frombuffer(extra, np.uint8), bitorder='little')
                        lo = hi = roll(s + delta - np.bincount(at[touched],
                            weights=bits[data.event[touched]], minlength=len(n)))
                    else:
                        lo = roll(s + delta - np.minimum(m, s))
                        hi = roll(s + delta - np.maximum(0, s+m-n))
                    assert np.all((lo <= exact) & (exact <= hi))
                    ref = alg.answer(q, exact, models)
                    approx, cls, rank = alg.certify(q, lo, hi, models)
                    np.testing.assert_array_equal(approx['cl'][cls], ref['cl'][cls])
                    np.testing.assert_array_equal(approx['r'][rank], ref['r'][rank])
                    result.append(dict(variant=method, scenario=scenario, rate=rate, seed=seed,
                                       requests=len(cls), both=int((cls & rank).sum()),
                                       ranking=int(rank.sum()), mismatches=0))
    return result


PUBLISHED = ('base', 'daily', 'bitmap', 'largest10', 'mixed10', 'gain10')


def publish(out, moodle_zip, connection_file=None, *, reference='measurements', history_path=None):
    """Time one correction through replacement of the active ClickHouse snapshot."""
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    log = runtime.Journal(out, 'adaptive_publication')
    with runtime.failure_record(log), execution_environment(connection_file), runtime.numeric_context():
        datasets = [mooc(reference, history_path), moodle(moodle_zip)]
        design = dict(methods=PUBLISHED, rates=[.05,.2], scenarios=SCENARIOS, seeds=SEEDS,
                      rounds=6, warmups=1, order_seed=ORDER_SEED+1,
                      inputs={d.name: d.inputs for d in datasets})
        log.save('design.json', design)
        with closing(runtime.connect()) as client:
            info = runtime.environment(client)
            log.save('settings.json', {k: info[k] for k in ('server_version','query_settings','python',
                                                           'packages','python_numeric_threads')})
            for d in datasets:
                with database(client, d) as db:
                    layouts = {method: build(d, method) for method in PUBLISHED}
                    active = db + '.current_state'
                    stage = db + '.next_state'
                    client.command(f'CREATE TABLE {active} (base String CODEC(ZSTD(3)), extra String CODEC(ZSTD(3))) '
                                   'ENGINE=MergeTree ORDER BY tuple() SETTINGS min_rows_for_wide_part=0,'
                                   'min_bytes_for_wide_part=0')
                    for session, seed in enumerate(SEEDS):
                        rng = np.random.default_rng([ORDER_SEED+1, session])
                        cells = [(s,r) for s in SCENARIOS for r in design['rates']]
                        schedules = {c: runtime.variant_orders(PUBLISHED,6,1,rng.integers(2**32)) for c in cells}
                        for k in range(-1,6):
                            rng.shuffle(cells)
                            for c in cells:
                                scenario, rate = c
                                changes, mask = journal(d, rate, scenario, seed)
                                corrected = d.bit.copy()
                                corrected[mask] = changes[3]
                                oracle = totals(d.group, corrected)[:,2]
                                rows = []
                                for i, method in enumerate(schedules[c][k]):
                                    client.command(f'TRUNCATE TABLE {active} SYNC')
                                    client.insert(active, [list(layouts[method])], column_names=['base','extra'])
                                    reader = alg.Reader(client, db+'.history')
                                    start = perf_counter()
                                    payload = fetch(client, db, 'current_state')
                                    counts, fresh, _ = resolve(payload, method, changes, reader)
                                    client.command(f'CREATE TABLE {stage} AS {active}')
                                    client.insert(stage, [list(fresh)], column_names=['base','extra'])
                                    client.command(f'EXCHANGE TABLES {active} AND {stage}')
                                    client.command(f'DROP TABLE {stage} SYNC')
                                    elapsed = perf_counter()-start
                                    assert np.array_equal(counts, oracle)
                                    assert fetch(client, db, 'current_state') == fresh
                                    validate(d, method, corrected, fresh)
                                    rows.append(dict(dataset=d.name, phase='publication', snapshot=d.name,
                                                     round=k, order=i, session=session, seed=seed, rate=rate,
                                                     scenario=scenario, variant=method, warmup=k < 0,
                                                     seconds=elapsed, messages=int(mask.sum()), reads=reader.values))
                                log.pair(rows)
                        print(d.name, 'publication', session+1, log.rows, flush=True)
        log.finish(dict(smoke=False, expected_measured_rows=864, mismatches=0))
    return out


def publication_summary(path='measurements/adaptive_publication'):
    """Mean time through atomic exchange and retirement, including the read."""
    folder = Path(path)
    meta = json.loads((folder/'run_complete.json').read_text())
    file = folder/'timings.jsonl'
    if (meta['module'] != 'adaptive_publication' or not meta['complete'] or meta['mismatches']
            or meta['timings_sha256'] != runtime.sha(file)):
        raise ValueError('Incomplete publication measurements')
    frame = pd.DataFrame(json.loads(line) for line in file.read_text().splitlines())
    grid = pd.MultiIndex.from_product([['MoocRadar','Moodle'], SCENARIOS, [.05,.2], range(3), range(-1,6), PUBLISHED],
                names=['dataset','scenario','rate','session','round','variant'])
    if (len(frame) != len(grid) or len(grid.difference(frame.set_index(grid.names).index))
            or not frame.warmup.eq(frame['round'] < 0).all()):
        raise ValueError('Incomplete publication pairs')
    means = frame[~frame.warmup].groupby(['dataset','scenario','rate','variant'],as_index=False)
    return means.agg(publication_ms=('seconds',lambda x: 1000*x.mean())).to_dict('records')
