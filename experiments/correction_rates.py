"""MoocRadar: sensitivity to the fraction of binary outcomes replaced.

One seed per session defines nested journals across replacement probabilities.
Replicas share the same journal; neither replicas nor measured rounds are
independent draws from the population of students.
"""
import gc
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from . import maintenance as m, maintenance_algorithms as alg
from .run import execution_environment
from .runtime import Journal, connect, environment, failure_record, numeric_context, sha, variant_orders
from .summarize import load_rows, paired_summary

RATES = (0.001, 0.01, 0.05, 0.10, 0.20)
FACTORS = (1, 10, 50)
SEEDS = (790601, 790602, 790603)
ORDER_SEED = 790610


def _inputs(reference, history_path):
    history_path = Path(history_path or m.REPRO / 'data/moocradar/history.parquet')
    overlay = Path(reference) / 'selection/overlay.json'
    models = json.loads(overlay.read_text(encoding='utf-8'))['MoocRadar']['fixed_maintenance_models']
    history = pd.read_parquet(history_path).sort_values('eid').reset_index(drop=True)
    if len(history) != alg.HROWS or not np.array_equal(history.eid, np.arange(alg.HROWS)):
        raise ValueError('Expected the canonical MoocRadar history')
    # Rebuild the same held-out requests from history, independently of any
    # pre-generated journal. The helper's temporary journal is never measured.
    case = m.prepare_case(history, models, m.CUT, calibration=True)
    if len(case['cases']) != 235 or len(case['raw']) != 10864:
        raise ValueError('Unexpected November 30 request population')
    requests = history_path.parent / 'workloads' / f'requests_{m.CUT}.parquet'
    if requests.exists():
        observed = pd.read_parquet(requests)
        expected = [(c['key'][0], c['key'][1], c['target']) for c in case['cases']]
        if list(observed[['user_id', 'course_id', 'target_index']].itertuples(index=False, name=None)) != expected:
            raise ValueError('Reconstructed requests differ from prepared requests')
    return history, case, models, {'history': sha(history_path), 'overlay': sha(overlay)}


def _journal(raw, rate, seed):
    """Sample by event, including replacements that equal the previous bit."""
    rng = np.random.default_rng(seed)
    selected = rng.random(len(raw)) < rate
    bits = rng.integers(0, 2, len(raw))
    journal = raw.loc[selected, ['eid', 'qid', 'course_id', 'bid']].copy()
    journal['new'] = bits[selected]
    return journal.reset_index(drop=True)


def _corrected(base, past, models, rate, seed):
    """Recompute the original course history and request cells after overwrites."""
    raw, q, catalog = base['raw'], base['q'], base['catalog']
    journal = _journal(raw, rate, seed)
    updated = past.copy()
    updated.loc[journal.eid, 'is_correct'] = journal['new'].to_numpy()
    keys = ['course_id', 'exercise_id']
    sums = updated.groupby(keys).is_correct.sum().reindex(pd.MultiIndex.from_frame(catalog[keys]))
    cells = np.zeros_like(q['S'])
    positions = q['baseoff'][raw.qid.to_numpy()] + raw.bid.to_numpy()
    np.add.at(cells, positions, updated.loc[raw.eid, 'is_correct'].to_numpy(np.int64))
    direct = alg.answer(dict(q, S=cells, catS=sums.to_numpy(np.int64)), cells, models)
    case = dict(base, journal=journal, updated_monitor=direct['mon'],
                updated={'d28_NS': {'p': direct['p']}, 'd28_N': {'r': direct['r']}})

    j = alg.expanded_journal(case, q)
    old = past.loc[j['eid'], 'is_correct'].to_numpy(np.int64)
    exact = q['S'].copy()
    np.add.at(exact, j['gid'], j['new'] - old)
    np.testing.assert_array_equal(exact, cells)
    reconstructed = alg.answer(q, exact, models)
    np.testing.assert_allclose(reconstructed['p'], direct['p'], atol=1e-12, rtol=0.)
    for key in ('r', 'mon', 'cl'):
        np.testing.assert_array_equal(reconstructed[key], direct[key])

    lower, upper = alg.bounds(q, alg.state(q, j))
    if np.any((cells < lower) | (cells > upper)):
        raise ValueError('Updated totals outside correction bounds')
    early, classes, rankings = alg.certify(q, lower, upper, models)
    np.testing.assert_array_equal(early['cl'][classes], direct['cl'][classes])
    np.testing.assert_array_equal(early['r'][rankings], direct['r'][rankings])
    counts = dict(rate=rate, seed=seed, events=len(raw), requests=q['n'],
                  journal_records=len(old), changed=int(np.count_nonzero(j['new'] != old)),
                  bb_reads=int((lower < upper)[j['gid']].sum()),
                  classes_certified=int(classes.sum()), rankings_certified=int(rankings.sum()),
                  both_certified=int((classes & rankings).sum()), mismatches=0)
    return case, counts


def _workloads(history, base, models, rates, seeds):
    past = history.loc[history.ts < pd.Timestamp(m.CUT),
                       ['eid', 'course_id', 'exercise_id', 'is_correct']].set_index('eid')
    return {(session, rate): _corrected(base, past, models, rate, seed)
            for session, seed in enumerate(seeds) for rate in rates}


def audit(reference='measurements', history_path=None):
    """Check all base journals and initial certificates on raw records, untimed."""
    with numeric_context():
        history, base, models, _ = _inputs(reference, history_path)
        workloads = _workloads(history, base, models, RATES, SEEDS)
        return [counts for _, counts in workloads.values()]


def _measure(client, factor, models, profile, workloads, design, log):
    rounds, warmups = design['rounds'], design['warmups']
    for session, seed in enumerate(design['seeds']):
        cells = [(rate, contract) for rate in design['rates'] for contract in m.CONTRACTS]
        rng = np.random.default_rng([ORDER_SEED, factor, session])
        schedules = {cell: variant_orders(m.METHODS, rounds, warmups, rng.integers(2**32))
                     for cell in cells}
        for round_index in range(-warmups, rounds):
            rng.shuffle(cells)
            for rate, contract in cells:
                case, counts = workloads[session, rate]
                rows = []
                gc.collect()
                for order, variant in enumerate(schedules[rate, contract][round_index]):
                    try:
                        result = alg.service(client, case, factor, models, m.CONTRACTS[contract],
                                             m.METHODS[variant], profile)
                    except Exception as exc:
                        log.event('incomplete_group', factor=factor, rate=rate, session=session,
                                  round=round_index, contract=contract, failed_variant=variant,
                                  exception_type=type(exc).__name__, completed_observations=rows)
                        raise
                    rows.append(dict(result, dataset='MoocRadar', snapshot=m.CUT,
                                     factor=factor, rate=rate, session=session, seed=seed,
                                     changed=counts['changed'] * factor, phase='response',
                                     contract=contract, variant=variant, order=order,
                                     round=round_index, warmup=round_index < 0,
                                     seconds=result['service_seconds']))
                log.pair(rows)
            if round_index == -1 or (round_index + 1) % 5 == 0:
                print(f'Corrections: x{factor}, session {session+1}, round {round_index+1}, '
                      f'{log.rows} observations', flush=True)


def run(out, connection_file=None, *, reference='measurements', history_path=None, smoke=False):
    """Time fresh paired local ClickHouse runs with the fixed reference models."""
    if not __debug__:
        raise RuntimeError('Run without -O to enable the response correctness checks')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    log = Journal(out, 'correction_rates')
    with failure_record(log), execution_environment(connection_file), numeric_context():
        history, base, models, hashes = _inputs(reference, history_path)
        design = dict(smoke=smoke, snapshot=m.CUT, order_seed=ORDER_SEED,
                      factors=FACTORS[:1] if smoke else FACTORS, rates=[0.05] if smoke else RATES,
                      rounds=1 if smoke else 20, warmups=1 if smoke else 3,
                      seeds=SEEDS[:1] if smoke else SEEDS, inputs=hashes,
                      policies=m.METHODS, contracts=m.CONTRACTS,
                      sampling='Nested Bernoulli journals, independent replacement bits including no-ops',
                      uncertainty=json.loads((m.ROOT / 'protocol.json').read_text(encoding='utf-8'))['uncertainty'])
        log.save('design.json', design)
        workloads = _workloads(history, base, models, design['rates'], design['seeds'])
        log.save('checks.json', [counts for _, counts in workloads.values()])
        calibration = m.prepare_case(history, models, m.CALIBRATION_CUT, calibration=True)
        with closing(connect()) as client, closing(m.Store(client, history)) as store:
            settings = environment(client)
            log.save('settings.json', {key: val for key, val in settings.items() if key != 'server_host'})
            store.prepare(calibration, 1, 'calibration')
            profile = m.calibrate(client, calibration, models)
            log.save('profile.json', profile)
            store.drop_prepared(calibration, 1)
            for factor in design['factors']:
                store.prepare(base, factor, f'f{factor}')
                _measure(client, factor, models, profile, workloads, design, log)
                store.drop_prepared(base, factor)
        expected = (len(design['factors']) * len(design['seeds']) * len(design['rates']) *
                    design['rounds'] * len(m.CONTRACTS) * len(m.METHODS))
        log.finish(dict(smoke=smoke, expected_measured_rows=expected, correctness_mismatches=0,
                        all_native_sources_cleaned=True))
    return out


def _trials(folder):
    complete = json.loads((folder / 'run_complete.json').read_text(encoding='utf-8'))
    path = folder / 'timings.jsonl'
    if (not complete['complete'] or complete['smoke'] or
            complete['timings_sha256'] != sha(path)):
        raise ValueError('Need a complete, unmodified measurement series, not a smoke run')
    data = pd.DataFrame(load_rows(path))
    if complete['module'] == 'maintenance':
        rates, factors = (0.05,), m.FACTORS
        protocol = folder.parent / 'protocol_frozen.json'
        data['rate'] = 0.05
    elif complete['module'] == 'correction_rates':
        rates, factors = RATES, FACTORS
        protocol = folder / 'design.json'
        if not (data.session.map(dict(enumerate(SEEDS))) == data.seed).all():
            raise ValueError('Unexpected correction seed')
    else:
        raise ValueError('Not a correction experiment')
    dims = ['rate', 'factor', 'contract', 'session', 'round', 'variant']
    expected = pd.MultiIndex.from_product(
        [rates, factors, list(m.CONTRACTS), range(3), range(-3, 20), list(m.METHODS)], names=dims)
    if (len(data) != len(expected) or not expected.difference(data.set_index(dims).index).empty
            or not data.warmup.eq(data['round'] < 0).all() or data.mismatches.ne(0).any()
            or data.snapshot.ne(m.CUT).any()):
        raise ValueError('Incomplete, mislabelled or incorrect correction trials')
    measured = data.loc[~data.warmup].copy()
    if not (measured.retrieved_values + measured.completion_values == measured.total_history_values).all():
        raise ValueError('Inconsistent history counts')
    if measured.groupby(['factor', 'session', 'rate']).journal_records.nunique().ne(1).any():
        raise ValueError('Journal sizes differ between paired runs')
    return measured, json.loads(protocol.read_text(encoding='utf-8'))['uncertainty']


def summarize(path='measurements'):
    """Reconstruct means and paired S versus BB contrasts without writing files.

    Positive reductions favor S. Intervals describe paired timing variation
    conditional on the three fixed sessions, not variation across new journals.
    """
    folder = Path(path)
    if not (folder / 'timings.jsonl').is_file():
        folder = folder / 'maintenance'
    data, uncertainty = _trials(folder)
    times = {'response': 'seconds', 'total': 'service_plus_completion_seconds',
             'completion': 'completion_seconds', 'history': 'history_seconds',
             'check': 'check_seconds', 'g_read': 'g_read_seconds'}
    counts = ['journal_records', 'retrieved_values', 'completion_values',
              'total_history_values', 'history_queries', 'g_read_queries', 'check_passes']
    keys = ['rate', 'factor', 'contract']
    for label, column in times.items():
        data[label + '_ms'] = 1000 * data[column]
    means = data.groupby(keys + ['variant'], as_index=False)[counts + [k + '_ms' for k in times]].mean()
    by_session = data.groupby(keys + ['session', 'seed', 'variant']).response_ms.mean().unstack()
    by_session = by_session[['BB', 'S']].rename(columns={'BB': 'batch_ms', 'S': 'selective_ms'})
    by_session['reduction_pct'] = 100 * (1 - by_session.selective_ms / by_session.batch_ms)
    comparisons = []
    for (rate, factor, contract), part in data.groupby(keys):
        for phase in ('response', 'total'):
            frame = part.assign(seconds=part[times[phase]])
            contrast = paired_summary(frame, 'BB', 'S', uncertainty, 'maintenance')
            comparisons.append(dict(rate=float(rate), factor=int(factor), contract=contract,
                                    phase=phase, **contrast))
    return {'means': means.to_dict('records'), 'comparisons': comparisons,
            'sessions': by_session.reset_index().to_dict('records'), 'scope': uncertainty['scope']}
