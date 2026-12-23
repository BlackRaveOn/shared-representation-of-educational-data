"""Replay recorded aggregate plans and verify pre-inference matrices without timing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adapters.moocradar import Snapshot
from adapters.transfers import TransferSnapshot
from .common import MoocSnapshot
from .native import Native


def verify_raw(raw, check):
    """Match the canonical rows to the ordered digest recorded by the native runner."""
    columns = ['eid', 'qid', 'item', 'day', 'value']
    ordered = raw if raw.eid.is_monotonic_increasing else raw.sort_values('eid')
    digest = hashlib.sha256(ordered[columns].to_numpy(dtype='<u8').tobytes()).hexdigest()
    if len(raw) != check['rows'] or digest != check['sha256']:
        raise ValueError(f"Canonical rows do not match {check['snapshot']} ({check['table']})")


def aggregate_rows(raw, specs):
    """Evaluate the serialized physical plan locally, emitting one row per nonempty bin."""
    tables = []
    for spec in specs:
        keys = ['qid', 'item'] if spec['by_item'] else ['qid']
        frame = raw.assign(bin=raw.day // spec['days'])
        table = frame.groupby(keys + ['bin'], sort=False).value.agg(n='size', s='sum').reset_index()
        table['slot'] = spec['slot']
        if not spec['by_item']:
            table['item'] = -1
        if not spec['with_sum']:
            table['s'] = 0
        tables.append(table[['slot', 'qid', 'item', 'bin', 'n', 's']].to_numpy(dtype=np.int64))
    return np.concatenate(tables)


def _check_aggregates(snapshot, raw, specs, rows):
    """Count events at each stored key directly, including unpopulated cells."""
    for spec in specs:
        selected = rows[rows[:, 0] == spec['slot']]
        qid, item, bin_no, n, s = selected[:, 1:].T
        if spec['by_item'] and snapshot.dataset == 'MoocRadar':
            size = snapshot.total_items
            src = snapshot.offsets[raw.qid] + raw.item.to_numpy()
            dst = snapshot.offsets[qid] + item
        elif spec['by_item']:
            size = snapshot.population * snapshot.nchannels
            src = raw.qid.to_numpy(dtype=np.int64) * snapshot.nchannels + raw.item.to_numpy()
            dst = qid * snapshot.nchannels + item
        else:
            size = snapshot.population
            src = raw.qid.to_numpy(dtype=np.int64)
            dst = qid
        width = spec['days']
        bins = snapshot.window_days // width
        indices = src * bins + raw.day.to_numpy() // width
        observed = dst * bins + bin_no
        expected = np.bincount(indices, minlength=size * bins)
        np.testing.assert_array_equal(np.sort(observed), np.flatnonzero(expected))
        np.testing.assert_array_equal(n, expected[observed])
        if spec['with_sum']:
            successful = np.bincount(indices[raw.value.to_numpy() == 1], minlength=size * bins)
            np.testing.assert_array_equal(s, successful[observed])


def _history_features(snapshot, history, changed):
    """Reconstruct course context from all previous events, outside the learner window too."""
    past = history.loc[history.ts < pd.Timestamp(snapshot.cut)]
    if changed:
        deleted = snapshot.raw.loc[snapshot.raw.eid % 100 == 0, 'eid']
        past = past.loc[~past.eid.isin(deleted)]
    totals = past.groupby(['course_id', 'exercise_id']).is_correct.agg(['size', 'sum'])
    blocks = snapshot.catalog.sort_values(['course_id', 'item'])
    counts = totals.reindex(pd.MultiIndex.from_frame(blocks[['course_id', 'exercise_id']]),
                            fill_value=0)
    positions = pd.Series(np.arange(len(blocks)), index=blocks.course_id)
    lookup = positions.groupby(level=0).agg(['min', 'size']).loc[snapshot.people.course_id]
    np.testing.assert_array_equal(lookup['size'], snapshot.sizes)
    start = lookup['min'].to_numpy() - snapshot.offsets
    index = np.repeat(start, snapshot.sizes) + np.arange(snapshot.total_items)
    n = counts['size'].to_numpy()[index]
    s = counts['sum'].to_numpy()[index]
    return np.column_stack((np.log1p(n), (s + 1) / (n + 2)))


def _mooc_reference(snapshot, raw, history, changed):
    """Accumulate each task's feature columns directly from events, without stored bins."""
    qid = raw.qid.to_numpy()
    block = snapshot.offsets[qid] + raw.item.to_numpy()
    success = raw.value.to_numpy()
    day = raw.day.to_numpy()
    target = snapshot.offsets + snapshot.target
    requested = block == target[qid]

    def counts(keys, size, width, with_success, keep):
        cells = (keys[keep], day[keep] // width)
        n = np.zeros((size, snapshot.window_days // width), dtype=np.int64)
        np.add.at(n, cells, 1)
        if not with_success:
            return n
        s = np.zeros_like(n)
        np.add.at(s, cells, success[keep])
        return np.column_stack((n, s))

    all_events = slice(None)
    classifier = (qid, snapshot.population, snapshot.class_days, snapshot.class_style == 'NS')
    ranker = counts(block, snapshot.total_items, snapshot.rank_days,
                    snapshot.rank_style == 'NS', all_events)
    context = _history_features(snapshot, history, changed)
    return {
        'classifier': np.column_stack((counts(*classifier, all_events),
                                       counts(*classifier, requested), context[target])),
        'ranker': np.column_stack((ranker, context)),
        'monitor': counts(qid, snapshot.population, snapshot.window_days, True, all_events)}


def _transfer_reference(snapshot, raw):
    qid, day, item = raw[['qid', 'day', 'item']].to_numpy(dtype=np.int64).T
    bins = snapshot.window_days // snapshot.days
    counts = np.zeros((snapshot.population, bins * snapshot.nchannels), dtype=np.int64)
    np.add.at(counts, (qid, day // snapshot.days * snapshot.nchannels + item), 1)
    monitor = np.zeros((snapshot.population, snapshot.nchannels), dtype=np.int64)
    np.add.at(monitor, (qid, item), 1)
    features = np.log1p(counts)
    if snapshot.dataset == 'ALPACAS':
        features = np.column_stack((features, snapshot.people.course == 'Global economics'))
    return {'classifier': features, 'monitor': monitor}


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _ordered(rows):
    return rows[np.lexsort(rows[:, :4].T[::-1])]


def verify_inputs(results, data_dir='data', client=None):
    """Check all SS and G inputs before/after deletion against an event-level reference.

    By default replay plans locally. Pass a ClickHouse client to additionally build
    each plan, check every native row and use native results for matrix checks.
    The caller owns the client. No timing measurements enter this validation.
    """
    native = Native(client) if client is not None else None
    try:
        report = _verify_inputs(results, data_dir, native)
        report['source'] = 'ClickHouse' if native else 'offline'
        if native:
            report['server_version'] = client.query('SELECT version()').first_row[0]
        return report
    finally:
        if native:
            native.close()


def _verify_inputs(results, data_dir, native):
    results, data_dir = Path(results), Path(data_dir)
    overlay = _read(results / 'selection' / 'overlay.json')
    common = results / 'common'
    digests = {(row['snapshot'], row['changed']): row for row in _read(common / 'raw_checks.json')}
    schedule = _read(common / 'schedule.json')
    history = pd.read_parquet(data_dir / 'moocradar' / 'history.parquet')
    checks = []
    for task in sorted(schedule, key=lambda x: x['index']):
        dataset, name = task['dataset'], task['snapshot']
        choice = overlay[dataset]
        if dataset == 'MoocRadar':
            folder = data_dir / 'moocradar' / 'serving' / name.removeprefix('moocradar_')
            snapshot = MoocSnapshot(Snapshot(folder, choice['models']), choice)
        else:
            snapshot = TransferSnapshot(dataset, dataset.lower(), choice, data_dir=data_dir)
        if snapshot.name != name:
            raise ValueError(f'Unexpected snapshot: {name}')
        for changed, raw in [(False, snapshot.raw), (True, snapshot.raw_changed)]:
            verify_raw(raw, digests[name, changed])
            if native:
                native.load('canonical', raw)
                verify_raw(raw, native.verify_raw('canonical', raw))
            reference = (_mooc_reference(snapshot, raw, history, changed)
                         if dataset == 'MoocRadar' else _transfer_reference(snapshot, raw))
            separate = None
            for shared, layout in [(False, 'separate_selected'), (True, 'shared_selected')]:
                filename = f"c{task['index']}_{layout}.json"
                specs = _read(common / 'serialized_plans' / filename)
                if specs != snapshot.specs(shared):
                    raise ValueError(f'Inconsistent physical plan: {filename}')
                rows = aggregate_rows(raw, specs)
                if native:
                    plan = native.build('validation', 'canonical', specs)
                    result = native.c.query(native.query(plan)).result_rows
                    observed = np.asarray(result, dtype=np.int64).reshape(-1, 6)
                    np.testing.assert_array_equal(_ordered(observed), _ordered(rows))
                    rows = observed
                    native.retire(plan)
                _check_aggregates(snapshot, raw, specs, rows)
                actual = snapshot.inputs(rows, shared, changed)
                if actual.keys() != reference.keys():
                    raise ValueError(f'Inconsistent tasks: {name}')
                maximum = 0.0
                for key, expected in reference.items():
                    matrix = actual[key]
                    if not np.isfinite(matrix).all() or not np.isfinite(expected).all():
                        raise ValueError(f'Non-finite {key} matrix: {name}')
                    if key == 'monitor':
                        np.testing.assert_array_equal(matrix, expected)
                    else:
                        np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-12)
                        maximum = max(maximum, float(np.max(np.abs(matrix - expected))))
                    if separate is not None:
                        np.testing.assert_array_equal(matrix, separate[key])
                if not shared:
                    separate = actual
                checks.append({
                    'dataset': dataset, 'snapshot': name, 'after_deletion': changed,
                    'layout': 'G' if shared else 'SS', 'event_rows': len(raw),
                    'aggregate_rows': len(rows), 'monitor_cells': actual['monitor'].size,
                    'classifier_cells': actual['classifier'].size,
                    'ranker_cells': actual['ranker'].size if 'ranker' in actual else 0,
                    'max_abs_error': maximum})
    summary = {k: sum(row[k] for row in checks)
               for k in ('aggregate_rows', 'classifier_cells', 'ranker_cells', 'monitor_cells')}
    summary.update(snapshots=len(schedule), layout_states=len(checks),
                   max_abs_error=max(row['max_abs_error'] for row in checks))
    return {'summary': summary, 'checks': checks}
