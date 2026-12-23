"""Compare saved aggregate plans within a single source, snapshot and task bundle.

Dedup reuses identical tables. Projection also allows a count-only consumer
to read a count and sum table with exactly the same keys and bin width.
Neither baseline rolls up rows. Storage is taken only from identical recorded
plans; row counts are reconstructed from the canonical event windows.
"""
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from .input_checks import aggregate_rows, verify_raw


def reuse_plan(specs, *, projection=False):
    """Keep the first copy of each table, preferring a wider one for projection.

    All specs must refer to the same canonical source, snapshot, bin origin
    and value semantics. Only slot numbers and task labels are nonsemantic.
    """
    ignore = {'slot', 'name'}
    if projection:
        ignore.add('with_sum')
    kept = {}
    for spec in specs:
        key = tuple(sorted((k, v) for k, v in spec.items() if k not in ignore))
        if key not in kept or (projection and spec['with_sum'] and not kept[key]['with_sum']):
            kept[key] = spec
    return list(kept.values())


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _snapshot(common, data_dir, item, storage, checks):
    dataset, snapshot = item['dataset'], item['snapshot']
    raw_dir = data_dir / dataset.lower() / 'serving'
    if dataset == 'MoocRadar':
        raw_dir /= snapshot.removeprefix('moocradar_')
    raw = pd.read_parquet(raw_dir / 'raw.parquet')
    plans, sizes = {}, {}
    for label, variant in [('SS', 'separate_selected'), ('G', 'shared_selected')]:
        filename = f"c{item['index']}_{variant}.json"
        path = common / 'serialized_plans' / filename
        plans[label] = _read(path)
        measured = storage[snapshot, variant]
        if path.stat().st_size != measured['plan_metadata_bytes']:
            raise ValueError(f'Plan size mismatch for {snapshot}/{variant}')
        sizes[label] = measured['total_bytes']
    plans['Dedup'] = reuse_plan(plans['SS'])
    plans['Projection'] = reuse_plan(plans['SS'], projection=True)
    result = {'dataset': dataset, 'snapshot': snapshot}
    for label, plan in plans.items():
        result[label + '_tables'] = len(plan)
        if label not in sizes:
            match = next((name for name in ('SS', 'G') if plan == plans[name]), None)
            result[label + '_matches'] = match
            sizes[label] = sizes.get(match)
        result[label + '_bytes'] = sizes[label]

    for changed, suffix in [(False, 'rows'), (True, 'updated_rows')]:
        events = raw.loc[raw.eid % 100 != 0] if changed else raw
        verify_raw(events, checks[snapshot, changed])
        rows = aggregate_rows(events, plans['SS'])
        counts = np.bincount(rows[:, 0], minlength=len(plans['SS']))
        for label in ('SS', 'Dedup', 'Projection'):
            result[f'{label}_{suffix}'] = sum(int(counts[s['slot']]) for s in plans[label])
        result[f'G_{suffix}'] = len(aggregate_rows(events, plans['G']))
    return result


def _summary(dataset, group):
    summary = {'dataset': dataset, 'snapshots': len(group)}
    for key in group[0]:
        if key in ('snapshot', 'dataset'):
            continue
        values = [row[key] for row in group]
        if key.endswith('_matches'):
            summary[key] = values[0] if len(set(values)) == 1 else 'mixed'
        else:
            summary[key] = None if None in values else mean(values)
    for label in ('Dedup', 'Projection'):
        for metric in ('rows', 'updated_rows', 'bytes'):
            baseline = summary[f'{label}_{metric}']
            summary[f'G_vs_{label}_{metric}_reduction_pct'] = (
                100 * (1 - summary[f'G_{metric}'] / baseline) if baseline else None)
    return summary


def analyze_dedup(results, data_dir='data'):
    """Audit the common comparison. Each snapshot receives equal weight."""
    common = Path(results) / 'common'
    storage = {(r['snapshot'], r['variant']): r for r in _read(common / 'storage.json')}
    checks = {(r['snapshot'], r['changed']): r for r in _read(common / 'raw_checks.json')}
    schedule = sorted(_read(common / 'schedule.json'), key=lambda row: row['index'])
    rows = [_snapshot(common, Path(data_dir), item, storage, checks) for item in schedule]
    grouped = {}
    for row in rows:
        grouped.setdefault(row['dataset'], []).append(row)
    return {'summary': [_summary(k, v) for k, v in grouped.items()], 'snapshots': rows}
