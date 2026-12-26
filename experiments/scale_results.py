"""Verify resident-state journals and compare plans on paired, held-out rounds."""
from bisect import bisect_left
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import resident, routing, runtime


PLANS = resident.PLANS
TEST = PLANS + ('selected',)
PAIRS = (('parent_scan', 'selected'), ('parent_lookup', 'selected'),
         ('parent_lookup', 'mask_lookup'))
TIMERS = ('seconds', 'total_seconds')


def _check_grid(frame, phase, design):
    variants = TEST if phase == 'test' else PLANS
    columns = ['session', 'round', 'case', 'variant']
    grid = pd.MultiIndex.from_product([range(design['sessions'][phase]),
                                       range(-design['warmups'], design['rounds'][phase]),
                                       design['cases'], variants], names=columns)
    if len(frame) != len(grid) or len(grid.difference(frame.set_index(columns).index)):
        raise ValueError(f'Incomplete or duplicated {phase} grid')
    journals = frame.groupby(columns[:-1])
    sizes = frame.case.map(routing.SIZES)
    if (journals.seed.nunique().ne(1).any() or journals.messages.nunique().ne(1).any()
            or frame.seed.nunique() * len(variants) != len(frame)
            or journals.order.nunique().ne(len(variants)).any()
            or not frame.order.isin(range(len(variants))).all()
            or not (sizes.isna() | sizes.eq(frame.messages)).all()):
        raise ValueError(f'Invalid journal pairing, size or order in {phase}')
    fixed = frame[frame.variant != 'selected']
    if not fixed.variant.eq(fixed.plan).all():
        raise ValueError('Incorrect comparator plan')
    scan = frame.plan.str.endswith('_scan')
    if (frame.lookups.gt(frame.messages).any() or frame.loc[scan, 'lookups'].ne(0).any()
            or frame.queries.ne((scan | frame.lookups.gt(0)).astype(int)).any()):
        raise ValueError('Invalid history request count')
    if phase == 'test':
        # Dispatch changes elapsed time, not the work performed by the chosen plan.
        counters = ['lookups', 'queries']
        baseline = fixed.set_index(['seed', 'plan'])[counters]
        selected = frame[frame.variant == 'selected'].set_index(['seed', 'plan'])[counters]
        if not selected.equals(baseline.reindex(selected.index)):
            raise ValueError('Selected plan and identical comparator performed different lookups')


def _check_schedule(frame, phase, design, dataset, factor):
    """Reconstruct journal seeds and variant order independently of recorded times."""
    rounds, warm = design['rounds'][phase], design['warmups']
    variants = TEST if phase == 'test' else PLANS
    base = design['seed'] + (1000000 if dataset == 'Moodle' else 0) + factor*500 + 100*(phase == 'test')
    for session, data in frame.groupby('session'):
        rng = np.random.default_rng([base, session])
        orders = [runtime.variant_orders(variants, rounds, warm, rng.integers(2**32))
                  for _ in routing.CASES]
        for r in data.itertuples():
            i = routing.CASES.index(r.case)
            seed = base*1000 + session*100 + 10*i + r.round + warm
            if r.seed != seed or orders[i][r.round][r.order] != r.variant:
                raise ValueError('Trial order or journal seed differs from the schedule')


def verify(path):
    """Replay the choice from calibration only and check each dispatch."""
    root = Path(path)
    meta = json.loads((root / 'run_complete.json').read_text(encoding='utf-8'))
    design = json.loads((root / 'design.json').read_text(encoding='utf-8'))
    choices = json.loads((root / 'choices.json').read_text(encoding='utf-8'))
    log = root / 'timings.jsonl'
    if (meta['module'] != 'resident' or not meta['complete'] or meta['smoke'] or design['smoke']
            or meta['mismatches'] or meta['timings_sha256'] != runtime.sha(log)
            or tuple(design['cases']) != routing.CASES or tuple(design['bins']) != routing.BINS
            or design['factors'] != resident.FACTORS or design['seed'] != resident.SEED):
        raise ValueError('Expected a complete resident-state experiment')
    with log.open(encoding='utf-8') as stream:
        rows = pd.DataFrame(json.loads(line) for line in stream)
    if (len(rows) != meta['timing_rows'] or rows.warmup.sum() != meta['warmup_rows']
            or (~rows.warmup).sum() != meta['measured_rows'] or not rows.module.eq('resident').all()
            or not rows.warmup.eq(rows['round'] < 0).all()
            or not rows.phase.isin(['calibration', 'test']).all()
            or not np.isfinite(rows[list(TIMERS)]).all().all() or not rows.seconds.gt(0).all()
            or not rows.total_seconds.ge(rows.seconds).all()
            or not rows[['messages', 'lookups', 'queries']].ge(0).all().all()):
        raise ValueError('Invalid timing rows')
    windows = {(d, f) for d, factors in design['factors'].items() for f in factors}
    if (set(zip(rows.dataset, rows.factor)) != windows
            or {(d, int(f)) for d in choices for f in choices[d]} != windows):
        raise ValueError('Unexpected dataset or replication factor')
    for (dataset, factor), window in rows.groupby(['dataset', 'factor']):
        cal = window[window.phase == 'calibration']
        test = window[window.phase == 'test']
        _check_grid(cal, 'calibration', design)
        _check_grid(test, 'test', design)
        _check_schedule(cal, 'calibration', design, dataset, factor)
        _check_schedule(test, 'test', design, dataset, factor)
        if set(cal.seed) & set(test.seed):
            raise ValueError('Calibration and test journals overlap')
        measured = cal[~cal.warmup]
        bins = np.searchsorted(routing.BINS, measured.messages)
        if set(bins) != set(range(len(routing.BINS) + 1)):
            raise ValueError('An unobserved size bin cannot be calibrated')
        fitted = resident.select(measured.to_dict('records'))
        if fitted != choices[dataset][str(factor)]:
            raise ValueError('Stored policy differs from calibration')
        for r in test[test.variant == 'selected'].itertuples():
            bucket = str(bisect_left(routing.BINS, r.messages))
            if r.plan != fitted['plans'][bucket] or r.plan.split('_')[0] != fitted['layout']:
                raise ValueError('Execution did not follow the frozen policy')
    measured = rows[~rows.warmup]
    return measured[measured.phase == 'calibration'], measured[measured.phase == 'test'], choices, design


def _weights(sessions, rounds, uncertainty):
    """Circular blocks within fixed sessions, shared by every timer and plan."""
    draws = uncertainty['resamples']
    for block in uncertainty['sensitivity_block_lengths']:
        if not 0 < block < rounds:
            raise ValueError('A block must be shorter than a test session')
        rng = np.random.default_rng(uncertainty['seed'] + block)
        starts = rng.integers(rounds, size=(draws, sessions, (rounds + block - 1) // block))
        indices = ((starts[..., None] + np.arange(block)) % rounds).reshape(draws, sessions, -1)
        indices = indices[:, :, :rounds] + np.arange(sessions)[None, :, None] * rounds
        weights = np.zeros((draws, sessions * rounds))
        np.add.at(weights, (np.arange(draws)[:, None, None], indices), 1)
        yield str(block), weights / (sessions * rounds)


def _comparisons(frame, weights, primary):
    # Keep the six workloads together when resampling the equal-weight mixture.
    cases = (*routing.CASES, 'mix')
    n = frame.session.nunique() * frame['round'].nunique()
    idx = pd.MultiIndex.from_product([routing.CASES, TEST])
    values = np.stack([frame.pivot(index=['session', 'round'], columns=['case', 'variant'],
                                   values=k).sort_index().reindex(columns=idx).to_numpy()
                       for k in TIMERS], axis=-1).reshape(n, len(routing.CASES), len(TEST), 2)
    values = np.concatenate([values, values.mean(axis=1, keepdims=True)], axis=1)
    means = values.mean(axis=0)
    pairs = np.array([(TEST.index(a), TEST.index(b)) for a, b in PAIRS])
    intervals = {}
    for block, w in weights.items():
        draws = np.einsum('ij,jk->ik', w, values.reshape(n, -1)).reshape(-1, *means.shape)
        reductions = 100 * (1 - draws[:, :, pairs[:, 1]] / draws[:, :, pairs[:, 0]])
        intervals[block] = np.quantile(reductions, [.025, .975], axis=0)
    for i, case in enumerate(cases):
        for j, (baseline, variant) in enumerate(PAIRS):
            for k, endpoint in enumerate(('answer', 'total')):
                a, b = means[i, pairs[j], k]
                limits = {block: ci[:, i, j, k].tolist() for block, ci in intervals.items()}
                yield dict(case=case, baseline=baseline, variant=variant, endpoint=endpoint,
                           baseline_mean_ms=1000 * a, variant_mean_ms=1000 * b, n_pairs=n,
                           reduction_percent=100 * (1 - b / a), ci95_reduction_percent=limits[str(primary)],
                           intervals_by_block_length=limits)


def _threshold(frame, weights, primary):
    """Post hoc replay of the counts-only policy with the last fixed bin boundary."""
    variant = np.where(frame.messages <= routing.BINS[-1], 'parent_lookup', 'parent_scan')
    replay = frame[frame.variant.eq(variant)]
    selected = frame[frame.variant.eq('selected')]
    ordered = ['session', 'round', 'case']
    if not replay.set_index(ordered).index.sort_values().equals(
            selected.set_index(ordered).index.sort_values()):
        raise ValueError('Unpaired threshold comparison')
    def means(rows):
        return rows.groupby(ordered[:2]).total_seconds.mean().to_numpy() * 1000
    a, b = means(replay), means(selected)
    w = weights[str(primary)]
    reductions = 100 * (1 - (w @ b) / (w @ a))
    return dict(threshold_ms=a.mean(), selected_ms=b.mean(),
                reduction_percent=100 * (1 - b.mean()/a.mean()),
                ci95_reduction_percent=np.quantile(reductions, [.025,.975]).tolist(),
                same_plan_share=float(selected.plan.eq(variant[frame.variant.eq('selected')]).mean()))


def summarize(path='measurements/resident'):
    """Means and p95 use individual batches; mix intervals pair complete rounds."""
    cal, test, choices, design = verify(path)
    sizes = json.loads((Path(path)/'sizes.json').read_text(encoding='utf-8'))
    test = test.copy()
    uncertainty = design['uncertainty']
    weights = dict(_weights(design['sessions']['test'], design['rounds']['test'], uncertainty))
    comparisons, threshold = [], []
    for (dataset, factor), frame in test.groupby(['dataset', 'factor']):
        size = sizes[dataset][str(factor)]
        if (size['parent_bytes'] != 12 * size['groups'] or size['mask_bytes'] % 12
                or not 0 < 100 * size['mask_bytes'] <= design['budget_percent'] * size['parent_bytes']
                or any(size[k] != factor * sizes[dataset]['1'][k]
                       for k in ('events', 'groups', 'parent_bytes', 'mask_bytes'))):
            raise ValueError('Inconsistent scale or detail storage budget')
        # A scan fetches all events even though it performs no selective lookup.
        test.loc[frame.index, 'history_values'] = np.where(frame.plan.str.endswith('_scan'),
                                                         size['events'], frame.lookups)
        effects = _comparisons(frame, weights, uncertainty['primary_block_length'])
        threshold.append(dict(dataset=dataset, factor=int(factor),
                              **_threshold(frame, weights, uncertainty['primary_block_length'])))
        comparisons.extend(dict(dataset=dataset, factor=int(factor), **r) for r in effects)
    keys = ['dataset', 'factor']
    groups = pd.concat([test, test.assign(case='mix')]).groupby(keys + ['case', 'variant'])
    means = groups.agg(response_ms=('seconds', 'mean'), completion_ms=('total_seconds', 'mean'),
                       mean_lookups=('lookups', 'mean'), mean_queries=('queries', 'mean'),
                       mean_history_values=('history_values', 'mean'))
    means[['response_p95_ms', 'completion_p95_ms']] = groups[list(TIMERS)].quantile(.95)
    means.loc[:, means.columns.str.endswith('_ms')] *= 1000
    calibration = cal.groupby(keys, as_index=False).agg(seconds=('total_seconds', 'sum'))
    return dict(choices=choices, sizes=sizes, threshold=threshold, means=means.reset_index().to_dict('records'),
                comparisons=comparisons, calibration=calibration.to_dict('records'))
