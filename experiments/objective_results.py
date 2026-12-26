"""Replay objective-specific calibration and compare policies on paired test journals."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import objectives as ob, routing as rt, runtime
from .routing_results import DATASETS, check_grid, contrast

PAIRS = (('static_parent', 'adaptive_parent'), ('static_detail', 'adaptive_detail'),
         ('static_parent', 'static_detail'), ('adaptive_parent', 'adaptive_detail'),
         ('static_parent', 'adaptive_detail'))


def verify(folder):
    folder = Path(folder)
    meta = json.loads((folder/'run_complete.json').read_text())
    design = json.loads((folder/'design.json').read_text())
    control = design.get('single_pass_parent', False)
    pooling = 'answer only, detailed layouts' if control else 'answer only'
    if (design['timers'] != ob.TIMERS or design['bins'] != list(rt.BINS)
            or design['calibration'] != list(ob.CALIBRATE) or design['test'] != list(ob.EVALUATE)
            or design['scan_pooling'] != pooling or design['workload_weights'] != 'equal'):
        raise ValueError('Inconsistent objectives or policy labels in the design')
    path = folder/'timings.jsonl'
    if (meta['module'] != 'objectives' or not meta['complete'] or meta['smoke'] or meta['mismatches']
            or meta['timings_sha256'] != runtime.sha(path)):
        raise ValueError('Expected a complete objectives experiment')
    rows = pd.DataFrame(json.loads(line) for line in path.read_text().splitlines())
    if (not rows.module.eq('objectives').all() or not rows.warmup.eq(rows['round'] < 0).all()
            or not np.isfinite(rows.seconds).all() or not rows.seconds.gt(0).all()
            or (~rows.warmup).sum() != meta['measured_rows'] or len(rows) != meta['timing_rows']):
        raise ValueError('Invalid trial labels, counts or times')
    builds = rows[rows.phase == 'build']
    grid = pd.MultiIndex.from_product([DATASETS, range(-1, 6), rt.LAYOUTS+('bitmap',)],
                                      names=['dataset', 'round', 'variant'])
    if len(builds) != len(grid) or len(grid.difference(builds.set_index(grid.names).index)):
        raise ValueError('Incomplete layout builds')
    cal = rows[rows.phase == 'calibration']
    test = rows[rows.phase == 'test']
    if len(cal)+len(test)+len(builds) != len(rows) or set(cal.seed) & set(test.seed):
        raise ValueError('Unexpected trial phase or seed overlap')
    for trials, phase, variants in [(cal, 'calibration', ob.CALIBRATE), (test, 'test', ob.EVALUATE)]:
        check_grid(trials, phase, variants)
        if control:
            direct = trials.layout.eq('parent') & trials.plan.isin(['array', 'sql'])
            if (not trials.single_pass_parent.eq(True).all()
                    or not trials.snapshot_reads.eq((~direct).astype(int)).all()
                    or not trials.loc[direct, 'history_queries'].eq(1).all()):
                raise ValueError('Incorrect single-pass scan accounting')
        elif 'single_pass_parent' in trials:
            raise ValueError('Unexpected single-pass trials in the original protocol')
        sizes = trials.case.map(rt.SIZES)
        if (not trials.order.isin(range(len(variants))).all() or not np.isfinite(trials.total_seconds).all()
                or not (sizes.isna() | sizes.eq(trials.messages)).all()):
            raise ValueError(f'Invalid order, time or workload size in {phase}')
    choices = {}
    for dataset in DATASETS:
        stored = json.loads((folder/(dataset+'.json')).read_text())
        calibration = cal[(cal.dataset == dataset) & ~cal.warmup]
        rules = ob.select(calibration)
        if rules != stored['rules'] or ob.winners(calibration, rules) != stored['winners']:
            raise ValueError(f'{dataset}: stored policies differ from calibration')
        for trials, policies in [(cal, {}), (test, rules)]:
            for row in trials[trials.dataset == dataset].itertuples():
                if rt.dispatch(row.variant, policies, row.messages) != (row.layout, row.plan):
                    raise ValueError(f'{dataset}: wrong layout or plan for {row.variant}')
        choices[dataset] = stored
    return test[~test.warmup], choices, design['uncertainty']


def _comparisons(winners, rules, objective, case):
    ids = dict(winners)
    pairs = list(PAIRS)
    for layout in rt.LAYOUTS[1:]:
        for policy in ob.POLICIES:
            ids[f'{policy}_{layout}'] = f'{objective}_{layout}_{policy}'
        if case == 'mix':
            pairs.append(('static_'+layout, 'adaptive_'+layout))
    layout = rules[ids['static_detail']]['layout']
    if layout != rules[ids['adaptive_detail']]['layout']:
        ids['adaptive_at_static_detail'] = ids['adaptive_'+layout]
        pairs.append(('static_detail', 'adaptive_at_static_detail'))
    return ids, pairs


def _agreement(a, b, buckets, objective, *, single_pass=False):
    """Compare the work at the selected endpoint, apart from dispatch overhead."""
    same_layout = a['layout'] == b['layout']
    same_plan = same_execution = True
    for i in buckets:
        p, q = a['plans'][i], b['plans'][i]
        same_plan = same_plan and p == q
        # A scan answers before fetching the layout. A singleton cannot use a
        # smaller complement in an unresolved cell, even with the min plan.
        scan = objective == 'answer' and p == q and p in ('array', 'sql')
        if single_pass and not same_layout and 'parent' in (a['layout'], b['layout']):
            scan = False
        singleton = i == 0 and {p, q} == {'j', 'min'}
        if not (scan or (same_layout and (p == q or singleton))):
            same_execution = False
    return dict(same_layout=same_layout, same_plan=same_plan, same_execution=same_execution)


def latency_summary(test, choices, threshold_ms=100.0):
    """Describe paired journal latencies. Only the sensitivity rows omit slow pairs."""
    summaries = []
    for dataset, frame in test.groupby('dataset'):
        for goal, timer in ob.TIMERS.items():
            selected = choices[dataset]['winners'][goal]
            labels = [selected[key] for key in ('static_detail', 'adaptive_detail')]
            index = ['session', 'round', 'case', 'seed']
            paired = frame.loc[frame.variant.isin(labels)].pivot(
                index=index, columns='variant', values=timer).reindex(columns=labels) * 1000
            if len(paired) != len(frame[index].drop_duplicates()) or paired.isna().any().any():
                raise ValueError('Missing timing for one member of a journal pair')
            paired.columns = ['fixed', 'adaptive']
            slow = paired.max(axis=1) > threshold_ms
            gap = paired.fixed - paired.adaptive
            share = 100 * gap[slow].sum() / gap.sum() if gap.sum() else None
            for sample, part in [('all', paired), ('sensitivity', paired[~slow])]:
                if sample == 'sensitivity' and not slow.any():
                    continue
                workloads = part.groupby(level='case').mean()
                if len(workloads) != len(rt.CASES):
                    raise ValueError('At least one workload is missing after pair removal')
                means = workloads.mean()
                row = dict(dataset=dataset, objective=goal, sample=sample, pairs=len(part),
                           reduction_pct=100 * (1 - means.adaptive / means.fixed),
                           slow_pairs=int(slow.sum()), gap_share_pct=share)
                for policy in part.columns:
                    row[policy + '_mean_ms'] = means[policy]
                    row[policy + '_median_ms'] = part[policy].median()
                    row[policy + '_p95_ms'] = part[policy].quantile(.95, interpolation='linear')
                summaries.append(row)
    return summaries


def summarize(path='measurements/objectives'):
    """Pair rounds within sessions, giving each workload one sixth of the mix."""
    test, choices, uncertainty = verify(path)
    single_pass = 'single_pass_parent' in test
    timers = list(ob.TIMERS.values())
    means, contrasts = [], []
    for dataset, frame in test.groupby('dataset'):
        rules = choices[dataset]['rules']
        for case, part in [*frame.groupby('case'), ('mix', frame)]:
            buckets = np.unique(np.searchsorted(rt.BINS, part.messages))
            if case == 'mix':
                part = part.groupby(['session', 'round', 'variant'], as_index=False)[timers].mean()
            averages = 1000 * part.groupby('variant')[timers].mean()
            for objective, timer in ob.TIMERS.items():
                labels = dict(dataset=dataset, case=case, objective=objective)
                winners = choices[dataset]['winners'][objective]
                ids, pairs = _comparisons(winners, rules, objective, case)
                for variant, name in ids.items():
                    times = averages.loc[name]
                    means.append(dict(**labels, variant=variant, policy_id=name, layout=rules[name]['layout'],
                                      mean_ms=float(times[timer]), response_ms=float(times.seconds),
                                      completion_ms=float(times.total_seconds)))
                cache = {}
                for baseline, variant in pairs:
                    a, b = ids[baseline], ids[variant]
                    if (a, b) not in cache:
                        cache[a, b] = contrast(part, a, b, uncertainty, timer)
                    agreement = _agreement(rules[a], rules[b], buckets, objective,
                                           single_pass=single_pass)
                    contrasts.append(dict(cache[a, b], **labels, timer=timer, baseline=baseline,
                                          variant=variant, baseline_id=a, variant_id=b, **agreement))
    return dict(choices=choices, means=means, contrasts=contrasts,
                latency=latency_summary(test, choices))
