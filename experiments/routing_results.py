"""Replay the frozen choice of layout and compute paired test contrasts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import routing as rt, runtime
from .summarize import paired_summary

DATASETS = ('MoocRadar', 'Moodle')


def check_grid(rows, phase, variants):
    keys = ['dataset', 'session', 'case', 'round', 'variant']
    grid = pd.MultiIndex.from_product([DATASETS, range(len(rt.SEEDS[phase])), rt.CASES,
                                      range(-rt.WARMUPS, rt.ROUNDS[phase]), variants], names=keys)
    if len(rows) != len(grid) or len(grid.difference(rows.set_index(keys).index)):
        raise ValueError(f'Incomplete or duplicated {phase} trials')
    grouped = rows.groupby(keys[:-1])
    if (grouped.messages.nunique().ne(1).any() or grouped.seed.nunique().ne(1).any()
            or grouped.order.nunique().ne(len(variants)).any()
            or not rows.total_seconds.ge(rows.seconds).all()):
        raise ValueError('Unpaired journals, invalid order or inconsistent timers')
    sessions = rows.session.map(dict(enumerate(rt.SEEDS[phase])))
    expected_seeds = (sessions*10000 + rows.case.map({k: 100*i for i, k in enumerate(rt.CASES)})
                      + rows['round'] + rt.WARMUPS)
    if not expected_seeds.eq(rows.seed).all():
        raise ValueError(f'Unexpected journal seeds for {phase}')


def verify(folder):
    folder = Path(folder)
    meta = json.loads((folder/'run_complete.json').read_text())
    path = folder/'timings.jsonl'
    if (meta['module'] != 'routing' or not meta['complete'] or meta['smoke'] or meta['mismatches']
            or meta['timings_sha256'] != runtime.sha(path)):
        raise ValueError('Expected a complete routing experiment')
    rows = pd.DataFrame(json.loads(line) for line in path.read_text().splitlines())
    if not rows.warmup.eq(rows['round'] < 0).all() or not rows.seconds.gt(0).all():
        raise ValueError('Invalid warmup flags or timing values')
    builds = rows[rows.phase == 'build']
    grid = pd.MultiIndex.from_product([DATASETS, range(-1, 6), rt.LAYOUTS+('bitmap',)],
                                      names=['dataset', 'round', 'variant'])
    if len(builds) != len(grid) or len(grid.difference(builds.set_index(grid.names).index)):
        raise ValueError('Incomplete layout builds')
    cal = rows[rows.phase == 'calibration']
    test = rows[rows.phase == 'test']
    check_grid(cal, 'calibration', rt.CALIBRATE)
    check_grid(test, 'test', rt.EVALUATE)
    if (len(cal)+len(test)+len(builds) != len(rows) or set(cal.seed) & set(test.seed)
            or (~rows.warmup).sum() != meta['measured_rows']):
        raise ValueError('Trial phase or seed overlap')
    choices = {}
    for dataset in DATASETS:
        meta = json.loads((folder/(dataset+'.json')).read_text())
        selected = rt.select(cal[(cal.dataset == dataset) & ~cal.warmup])
        if selected != meta['rules']:
            raise ValueError('Stored policy differs from calibration')
        choices[dataset] = meta
        for row in test[test.dataset == dataset].itertuples():
            if rt.dispatch(row.variant, selected, row.messages) != (row.layout, row.plan):
                raise ValueError('An evaluation batch used the wrong plan')
    return builds[~builds.warmup], cal[~cal.warmup], test[~test.warmup], choices


def contrast(frame, control, candidate, uncertainty, time='seconds'):
    data = frame[['session', 'round', 'variant', time]].rename(columns={time: 'seconds'})
    data = data.assign(snapshot='fixed')
    result = paired_summary(data, control, candidate, uncertainty, 'routing')
    return {key: result[key] for key in ('baseline', 'variant', 'baseline_mean_ms', 'variant_mean_ms',
                                         'reduction_percent', 'ci95_reduction_percent', 'n_pairs',
                                         'intervals_by_block_length')}


def summarize(path='measurements/routing'):
    """A paired round for the equal mix is the mean over its six workloads."""
    builds, cal, test, choices = verify(path)
    design = json.loads((Path(path)/'design.json').read_text())
    uncertainty = design['uncertainty']
    storage = builds.groupby(['dataset', 'variant'], as_index=False).agg(
        payload_bytes=('payload_bytes', 'mean'), disk_bytes=('disk_bytes', 'mean'),
        build_ms=('seconds', lambda x: 1000*x.mean()))
    cal = cal.assign(bucket=np.searchsorted(rt.BINS, cal.messages))
    fit = cal.groupby(['dataset', 'bucket', 'variant'], as_index=False).agg(
        batches=('seed', 'size'), response_ms=('seconds', lambda x: 1000*x.mean()))
    mix = test.groupby(['dataset','session','round','variant'], as_index=False)[
        ['seconds','total_seconds']].mean()
    all_cases = pd.concat([test, mix.assign(case='mix')], ignore_index=True)
    by_case = all_cases.groupby(['dataset','case','variant'], as_index=False).agg(
        response_ms=('seconds',lambda x: 1000*x.mean()),
        completion_ms=('total_seconds',lambda x: 1000*x.mean()))
    usage = test.groupby(['dataset','case','variant','layout','plan'], as_index=False).agg(
        journals=('seed','size'), no_history=('history_queries', lambda x: int(x.eq(0).sum())))
    contrasts = []
    for (dataset, case), part in all_cases.groupby(['dataset','case']):
        controls = [v for v in rt.EVALUATE if v != 'joint'] if case == 'mix' else ['static','parent_route']
        for control in controls:
            for timer in (['seconds','total_seconds'] if case == 'mix' and control in
                          ('static','parent_route') else ['seconds']):
                result = contrast(part, control, 'joint', uncertainty, timer)
                contrasts.append(dict(dataset=dataset, case=case, timer=timer, **result))
    return dict(choices=choices, storage=storage.to_dict('records'), fit=fit.to_dict('records'),
                means=by_case.to_dict('records'), usage=usage.to_dict('records'), contrasts=contrasts)
