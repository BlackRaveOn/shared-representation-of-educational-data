"""Calibrate fixed and size-dependent plans for two distinct service deadlines."""
import numpy as np
import pandas as pd

from . import routing as rt

TIMERS = {'answer': 'seconds', 'total': 'total_seconds'}
POLICIES = ('static', 'adaptive')
CALIBRATE = tuple(f'{layout}_{plan}' for layout in rt.LAYOUTS for plan in rt.PLANS)
EVALUATE = tuple(f'{objective}_{layout}_{policy}' for objective in TIMERS
                 for layout in rt.LAYOUTS for policy in POLICIES)


def _costs(data):
    """Return layout-specific time sums per size bin (one trial per plan and journal)."""
    if data.empty or not np.isfinite(data[list(TIMERS.values())]).all().all():
        raise ValueError('Missing or non-finite times')
    if not ((data.total_seconds >= data.seconds) & (data.seconds > 0)).all():
        raise ValueError('Inconsistent completion times')
    if not (data.phase.eq('calibration') & ~data.warmup).all() or data.dataset.nunique() != 1:
        raise ValueError('Expected measured calibration batches from one dataset')
    grid = data.groupby(['seed', 'variant']).size().unstack()
    if set(grid) != set(CALIBRATE) or not grid.eq(1).all().all():
        raise ValueError('Every journal requires all layout and plan pairs')
    if data.groupby('seed').messages.nunique().ne(1).any():
        raise ValueError('Inconsistent journal sizes')
    rows = data.assign(bucket=np.searchsorted(rt.BINS, data.messages))
    totals = rows.groupby(['bucket', 'variant'])[list(TIMERS.values())].sum().unstack()
    if len(totals) != len(rt.BINS) + 1:
        raise ValueError('Every size bin must be represented')
    for objective, timer in TIMERS.items():
        frame = totals[timer].copy()
        if objective == 'answer':
            # Only pool identical pre-answer code paths. The control builds
            # group sizes during the Parent scan, unlike the detailed layouts.
            layouts = rt.LAYOUTS
            if 'single_pass_parent' in data:
                if not data.single_pass_parent.eq(True).all():
                    raise ValueError('Mixed scan protocols')
                layouts = layouts[1:]
            for plan in ('array', 'sql'):
                keys = [f'{layout}_{plan}' for layout in layouts]
                pooled = frame[keys].mean(axis=1)
                for key in keys:
                    frame[key] = pooled
        for layout in rt.LAYOUTS:
            costs = frame[[f'{layout}_{plan}' for plan in rt.PLANS]].copy()
            costs.columns = rt.PLANS
            yield objective, layout, costs


def select(calibration):
    rules = {}
    for objective, layout, costs in _costs(calibration):
        fixed = costs.sum(axis=0).idxmin()
        for policy, plans in [('static', [fixed] * len(costs)),
                              ('adaptive', costs.idxmin(axis=1).tolist())]:
            rule = dict(layout=layout, plans=plans)
            if policy == 'static':
                rule['fixed'] = fixed
            rules[f'{objective}_{layout}_{policy}'] = rule
    return rules


def winners(calibration, rules):
    """Choose one layout for the whole window separately for each policy."""
    choices = {objective: {} for objective in TIMERS}
    scores = {}
    for objective, layout, costs in _costs(calibration):
        for policy in POLICIES:
            name = f'{objective}_{layout}_{policy}'
            scores[name] = sum(float(costs.at[i, plan])
                               for i, plan in enumerate(rules[name]['plans']))
    for objective in TIMERS:
        for policy in POLICIES:
            choices[objective][policy+'_parent'] = f'{objective}_parent_{policy}'
            options = [f'{objective}_{layout}_{policy}' for layout in rt.LAYOUTS[1:]]
            choices[objective][policy+'_detail'] = min(options, key=scores.get)
    return choices


def run(out, moodle_zip, connection_file=None, *, reference='measurements', history_path=None,
        smoke=False, single_pass=False):
    """Use exactly the same windows, seeds, bins and timer boundaries as routing."""
    return rt.run(out, moodle_zip, connection_file, reference=reference, history_path=history_path,
                  smoke=smoke, compare_objectives=True, single_pass=single_pass)
