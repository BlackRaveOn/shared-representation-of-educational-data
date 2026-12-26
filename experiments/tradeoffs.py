"""Service times and calibration costs for either objective-specific campaign."""
import json
from math import ceil
from pathlib import Path

from . import objective_results, objectives, routing
from .routing_results import contrast


WORKLOADS = {
    'mix': routing.CASES,
    'fixed_sizes': tuple(routing.SIZES),
    'mass': ('independent', 'clustered'),
}
COMPARISONS = {
    'plan_parent': ('static_parent', 'adaptive_parent'),
    'plan_detail': ('static_detail', 'adaptive_detail'),
    'detail_adaptive': ('adaptive_parent', 'adaptive_detail'),
}


def _comparisons(test, choices, uncertainty):
    # Match the primary interval in objective_results for both timers.
    bootstrap = dict(uncertainty, sensitivity_block_lengths=[uncertainty['primary_block_length']])
    for dataset, frame in test.groupby('dataset'):
        selected = choices[dataset]
        for workload, cases in WORKLOADS.items():
            groups = frame[frame.case.isin(cases)].groupby(['session', 'round', 'variant'],
                                                         as_index=False)
            paired = groups[list(objectives.TIMERS.values())].mean()
            for objective, winners in selected['winners'].items():
                for comparison, (control, candidate) in COMPARISONS.items():
                    a, b = winners[control], winners[candidate]
                    same = selected['rules'][a]['layout'] == selected['rules'][b]['layout']
                    for endpoint, timer in objectives.TIMERS.items():
                        result = contrast(paired, a, b, bootstrap, timer)
                        result.pop('intervals_by_block_length')
                        yield dict(dataset=dataset, workload=workload, objective=objective,
                                   comparison=comparison, same_layout=same, endpoint=endpoint,
                                   **result)


def _calibration(trials, comparisons):
    """Sum measured operations, excluding builds, warm-ups and harness overhead."""
    costs = {}
    for row in trials:
        if row['phase'] == 'calibration' and not row['warmup']:
            by_layout = costs.setdefault(row['dataset'], {})
            layout = row['layout']
            by_layout[layout] = by_layout.get(layout, 0.) + row['total_seconds']

    for row in comparisons:
        if (row['workload'], row['comparison'], row['objective'], row['endpoint']) != (
                'mix', 'detail_adaptive', 'total', 'total'):
            continue
        by_layout = costs[row['dataset']]
        parent = by_layout['parent']
        full = sum(by_layout.values())
        saving = row['baseline_mean_ms'] - row['variant_mean_ms']
        yield dict(dataset=row['dataset'], full_seconds=full, parent_seconds=parent,
                   extra_seconds=full - parent, saving_ms=saving,
                   break_even_batches=ceil(1000 * (full - parent) / saving) if saving > 0 else None,
                   positive_interval=row['ci95_reduction_percent'][0] > 0)


def summarize(path='measurements/objectives'):
    """Evaluate frozen policies on equal-weight case mixes, without refitting.

    The objective selects the policies. The endpoint only changes the timer.
    Comparisons with different layouts can reflect both layout and plan changes.
    Break-even batches are illustrative point estimates for a stationary mix:
    the additional measured time for the full calibration grid over Parent alone
    divided by the per-batch reduction in mean completion time. If the interval
    includes zero, finite payback is not established.
    """
    test, choices, uncertainty = objective_results.verify(path)
    comparisons = list(_comparisons(test, choices, uncertainty))
    with (Path(path) / 'timings.jsonl').open(encoding='utf-8') as stream:
        calibration = list(_calibration(map(json.loads, stream), comparisons))
    return dict(comparisons=comparisons, calibration=calibration)
