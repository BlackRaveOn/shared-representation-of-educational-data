"""MoocRadar ablation: column reuse alone versus column reuse plus roll-up."""
import json
from pathlib import Path

import numpy as np

from adapters.moocradar import Snapshot, CUTS
from .common import MoocSnapshot, benchmark_snapshot
from .native import Native
from .run import execution_environment
from .runtime import Journal, connect, environment, numeric_context, failure_record
from .summarize import summarize_module


class ProjectionSnapshot(MoocSnapshot):
    """The classifier's block counts also supply the ranker. Monitoring is separate."""
    project_counts = True

    def specs(self, shared):
        specs = super().specs(shared)
        if shared:
            return specs
        if self.class_days != self.rank_days or self.rank_style != 'N' or self.class_style != 'NS':
            raise ValueError('This ablation requires matched bins and the NS/N model pair')
        return [specs[0], specs[2]]


def measure_projection(results, connection_file=None, data_dir='data', output_dir=None):
    """Keep the original fitted models fixed and time both plans in paired rounds."""
    results = Path(results)
    out = Path(output_dir) if output_dir else results / 'projection'
    if out.name != 'projection':
        raise ValueError("The output directory must be named 'projection'")
    choice = json.loads((results / 'selection/overlay.json').read_text())['MoocRadar']
    protocol = json.loads((results / 'protocol_frozen.json').read_text())
    schedule = np.random.default_rng(790021).permutation(len(CUTS)).tolist()
    variants = {'projection': (False, False), 'shared_selected': (True, False)}
    journal = Journal(out, 'projection')
    settings = {'phases': ['answer', 'build', 'update'], 'sessions': 3, 'rounds': 60,
                'warmups': 3}
    journal.save('design.json', {**settings, 'schedule': [CUTS[i] for i in schedule],
                                 'seed': 790021, 'variants': list(variants)})
    rows = {key: [] for key in ('checks', 'raw_checks', 'storage', 'common_inputs')}
    with execution_environment(connection_file), numeric_context(), failure_record(journal):
        client = connect()
        try:
            native = Native(client)
            try:
                journal.save('environment.json', environment(client))
                for index in schedule:
                    folder = Path(data_dir) / 'moocradar/serving' / CUTS[index]
                    snap = ProjectionSnapshot(Snapshot(folder, choice['models']), choice)
                    observed = benchmark_snapshot(
                        journal, native, snap, variants=variants, **settings,
                        seed=790021 + index * 1000, scenario='projection', prefix=f'p{index}')
                    for key in rows:
                        rows[key].extend(observed[key] if key != 'common_inputs' else [observed[key]])
                        journal.save(key + '.json', rows[key])
            finally:
                native.close()
        finally:
            client.close()
    expected = len(schedule) * settings['sessions'] * settings['rounds'] * 3 * len(variants)
    journal.finish({'expected_measured_rows': expected, 'correctness_checks': len(rows['checks'])})
    return summarize_module(out, protocol)

