"""Pointwise bootstrap intervals from held-out predictions of fixed models."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from .runtime import sha


def _resamples(y, groups, count, seed, *, stratified=False):
    """Keep clusters intact, or preserve class counts for stratified sampling."""
    rng = np.random.default_rng(seed)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('AUC requires both binary outcomes.')
    for _ in range(count):
        if stratified:
            rows = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        else:
            draw = rng.choice(len(groups), len(groups), replace=True)
            rows = np.concatenate([groups[i] for i in draw])
        if np.any(y[rows] != y[rows[0]]):
            yield rows


def _snapshot(frame, count, seed):
    y = frame.y.to_numpy()
    groups = list(frame.groupby('user_id', sort=False, dropna=False).indices.values())
    names = ('auc', 'logloss', 'hit5', 'ndcg5')
    columns = ('p', 'hit', 'ndcg')
    selected = [frame['selected_' + col].to_numpy() for col in columns]
    reference = [frame['reference_' + col].to_numpy() for col in columns]

    def metrics(ix, p, hit, ndcg):
        return np.array([roc_auc_score(y[ix], p[ix]), log_loss(y[ix], p[ix]),
                         hit[ix].mean(), ndcg[ix].mean()])

    def difference(ix):
        return metrics(ix, *selected) - metrics(ix, *reference)

    delta = difference(slice(None))
    draws = [difference(ix) for ix in _resamples(y, groups, count, seed)]
    ci = np.quantile(draws, [.025, .975], axis=0)
    return {
        'n': len(frame), 'learners': len(groups), 'valid_resamples': len(draws),
        'differences': {name: {'delta': float(delta[j]), 'ci95': ci[:, j].tolist()}
                        for j, name in enumerate(names)},
    }


def _transfer(frame, dataset, count, seed):
    y = frame.y.to_numpy()
    selected = frame.selected_probability.to_numpy()
    daily = frame.daily_probability.to_numpy()
    stratified = dataset == 'Moodle'
    key = 'y' if stratified else 'bootstrap_cluster_id'
    groups = list(frame.groupby(key, sort=True, dropna=False).indices.values())
    draws = []
    for ix in _resamples(y, groups, count, seed, stratified=stratified):
        auc = roc_auc_score(y[ix], selected[ix])
        draws.append((auc, auc - roc_auc_score(y[ix], daily[ix]),
                      log_loss(y[ix], selected[ix]) - log_loss(y[ix], daily[ix])))
    ci = np.quantile(draws, [.025, .975], axis=0)
    return {
        'test_n': len(y), 'positive_n': int(y.sum()), 'negative_n': int((y == 0).sum()),
        'cluster_n': len(y) if stratified else len(groups), 'valid_resamples': len(draws),
        'selected_auc_ci95': ci[:, 0].tolist(),
        'selected_minus_daily_auc_ci95': ci[:, 1].tolist(),
        'selected_minus_daily_logloss_ci95': ci[:, 2].tolist(),
    }


def quality_intervals(results, data_dir=None):
    """Recompute 95% intervals from a run directory without modifying its files.

    Supply the prepared data directory to include the Moodle training-prior baseline.
    """
    results = Path(results)
    selection = results / 'selection'
    temporal = selection / 'moocradar_temporal' / 'predictions.parquet'
    transfers = {ds: selection / ds.lower() / 'test_predictions.csv'
                 for ds in ('ALPACAS', 'Moodle')}
    protocol = {
        'temporal_resamples': 1000, 'transfer_resamples': 2000,
        'temporal_seed_start': 791200, 'transfer_seed_start': 791300,
        'transfer_units': {'ALPACAS': 'published USER_ID clusters with all course participations',
                           'Moodle': 'unique evaluation participations, stratified by target'},
    }
    by_cut = {}
    for i, (cut, frame) in enumerate(pd.read_parquet(temporal).groupby('cut', sort=True)):
        by_cut[str(cut)] = _snapshot(frame, protocol['temporal_resamples'],
                                     protocol['temporal_seed_start'] + i)
    estimates = {}
    for i, (dataset, path) in enumerate(transfers.items()):
        frame = pd.read_csv(path)
        estimates[dataset] = _transfer(frame, dataset, protocol['transfer_resamples'],
                                       protocol['transfer_seed_start'] + i)
        if dataset == 'Moodle' and data_dir is not None:
            training = Path(data_dir) / 'moodle' / 'training' / 'participants_train.parquet'
            prior = np.full(len(frame), pd.read_parquet(training, columns=['y']).y.mean())
            estimates[dataset]['training_prior'] = {
                'auc': float(roc_auc_score(frame.y, prior)),
                'logloss': float(log_loss(frame.y, prior)),
                'accuracy': float(accuracy_score(frame.y, prior >= .5)),
            }
    return {
        'prediction_sha256': {str(p.relative_to(results)): sha(p)
                              for p in (temporal, *transfers.values())},
        'protocol': protocol, 'temporal_by_cut': by_cut, 'transfers': estimates,
    }
