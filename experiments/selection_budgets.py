"""MoocRadar selection under fixed response-time budgets."""
from __future__ import annotations

from contextlib import closing
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import runtime
from .constraints import DEFAULT, QUALITY, _eligible, _round_pairs
from .run import execution_environment

RATIOS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0, 1.25, 1.5)
REFERENCE = "d1_NS__d1_NS"
FOLDERS = ("moocradar_primary", *(f"moocradar_temporal/fold{i}" for i in range(4)))
TOLERANCES = (0, 0.005, 0.01, 0.02, 0.05)
GRID = np.asarray(list(product(TOLERANCES, (0, 0.01, 0.02, 0.05), TOLERANCES, (0, 0.01, 0.02, 0.05))))


def measure_budgets(output_dir, connection_file=None, history_path="data/moocradar/history.parquet"):
    """Recalibrate five catalogs and record the per-task costs needed for independent selection."""
    from . import selection
    from adapters import mooc_features as mc

    history_path = Path(history_path)
    history = pd.read_parquet(history_path)
    history["ts"] = pd.to_datetime(history.ts)
    if len(history) != 898933:
        raise ValueError("Expected the complete MoocRadar history")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    dates = ["2020-11-02"] + [f["calibration"] for f in mc.protocol()["temporal_folds"]]
    seeds = [400016] + [530017] * 4
    runtime.save(out / "design.json", {
        "history_sha256": runtime.sha(history_path), "dates": dates, "training_seeds": seeds,
        "ratios": RATIOS, "reference": REFERENCE, "rounds": 10, "warmups": 3,
        "order_seed": 790041, "folds": FOLDERS,
    })

    @lru_cache(maxsize=None)
    def snapshot(date):
        return mc.snapshot(history, date)

    with execution_environment(connection_file), runtime.numeric_context(), closing(runtime.connect()) as client:
        env = runtime.environment(client)
        env.pop("server_host", None)
        runtime.save(out / "environment.json", env)
        with closing(selection.CatalogNative(client, out / "native_history_checks.json")) as native:
            for name, date, seed in zip(FOLDERS, dates, seeds, strict=True):
                folder = out / "selection" / name
                training = pd.date_range("2020-05-25", pd.Timestamp(date) - pd.Timedelta(days=7), freq="7D")
                cases = snapshot(pd.Timestamp(date))
                train_cases = [case for t in training for case in snapshot(t)]
                models, payload = selection.train_mooc(train_cases, seed)
                raw = selection.raw_window(history, cases, date)
                label = "primary_cal" if name == FOLDERS[0] else folder.name + "_cal"
                info, rows, pred, sizes = selection.calibrate_mooc(
                    native, label, raw, cases, models, payload, folder
                )
                runtime.save(folder / "task_costs.json", {
                    "table_bytes": sizes,
                    "model_bytes": {
                        task: {k: selection.model_bytes(v) for k, v in payload[task].items()}
                        for task in ("class", "rank")
                    },
                })
                selection.sensitivity(rows, payload, pred, sizes, info["reference"], folder)
                print(f"{folder.name}: {len(rows)} pairs, {info['oracle_checks']} output checks", flush=True)
    return out


def _independent(plans, quality, costs):
    """Reconstruct the two standalone choices before merging their aggregates."""
    selected = []
    for task in ("class", "rank"):
        model_bytes = costs["model_bytes"][task]
        order = sorted(model_bytes, key=lambda k: (costs["table_bytes"][k] + model_bytes[k], k))
        # Quality is separable, the catalog is Cartesian, and time is tested only
        # after merging. Any admissible partner therefore witnesses task eligibility.
        eligible = np.column_stack([quality[:, plans[task].to_numpy() == k].any(axis=1)
                                    for k in order])
        if not eligible.any(axis=1).all():
            raise ValueError(f"No independent {task} candidate")
        selected.append(np.asarray(order)[eligible.argmax(axis=1)])
    return plans.index.get_indexer([f"{c}__{r}" for c, r in zip(*selected)])


def _unions(folder, info, plans, quality):
    """-1 means unrecorded, never an infeasible union or a proxy plan."""
    union = np.full(len(GRID), -1)
    original = np.flatnonzero((GRID == DEFAULT).all(axis=1)).item()
    sensitivity = folder / "sensitivity.csv"
    task_costs = folder / "task_costs.json"
    if sensitivity.is_file():
        frame = pd.read_csv(sensitivity)
        frame = frame[QUALITY + ["union"]].drop_duplicates()
        if len(frame) != len(GRID) or frame.duplicated(QUALITY).any():
            raise ValueError(f"{folder}: incomplete or inconsistent independent choices")
        observed = frame.set_index(QUALITY)["union"].loc[list(map(tuple, GRID))]
        union[:] = plans.index.get_indexer(observed)
        if (union < 0).any():
            raise ValueError(f"{folder}: unknown configuration")
        if task_costs.is_file():
            costs = json.loads(task_costs.read_text(encoding="utf-8"))
            if not np.array_equal(union, _independent(plans, quality, costs)):
                raise ValueError(f"{folder}: independent choices disagree with task costs")
    elif folder.name == "moocradar_primary" or task_costs.exists():
        raise FileNotFoundError(sensitivity)
    else:
        # Original temporal calibrations recorded only the default independent pair.
        union[original] = plans.index.get_loc(info["union"]["id"])
    known = np.flatnonzero(union >= 0)
    if (plans.index[union[original]] != info["union"]["id"] or
            not quality[known, union[known]].all()):
        raise ValueError(f"{folder}: inconsistent union")
    return union


def _best(quality, order):
    """First admissible plan under the supplied ordering, or -1 if none."""
    return np.where(quality.any(axis=1), order[quality[:, order].argmax(axis=1)], -1)


def _schedule(quality, costs, times, reference, union, held=None):
    # The catalog is indexed in lexical order. Candidate ordering and the absolute
    # time cap use training observations only, including the reference latency.
    order = np.lexsort((times, costs))
    compact = _best(quality, order)
    known = union >= 0
    for ratio in RATIOS:
        cap = ratio * times[reference]
        feasible = quality & (times <= cap)
        admissible = feasible.any(axis=1)
        chosen = _best(feasible, order)
        union_ok = known & (times[union] <= cap)
        rescued = known & admissible & ~union_ok
        replaced = admissible & (times[compact] > cap)
        if (union_ok & ~admissible).any():
            raise ValueError("A feasible union must be a feasible joint candidate")
        delta = 1 - costs[chosen[union_ok]] / costs[union[union_ok]]
        row = dict(ratio=ratio, cap_ms=1000 * cap, vectors=len(quality),
                   joint_feasible=admissible.sum(), compact_replaced=replaced.sum(),
                   union_known=known.sum(), union_feasible=union_ok.sum(),
                   joint_only=rescued.sum(), neither=(known & ~admissible).sum(),
                   same_pair=(union_ok & (chosen == union)).sum(),
                   cheaper_joint=(delta > 0).sum(),
                   mean_saving_pct=100 * delta.mean() if len(delta) else None)
        if held is not None:
            passed = admissible & (held[chosen] <= cap)
            row.update(held_joint_pass=passed.sum(),
                       held_union_pass=(union_ok & (held[union] <= cap)).sum(),
                       confirmed_joint_only=(rescued & passed & (held[union] > cap)).sum(),
                       confirmed_replacement=(replaced & passed & (held[compact] > cap)).sum())
        yield row


def _windows(plans, quality, union, blocks):
    """Every cap in [fastest, baseline) excludes the baseline but admits a solution."""
    times = plans.seconds.to_numpy()
    compact = _best(quality, np.lexsort((times, plans.total_bytes.to_numpy())))
    fastest = _best(quality, np.lexsort((plans.total_bytes.to_numpy(), times)))
    omitted = (blocks.sum(axis=0) - blocks) / (len(blocks) - 1)
    for name, baseline in [("compact", compact), ("union", union)]:
        different = (baseline >= 0) & (times[fastest] < times[baseline])
        pairs = np.column_stack((baseline[different], fastest[different]))
        ids, counts = np.unique(pairs, axis=0, return_counts=True)
        for (base, fast), count in zip(ids, counts):
            low, high = omitted[:, fast].max(), omitted[:, base].min()
            yield dict(baseline=name, base_plan=plans.index[base], fast_plan=plans.index[fast],
                       vectors=count, lower_ms=1000 * times[fast], upper_ms=1000 * times[base],
                       stable=low < high, max_omitted_fast_ms=1000 * low,
                       min_omitted_base_ms=1000 * high,
                       faster_blocks=(blocks[:, fast] < blocks[:, base]).sum())


def analyze_budgets(results="measurements"):
    """Compare the joint and independent rules on a fixed grid and continuous latency intervals.

    Each validation split holds out one permutation and its reverse. The remaining
    four pairs determine both the absolute cap and the chosen plan. Counts across
    vectors and splits overlap; they describe sensitivity, not independent samples.
    """
    fixed, validation, windows, alternatives = [], [], [], []
    for name in FOLDERS:
        folder = Path(results) / "selection" / name
        info = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        raw = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
        plans = pd.DataFrame(raw).set_index("id", verify_integrity=True).sort_index()
        reference = plans.index.get_loc(REFERENCE)
        times = plans.seconds.to_numpy()
        costs = plans.total_bytes.to_numpy()
        quality = _eligible(plans, info["reference"], GRID)
        if not quality.any(axis=1).all() or times[reference] != info["reference"]["seconds"]:
            raise ValueError(f"{folder}: inconsistent quality or timing reference")
        blocks = _round_pairs(folder, plans)
        union = _unions(folder, info, plans, quality)
        fixed.extend(dict(calibration=folder.name, **row)
                     for row in _schedule(quality, costs, times, reference, union))
        order = np.lexsort((times, costs))
        for ratio in RATIOS:
            cap = ratio * times[reference]
            selected = _best(quality & (times <= cap), order)
            changed = (union >= 0) & (times[union] > cap) & (selected >= 0)
            pairs = np.column_stack((union[changed], selected[changed]))
            distinct, counts = np.unique(pairs, axis=0, return_counts=True)
            for (base, alt), count in zip(distinct, counts):
                alternatives.append(dict(
                    calibration=folder.name, ratio=ratio, cap_ms=1000 * cap,
                    union=plans.index[base], joint=plans.index[alt], settings=count,
                    extra_bytes=costs[alt] - costs[base], union_ms=1000 * times[base],
                    joint_ms=1000 * times[alt]))
        windows.extend(dict(calibration=folder.name, **row)
                       for row in _windows(plans, quality, union, blocks))
        for i, held in enumerate(blocks):
            train = np.delete(blocks, i, axis=0).mean(axis=0)
            validation.extend(dict(calibration=folder.name, held_pair=i, **row)
                              for row in _schedule(quality, costs, train, reference, union, held))
    return json.loads(json.dumps(dict(fixed=fixed, validation=validation, windows=windows,
                                      alternatives=alternatives),
                                 default=lambda value: value.item(), allow_nan=False))
