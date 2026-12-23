"""Explore storage/latency trade-offs using recorded MoocRadar calibrations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


QUALITY = ["auc_drop", "logloss_increase", "ndcg5_drop", "hit5_drop"]
DEFAULT = (0.01, 0.02, 0.02, 0.02)


def _round_pairs(folder, candidates):
    """Keep the original order and its reversal together when deleting rounds."""
    data = pd.read_csv(folder / "calibration/timings.csv", float_precision="round_trip")
    data = data.loc[~data.warmup].sort_values(["round", "order"])
    timing = data.pivot(index="round", columns="variant", values="seconds")[candidates.index]
    if timing.shape != (10, 64) or not np.isfinite(timing).all().all():
        raise ValueError(f"{folder}: expected ten complete measured rounds of 64 plans")
    if not np.allclose(timing.mean(), candidates.seconds, rtol=1e-12, atol=1e-14):
        raise ValueError(f"{folder}: timing means differ from the calibration catalog")
    orders = data.groupby("round").variant.agg(tuple).tolist()
    pairs = [(i, j) for i in range(10) for j in range(i + 1, 10)
             if orders[i] == orders[j][::-1]]
    if sorted(i for pair in pairs for i in pair) != list(range(10)):
        raise ValueError(f"{folder}: expected five permutation/reversal pairs")
    return timing.to_numpy()[np.asarray(pairs)].mean(axis=1)


def _eligible(plan, ref, grid):
    # Match the tolerance checks in selection.feasible before imposing a time cap.
    losses = np.column_stack([ref["auc"] - plan.auc, plan.logloss - ref["logloss"],
                              ref["ndcg5"] - plan.ndcg5, ref["hit5"] - plan.hit5])
    return (losses[None, :, :] <= grid[:, None, :] + 1e-12).all(axis=2)


def _calibration(folder, grid, original=None):
    info = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    ref = info["reference"]
    plans = pd.DataFrame(json.loads((folder / "candidates.json").read_text(encoding="utf-8")))
    plans = plans.sort_values(["total_bytes", "seconds", "id"]).set_index("id")
    blocks = _round_pairs(folder, plans)
    omitted = (blocks.sum(axis=0) - blocks) / (len(blocks) - 1)
    times, sizes = plans.seconds.to_numpy(), plans.total_bytes.to_numpy()
    feasible = _eligible(plans, ref, grid)
    name = folder.name
    if not feasible.any(axis=1).all():
        raise ValueError(f"{name}: no quality-feasible plan for a tolerance vector")
    defaults = np.flatnonzero((grid == DEFAULT).all(axis=1)).item()
    base = np.flatnonzero(feasible[defaults] & (times <= 1.25 * ref["seconds"]))
    if plans.index[base[0]] != info["chosen"]["id"]:
        raise ValueError(f"{name}: recorded selection does not match reconstructed choice")
    recorded = {defaults: info["union"]["id"]}
    if original is not None:
        # The primary calibration stores a union for every tolerance vector. The
        # temporal splits only record the union at the original quality limits.
        recorded = dict(enumerate(original.drop_duplicates(QUALITY)["union"]))
        for ratio, group in original.groupby("time_ratio_max"):
            allowed = feasible & (times <= ratio * ref["seconds"])
            chosen = [plans.index[row.argmax()] if row.any() else None for row in allowed]
            group = group.set_index(QUALITY).loc[list(map(tuple, grid))]
            if group.chosen.fillna("").tolist() != [plan or "" for plan in chosen]:
                raise ValueError("Original joint selection could not be reproduced")
            for idx, union in enumerate(group["union"]):
                if union != recorded[idx] or allowed[idx, plans.index.get_loc(union)] != group.union_feasible.iloc[idx]:
                    raise ValueError("Inconsistent original union or feasibility indicator")

    stats = dict(calibration=name, quality_vectors=len(grid), feasible_default=len(base),
                 max_time_ratio=float(times.max() / ref["seconds"]),
                 union_vectors=len(recorded), union_equals_compact=0,
                 union_misses_feasible_cap=0, storage_time_conflicts=0,
                 stable_separation=0, all_blocks_faster=0)
    comparisons = []
    for row, valid in enumerate(feasible):
        candidates = np.flatnonzero(valid)
        compact = candidates[0]
        fastest = candidates[times[candidates].argmin()]
        if row in recorded:
            union = plans.index.get_loc(recorded[row])
            if not valid[union]:
                raise ValueError(f"{name}: union violates a quality tolerance")
            stats["union_equals_compact"] += int(union == compact)
            stats["union_misses_feasible_cap"] += int(times[fastest] < times[union])
        # Some cap makes the least-storage plan infeasible while a solution
        # exists exactly on [T_fastest, T_compact). No cap grid is needed.
        if times[fastest] >= times[compact]:
            continue
        lo = omitted[:, fastest].max()
        hi = omitted[:, compact].min()
        wins = int((blocks[:, fastest] < blocks[:, compact]).sum())
        stats["storage_time_conflicts"] += 1
        stats["stable_separation"] += int(lo < hi)
        stats["all_blocks_faster"] += int(wins == len(blocks))
        comparisons.append(dict(
            calibration=name, compact=plans.index[compact], fastest=plans.index[fastest],
            extra_bytes=int(sizes[fastest] - sizes[compact]),
            fast_ms=float(times[fastest] * 1000), compact_ms=float(times[compact] * 1000),
            max_omitted_fast_ms=float(lo * 1000), min_omitted_compact_ms=float(hi * 1000),
            faster_blocks=wins))
    return stats, comparisons


def analyze_constraints(results, output_dir=None):
    """Replay the original limits and explore every binding absolute time cap.

    The counts refer to overlapping tolerance vectors, not independent samples.
    Stable separation means one fixed time cap separates the same two plans after
    each of the five block deletions. It is not a statistical confidence bound.
    """
    root = Path(results) / "selection"
    primary = root / "moocradar_primary"
    original = pd.read_csv(primary / "sensitivity.csv")
    grid = original.drop_duplicates(QUALITY)[QUALITY].to_numpy()
    caps = sorted(original.time_ratio_max.unique().tolist())
    if (grid.shape != (400, 4) or caps != [1, 1.25, 1.5] or len(original) != 1200
            or original.duplicated(QUALITY + ["time_ratio_max"]).any()):
        raise ValueError("Expected the complete primary quality and latency grid")
    summary = dict(combinations=len(original), ratios=caps,
                   same_models=int(original.same_models.sum()),
                   feasible_unions=int(original.union_feasible.sum()),
                   unique_choices=int(original.chosen.nunique()))
    calibrations, comparisons = [], []
    folders = [primary] + [root / "moocradar_temporal" / f"fold{i}" for i in range(4)]
    for folder in folders:
        stats, rows = _calibration(folder, grid, original if folder == primary else None)
        calibrations.append(stats)
        comparisons.extend(rows)
    if comparisons:
        pairs = pd.DataFrame(comparisons)
        comparisons = pairs.value_counts(sort=False).reset_index(name="vectors").to_dict("records")
    totals = {key: sum(row[key] for row in calibrations) for key in
              ("quality_vectors", "storage_time_conflicts", "stable_separation", "all_blocks_faster")}
    result = dict(original=summary, calibrations=calibrations, comparisons=comparisons, totals=totals)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(exist_ok=True, parents=True)
        for key in ("calibrations", "comparisons"):
            pd.DataFrame(result[key]).to_csv(out / f"{key}.csv", index=False)
        (out / "constraints.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
