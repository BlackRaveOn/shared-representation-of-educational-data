"""Equal-cost half-group summaries and exact masks for fixed event membership."""
import numpy as np

from . import adaptive as ad
from .smaller_side import expected

MASK_TAG = 1 << 31


def unpack(extra):
    """Return split and mask triples in key order, without the type bit."""
    rows = np.frombuffer(extra, ad.WORD).reshape(-1, 3).astype(np.int64)
    tagged = rows[:, 0] >= MASK_TAG
    rows[tagged, 0] -= MASK_TAG
    return rows[~tagged], rows[tagged]


def encode(data, layout, budget=10):
    """Allocate at most one 12-byte record per group by expected reads saved."""
    if layout not in ('parent', 'split', 'mask', 'hybrid') or not 0 <= budget <= 100:
        raise ValueError('Unknown layout or budget outside [0, 100]')
    if (np.any(data.group < 0) or np.any(data.group >= MASK_TAG)
            or np.any(data.event < 0) or np.any(data.event >= 2**32)):
        raise ValueError('Expected unsigned 31-bit group and 32-bit event identifiers')
    group = data.group.astype(np.int64, copy=False)
    event = data.event.astype(np.int64, copy=False)
    base = ad.totals(group, data.bit)
    raw = base.astype(ad.WORD).tobytes()
    capacity = int(len(base) * budget // 100)
    if layout == 'parent' or not capacity:
        return raw, b''

    gid, n, s = base.T
    cost = expected(n, s)
    records = np.zeros_like(base)
    records[:, 0] = gid
    scores = np.zeros_like(cost)
    if layout in ('split', 'hybrid'):
        order = np.lexsort((event, group))
        left = (n + 1) // 2
        start = np.cumsum(n) - n
        prefix = np.r_[0, np.cumsum(data.bit[order], dtype=np.int64)]
        counts = prefix[start + left] - prefix[start]
        records[:, 1] = event[order[start + left - 1]]
        records[:, 2] = counts
        scores = cost - expected(left, counts) - expected(n-left, s-counts)
    if layout in ('mask', 'hybrid'):
        # A collision-free mask avoids every lookup, so it wins even on ties.
        slot = event % 64
        addresses, freq = np.unique(64 * group + slot, return_counts=True)
        eligible = ~np.isin(gid, addresses[freq > 1] // 64)
        scores[eligible] = cost[eligible]
        words = np.zeros(len(base), dtype=np.uint64)
        bits = data.bit.astype(np.uint64) << slot.astype(np.uint64)
        np.bitwise_or.at(words, np.searchsorted(gid, group), bits)
        records[eligible, 0] |= MASK_TAG
        records[eligible, 1] = words[eligible] & np.uint64(0xffffffff)
        records[eligible, 2] = words[eligible] >> np.uint64(32)

    priority = np.lexsort((gid, -scores))
    selected = priority[scores[priority] > 0][:capacity]
    return raw, records[np.sort(selected)].astype(ad.WORD).tobytes()


def validate(data, corrected, payload):
    """Reconstruct counts and bits from corrected events without reselecting groups."""
    raw, extra = payload
    base = np.frombuffer(raw, ad.WORD).reshape(-1, 3)
    np.testing.assert_array_equal(base, ad.totals(data.group, corrected))
    keys = np.frombuffer(extra, ad.WORD).reshape(-1, 3)[:, 0] & (MASK_TAG - 1)
    assert np.all(keys[1:] > keys[:-1]) and np.isin(keys, base[:, 0]).all()
    splits, masks = unpack(extra)
    if len(splits):
        parents, limits, counts = splits.T
        take = np.isin(data.group, parents)
        at = np.searchsorted(parents, data.group[take])
        first = data.event[take] <= limits[at]
        sizes = np.bincount(at, minlength=len(splits))
        np.testing.assert_array_equal(np.bincount(at[first], minlength=len(splits)), (sizes+1)//2)
        assert np.all(sizes > 1)
        last = np.full(len(splits), -1, dtype=np.int64)
        np.maximum.at(last, at[first], data.event[take][first])
        np.testing.assert_array_equal(last, limits)
        summed = np.bincount(at[first], weights=corrected[take][first], minlength=len(splits))
        np.testing.assert_array_equal(summed, counts)
    if len(masks):
        take = np.isin(data.group, masks[:, 0])
        at = np.searchsorted(masks[:, 0], data.group[take])
        slot = data.event[take] % 64
        assert len(np.unique(64 * at + slot)) == len(at)
        bits = np.zeros((len(masks), 64), dtype=np.uint8)
        bits[at, slot] = corrected[take]
        packed = np.packbits(bits, axis=1, bitorder='little')
        np.testing.assert_array_equal(packed.view(ad.WORD), masks[:, 1:])
