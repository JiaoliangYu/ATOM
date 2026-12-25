# SPDX-License-Identifier: MIT
"""The FP8 prefill key workspace and pass plan: host arithmetic, runnable
without AITER or a GPU. Packed bands: tests/models/deepseek_v41/test_indexer.py."""

import itertools

import numpy as np
import pytest
import torch

from atom.distributed.dcp_layout import dcp_local_index, dcp_owner_rank
from atom.model_ops.indexer.workspace import (
    ROW_ALIGN,
    ConcatKeyWorkspace,
    aligned_spans,
    band_offsets,
    concat_passes,
    dcp_gather_index,
)


@pytest.mark.parametrize("seed", range(4))
def test_key_workspace_holds_any_pass_and_never_grows(seed):
    """Views of held buffers, refused past capacity; under DCP8 (S=2) any pass
    within the key capacity fits the gathered buffer, shards padded."""
    ws = ConcatKeyWorkspace.for_config(1000, 24, 6, 2, torch.uint8, "cpu", 8, 2)
    held = ws.keys(ws.capacity)[0].data_ptr()
    assert all(ws.keys(n)[0].data_ptr() == held for n in range(8, ws.capacity, 64))
    with pytest.raises(ValueError, match="1025 keys exceed the 1024-key"):
        ws.keys(ws.capacity + 1)
    cuts = np.sort(np.random.default_rng(seed).integers(0, ws.capacity, 5))
    shards = -(-np.diff([0, *cuts, ws.capacity]) // 16) * 2
    assert ws.gathered(8 * int(shards.sum()))[1].dtype == torch.float32


@pytest.mark.parametrize("cuts", [[(0, 4)], [(0, 2), (2, 4)], [(0, 1), (1, 3), (3, 4)]])
def test_dcp_gathers_put_each_pass_of_shards_back_in_key_order(cuts):
    """Interleaved, padded shards (W=4, S=2): each pass's index takes its
    requests' keys out of their all-gather, every key once, in order."""
    world, interleave, lens = 4, 2, np.array([45, 17, 130, 3])
    g_cu = np.concatenate([[0], np.cumsum(lens)])
    cu_pad = np.concatenate([[0], np.cumsum(-(-lens // 8) * interleave)])
    for (first, end), g in zip(
        cuts, dcp_gather_index(cuts, g_cu, cu_pad, world, interleave)
    ):
        shards = np.full((world, g.local_total), -1)
        for r in range(first, end):
            pos = np.arange(lens[r])
            local = cu_pad[r] - cu_pad[first] + dcp_local_index(pos, world, interleave)
            shards[dcp_owner_rank(pos, world, interleave), local] = g_cu[r] + pos
        assert np.array_equal(g.local_cu, cu_pad[first : end + 1] - cu_pad[first])
        taken = shards.reshape(-1)[g.gather_index]
        assert np.array_equal(taken, np.arange(g_cu[first], g_cu[end]))


@pytest.mark.parametrize("world", [1, 2, 8])
@pytest.mark.parametrize("key_capacity", [10**6, 700, 300])
def test_passes_take_whole_requests_that_fit_split_over_every_rank(world, key_capacity):
    rows, keys, plane = [5, 0, 9, 3, 12], [300, 120, 260, 30, 290], 1024
    row_cu = np.array([0, *itertools.accumulate(rows)])
    key_cu = np.array([0, *itertools.accumulate(keys)])
    ends = np.concatenate([np.arange(k - r, k) + 1 for r, k in zip(rows, keys)])
    offsets = [np.full(row_cu[-1], -1, np.int32) for _ in range(world)]
    plans = [
        concat_passes(
            row_cu, key_cu, ends, offsets[rank], key_capacity, plane, rank, world
        )
        for rank in range(world)
    ]
    passes = plans[0]
    assert passes[0].first == 0 and passes[-1].end == len(keys)
    for p, nxt in zip(passes, [*passes[1:], None]):
        assert p.keys == key_cu[p.end] - key_cu[p.first] <= key_capacity
        assert p.key_base == key_cu[p.first] and p.row_base == row_cu[p.first]
        # the next request would not have fit
        assert nxt is None or key_cu[p.end + 1] - key_cu[p.first] > key_capacity
    for index, p in enumerate(passes):
        shares = [plan[index] for plan in plans]
        assert all(s[:6] == p[:6] and s.hi - s.lo <= p.stride for s in shares)
        covered = [row for s in shares for row in range(s.lo, s.hi)]
        assert covered == list(range(row_cu[p.first], row_cu[p.end]))
    for plan, rank_offsets in zip(plans, offsets):
        for p in plan:
            assert [r for b in p.bands for r in range(*b)] == list(range(p.lo, p.hi))
            for first, end in p.bands:
                spans = aligned_spans(ends[first:end].astype(np.int64))
                within = rank_offsets[first:end]
                assert np.array_equal(within, np.cumsum(spans) - spans)
                assert spans.sum() <= plane


def test_passes_refuse_a_request_past_the_key_workspace():
    cu, ends = np.array([0, 1, 2]), np.array([10, 400], np.int32)
    with pytest.raises(ValueError, match="request 1's 400 keys"):
        concat_passes(
            cu, np.array([0, 10, 410]), ends, np.zeros(2, np.int32), 300, 4096
        )


def _reference_band_offsets(visible, capacity, out):
    spans = (visible.astype(np.int64) + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
    if spans.size and int(spans.max()) > capacity:
        raise ValueError(
            f"a {int(spans.max())}-element row exceeds the {capacity}-element "
            "packed logits buffer"
        )
    ends = np.cumsum(spans)
    bands, first, base = [], 0, 0
    while first < len(spans):
        end = int(np.searchsorted(ends, base + capacity, side="right"))
        out[first:end] = ends[first:end] - spans[first:end] - base
        bands.append((first, end))
        base, first = int(ends[end - 1]), end
    return tuple(bands)


def _assert_band_offsets_match_reference(visible, capacity, *, out_pad=0):
    n = len(visible)
    sentinel = -777
    out_fast = np.full(n + out_pad, sentinel, dtype=np.int32)
    out_ref = np.full(n + out_pad, sentinel, dtype=np.int32)
    bands_fast = band_offsets(visible, capacity, out_fast)
    bands_ref = _reference_band_offsets(visible, capacity, out_ref)
    assert bands_fast == bands_ref
    assert np.array_equal(out_fast, out_ref)
    if out_pad:
        assert np.all(out_fast[n:] == sentinel)


def test_aligned_spans_exact_boundaries():
    vals = [0, 1, 2, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 131071, 131072]
    for v in vals:
        assert aligned_spans(v) == (v + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
    for dtype in (np.int32, np.int64):
        arr = np.asarray(vals, dtype=dtype)
        expected = (arr + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
        assert np.array_equal(aligned_spans(arr), expected)


def test_band_offsets_fast_path_boundaries_and_zeros():
    _assert_band_offsets_match_reference(np.empty(0, dtype=np.int32), 1024)
    _assert_band_offsets_match_reference(np.empty(0, dtype=np.int32), 0)
    _assert_band_offsets_match_reference(np.array([0], dtype=np.int32), 0)
    _assert_band_offsets_match_reference(np.array([1], dtype=np.int32), 64)
    _assert_band_offsets_match_reference(np.array([64], dtype=np.int32), 64)
    _assert_band_offsets_match_reference(
        np.array([64], dtype=np.int32), 128, out_pad=16
    )
    # Exact 1-band vs 2-band capacity boundary.
    vis = np.array([1, 64, 33, 60], dtype=np.int32)
    out = np.empty(4, dtype=np.int32)
    assert band_offsets(vis, 256, out) == ((0, 4),)
    for cap in (256, 255, 192):
        _assert_band_offsets_match_reference(vis, cap, out_pad=8)
    vis_over = np.array([64, 64, 64, 64, 1], dtype=np.int32)
    for cap in (256, 320):
        _assert_band_offsets_match_reference(vis_over, cap, out_pad=4)
    # Zero and interleaved padding rows across 1-band and multi-band capacities.
    _assert_band_offsets_match_reference(np.zeros(16, dtype=np.int32), 0)
    _assert_band_offsets_match_reference(np.zeros(16, dtype=np.int32), 64)
    vis_pad = np.array([0, 64, 0, 0, 128, 0, 65, 0, 0], dtype=np.int32)
    for cap in (128, 192, 256, 320, 1024):
        _assert_band_offsets_match_reference(vis_pad, cap, out_pad=5)


def test_band_offsets_random_shapes_and_capacities():
    rng = np.random.default_rng(42)
    for _ in range(80):
        n = int(rng.integers(1, 300))
        vis = rng.integers(0, 2048, size=n, dtype=np.int32)
        vis[rng.random(n) < 0.2] = 0
        spans = (vis.astype(np.int64) + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN
        max_span, total = int(spans.max()), int(spans.sum())
        for cap in (
            total,
            max(total + ROW_ALIGN, max_span),
            max(total - 1, max_span),
            max(max_span, total // 3),
            max_span,
        ):
            _assert_band_offsets_match_reference(vis, cap, out_pad=7)


def test_band_offsets_refuses_row_exceeding_capacity():
    out = np.empty(4, dtype=np.int32)
    with pytest.raises(ValueError, match="128-element row exceeds the 64"):
        band_offsets(np.array([65], dtype=np.int32), 64, out)
    with pytest.raises(ValueError, match="192-element row exceeds the 128"):
        band_offsets(np.array([10, 130, 5], dtype=np.int32), 128, out)
