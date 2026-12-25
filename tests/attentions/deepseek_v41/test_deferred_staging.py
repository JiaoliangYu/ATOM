# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Single-pass deferred staging and settle for DeepSeek-V4.1 speculative decode."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
from atom.utils.h2d import PublicationOwner
from tests.attentions.deepseek_v41.helpers import (
    PagedRequest,
    metadata_buffers,
    prepare_step,
    stage_query_layout,
)

BUILDER_RATIOS = (1, 2)
ALL_RATIOS = (1, 2, 4, 8, 128)


@pytest.fixture(scope="module", autouse=True)
def backend_imports():
    with atom_without_aiter():
        yield


class _SpecProcessor:
    """Minimal tokenID_processor tracking deferred speculative status."""

    def __init__(self, rejected, *, spec_status_owed: bool):
        self._rejected = np.asarray(rejected, dtype=np.int32)
        self.spec_status_owed = spec_status_owed
        self.taken = 0

    def verify_ctx_lens(self, span_heads):
        return span_heads if self.spec_status_owed else span_heads - self._rejected

    def take_deferred_spec_status(self):
        self.taken += 1
        self.spec_status_owed = False


def _make_builder(
    monkeypatch,
    processor,
    *,
    max_bs=4,
    max_q_len=6,
    blocks=8,
    pages=8,
    grouped=True,
    service=None,
):
    from atom.model_ops.attentions.deepseek_v41 import backend as backend_mod
    from atom.model_ops.attentions.deepseek_v41 import metadata as metadata_mod
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.deepseek_v41.score_planner import ScorePlanner
    from atom.model_ops.deepseek_v41.score_workspace import ScoreWorkspace

    max_tokens = max_bs * max_q_len
    geo = V41PoolGeometry(
        layers=len(BUILDER_RATIOS),
        owners=tuple((layer, ratio) for layer, ratio in enumerate(BUILDER_RATIOS)),
        block_size=128,
        window_size=16,
        head_dim=32,
        index_dim=128,
        kv_dtype="fp8",
        speculative_tokens=max_q_len - 1,
        layer_ratios=BUILDER_RATIOS,
        index_fp4=True,
        index_block_rows=8,
    )
    buffers = metadata_buffers(max_bs, max_tokens, blocks, "cpu", geo)
    buffers["positions"].publication_group = "v41_step"

    builder = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
    builder.geometry, builder.device, builder.block_size = geo, "cpu", geo.block_size
    builder.max_bs, builder.max_num_batched_tokens, builder.block_table_cols = (
        max_bs,
        max_tokens,
        blocks,
    )
    builder._prefill_window_fusion = False
    builder._prefill_window_staging = None
    builder._decoder_replays = False
    builder._unsettled = None
    builder.step_planners = ()
    builder.engram = None
    builder.decode_round = (
        None
        if service is None
        else SimpleNamespace(
            service=lambda *args, **kwargs: service,
            laid_out=lambda md: None,
        )
    )
    builder.score_workspace = ScoreWorkspace(
        geo, max_tokens, blocks, "cpu", pages=pages
    )
    builder.cache = PagedAttentionCache(
        geo,
        pages,
        max_bs,
        "cpu",
        max_tokens=max_tokens,
        workspace=builder.score_workspace,
    )
    builder.model_runner = SimpleNamespace(
        forward_vars=buffers,
        config=SimpleNamespace(enable_tbo=False),
        spec_status_deferred=False,
        tokenID_processor=processor,
        h2d_groups=None,
    )
    planner = ScorePlanner(builder.score_workspace, BUILDER_RATIOS, max_tokens)
    builder.add_step_planner(planner)

    counts = {
        "stage_positions": 0,
        "compress_plans": 0,
        "planner": 0,
        "publish": 0,
    }

    real_stage_positions = metadata_mod.stage_positions

    def counting_stage_positions(*args, **kwargs):
        counts["stage_positions"] += 1
        return real_stage_positions(*args, **kwargs)

    monkeypatch.setattr(metadata_mod, "stage_positions", counting_stage_positions)
    monkeypatch.setattr(backend_mod, "stage_positions", counting_stage_positions)

    real_build_plans = builder._build_compress_plans

    def counting_build_plans(*args, **kwargs):
        counts["compress_plans"] += 1
        return real_build_plans(*args, **kwargs)

    monkeypatch.setattr(builder, "_build_compress_plans", counting_build_plans)

    real_planner_call = planner.__call__

    def counting_planner(*args, **kwargs):
        counts["planner"] += 1
        return real_planner_call(*args, **kwargs)

    builder.step_planners = (counting_planner,)

    owner = group = None
    if grouped:
        owner = PublicationOwner("cpu")
        member_names = builder.h2d_group_members()["step_metadata"]
        members = tuple(owner.bind(buffers[name], name) for name in member_names)
        group = owner.group("step_metadata", members)
        builder.model_runner.h2d_groups = {"step_metadata": group}

        real_publish = group.publish

        def counting_publish(*args, **kwargs):
            counts["publish"] += 1
            return real_publish(*args, **kwargs)

        monkeypatch.setattr(group, "publish", counting_publish)

    return builder, owner, buffers, counts


def _run_decode(
    monkeypatch,
    initial_heads,
    rejected,
    *,
    spec_status_owed: bool,
    grouped: bool = True,
    is_dummy: bool = False,
    service=None,
):
    max_bs, max_q_len = 4, 6
    running_tokens = max_bs * max_q_len
    processor = _SpecProcessor(rejected, spec_status_owed=spec_status_owed)
    builder, owner, buffers, counts = _make_builder(
        monkeypatch,
        processor,
        max_bs=max_bs,
        max_q_len=max_q_len,
        grouped=grouped,
        service=service,
    )
    count = len(initial_heads)
    lengths = (max_q_len,) * count
    if owner is not None:
        owner.begin()
    stage_query_layout(builder, lengths, max_bs, running_tokens)
    batch = SimpleNamespace(
        is_dummy_run=is_dummy,
        is_final_chunk=None,
        replaying={},
        multimodal_data={},
        state_slots_committed=[] if is_dummy else list(range(count)),
        req_ids=(-1,) * count if is_dummy else tuple(range(count)),
        num_scheduled_tokens=lengths,
        num_spec_step=max_q_len - 1,
        context_lens=tuple(head + max_q_len for head in initial_heads),
        block_tables=(tuple(range(6)),) * count,
        total_seqs_num=count,
        total_tokens_num=count * max_q_len,
    )
    metadata, positions = builder.prepare_decode(
        batch, max_bs, running_tokens, max_q_len
    )
    pre_settle = dict(counts)
    if spec_status_owed:
        builder.take_spec_status(processor)
    if owner is not None:
        owner.finish()
    return metadata, positions, buffers, counts, pre_settle


def _assert_visible_matches_positions(step, ratios):
    for ratio in ratios:
        expected = ((step.positions + 1) // ratio).to(torch.int32)
        assert torch.equal(step.visible[ratio], expected), (
            f"visible[{ratio}] mismatch: got {step.visible[ratio].tolist()}, "
            f"expected {expected.tolist()}"
        )


def _assert_steps_match(actual, reference):
    md_a, bufs_a = actual
    md_b, bufs_b = reference
    step_a, step_b = md_a.step, md_b.step
    assert md_a.max_seqlen_k == md_b.max_seqlen_k
    assert step_a.requests == step_b.requests
    assert np.array_equal(step_a.request_positions, step_b.request_positions)
    assert torch.equal(step_a.positions, step_b.positions)
    for ratio in BUILDER_RATIOS:
        assert torch.equal(step_a.visible[ratio], step_b.visible[ratio])
    assert step_a.planned_host == step_b.planned_host
    assert set(step_a.planned) == set(step_b.planned)
    for name in step_a.planned:
        assert torch.equal(step_a.planned[name], step_b.planned[name])
    assert set(step_a.plans) == set(step_b.plans)
    for ratio in step_a.plans:
        pa, pb = step_a.plans[ratio], step_b.plans[ratio]
        assert pa.num_compress == pb.num_compress
        assert pa.num_write == pb.num_write
        assert torch.equal(pa.compress_plan_gpu, pb.compress_plan_gpu)
        assert torch.equal(pa.write_plan_gpu, pb.write_plan_gpu)
        assert torch.equal(pa.key_rope_positions_gpu, pb.key_rope_positions_gpu)
    for name, buf in bufs_a.items():
        assert torch.equal(buf.gpu, bufs_b[name].gpu), f"buffer mismatch: {name}"


@pytest.mark.parametrize(
    "initial_heads,rejected",
    [
        ([130, 261, 519], [3, 1, 5]),  # moved step: rejections > 0
        ([130, 261, 519], [0, 0, 0]),  # unmoved step: zero rejections
    ],
    ids=["moved", "unmoved"],
)
def test_prepare_decode_defers_staging_until_take_spec_status(
    monkeypatch, initial_heads, rejected
):
    """Speculative decode with owed status defers positions, visibility,
    planner tables, and compress plans out of `prepare_decode` and builds them
    once in `take_spec_status` whether requests moved or not."""
    final_heads = [h - r for h, r in zip(initial_heads, rejected)]
    md, positions, bufs, counts, pre = _run_decode(
        monkeypatch, initial_heads, rejected, spec_status_owed=True
    )
    assert pre == {
        "stage_positions": 0,
        "compress_plans": 0,
        "planner": 0,
        "publish": 0,
    }
    assert counts == {
        "stage_positions": 1,
        "compress_plans": 1,
        "planner": 1,
        "publish": 1,
    }
    assert positions is md.step.positions
    assert md.step.request_positions.tolist() == final_heads
    _assert_visible_matches_positions(md.step, BUILDER_RATIOS)

    ref_md, _, ref_bufs, ref_counts, _ = _run_decode(
        monkeypatch, final_heads, [0] * len(final_heads), spec_status_owed=False
    )
    assert ref_counts == {
        "stage_positions": 1,
        "compress_plans": 1,
        "planner": 1,
        "publish": 1,
    }
    _assert_steps_match((md, bufs), (ref_md, ref_bufs))


def test_lean_decode_defers_positions_and_skips_plans_and_planners(monkeypatch):
    from atom.utils.forward_context import RoundService

    md, _, _, counts, pre = _run_decode(
        monkeypatch,
        [130, 261],
        [2, 0],
        spec_status_owed=True,
        service=RoundService.LEAN,
    )
    assert pre == {
        "stage_positions": 0,
        "compress_plans": 0,
        "planner": 0,
        "publish": 0,
    }
    assert counts == {
        "stage_positions": 1,
        "compress_plans": 0,
        "planner": 0,
        "publish": 1,
    }
    assert md.step.plans == {}
    assert md.step.planned == {}
    assert md.step.request_positions.tolist() == [128, 261]
    _assert_visible_matches_positions(md.step, BUILDER_RATIOS)


def test_dummy_and_ungrouped_decode_keep_eager_staging(monkeypatch):
    # Dummy run: eager in `prepare_decode`, `_settle_heads` leaves it alone.
    md, _, _, counts, pre = _run_decode(
        monkeypatch, [130, 261], [3, 1], spec_status_owed=True, is_dummy=True
    )
    assert pre == {
        "stage_positions": 1,
        "compress_plans": 1,
        "planner": 1,
        "publish": 0,
    }
    assert counts == {
        "stage_positions": 1,
        "compress_plans": 1,
        "planner": 1,
        "publish": 1,
    }
    assert md.step.request_positions.tolist() == [130, 261]
    _assert_visible_matches_positions(md.step, BUILDER_RATIOS)

    # Ungrouped caller (`h2d_groups=None`): eager staging, no defer_positions error.
    md_u, _, _, counts_u, pre_u = _run_decode(
        monkeypatch, [130, 261], [0, 0], spec_status_owed=True, grouped=False
    )
    assert pre_u["stage_positions"] == 1
    assert counts_u["stage_positions"] == 1
    assert counts_u["publish"] == 0
    _assert_visible_matches_positions(md_u.step, BUILDER_RATIOS)


def test_stage_positions_visible_across_ratios_1_2_4_8_128():
    """Published `visible[ratio]` equals `(positions + 1) // ratio` for ratio=1
    (floor_divide skipped) and every larger ratio (2, 4, 8, 128), including
    boundary positions and zero-position padding rows."""
    requests = (
        PagedRequest(0, 0, 0, 5, 0, (0,)),
        PagedRequest(1, 126, 5, 4, 1, (0, 1)),
        PagedRequest(2, 255, 9, 4, 2, (0, 1, 2)),
    )
    step = prepare_step(
        requests,
        torch.device("cpu"),
        running_bs=4,
        running_tokens=16,
        ratios=ALL_RATIOS,
    )
    _assert_visible_matches_positions(step, ALL_RATIOS)


def test_defer_positions_requires_publication_group():
    from atom.model_ops.attentions.deepseek_v41.metadata import (
        RequestSpan,
        prepare_batch_step,
    )

    with pytest.raises(
        ValueError, match="defer_positions requires a publication_group"
    ):
        prepare_batch_step(
            (RequestSpan(0, 16, 0, 1, 0),),
            torch.device("cpu"),
            block_tables=[np.arange(4, dtype=np.int32)],
            publication_group=None,
            defer_positions=True,
        )
