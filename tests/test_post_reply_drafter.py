# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter


def test_post_reply_drafter_rpc_gates_eplb_and_lifetime(monkeypatch):
    def _n(*_a, **_k):
        return None

    def _s(names="", val=_n, **kw):
        return SimpleNamespace(**dict.fromkeys(names.split(), val), **kw)

    def _kv(names, *vals):
        return dict(zip(names.split(), vals, strict=True))

    b0 = _s("any_logprobs is_dummy_run is_mixed flush_prev", False).__dict__
    b0 |= _kv("total_tokens_num total_seqs_num num_spec_step req_ids", 1, 1, 0, [1])
    b0 |= _kv("next_token_ids cu_stream_fraction temperatures", None, 1.0, [0.0])
    b0 |= _kv("state_maintenance_ops required_channel", None, None)

    def _b(tag="b", pre=0, out=True):
        d = 1 - pre
        k1 = "tag total_seqs_num_prefill total_seqs_num_decode"
        k2 = "total_tokens_num_prefill total_tokens_num_decode"
        return SimpleNamespace(
            **b0, **_kv(k1, tag, pre, d), **_kv(k2, pre, d), produces_output=lambda: out
        )

    def _run(runner, rpcs, primary=True):
        out, w = [], ap.AsyncIOProc.__new__(ap.AsyncIOProc)
        ks = "_side_kv_error kv_output all_ranks_barrier label rank runners get_func"
        w.__dict__ |= _kv(ks, None, None, None, "w", 0, [runner], iter(rpcs).__next__)
        w.primary_output = (
            _s(send=lambda o: (out.append(o), ev.append("send"))) if primary else None
        )
        w.rpc_output = _s(send_multipart=lambda _: ev.append("rpc"))
        w._serialize_rpc_result = lambda _: [b"ok"]
        w._run_generic_rpc = lambda rn, f, a, kw, _: getattr(rn, f)(*a, **kw)
        w.busy_loop()
        return out

    with atom_without_aiter() as load:
        mr, ap = load("atom.model_engine.model_runner"), load(
            "atom.model_engine.async_proc"
        )
        eplb, i32, ev = load("atom.model_ops.eplb"), torch.int32, []
        pos, hid = torch.tensor([77], dtype=torch.int64), torch.tensor([[3.5, 4.5]])
        samp, idx = torch.tensor([42], dtype=i32), torch.tensor([5], dtype=i32)
        z1, z18 = torch.zeros(1, dtype=torch.int64), torch.zeros((1, 8))
        fc = _s(
            spec_decode_metadata=None, attn_metadata="md", context=_s(positions=pos)
        )
        cur_s = _s("wait_stream", wait_event=lambda _: ev.append("wait"))

        def _rec(n):
            if "post_reply" in n:
                ev.append("prof")
            return nullcontext()

        for k, v in _kv(
            "prepare_token_constraints constraint_errors sp_is_enabled pcp_is_enabled "
            "get_tp_group get_pcp_world_size get_kvconnector get_forward_context "
            "get_pp_group reset_forward_context defers_output SpecStatusQueue CpuGpuBuffer",
            _n,
            _n,
            lambda: 0,
            lambda: 0,
            lambda: _s(world_size=1),
            lambda: 1,
            lambda: None,
            lambda: fc,
            lambda: _s(world_size=1, is_last_rank=1),
            lambda: ev.append("rst"),
            lambda c, _: c.deferred,
            lambda *_: _s("send drain receive"),
            lambda n, **_: _s(gpu=torch.zeros(n, dtype=i32)),
        ).items():
            monkeypatch.setattr(mr, k, v)
        monkeypatch.setattr(mr, "record_function", _rec)
        monkeypatch.setattr(mr.TokenConstraints, "apply", _n)
        monkeypatch.setattr(mr.torch.cuda, "stream", lambda _: nullcontext())
        monkeypatch.setattr(mr.torch.cuda, "Stream", lambda *_: None)
        monkeypatch.setattr(mr.torch.cuda, "current_stream", lambda: cur_s)
        r_ns = (
            "_advance_forward_vars _gate_staging_reuse _mark_staging_h2d_enqueued "
            "_settle_target_pcp_split _finish_pp_aux _kv_after_forward _run_post_forward_state_stores"
        )
        r_base = (
            _s(r_ns).__dict__
            | _s(
                "eplb_manager _served _settle_outputs step_dp_sync attn_family", None
            ).__dict__
        )
        r_base |= _s(
            "_done_event _model_fwd_event forward_done_event", _s("record")
        ).__dict__
        r_base |= _kv(
            "spec_status_deferred _pp_last_async_out device _decode_streams attn_metadata_builder "
            "exit _commit_target_step run_model sampler run_lm_head prepare_model "
            "_record_forward_vars_event _record_kv_cache_ready",
            False,
            False,
            torch.device("cpu"),
            {1.0: cur_s},
            _s("commit_speculative_state publish_draft_state"),
            lambda: ev.append("x"),
            lambda *_: idx,
            lambda *_: hid,
            lambda *_, **__: samp,
            lambda *_: (None, z18),
            lambda _: (z1, pos, None, None, True, False),
            lambda: ev.append("fv"),
            lambda b: ev.append(f"kv:{b.tag}"),
        )

        def _wire(m=monkeypatch, cls=None, **opts):
            q, step, has_d = [], {"k": 0}, bool(opts.get("has_drafter", 1))
            d2h = _s("drain", send=lambda t: q.append(t.numpy().copy()) or "ev")
            d2h.receive = lambda: (ev.append("rx"), q.pop(0) if q else None)[1]
            m.setattr(mr, "D2HQueue", lambda *_: d2h)
            m.setattr(mr, "_kv_config_has_producer", lambda _: bool(opts.get("pd")))
            r = (cls or mr.ModelRunner).__new__(cls or mr.ModelRunner)
            cfg = _s(max_num_seqs=4, deferred=bool(opts.get("def_out", 1)))
            cfg.parallel_config = _s(data_parallel_size=2 if opts.get("dp") else 1)
            pool = (
                None if opts.get("no_pool") else _s(shares_blocks=bool(opts.get("sb")))
            )
            r.__dict__.update(r_base, config=cfg, _kv_pool_memory_provider=pool)
            r.profiler, r._final_chunk_ready = opts.get("p"), opts.get("fcr")
            tp = mr.tokenIDProcessor(r, 4, use_spec=has_d, num_spec_tokens=2)
            r.tokenID_processor = tp
            tp.input_ids.gpu[:] = torch.tensor([0, 91, 92, 93, 0], dtype=i32)
            tp.prev_rejected_num = tp.prev_bonus_num = np.zeros(1, np.int32)
            tp.prepare_sampled_ids = lambda b, *_a, **_k: (
                setattr(tp, "prev_req_ids", tp.prev_batch and tp.prev_batch.req_ids),
                setattr(tp, "prev_batch", b),
                ({1: (40 + step["k"],)}, None) if tp.prev_req_ids else ({}, None),
            )[-1]
            ring = [torch.zeros((2, 2), dtype=i32) for _ in range(2)]

            def _propose(**kw):
                v = (int(kw["target_token_ids"][0]), int(kw["target_positions"][0]))
                v += (int(kw["next_token_ids"][0]), int(kw["num_reject_tokens"][0]))
                assert v == (91, 77, 0 if step["k"] in (5, 6, 7) else 42, 0)
                assert (
                    torch.is_inference_mode_enabled()
                    and kw["target_hidden_states"] is hid
                )
                assert kw["last_token_indices"] is idx
                step["k"] += 1
                k = step["k"]
                ev.append(f"p:{k}")
                ring[k & 1][:1].copy_(torch.tensor([[k * 10 + 1, k * 10 + 2]]))
                return ring[k & 1][:1]

            if has_d:
                dr = _s("compute_draft_kv", propose=_propose, draft_tokens_per_seq=2)
                dr.draft_kv_duplicates_propose, dr.verify_scheduler = False, opts.get(
                    "vs"
                )
                dr.context_kv_only = bool(opts.get("ckv"))
                if not isinstance(dr, mr.Drafter):
                    m.setattr(mr, "Drafter", type(dr))
                r.drafter = dr
                r._bind_drafter_token_processor()
            r._ring = ring
            return r

        mon = _s(
            on_forward_start=lambda: ev.append("es"),
            on_forward_end=lambda *_: ev.append("ee"),
        )
        mgr = _s(
            live_metadata=object(), placements=[_s(monitor=mon)], decode_stats=False
        )
        mgr.on_forward_pass_end = lambda *_, **__: ev.append("ep")
        monkeypatch.setattr(eplb, "_MANAGER", mgr)
        monkeypatch.setenv("ATOM_POST_REPLY_DRAFTER", "1")
        r = _wire(p=object(), dp=True)
        assert r.tokenID_processor._draft_ids_buf.shape == (4, 2)
        r.profile_twice = lambda: [r.forward(_b("p0")), r.forward(_b("p1"))]
        p0, p1 = _run(
            r,
            [
                ("profile_twice", []),
                ("forward", [ap.RpcPayload("r1", (_b("g0"),))]),
                ("exit", []),
            ],
        )[0]
        assert p0.draft_token_ids.size == 0 and np.array_equal(
            p1.draft_token_ids, np.array([[11, 12]], np.int32)
        )
        e1 = "es p:1 rx rst fv kv:p0 ee ep es wait p:2 rx rst fv kv:p1 ee ep send"
        assert " ".join(ev) == f"{e1} es wait p:3 rx rst fv kv:g0 ee ep rpc x"
        r.tokenID_processor.prev_batch = r.tokenID_processor.prev_req_ids = None
        r.tokenID_processor.pre_num_decode_token_per_seq = 1
        ev.clear()
        s_out = _run(
            r, [("forward", [_b("s0")]), ("forward", [_b("s1")]), ("exit", [])]
        )
        assert s_out[0].draft_token_ids.size == 0 and np.array_equal(
            s_out[1].draft_token_ids, np.array([[41, 42]], np.int32)
        )
        assert r.tokenID_processor.pre_num_decode_token_per_seq == 3
        exp5 = torch.tensor([[51, 52]], dtype=i32)
        assert r.tokenID_processor.draft_token_ids.data_ptr() == r._ring[1].data_ptr()
        e2 = "es rx send prof wait p:4 rst fv kv:s0 ee ep"
        assert " ".join(ev) == f"{e2} es rx send prof wait p:5 rst fv kv:s1 ee ep x"
        copies, orig_copy = [], torch.Tensor.copy_

        def _spy_copy(self, other, *a, **kw):
            if self.data_ptr() == r.tokenID_processor._draft_ids_buf.data_ptr():
                copies.append(1)
            return orig_copy(self, other, *a, **kw)

        with monkeypatch.context() as mc:
            mc.setattr(torch.Tensor, "copy_", _spy_copy)
            r.forward(_b("m0", out=False))
            assert (
                r.tokenID_processor.draft_token_ids.data_ptr()
                == r.tokenID_processor._draft_ids_buf.data_ptr()
            )
            r.forward(_b("m1", out=False))
        assert copies == [1] and torch.equal(r.tokenID_processor.draft_token_ids, exp5)
        r.tokenID_processor.draft_token_ids = None
        r.forward(_b("m_nil", out=False))
        assert r.tokenID_processor.draft_token_ids is None
        r.tokenID_processor.draft_token_ids = r.tokenID_processor._draft_ids_buf[:1]
        assert _run(r, [("forward", [_b("t1")]), ("exit", [])], primary=False) == []
        reads, k_env, env_d = (
            [],
            "ATOM_POST_REPLY_DRAFTER",
            mr.envs.environment_variables,
        )
        orig, _ = env_d[k_env], ev.clear()
        with monkeypatch.context() as m:
            m.setenv(k_env, "0")
            m.setitem(env_d, k_env, lambda: reads.append(1) or orig())
            r_off = _wire(m)
            assert r_off.tokenID_processor._draft_ids_buf is None
            _run(r_off, [("forward", [_b("a")]), ("forward", [_b("b")]), ("exit", [])])
        assert reads == [1] and not r_off._post_reply_draft.eligible
        assert " ".join(ev[:8]) == "es p:1 rx rst fv kv:a ee ep"
        r_pre = _wire(no_pool=True)
        assert (
            r_pre.forward_step_rpc(_b("w"), None) is not None
            and r_pre._post_reply_draft is None
        )
        r_pre._kv_pool_memory_provider = _s(shares_blocks=True)
        r_pre.forward_step_rpc(_b("w2"), None)
        assert r_pre._post_reply_draft and not r_pre._post_reply_draft.eligible

        class _Sub(mr.ModelRunner):
            pass

        vs = _s("record_ell", ell_nonblocking=dict)
        for kw in (
            {"has_drafter": 0},
            {"ckv": 1},
            {"def_out": 0, "dp": 1},
            {"pd": 1},
            {"fcr": {}},
            {"sb": 1},
            {"vs": vs},
            {"cls": mr.RapidServeModelRunner},
            {"cls": _Sub},
        ):
            rg = _wire(**kw)
            assert rg.tokenID_processor._draft_ids_buf is None
            rg.forward_step_rpc(_b("g"), None)
            assert (
                not rg._post_reply_draft.eligible
                and rg._post_reply_draft.reply is mr._UNARMED
            )
        ec = "es rx send p:1 rst fv kv:d ee ep es wait p:2 rx rst fv kv:p ee ep send x"
        for conn in (_s("publish_prefill_chunks"), _s("record_kv_cache_ready")):
            monkeypatch.setattr(mr, "get_kvconnector", lambda c=conn: c)
            ev.clear()
            _run(
                _wire(),
                [("forward", [_b("d", 0)]), ("forward", [_b("p", 1)]), ("exit", [])],
            )
            assert " ".join(ev) == ec
        monkeypatch.setattr(mr, "get_kvconnector", lambda: None)
        ev.clear()
        rn, nested = _wire(), [1]
        real_run = rn.run_model
        rn.run_model = lambda ids, b: (
            nested and (nested.pop(), rn.forward(_b("n"))),
            real_run(ids, b),
        )[-1]
        _run(rn, [("forward", [_b("outer")]), ("exit", [])])
        assert (
            " ".join(ev)
            == "es es p:1 rx rst fv kv:n ee ep rx send wait p:2 rst fv kv:outer ee ep x"
        )
        rn.run_model = real_run
        ev.clear()
        with monkeypatch.context() as m:
            m.setattr(mr, "constraint_errors", lambda _: 1 / 0)
            with pytest.raises(ZeroDivisionError):
                _run(rn, [("forward", [_b("pb")])])
        st = rn._post_reply_draft
        assert (
            ev == ["es", "rx"] and st.reply is mr._UNARMED and st.draft_inputs is None
        )
        orig_es = mon.on_forward_start
        mon.on_forward_start = lambda: 1 / 0
        with pytest.raises(ZeroDivisionError):
            _run(rn, [("forward", [_b("eb")])])
        mon.on_forward_start = orig_es
        assert st.reply is mr._UNARMED
        ev.clear()
        rn.drafter.propose = lambda **_k: 1 / 0
        with pytest.raises(ZeroDivisionError):
            _run(rn, [("forward", [_b("db")])])
        assert ev == ["es", "rx", "send", "wait", "rst"] and st.reply is mr._UNARMED
