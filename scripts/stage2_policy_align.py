"""Stage 2 Policy Action / Top-1 / KL Parity harness (s12 -> s96 -> s256 -> s1000 -> s6000).

Replays frozen C# v2.2 shards against in-process `rust_host.Server` (`reset_flags=134216475`),
tokenizes 100% of C# and Rust frames in CPU workers with active `CycleBan`, and runs paired
same-batch GPU inference (`bf16` + `fp32`) on:
  - 100% of non-identical `(Sample, perm, CycleBan)` steps (`Bucket B`), and
  - a deterministic stratified audit sample of bit-for-bit identical steps (`Bucket A`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import heapq
import json
import multiprocessing
import os
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_SPIRENET_PY = os.environ.get("SPIRENET_PY") or str(Path(os.environ.get("SPIRENET_DIR", "spirenet")) / "py")
if Path(_SPIRENET_PY).is_dir() and _SPIRENET_PY not in sys.path:
    sys.path.insert(0, _SPIRENET_PY)

import host_lockstep as hl
import rust_host as rh
import v22_shard_align as va

from spire import schema as S
from spire.cycle import CycleBan
from spire.proto import ResetCmd, StepCmd, parse_frame
from spire.removal import load_rule
from spire.tokenize import Sample, Tokenizer

STAGE2_LADDER_DIR = Path(__file__).resolve().parent.parent / "reports/stage2_ladder"
_SAMPLE_SLOTS = ("counts", "types", "raw", "rel", "edges", "cond", "history", "ban_cards")

_WORKER_ASSETS: rh.Assets | None = None
_WORKER_TOK: dict[str, Tokenizer] = {}
_WORKER_REM: dict[str, Any] = {}


def make_cb(tok: Tokenizer, removal: Any) -> CycleBan:
    return CycleBan(
        tok.vocab,
        commit_select=tok.config.commit_select,
        removal=removal,
        mode=tok.config.rules_mode,
        mask_dominated_potion_discard=tok.config.mask_dominated_potion_discard,
        mask_reward_relic_before_card=tok.config.mask_reward_relic_before_card,
    )


def samples_equal(sc: Sample, sr: Sample) -> tuple[bool, str]:
    """Checks exact equality of every array and tuple slot on two Samples."""
    for slot in _SAMPLE_SLOTS:
        vc = getattr(sc, slot)
        vr = getattr(sr, slot)
        if slot == "counts":
            if vc != vr:
                return False, slot
        elif slot == "ban_cards":
            if vc is None and vr is None:
                continue
            if (vc is None) != (vr is None):
                return False, slot
            if vc.shape != vr.shape or not np.array_equal(vc, vr):
                return False, slot
        else:
            if vc.shape != vr.shape or not np.array_equal(vc, vr):
                return False, slot
    return True, ""


def clone_sample(s: Sample) -> Sample:
    return Sample(
        s.types.copy(),
        s.raw.copy(),
        s.rel.copy(),
        s.edges.copy(),
        s.cond.copy(),
        s.counts,
        s.history.copy(),
        None if s.ban_cards is None else s.ban_cards.copy(),
    )


def _audit_hash(role: str, seed: str, step: int) -> int:
    return int.from_bytes(
        hashlib.blake2b(f"{role}:{seed}:{step}".encode("utf-8"), digest_size=4).digest(),
        "little",
    )


def _init_stage2_worker(vocab_path: str, catalog_path: str, tok_configs: dict[str, Any]) -> None:
    global _WORKER_ASSETS, _WORKER_TOK, _WORKER_REM
    _WORKER_ASSETS = rh.Assets(vocab_path, catalog_path)
    _WORKER_TOK = {}
    _WORKER_REM = {}
    for role, cfg in tok_configs.items():
        tok = Tokenizer(_WORKER_ASSETS.vocab, cfg)
        rem = load_rule(_WORKER_ASSETS.vocab, cfg.removal_ratings) if (cfg.removal_rule and cfg.removal_ratings) else None
        _WORKER_TOK[role] = tok
        _WORKER_REM[role] = rem


def run_episode_stage2_cpu(
    role: str,
    meta: dict[str, Any],
    rflags: int,
    raw_steps: list[tuple[bytes, int, int, bytes]],
    assets: rh.Assets,
    tok: Tokenizer,
    removal: Any,
    max_steps: int,
    audit_per_role: int,
    role_ep_count: int,
) -> dict[str, Any]:
    """Replays one C# shard episode in Rust and tokenizes 100% of C# and Rust frames."""
    voc = assets.vocab
    srv = rh.Server(assets, max_decisions=2000, turn_cap=500)
    cid = voc.id("character", role)
    snum = hl.seed_to_num(meta["seed"])
    raw_r = next(srv.replies(ResetCmd(characters=(cid,), ascension=10, seed=snum, flags=rflags)))
    f_r = parse_frame(raw_r)

    diff_counts: Counter[tuple[str, str]] = Counter()
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]] = {}
    proto_errs: list[str] = []
    divergence = None
    prev_action_desc = "<RESET>"
    zero_diff_steps = 0
    steps = 0
    floor_reached = 0

    ep_f_c: list[Any] = []
    ep_f_r: list[Any] = []
    ep_meta: list[tuple[int, int, str, int, bytes, dict[int, int], set[tuple[str, str]], str, list[str], list[str]]] = []

    limit = len(raw_steps) if max_steps <= 0 else min(len(raw_steps), max_steps)
    for st in range(limit):
        rf, act_c, _n_act, lb = raw_steps[st]
        f_c = parse_frame(rf)
        fl_c = int(f_c.glob[S.G.TOTAL_FLOOR])
        kind_c = S.Kind(int(f_c.glob[S.G.KIND])).name
        floor_reached = max(floor_reached, fl_c)
        ctx = {"role": role, "seed": meta["seed"], "step": st, "floor": fl_c, "kind": kind_c}

        if len(proto_errs) < 5:
            proto_errs.extend(va.check_rs_proto(f_r, ctx))

        if f_r.is_terminal:
            divergence = {
                **ctx,
                "type": "EARLY_TERMINAL",
                "act_index": int(f_c.glob[S.G.ACT_INDEX]),
                "encounter": va._encounter_desc(f_c, voc),
                "prev_action": prev_action_desc,
                "details": {"rs_result": int(f_r.result), "cs_win": meta["win"]},
            }
            break

        state_err = hl.check_state_parity(f_c, f_r, voc)
        if state_err:
            divergence = {
                **ctx,
                "type": "STATE_DIVERGENCE",
                "act_index": int(f_c.glob[S.G.ACT_INDEX]),
                "encounter": va._encounter_desc(f_c, voc),
                "prev_action": prev_action_desc,
                "details": {
                    k: [list(v[0]) if isinstance(v[0], list) else v[0], list(v[1]) if isinstance(v[1], list) else v[1]]
                    for k, v in state_err.items()
                },
            }
            break

        ex_c, rl_c, d_c = hl.build_action_keys(f_c, voc)
        ex_r, rl_r, d_r = hl.build_action_keys(f_r, voc)
        m_cr = hl.match_actions((ex_c, rl_c), (ex_r, rl_r))
        if len(m_cr) != len(ex_c) or len(ex_r) != len(ex_c) or act_c not in m_cr:
            divergence = {
                **ctx,
                "type": "ACTION_SET_MISMATCH",
                "act_index": int(f_c.glob[S.G.ACT_INDEX]),
                "encounter": va._encounter_desc(f_c, voc),
                "prev_action": prev_action_desc,
                "details": {
                    "cs_pick": d_c[act_c] if 0 <= act_c < len(d_c) else str(act_c),
                    "cs_only": [d_c[i] for i in range(len(d_c)) if i not in m_cr][:12],
                    "rs_only": [d_r[j] for j in range(len(d_r)) if j not in set(m_cr.values())][:12],
                },
            }
            break

        sk = va.diff_all_v22(f_c, f_r, diff_counts, diff_examples, ctx)
        steps += 1
        if not sk:
            zero_diff_steps += 1

        cs_act_desc = d_c[act_c] if 0 <= act_c < len(d_c) else str(act_c)
        ep_f_c.append(f_c)
        ep_f_r.append(f_r)
        ep_meta.append((st, fl_c, kind_c, act_c, lb, m_cr, sk, cs_act_desc, d_c, d_r))

        prev_action_desc = cs_act_desc
        raw_r = next(srv.replies(StepCmd(step_id=srv.step_id, action_index=m_cr[act_c])))
        f_r = parse_frame(raw_r)

    if divergence is None and limit == len(raw_steps):
        want_res = 1 if meta["win"] else 2
        if not f_r.is_terminal:
            divergence = {
                "role": role,
                "seed": meta["seed"],
                "step": limit,
                "floor": floor_reached,
                "act_index": -1,
                "kind": "END",
                "encounter": "",
                "prev_action": prev_action_desc,
                "type": "LATE_TERMINAL",
                "details": {"rs_terminal": False, "cs_win": meta["win"]},
            }
        elif int(f_r.result) != want_res:
            divergence = {
                "role": role,
                "seed": meta["seed"],
                "step": limit,
                "floor": floor_reached,
                "act_index": -1,
                "kind": "END",
                "encounter": "",
                "prev_action": prev_action_desc,
                "type": "TERMINAL_RESULT_MISMATCH",
                "details": {"rs_result": int(f_r.result), "cs_win": meta["win"]},
            }

    unplayed_scored_tail_steps = sum(1 for _, _, na, _ in raw_steps[steps:] if na > 1)

    all_sample_eq = 0
    all_perm_id = 0
    all_cb_cr_eq = 0
    scored_steps = 0
    eq_scored_steps = 0
    cb_cs_sh_mismatch = 0
    cb_record_guard_c = 0
    cb_record_guard_r = 0
    cb_sh_mismatch_examples: list[dict[str, Any]] = []
    kind_total: Counter[str] = Counter()
    kind_eq: Counter[str] = Counter()
    bucket_b_items: list[dict[str, Any]] = []
    audit_candidates: list[tuple[int, int]] = []  # (hval, idx)

    if steps > 0:
        sc_list = tok.encode_batch(ep_f_c, sort=False).samples(copy=False)
        sr_list = tok.encode_batch(ep_f_r, sort=False).samples(copy=False)
        cb_c = make_cb(tok, removal)
        cb_r = make_cb(tok, removal)
        ep_audit_cap = -1 if audit_per_role < 0 else (0 if audit_per_role == 0 else max(1, audit_per_role // max(1, role_ep_count) + 3))
        seed = meta["seed"]

        for idx in range(steps):
            f_c = ep_f_c[idx]
            f_r = ep_f_r[idx]
            sc = sc_list[idx]
            sr = sr_list[idx]
            st, fl_c, kind_c, act_c, lb, m_cr, sk, cs_act_desc, d_c, d_r = ep_meta[idx]

            cb_c.observe(f_c, sc)
            cb_r.observe(f_r, sr)

            if lb:
                z_sh, _ = va._shard_logp(lb)
                sh_bans = set(np.flatnonzero(np.isneginf(z_sh)).tolist())
                if sh_bans != set(cb_c.active_bans):
                    cb_cs_sh_mismatch += 1
                    if len(cb_sh_mismatch_examples) < 3:
                        cb_sh_mismatch_examples.append({
                            "role": role,
                            "seed": seed,
                            "step": st,
                            "kind": kind_c,
                            "sh_bans": sorted(sh_bans),
                            "cb_bans": sorted(cb_c.active_bans),
                        })

            cb_cr_eq = {m_cr[i] for i in cb_c.active_bans} == set(cb_r.active_bans)
            perm_id = all(m_cr[i] == i for i in range(len(m_cr)))
            is_eq, diff_field = samples_equal(sc, sr)

            if act_c in cb_c.active_bans:
                cb_record_guard_c += 1
                cb_c.observed = None
            else:
                cb_c.record(f_c, act_c)

            act_r_forced = m_cr[act_c]
            if act_r_forced in cb_r.active_bans:
                cb_record_guard_r += 1
                cb_r.observed = None
            else:
                cb_r.record(f_r, act_r_forced)

            all_sample_eq += int(is_eq)
            all_perm_id += int(perm_id)
            all_cb_cr_eq += int(cb_cr_eq)

            if f_c.n_actions > 1:
                scored_steps += 1
                kind_total[kind_c] += 1
                if is_eq and perm_id and cb_cr_eq:
                    eq_scored_steps += 1
                    kind_eq[kind_c] += 1
                    if ep_audit_cap != 0:
                        audit_candidates.append((_audit_hash(role, seed, st), idx))
                else:
                    bucket_b_items.append({
                        "sc": clone_sample(sc),
                        "sr": clone_sample(sr),
                        "nac": int(f_c.n_actions),
                        "nar": int(f_r.n_actions),
                        "lb": lb,
                        "act_c": int(act_c),
                        "m_cr": m_cr,
                        "seed": seed,
                        "step": int(st),
                        "floor": int(fl_c),
                        "kind": kind_c,
                        "sk": list(sk),
                        "cs_act_desc": cs_act_desc,
                        "d_c": d_c,
                        "d_r": d_r,
                        "diff_field": diff_field,
                        "cb_cr_eq": cb_cr_eq,
                        "perm_id": perm_id,
                    })

        audit_items: list[dict[str, Any]] = []
        if ep_audit_cap < 0:
            selected_audit = audit_candidates
        elif ep_audit_cap > 0 and audit_candidates:
            selected_audit = heapq.nsmallest(ep_audit_cap, audit_candidates, key=lambda x: x[0])
        else:
            selected_audit = []

        for hval, idx in selected_audit:
            f_c = ep_f_c[idx]
            f_r = ep_f_r[idx]
            st, fl_c, kind_c, act_c, lb, m_cr, sk, cs_act_desc, d_c, d_r = ep_meta[idx]
            audit_items.append({
                "hval": hval,
                "sc": clone_sample(sc_list[idx]),
                "sr": clone_sample(sr_list[idx]),
                "nac": int(f_c.n_actions),
                "nar": int(f_r.n_actions),
                "lb": lb,
                "act_c": int(act_c),
                "m_cr": m_cr,
                "seed": seed,
                "step": int(st),
                "floor": int(fl_c),
                "kind": kind_c,
                "sk": list(sk),
                "cs_act_desc": cs_act_desc,
                "d_c": d_c,
                "d_r": d_r,
                "diff_field": "",
                "cb_cr_eq": True,
                "perm_id": True,
            })
    else:
        audit_items = []

    return {
        "role": role,
        "seed": meta["seed"],
        "steps": steps,
        "shard_steps": len(raw_steps),
        "floor_reached": floor_reached,
        "zero_div": divergence is None,
        "divergence": divergence,
        "proto_errs": proto_errs,
        "zero_diff_steps": zero_diff_steps,
        "diff_counts": diff_counts,
        "diff_examples": diff_examples,
        "scored_steps": scored_steps,
        "unplayed_scored_tail_steps": unplayed_scored_tail_steps,
        "eq_scored_steps": eq_scored_steps,
        "all_sample_eq": all_sample_eq,
        "all_perm_id": all_perm_id,
        "all_cb_cr_eq": all_cb_cr_eq,
        "cb_cs_sh_mismatch": cb_cs_sh_mismatch,
        "cb_sh_mismatch_examples": cb_sh_mismatch_examples,
        "cb_record_guard_c": cb_record_guard_c,
        "cb_record_guard_r": cb_record_guard_r,
        "kind_total": dict(kind_total),
        "kind_eq": dict(kind_eq),
        "bucket_b_items": bucket_b_items,
        "audit_items": audit_items,
    }


def _stage2_worker_task(args: tuple[str, dict[str, Any], int, list[tuple[bytes, int, int, bytes]], int, int, int]) -> dict[str, Any]:
    role, meta, rflags, raw_steps, max_steps, audit_per_role, role_ep_count = args
    assert _WORKER_ASSETS is not None
    return run_episode_stage2_cpu(
        role,
        meta,
        rflags,
        raw_steps,
        _WORKER_ASSETS,
        _WORKER_TOK[role],
        _WORKER_REM[role],
        max_steps,
        audit_per_role,
        role_ep_count,
    )


def _extract_tok_configs(roles: list[str]) -> dict[str, Any]:
    """Loads each checkpoint's TokenizerConfig on CPU without touching CUDA."""
    from spire.evalpanel import load_policy_net

    cfgs: dict[str, Any] = {}
    for role in roles:
        ckpt = sorted(hl.CKPT_DIR.glob(f"{role}-*-ema.pt"))[0]
        net, tok, _ver, _extra = load_policy_net(ckpt, device="cpu", weights="ema")
        cfgs[role] = tok.config
        del net, tok
    return cfgs


def _make_fp32_policy(net: Any, tok: Any, ver: int) -> Any:
    import torch
    from spire.evalpanel import TorchPolicy
    from spire.tokenize import batch_to

    pol = TorchPolicy(net, tok, mode="greedy", use_graphs=False, version=ver, include_pwin=False)

    def _fp32_eager(batch: Any, crit: np.ndarray | None) -> np.ndarray:
        with torch.inference_mode(), contextlib.nullcontext():
            b = batch_to(batch, pol.device)
            o = pol.net(b) if crit is None else pol.net.forward_critic(
                b, torch.from_numpy(crit).to(pol.device)
            )
            cols = [o["logits"].float(), o["value"].float()[:, None]]
            if crit is not None:
                cols.append(o["vc"].float())
            return torch.cat(cols, 1).cpu().numpy()

    pol._eager = _fp32_eager
    return pol


def eval_paired_batch(pol: Any, items: list[dict[str, Any]], batch_size: int) -> list[dict[str, Any]]:
    """Evaluates C# vs Rust Sample pairs in matched batches without overwriting z_r's CycleBan mask."""
    if not items:
        return []
    out_rows: list[dict[str, Any]] = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        batch_sc = [it["sc"] for it in chunk]
        batch_sr = [it["sr"] for it in chunk]
        nc = np.array([it["nac"] for it in chunk], dtype=np.int64)
        nr = np.array([it["nar"] for it in chunk], dtype=np.int64)
        oc = pol.finish(pol.launch(batch_sc, nc))
        or_ = pol.finish(pol.launch(batch_sr, nr))

        for j, it in enumerate(chunk):
            nac = it["nac"]
            nar = it["nar"]
            m_cr = it["m_cr"]
            z_c = oc.logits[j, :nac].astype(np.float64)
            z_r = or_.logits[j, :nar].astype(np.float64)
            a_c = int(np.argmax(z_c))
            a_r = int(np.argmax(z_r))
            top1 = m_cr.get(a_c) == a_r

            idx2 = np.array([m_cr[k] for k in range(nac)], dtype=np.int64)
            z_r_al = z_r[idx2]
            fin_c = np.isfinite(z_c)
            fin_r = np.isfinite(z_r_al)

            if fin_c.any():
                mc = float(np.max(z_c[fin_c]))
                ex_c = np.where(fin_c, np.exp(np.clip(z_c - mc, -80.0, 0.0)), 0.0)
                lse_c = mc + float(np.log(max(float(ex_c.sum()), 1e-30)))
                lp_c = np.where(fin_c, z_c - lse_c, -np.inf)
                p_c = np.where(fin_c, np.exp(np.clip(lp_c, -40.0, 0.0)), 0.0)
                ps = float(p_c[fin_c].sum())
                if ps > 0.0:
                    p_c = p_c / ps
            else:
                lp_c = np.full(nac, -np.inf)
                p_c = np.zeros(nac)

            if fin_r.any():
                mr = float(np.max(z_r_al[fin_r]))
                ex_r = np.where(fin_r, np.exp(np.clip(z_r_al - mr, -80.0, 0.0)), 0.0)
                lse_r = mr + float(np.log(max(float(ex_r.sum()), 1e-30)))
                lp_r_al = np.where(fin_r, z_r_al - lse_r, -30.0)
            else:
                lp_r_al = np.full(nac, -30.0)

            if fin_c.any():
                kl = float(max(0.0, np.sum(p_c[fin_c] * (np.clip(lp_c[fin_c], -30.0, 0.0) - np.clip(lp_r_al[fin_c], -30.0, 0.0)))))
            else:
                kl = 0.0

            if np.array_equal(fin_c, fin_r) and fin_c.any():
                cz1 = z_c[fin_c] - float(np.mean(z_c[fin_c]))
                cz2 = z_r_al[fin_c] - float(np.mean(z_r_al[fin_c]))
                ld = float(np.max(np.abs(cz1 - cz2)))
            else:
                ld = 99.0

            sh_cs_top1: bool | None = None
            sh_rs_top1: bool | None = None
            sh_cs_kl = 0.0
            sh_rs_kl = 0.0
            lb = it["lb"]
            if lb:
                z_sh, lp_sh = va._shard_logp(lb)
                m_cs, _ = va._policy_metrics_masked(z_sh, lp_sh, it["act_c"], z_c.astype(np.float32), {k: k for k in range(nac)})
                m_rs, _ = va._policy_metrics_masked(z_sh, lp_sh, it["act_c"], z_r.astype(np.float32), m_cr)
                if m_cs is not None and m_rs is not None:
                    sh_cs_top1 = bool(m_cs[0])
                    sh_cs_kl = float(m_cs[1])
                    sh_rs_top1 = bool(m_rs[0])
                    sh_rs_kl = float(m_rs[1])

            out_rows.append({
                "top1": top1,
                "kl": kl,
                "ld": ld,
                "a_c": a_c,
                "a_r": a_r,
                "sh_cs_top1": sh_cs_top1,
                "sh_rs_top1": sh_rs_top1,
                "sh_cs_kl": sh_cs_kl,
                "sh_rs_kl": sh_rs_kl,
            })
    return out_rows


def _pct(num: int, den: int, digits: int = 4) -> float:
    return round(100.0 * num / den, digits) if den > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("s12", "s96", "s256", "s1000", "s6000", "custom"))
    parser.add_argument("--tag", default="")
    parser.add_argument("--roles", default="")
    parser.add_argument("--seed-file", default="")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--cache-key", default="")
    parser.add_argument("--audit-per-role", type=int, default=200)
    args = parser.parse_args()

    role_filter = {r.strip().upper() for r in args.roles.split(",") if r.strip()} or None
    seed_map = va.select_stage_seeds(args.stage, role_filter, args.seed_file)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    cache_key = args.cache_key or (Path(args.seed_file).stem if args.stage == "custom" else args.stage)
    tag = args.tag or f"{args.stage}_stage2_{time.strftime('%Y%m%d_%H%M%S')}"

    spec = tomllib.loads(hl.DEFAULT_CS_CFG.read_text(encoding="utf-8"))
    vocab_path, catalog_path = spec["vocab"], spec["catalog"]

    t0 = time.perf_counter()
    roles_order = list(seed_map.keys())
    tok_configs = _extract_tok_configs(roles_order)

    import torch
    from spire.evalpanel import TorchPolicy, load_policy_net

    agg_diffs: Counter[tuple[str, str]] = Counter()
    agg_examples: dict[tuple[str, str], list[dict[str, Any]]] = {}
    kl_diff_sum_bf16: Counter[tuple[str, str]] = Counter()
    kl_diff_miss_bf16: Counter[tuple[str, str]] = Counter()
    kl_diff_miss_fp32: Counter[tuple[str, str]] = Counter()
    proto_errs: list[str] = []
    divergences: list[dict[str, Any]] = []
    cb_sh_mismatch_examples: list[dict[str, Any]] = []
    bucket_b_reason_counts: Counter[str] = Counter()
    role_summaries: dict[str, Any] = {}
    flip_heap: list[tuple[float, int, dict[str, Any]]] = []
    uid_seq = 0

    kind_totals: Counter[str] = Counter()
    kind_eqs: Counter[str] = Counter()
    kind_bb_n: Counter[str] = Counter()
    kind_bb_hits_bf16: Counter[str] = Counter()
    kind_bb_hits_fp32: Counter[str] = Counter()
    kind_kl_sum_bf16: defaultdict[str, float] = defaultdict(float)

    sh_ctrl_au = {"n": 0, "cs_hits": 0, "rs_hits": 0, "cs_kl": 0.0, "rs_kl": 0.0}
    sh_ctrl_bb = {"n": 0, "cs_hits": 0, "rs_hits": 0, "cs_kl": 0.0, "rs_kl": 0.0}
    audit_tot = {"n": 0, "hits_bf16": 0, "kl_bf16": 0.0, "max_ld_bf16": 0.0, "hits_fp32": 0, "kl_fp32": 0.0, "max_ld_fp32": 0.0}

    tot_ep = tot_target = tot_zdiv = tot_steps = tot_zdiff = 0
    tot_scored = tot_tail = tot_eq_scored = 0
    tot_all_eq = tot_all_perm_id = tot_all_cb_cr_eq = 0
    tot_cb_cs_sh_mismatch = tot_cb_guard_c = tot_cb_guard_r = 0
    tot_bb = tot_hits_bf16 = tot_hits_fp32 = 0
    tot_kl_bf16 = tot_kl_fp32 = 0.0
    tot_max_kl_bf16 = tot_max_kl_fp32 = 0.0

    workers = max(1, args.workers)
    mp_ctx = multiprocessing.get_context("spawn")
    local_assets: rh.Assets | None = None
    local_tok: dict[str, Tokenizer] = {}
    local_rem: dict[str, Any] = {}

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp_ctx,
        initializer=_init_stage2_worker,
        initargs=(vocab_path, catalog_path, tok_configs),
    ) as ex:
        for role, seeds in seed_map.items():
            rt0 = time.perf_counter()
            ep_res: list[dict[str, Any]] = []
            in_flight: list[concurrent.futures.Future] = []
            cfile = (cache_dir / f"full_{cache_key}_{role}.pkl") if cache_dir else None
            role_ep_count = len(seeds)

            for meta, rflags, raw_steps in va.iter_role_episodes(
                role, set(seeds), cache_file=cfile, drop_logits=False
            ):
                if workers == 1:
                    if local_assets is None:
                        local_assets = rh.Assets(vocab_path, catalog_path)
                    if role not in local_tok:
                        cfg = tok_configs[role]
                        local_tok[role] = Tokenizer(local_assets.vocab, cfg)
                        local_rem[role] = load_rule(local_assets.vocab, cfg.removal_ratings) if (cfg.removal_rule and cfg.removal_ratings) else None
                    ep_res.append(
                        run_episode_stage2_cpu(
                            role, meta, rflags, raw_steps, local_assets, local_tok[role], local_rem[role],
                            args.max_steps, args.audit_per_role, role_ep_count,
                        )
                    )
                else:
                    in_flight.append(
                        ex.submit(_stage2_worker_task, (role, meta, rflags, raw_steps, args.max_steps, args.audit_per_role, role_ep_count))
                    )
                    if len(in_flight) >= workers * 4:
                        done, pending_f = concurrent.futures.wait(
                            in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                        )
                        for fut in done:
                            ep_res.append(fut.result())
                        in_flight = list(pending_f)

            for fut in concurrent.futures.as_completed(in_flight):
                ep_res.append(fut.result())

            r_steps = sum(e["steps"] for e in ep_res)
            r_zdiv = sum(1 for e in ep_res if e["zero_div"])
            r_zdiff = sum(e["zero_diff_steps"] for e in ep_res)
            r_scored = sum(e["scored_steps"] for e in ep_res)
            r_tail = sum(e["unplayed_scored_tail_steps"] for e in ep_res)
            r_eq_scored = sum(e["eq_scored_steps"] for e in ep_res)
            r_all_eq = sum(e["all_sample_eq"] for e in ep_res)
            r_all_perm = sum(e["all_perm_id"] for e in ep_res)
            r_all_cb = sum(e["all_cb_cr_eq"] for e in ep_res)
            r_cb_sh = sum(e["cb_cs_sh_mismatch"] for e in ep_res)
            r_guard_c = sum(e["cb_record_guard_c"] for e in ep_res)
            r_guard_r = sum(e["cb_record_guard_r"] for e in ep_res)

            role_bb_items: list[dict[str, Any]] = []
            role_audit_pool: list[dict[str, Any]] = []
            for e in ep_res:
                proto_errs.extend(e["proto_errs"])
                if e["divergence"] is not None:
                    divergences.append(e["divergence"])
                agg_diffs.update(e["diff_counts"])
                for k, exs in e["diff_examples"].items():
                    dst = agg_examples.setdefault(k, [])
                    for ex_item in exs:
                        if len(dst) < 4:
                            dst.append(ex_item)
                for m_ex in e["cb_sh_mismatch_examples"]:
                    if len(cb_sh_mismatch_examples) < 10:
                        cb_sh_mismatch_examples.append(m_ex)
                for kname, cnt in e["kind_total"].items():
                    kind_totals[kname] += cnt
                for kname, cnt in e["kind_eq"].items():
                    kind_eqs[kname] += cnt
                role_bb_items.extend(e["bucket_b_items"])
                role_audit_pool.extend(e["audit_items"])

            if args.audit_per_role > 0 and len(role_audit_pool) > args.audit_per_role:
                role_audit_items = heapq.nsmallest(args.audit_per_role, role_audit_pool, key=lambda it: it["hval"])
            elif args.audit_per_role == 0:
                role_audit_items = []
            else:
                role_audit_items = role_audit_pool
            del role_audit_pool, ep_res

            ckpt = sorted(hl.CKPT_DIR.glob(f"{role}-*-ema.pt"))[0]
            net, tok_gpu, ver, _extra = load_policy_net(ckpt, device="cuda", weights="ema")
            pol_bf16 = TorchPolicy(net, tok_gpu, mode="greedy", use_graphs=False, version=ver, include_pwin=False)
            pol_fp32 = _make_fp32_policy(net, tok_gpu, ver)

            bb_bf16 = eval_paired_batch(pol_bf16, role_bb_items, args.batch_size)
            bb_fp32 = eval_paired_batch(pol_fp32, role_bb_items, args.batch_size)
            au_bf16 = eval_paired_batch(pol_bf16, role_audit_items, args.batch_size)
            au_fp32 = eval_paired_batch(pol_fp32, role_audit_items, args.batch_size)

            del pol_bf16, pol_fp32, net, tok_gpu
            torch.cuda.empty_cache()

            r_bb = len(role_bb_items)
            r_bb_hits_bf16 = sum(1 for r in bb_bf16 if r["top1"])
            r_bb_hits_fp32 = sum(1 for r in bb_fp32 if r["top1"])
            r_kl_bf16 = sum(r["kl"] for r in bb_bf16)
            r_kl_fp32 = sum(r["kl"] for r in bb_fp32)
            r_max_kl_bf16 = max((r["kl"] for r in bb_bf16), default=0.0)
            r_max_kl_fp32 = max((r["kl"] for r in bb_fp32), default=0.0)

            for it, rb, rf in zip(role_bb_items, bb_bf16, bb_fp32):
                reason_tags = []
                if it["diff_field"]:
                    reason_tags.append(f"sample:{it['diff_field']}")
                if not it["perm_id"]:
                    reason_tags.append("perm_id=False")
                if not it["cb_cr_eq"]:
                    reason_tags.append("cb_cr_eq=False")
                bucket_b_reason_counts["+".join(reason_tags) or "unknown"] += 1

                kname = it["kind"]
                kind_bb_n[kname] += 1
                kind_bb_hits_bf16[kname] += int(rb["top1"])
                kind_bb_hits_fp32[kname] += int(rf["top1"])
                kind_kl_sum_bf16[kname] += rb["kl"]

                for k in it["sk"]:
                    kl_diff_sum_bf16[k] += rb["kl"]
                    if not rb["top1"]:
                        kl_diff_miss_bf16[k] += 1
                    if not rf["top1"]:
                        kl_diff_miss_fp32[k] += 1

                if not rb["top1"] or not rf["top1"]:
                    d_c = it["d_c"]
                    d_r = it["d_r"]
                    ac = rb["a_c"]
                    ar_b = rb["a_r"]
                    ar_f = rf["a_r"]
                    flip_item = {
                        "role": role,
                        "seed": it["seed"],
                        "step": it["step"],
                        "floor": it["floor"],
                        "kind": kname,
                        "diff_field": it["diff_field"],
                        "cb_cr_eq": it["cb_cr_eq"],
                        "perm_id": it["perm_id"],
                        "cs_act": d_c[ac] if 0 <= ac < len(d_c) else str(ac),
                        "rs_act_bf16": d_r[ar_b] if 0 <= ar_b < len(d_r) else str(ar_b),
                        "rs_act_fp32": d_r[ar_f] if 0 <= ar_f < len(d_r) else str(ar_f),
                        "top1_bf16": bool(rb["top1"]),
                        "top1_fp32": bool(rf["top1"]),
                        "kl_bf16": round(rb["kl"], 6),
                        "kl_fp32": round(rf["kl"], 6),
                        "ld_bf16": round(rb["ld"], 4),
                        "diffs": sorted(f"{k[0]}.{k[1]}" for k in it["sk"])[:12],
                    }
                    uid_seq += 1
                    entry = (rb["kl"], uid_seq, flip_item)
                    if len(flip_heap) < 50:
                        heapq.heappush(flip_heap, entry)
                    elif rb["kl"] > flip_heap[0][0]:
                        heapq.heapreplace(flip_heap, entry)

            for r in bb_bf16:
                if r["sh_cs_top1"] is not None and r["sh_rs_top1"] is not None:
                    sh_ctrl_bb["n"] += 1
                    sh_ctrl_bb["cs_hits"] += int(r["sh_cs_top1"])
                    sh_ctrl_bb["rs_hits"] += int(r["sh_rs_top1"])
                    sh_ctrl_bb["cs_kl"] += r["sh_cs_kl"]
                    sh_ctrl_bb["rs_kl"] += r["sh_rs_kl"]
            for r in au_bf16:
                if r["sh_cs_top1"] is not None and r["sh_rs_top1"] is not None:
                    sh_ctrl_au["n"] += 1
                    sh_ctrl_au["cs_hits"] += int(r["sh_cs_top1"])
                    sh_ctrl_au["rs_hits"] += int(r["sh_rs_top1"])
                    sh_ctrl_au["cs_kl"] += r["sh_cs_kl"]
                    sh_ctrl_au["rs_kl"] += r["sh_rs_kl"]

            r_au_n = len(role_audit_items)
            r_au_hits_b = sum(1 for r in au_bf16 if r["top1"])
            r_au_hits_f = sum(1 for r in au_fp32 if r["top1"])
            r_au_kl_b = sum(r["kl"] for r in au_bf16)
            r_au_kl_f = sum(r["kl"] for r in au_fp32)
            r_au_ld_b = max((r["ld"] for r in au_bf16), default=0.0)
            r_au_ld_f = max((r["ld"] for r in au_fp32), default=0.0)

            audit_tot["n"] += r_au_n
            audit_tot["hits_bf16"] += r_au_hits_b
            audit_tot["hits_fp32"] += r_au_hits_f
            audit_tot["kl_bf16"] += r_au_kl_b
            audit_tot["kl_fp32"] += r_au_kl_f
            audit_tot["max_ld_bf16"] = max(audit_tot["max_ld_bf16"], r_au_ld_b)
            audit_tot["max_ld_fp32"] = max(audit_tot["max_ld_fp32"], r_au_ld_f)

            r_hits_bf16 = r_eq_scored + r_bb_hits_bf16
            r_hits_fp32 = r_eq_scored + r_bb_hits_fp32
            r_misses_bf16 = r_scored - r_hits_bf16
            r_misses_fp32 = r_scored - r_hits_fp32
            r_t1_bf16 = _pct(r_hits_bf16, r_scored)
            r_t1_fp32 = _pct(r_hits_fp32, r_scored)
            r_wc_bf16 = _pct(r_hits_bf16, r_scored + r_tail)
            r_wc_fp32 = _pct(r_hits_fp32, r_scored + r_tail)
            r_mean_kl_bf16 = (r_kl_bf16 / r_scored) if r_scored > 0 else 0.0
            r_mean_kl_fp32 = (r_kl_fp32 / r_scored) if r_scored > 0 else 0.0

            dt = time.perf_counter() - rt0
            role_summaries[role] = {
                "episodes": len(seeds),
                "target": len(seeds),
                "zero_div": r_zdiv,
                "steps": r_steps,
                "zero_diff_pct": _pct(r_zdiff, r_steps, 2),
                "scored_steps": r_scored,
                "unplayed_scored_tail_steps": r_tail,
                "exact_sample_eq_steps": r_all_eq,
                "exact_sample_eq_scored_steps": r_eq_scored,
                "exact_sample_eq_pct": _pct(r_all_eq, r_steps),
                "perm_id_pct": _pct(r_all_perm, r_steps),
                "cb_cr_eq_pct": _pct(r_all_cb, r_steps),
                "cb_cs_sh_mismatch": r_cb_sh,
                "cb_record_guard_c": r_guard_c,
                "cb_record_guard_r": r_guard_r,
                "bucket_b_steps": r_bb,
                "bucket_b_top1_pct_bf16": _pct(r_bb_hits_bf16, r_bb) if r_bb else 100.0,
                "bucket_b_top1_pct_fp32": _pct(r_bb_hits_fp32, r_bb) if r_bb else 100.0,
                "paired_top1_hits_bf16": r_hits_bf16,
                "paired_top1_misses_bf16": r_misses_bf16,
                "paired_top1_pct_bf16": r_t1_bf16,
                "paired_mean_kl_bf16": round(r_mean_kl_bf16, 7),
                "paired_top1_hits_fp32": r_hits_fp32,
                "paired_top1_misses_fp32": r_misses_fp32,
                "paired_top1_pct_fp32": r_t1_fp32,
                "paired_mean_kl_fp32": round(r_mean_kl_fp32, 7),
                "worst_case_top1_pct_bf16": r_wc_bf16,
                "worst_case_top1_pct_fp32": r_wc_fp32,
                "audit_eq": {
                    "steps": r_au_n,
                    "top1_pct_bf16": _pct(r_au_hits_b, r_au_n) if r_au_n else None,
                    "max_ld_bf16": r_au_ld_b if r_au_n else None,
                    "mean_kl_bf16": round(r_au_kl_b / r_au_n, 8) if r_au_n else None,
                    "top1_pct_fp32": _pct(r_au_hits_f, r_au_n) if r_au_n else None,
                    "max_ld_fp32": r_au_ld_f if r_au_n else None,
                    "mean_kl_fp32": round(r_au_kl_f / r_au_n, 8) if r_au_n else None,
                },
                "elapsed_s": round(dt, 2),
            }
            print(
                f"[{role:11s}] ep={r_zdiv}/{len(seeds)} st={r_steps:7d} scored={r_scored:6d} "
                f"eq={_pct(r_all_eq, r_steps, 2):6.2f}% bb={r_bb:5d} "
                f"bf16={r_t1_bf16:7.4f}% fp32={r_t1_fp32:7.4f}% wc_bf16={r_wc_bf16:7.4f}% "
                f"KL={r_mean_kl_bf16:.6f} audit={r_au_hits_b}/{r_au_n}(ld={r_au_ld_b:.4g}) ({dt:.1f}s)",
                flush=True,
            )

            tot_ep += len(seeds)
            tot_target += len(seeds)
            tot_zdiv += r_zdiv
            tot_steps += r_steps
            tot_zdiff += r_zdiff
            tot_scored += r_scored
            tot_tail += r_tail
            tot_eq_scored += r_eq_scored
            tot_all_eq += r_all_eq
            tot_all_perm_id += r_all_perm
            tot_all_cb_cr_eq += r_all_cb
            tot_cb_cs_sh_mismatch += r_cb_sh
            tot_cb_guard_c += r_guard_c
            tot_cb_guard_r += r_guard_r
            tot_bb += r_bb
            tot_hits_bf16 += r_hits_bf16
            tot_hits_fp32 += r_hits_fp32
            tot_kl_bf16 += r_kl_bf16
            tot_kl_fp32 += r_kl_fp32
            tot_max_kl_bf16 = max(tot_max_kl_bf16, r_max_kl_bf16)
            tot_max_kl_fp32 = max(tot_max_kl_fp32, r_max_kl_fp32)

    elapsed = time.perf_counter() - t0
    tot_misses_bf16 = tot_scored - tot_hits_bf16
    tot_misses_fp32 = tot_scored - tot_hits_fp32
    tot_bb_hits_bf16 = tot_hits_bf16 - tot_eq_scored
    tot_bb_hits_fp32 = tot_hits_fp32 - tot_eq_scored

    kind_summary = {}
    for kname in sorted(kind_totals):
        kt = kind_totals[kname]
        keq = kind_eqs[kname]
        kbb = kind_bb_n[kname]
        kh_b = keq + kind_bb_hits_bf16[kname]
        kh_f = keq + kind_bb_hits_fp32[kname]
        kind_summary[kname] = {
            "scored_steps": kt,
            "bucket_b_steps": kbb,
            "paired_top1_pct_bf16": _pct(kh_b, kt),
            "paired_top1_pct_fp32": _pct(kh_f, kt),
            "mean_kl_bf16": round(kind_kl_sum_bf16[kname] / max(1, kt), 7),
        }

    kl_diff_board = []
    sort_keys = sorted(agg_diffs, key=lambda k: (-kl_diff_sum_bf16.get(k, 0.0), -kl_diff_miss_bf16.get(k, 0), -agg_diffs[k]))
    for k in sort_keys[:40]:
        cnt = agg_diffs[k]
        skl = kl_diff_sum_bf16.get(k, 0.0)
        kl_diff_board.append({
            "key": f"{k[0]}.{k[1]}",
            "steps": cnt,
            "pct_steps": _pct(cnt, tot_steps, 2),
            "sum_kl_bf16": round(skl, 5),
            "top1_misses_bf16": kl_diff_miss_bf16.get(k, 0),
            "top1_misses_fp32": kl_diff_miss_fp32.get(k, 0),
            "examples": agg_examples.get(k, [])[:2],
        })

    div_clusters = Counter(
        (d["type"], d["role"], d["kind"], d.get("encounter", ""), d.get("prev_action", ""))
        for d in divergences
    )
    cluster_rows = [
        {"type": k[0], "role": k[1], "kind": k[2], "encounter": k[3], "prev_action": k[4], "count": c}
        for k, c in div_clusters.most_common(30)
    ]
    divergent_seeds: dict[str, list[str]] = {}
    for dv in divergences:
        divergent_seeds.setdefault(dv["role"], []).append(dv["seed"])

    sh_ctrl = {k: sh_ctrl_au[k] + sh_ctrl_bb[k] for k in sh_ctrl_au}
    cs_sh_t1 = _pct(sh_ctrl["cs_hits"], sh_ctrl["n"]) if sh_ctrl["n"] else None
    rs_sh_t1 = _pct(sh_ctrl["rs_hits"], sh_ctrl["n"]) if sh_ctrl["n"] else None
    gap_pp = round(abs(rs_sh_t1 - cs_sh_t1), 4) if (cs_sh_t1 is not None and rs_sh_t1 is not None) else None

    au_cs_sh_t1 = _pct(sh_ctrl_au["cs_hits"], sh_ctrl_au["n"]) if sh_ctrl_au["n"] else None
    au_rs_sh_t1 = _pct(sh_ctrl_au["rs_hits"], sh_ctrl_au["n"]) if sh_ctrl_au["n"] else None
    au_gap_pp = round(abs(au_rs_sh_t1 - au_cs_sh_t1), 4) if (au_cs_sh_t1 is not None and au_rs_sh_t1 is not None) else None

    bb_cs_sh_t1 = _pct(sh_ctrl_bb["cs_hits"], sh_ctrl_bb["n"]) if sh_ctrl_bb["n"] else None
    bb_rs_sh_t1 = _pct(sh_ctrl_bb["rs_hits"], sh_ctrl_bb["n"]) if sh_ctrl_bb["n"] else None

    if tot_scored > 0 and (tot_eq_scored == 0 or sh_ctrl_au["n"] > 0) and (tot_bb == 0 or sh_ctrl_bb["n"] > 0):
        p_au_cs = (sh_ctrl_au["cs_hits"] / sh_ctrl_au["n"]) if sh_ctrl_au["n"] else 0.0
        p_au_rs = (sh_ctrl_au["rs_hits"] / sh_ctrl_au["n"]) if sh_ctrl_au["n"] else 0.0
        p_bb_cs = (sh_ctrl_bb["cs_hits"] / sh_ctrl_bb["n"]) if sh_ctrl_bb["n"] else 0.0
        p_bb_rs = (sh_ctrl_bb["rs_hits"] / sh_ctrl_bb["n"]) if sh_ctrl_bb["n"] else 0.0
        pop_cs = 100.0 * (tot_eq_scored * p_au_cs + tot_bb * p_bb_cs) / tot_scored
        pop_rs = 100.0 * (tot_eq_scored * p_au_rs + tot_bb * p_bb_rs) / tot_scored
        pop_cs_t1 = round(pop_cs, 4)
        pop_rs_t1 = round(pop_rs, 4)
        pop_gap_pp = round(abs(pop_rs - pop_cs), 4)
    else:
        pop_cs_t1 = None
        pop_rs_t1 = None
        pop_gap_pp = None

    report = {
        "stage": args.stage,
        "tag": tag,
        "elapsed_s": round(elapsed, 2),
        "episodes_target": tot_target,
        "episodes": tot_ep,
        "zero_div": tot_zdiv,
        "zero_div_pct": _pct(tot_zdiv, tot_ep, 2),
        "steps_checked": tot_steps,
        "zero_diff_pct": _pct(tot_zdiff, tot_steps, 2),
        "unique_diff_keys_total": len(agg_diffs),
        "proto_error_count": len(proto_errs),
        "proto_errors_sample": proto_errs[:20],
        "scored_steps": tot_scored,
        "unplayed_scored_tail_steps": tot_tail,
        "exact_sample_eq_steps": tot_all_eq,
        "exact_sample_eq_pct": _pct(tot_all_eq, tot_steps),
        "exact_sample_eq_scored_steps": tot_eq_scored,
        "exact_sample_eq_scored_pct": _pct(tot_eq_scored, tot_scored),
        "perm_id_pct": _pct(tot_all_perm_id, tot_steps),
        "cb_cr_eq_pct": _pct(tot_all_cb_cr_eq, tot_steps),
        "cb_cs_sh_mismatch": tot_cb_cs_sh_mismatch,
        "cb_cs_sh_mismatch_examples": cb_sh_mismatch_examples,
        "cb_record_guard_c": tot_cb_guard_c,
        "cb_record_guard_r": tot_cb_guard_r,
        "bucket_b_steps": tot_bb,
        "bucket_b_reasons": dict(bucket_b_reason_counts.most_common()),
        "bucket_b_top1_pct_bf16": _pct(tot_bb_hits_bf16, tot_bb) if tot_bb else 100.0,
        "bucket_b_top1_pct_fp32": _pct(tot_bb_hits_fp32, tot_bb) if tot_bb else 100.0,
        "paired_top1_hits_bf16": tot_hits_bf16,
        "paired_top1_misses_bf16": tot_misses_bf16,
        "paired_top1_pct_bf16": _pct(tot_hits_bf16, tot_scored),
        "paired_mean_kl_bf16": round(tot_kl_bf16 / max(1, tot_scored), 7),
        "paired_max_kl_bf16": round(tot_max_kl_bf16, 6),
        "paired_top1_hits_fp32": tot_hits_fp32,
        "paired_top1_misses_fp32": tot_misses_fp32,
        "paired_top1_pct_fp32": _pct(tot_hits_fp32, tot_scored),
        "paired_mean_kl_fp32": round(tot_kl_fp32 / max(1, tot_scored), 7),
        "paired_max_kl_fp32": round(tot_max_kl_fp32, 6),
        "worst_case_top1_pct_bf16": _pct(tot_hits_bf16, tot_scored + tot_tail),
        "worst_case_top1_pct_fp32": _pct(tot_hits_fp32, tot_scored + tot_tail),
        "audit_eq": {
            "steps": audit_tot["n"],
            "top1_pct_bf16": _pct(audit_tot["hits_bf16"], audit_tot["n"]) if audit_tot["n"] else None,
            "max_ld_bf16": audit_tot["max_ld_bf16"] if audit_tot["n"] else None,
            "mean_kl_bf16": round(audit_tot["kl_bf16"] / audit_tot["n"], 8) if audit_tot["n"] else None,
            "top1_pct_fp32": _pct(audit_tot["hits_fp32"], audit_tot["n"]) if audit_tot["n"] else None,
            "max_ld_fp32": audit_tot["max_ld_fp32"] if audit_tot["n"] else None,
            "mean_kl_fp32": round(audit_tot["kl_fp32"] / audit_tot["n"], 8) if audit_tot["n"] else None,
        },
        "shard_control": {
            "n": sh_ctrl["n"],
            "cs_vs_shard_top1_pct": cs_sh_t1,
            "rs_vs_shard_top1_pct": rs_sh_t1,
            "top1_gap_pp": gap_pp,
            "cs_vs_shard_mean_kl": round(sh_ctrl["cs_kl"] / sh_ctrl["n"], 6) if sh_ctrl["n"] else None,
            "rs_vs_shard_mean_kl": round(sh_ctrl["rs_kl"] / sh_ctrl["n"], 6) if sh_ctrl["n"] else None,
            "audit_n": sh_ctrl_au["n"],
            "audit_cs_vs_shard_top1_pct": au_cs_sh_t1,
            "audit_rs_vs_shard_top1_pct": au_rs_sh_t1,
            "audit_top1_gap_pp": au_gap_pp,
            "bucket_b_n": sh_ctrl_bb["n"],
            "bucket_b_cs_vs_shard_top1_pct": bb_cs_sh_t1,
            "bucket_b_rs_vs_shard_top1_pct": bb_rs_sh_t1,
            "pop_weighted_cs_vs_shard_top1_pct": pop_cs_t1,
            "pop_weighted_rs_vs_shard_top1_pct": pop_rs_t1,
            "pop_weighted_top1_gap_pp": pop_gap_pp,
        },
        "roles": role_summaries,
        "kind_summary": kind_summary,
        "kl_diff_leaderboard": kl_diff_board,
        "top1_flip_examples": [e[2] for e in sorted(flip_heap, key=lambda x: (-x[0], -x[1]))],
        "divergent_seeds": divergent_seeds,
        "divergence_clusters": cluster_rows,
        "divergences": divergences[:100],
    }

    STAGE2_LADDER_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STAGE2_LADDER_DIR / f"{tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== STAGE 2 LADDER [{args.stage} / {tag}] ({elapsed:.1f}s) ===", flush=True)
    print(
        f"Zero-Div: {tot_zdiv}/{tot_ep} ({report['zero_div_pct']:.2f}%) | Steps: {tot_steps} | "
        f"0-Diff: {report['zero_diff_pct']:.2f}% | SampleEq: {report['exact_sample_eq_pct']:.4f}% | "
        f"BucketB: {tot_bb} | ProtoErrs: {len(proto_errs)}",
        flush=True,
    )
    print(
        f"PAIRED bf16: top1={report['paired_top1_pct_bf16']:.4f}% (miss={tot_misses_bf16}) "
        f"wc={report['worst_case_top1_pct_bf16']:.4f}% meanKL={report['paired_mean_kl_bf16']:.7f}",
        flush=True,
    )
    print(
        f"PAIRED fp32: top1={report['paired_top1_pct_fp32']:.4f}% (miss={tot_misses_fp32}) "
        f"wc={report['worst_case_top1_pct_fp32']:.4f}% meanKL={report['paired_mean_kl_fp32']:.7f}",
        flush=True,
    )
    print(
        f"Audit Eq ({audit_tot['n']} st): bf16={report['audit_eq']['top1_pct_bf16']}% (max_ld={audit_tot['max_ld_bf16']}) | "
        f"fp32={report['audit_eq']['top1_pct_fp32']}% (max_ld={audit_tot['max_ld_fp32']})",
        flush=True,
    )
    print(
        f"Shard Ctrl (n={sh_ctrl['n']}): CS={cs_sh_t1}% vs RS={rs_sh_t1}% (gap={gap_pp}pp) | "
        f"au_gap={au_gap_pp}pp pop_gap={pop_gap_pp}pp | "
        f"cb_sh_mis={tot_cb_cs_sh_mismatch} guards=({tot_cb_guard_c},{tot_cb_guard_r})",
        flush=True,
    )
    print("Top KL Diff Keys:", [(d["key"], d["sum_kl_bf16"], d["top1_misses_bf16"], d["steps"]) for d in kl_diff_board[:10]])
    print("Report saved:", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
