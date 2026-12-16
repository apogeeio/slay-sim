"""Process-first v2.2 C#-shard vs Rust alignment harness (s12 -> s96 -> s256 -> s1000 -> s6000).

Replays frozen C# v2.2 trajectories stored in `$SLAY_DATA_DIR/trajectories/v2.2/{ROLE}/shards/`
step-by-step against in-process `rust_host.Server` (exact same `reset_flags=134216475`).
Before every action step (and optionally before policy inference), verifies:
  1. Proto invariants (`public_inputs_v2_problems`, `calc5_problems`, `calc6_problems`).
  2. B-class semantic state parity and bijective legal action sets.
  3. Full 32-table + GLOBAL A-class cell-by-cell diffs (`0..31`).
  4. Optional batched GPU policy parity (`top1`, `KL(pi_cs || pi_rs)`, `max_logit_diff`)
     against the exact float16 logits saved in the C# shard, with KL-weighted diff ranking.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import heapq
import json
import os
import pickle
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_lockstep as hl
import rust_host as rh
import verify_shard as vs

from spire import schema as S
from spire.proto import (
    ResetCmd,
    StepCmd,
    calc5_problems,
    calc6_problems,
    parse_frame,
    public_inputs_v2_problems,
)

SHARD_ROOT = Path(os.environ.get("SPIRE_SHARD_ROOT", str(hl.DATA_DIR / "trajectories/v2.2")))
PANEL_DIR = Path(os.environ.get("SPIRE_PANEL_DIR", str(hl.SPIRENET_DIR / "eval/panels")))
LADDER_DIR = Path(__file__).resolve().parent.parent / "reports/align_ladder"
ROLES = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
V22_FLAGS = 134216475  # all v2.2 checkpoints use actor_reset_flags = 0x07fffb1b

EXTRA_V22_TABLES: tuple[tuple[str, Any, Any], ...] = (
    ("STRUCT_REF", S.StructRefCol, lambda f: f.struct_refs),
    ("PUB_RUN", S.PubRunCol, lambda f: f.pub_run),
    ("PUB_CARD_META", S.PubCardMetaCol, lambda f: f.pub_card_meta),
    ("PUB_FOE_PASSIVE", S.PubFoePassiveCol, lambda f: f.pub_foe_passive),
    ("PUB_CARD_ROW_EXTRA", S.PubCardRowExtraCol, lambda f: f.pub_card_row_extra),
    ("PUB_MAP_NODE_ODDS", S.PubMapNodeOddsCol, lambda f: f.pub_map_node_odds),
    ("PUB_PARENT_MENU", S.PubParentMenuCol, lambda f: f.pub_parent_menu),
    ("POT_CALC", S.PotCalcCol, lambda f: f.pot_calc),
    ("CARD_X_CALC", S.CardXCalcCol, lambda f: f.card_x_calc),
    ("FOE_CALC5", S.FoeCalc5Col, lambda f: f.foe_calc5),
    ("FOE_CALC6", S.FoeCalc6Col, lambda f: f.foe_calc6),
    ("TURN_CALC6", S.TurnCalc6Col, lambda f: f.turn_calc6),
)


def _ordering(seed: str) -> bytes:
    return hashlib.sha256(("slay-dec11-" + seed).encode()).digest()


def select_stage_seeds(
    stage: str, role_filter: set[str] | None, seed_file: str = ""
) -> dict[str, list[str]]:
    """Returns deterministic ordered seed lists per role for s12/s96/s256/s1000/s6000/custom."""
    out: dict[str, list[str]] = {}
    if stage == "custom":
        if not seed_file:
            raise ValueError("--seed-file is required when --stage custom")
        raw = json.loads(Path(seed_file).read_text(encoding="utf-8"))
        for role in ROLES:
            if role_filter and role not in role_filter:
                continue
            seeds = list(raw.get(role, []))
            if seeds:
                out[role] = seeds
        return out
    if stage == "s12":
        for role, seed in hl.DEFAULT_SUITE:
            if role_filter and role not in role_filter:
                continue
            out.setdefault(role, []).append(seed)
        return out

    counts_256 = {"IRONCLAD": 43, "SILENT": 43, "DEFECT": 43, "REGENT": 43, "NECROBINDER": 42, "FOOL": 42}
    counts_1000 = {"IRONCLAD": 167, "SILENT": 167, "DEFECT": 167, "REGENT": 167, "NECROBINDER": 166, "FOOL": 166}

    for role in ROLES:
        if role_filter and role not in role_filter:
            continue
        panel = json.loads((PANEL_DIR / f"{role}-a10-dev1000.json").read_text(encoding="utf-8"))
        seeds_all = panel["seeds"]
        if stage == "s96":
            pool = sorted((s for s in seeds_all[2:] if _ordering(s)[0] < 128), key=_ordering)
            out[role] = pool[:16]
        elif stage == "s256":
            pool = sorted(seeds_all[2:], key=_ordering)
            out[role] = pool[: counts_256[role]]
        elif stage == "s1000":
            pool = sorted(seeds_all[2:], key=_ordering)
            out[role] = pool[: counts_1000[role]]
        elif stage == "s6000":
            out[role] = list(seeds_all[:1000])
        else:
            raise ValueError(f"unknown stage: {stage}")
    return out


def iter_role_episodes(
    role: str,
    want_seeds: set[str],
    cache_file: Path | None = None,
    drop_logits: bool = False,
):
    """Streams shard files for `role` (or loads from local ext4 pickle cache), yielding (meta, reset_flags, steps)."""
    if cache_file is not None and cache_file.exists():
        with open(cache_file, "rb") as fh:
            cached: list[tuple[dict[str, Any], int, list[tuple[bytes, int, int, bytes]]]] = pickle.load(fh)
        cached_seeds = {m["seed"] for m, _, _ in cached}
        if want_seeds.issubset(cached_seeds):
            for meta, rflags, steps in cached:
                if meta["seed"] in want_seeds:
                    yield meta, rflags, steps
            return

    remaining = set(want_seeds)
    shards = sorted((SHARD_ROOT / role / "shards").glob("shard_*.bin.zst"))
    dctx = zstd.ZstdDecompressor()
    step_hdr = vs._STEP_HDR
    step_sz = step_hdr.size
    u32 = vs._U32
    collected: list[tuple[dict[str, Any], int, list[tuple[bytes, int, int, bytes]]]] = []
    for sp in shards:
        if not remaining:
            break
        with open(sp, "rb") as raw, dctx.stream_reader(raw) as zr:
            magic = vs.read_exact(zr, len(vs.SHARD_MAGIC))
            if magic != vs.SHARD_MAGIC:
                raise ValueError(f"{sp}: bad magic {magic!r}")
            (hlen,) = u32.unpack(vs.read_exact(zr, 4))
            hdr = json.loads(vs.read_exact(zr, hlen).decode("utf-8"))
            rflags = int(hdr.get("reset_flags", V22_FLAGS))
            while remaining:
                b = zr.read(4)
                if not b:
                    break
                if len(b) < 4:
                    b += vs.read_exact(zr, 4 - len(b))
                (mlen,) = u32.unpack(b)
                meta = json.loads(vs.read_exact(zr, mlen).decode("utf-8"))
                (n_steps,) = u32.unpack(vs.read_exact(zr, 4))
                keep = meta["seed"] in remaining
                steps = [] if keep else None
                for _ in range(n_steps):
                    flen, act, n_act, _val, _pwin, _ent, _fl, _ac, _kd, llen = step_hdr.unpack(
                        vs.read_exact(zr, step_sz)
                    )
                    rf = vs.read_exact(zr, flen)
                    lb = vs.read_exact(zr, llen)
                    if keep:
                        steps.append((rf, act, n_act, b"" if drop_logits else lb))
                if keep:
                    remaining.remove(meta["seed"])
                    if cache_file is not None:
                        collected.append((meta, rflags, steps))
                    else:
                        yield meta, rflags, steps

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_file.with_suffix(f".tmp.{os.getpid()}.pkl")
        with open(tmp_path, "wb") as fh:
            pickle.dump(collected, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_file)
        for item in collected:
            yield item


def diff_all_v22(
    f_cs: Any,
    f_rs: Any,
    diff_counts: Counter[tuple[str, str]],
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]],
    ctx: dict[str, Any],
) -> set[tuple[str, str]]:
    """Diffs GLOBAL[0..63], 16 core tables, FORECAST, CALC(17..19), and v2.2 trailers(20..31)."""
    step_keys = hl.diff_frames(f_cs, f_rs, diff_counts, diff_examples, ctx)
    for tname, col_enum, getter in EXTRA_V22_TABLES:
        hl._diff_array(
            tname,
            col_enum,
            getter(f_cs),
            getter(f_rs),
            step_keys,
            diff_counts,
            diff_examples,
            ctx,
        )
    return step_keys


def check_rs_proto(f_rs: Any, ctx: dict[str, Any]) -> list[str]:
    """Validates enabled v2.2 trailer invariants on the Rust frame."""
    probs: list[str] = []
    if f_rs.pub_rows is not None:
        probs.extend(public_inputs_v2_problems(f_rs))
    if f_rs.c5_rows is not None:
        probs.extend(calc5_problems(f_rs))
    if f_rs.c6_rows is not None:
        probs.extend(calc6_problems(f_rs))
    return [f"{ctx['role']}/{ctx['seed']}@st{ctx['step']}: {p}" for p in probs]


def _shard_logp(logits_f16_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    z = np.frombuffer(logits_f16_bytes, dtype=np.float16).astype(np.float32)
    fin = np.isfinite(z)
    if not fin.any():
        return z, np.full_like(z, -30.0)
    mx = float(np.max(z[fin]))
    ex = np.where(fin, np.exp(np.clip(z - mx, -80.0, 0.0)), 0.0)
    lse = mx + float(np.log(max(float(ex.sum()), 1e-30)))
    lp = np.where(fin, z - lse, -np.inf)
    return z, lp


def _policy_metrics_masked(
    z_c: np.ndarray,
    lp_c: np.ndarray,
    act_c: int,
    z_r: np.ndarray,
    m_cr: dict[int, int],
) -> tuple[tuple[bool, float, float] | None, int]:
    """Applies the shard's -inf wrapper mask onto z_r before computing top1, KL(pi_cs||pi_rs), and max_ld."""
    n1, n2 = len(z_c), len(z_r)
    if n1 == 0 or n1 != n2 or len(m_cr) != n1:
        return None, 0
    z_r_masked = z_r.astype(np.float64, copy=True)
    for ci, ri in m_cr.items():
        if 0 <= ci < n1 and np.isneginf(z_c[ci]):
            z_r_masked[ri] = -np.inf
    fin_r = np.isfinite(z_r_masked)
    if not fin_r.any():
        return None, 0
    m_max = float(np.max(z_r_masked[fin_r]))
    lse_r = m_max + float(np.log(max(float(np.sum(np.exp(np.clip(z_r_masked[fin_r] - m_max, -80.0, 0.0)))), 1e-30)))
    lp_r = np.where(fin_r, z_r_masked - lse_r, -np.inf)
    a_r = int(np.argmax(z_r_masked))
    top1 = (m_cr.get(act_c) == a_r)

    idx2 = np.array([m_cr[i] for i in range(n1)], dtype=np.int64)
    z2_al = z_r_masked[idx2]
    lp2_al = lp_r[idx2]
    fin = np.isfinite(z_c) & np.isfinite(z2_al)
    if not fin.any():
        return (top1, 0.0, 0.0), a_r
    lp1_f = np.clip(lp_c[fin].astype(np.float64), -30.0, 0.0)
    p1_f = np.exp(np.clip(lp_c[fin].astype(np.float64), -40.0, 0.0))
    p1_sum = float(p1_f.sum())
    if p1_sum > 0.0:
        p1_f = p1_f / p1_sum
    lp2_f = np.clip(lp2_al[fin], -30.0, 0.0)
    kl = float(max(0.0, np.sum(p1_f * (lp1_f - lp2_f))))
    cz1 = z_c[fin].astype(np.float64) - float(np.mean(z_c[fin]))
    cz2 = z2_al[fin] - float(np.mean(z2_al[fin]))
    ld = float(np.max(np.abs(cz1 - cz2)))
    return (top1, kl, ld), a_r


def _encounter_desc(f_cs: Any, voc: Any) -> str:
    cre = f_cs.tables[S.Table.CREATURES]
    mons = []
    for r in cre:
        if int(r[S.CreatureCol.KIND]) == S.CreatureKind.ENEMY:
            mons.append(hl.vname(voc, "monster", int(r[S.CreatureCol.MODEL_ID])))
    return ",".join(mons)


def run_episode_cpu(
    role: str,
    meta: dict[str, Any],
    rflags: int,
    raw_steps: list[tuple[bytes, int, int, bytes]],
    assets: rh.Assets,
    max_steps: int,
) -> dict[str, Any]:
    """Replays one C# shard episode in-process against `rust_host.Server` (CPU mode)."""
    voc = assets.vocab
    srv = rh.Server(assets, max_decisions=2000, turn_cap=500)
    cid = voc.id("character", role)
    snum = hl.seed_to_num(meta["seed"])
    raw_r = next(srv.replies(ResetCmd(characters=(cid,), ascension=10, seed=snum, flags=rflags)))
    f_r = parse_frame(raw_r)

    diff_counts: Counter[tuple[str, str]] = Counter()
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]] = {}
    proto_errs: list[str] = []
    ep_diff_keys: Counter[tuple[str, str]] = Counter()
    divergence = None
    prev_action_desc = "<RESET>"
    zero_diff_steps = 0
    steps = 0
    floor_reached = 0

    limit = len(raw_steps) if max_steps <= 0 else min(len(raw_steps), max_steps)
    for st in range(limit):
        rf, act_c, _n_act, _lb = raw_steps[st]
        f_c = parse_frame(rf)
        fl_c = int(f_c.glob[S.G.TOTAL_FLOOR])
        kind_c = S.Kind(int(f_c.glob[S.G.KIND])).name
        floor_reached = max(floor_reached, fl_c)
        ctx = {"role": role, "seed": meta["seed"], "step": st, "floor": fl_c, "kind": kind_c}

        if len(proto_errs) < 5:
            proto_errs.extend(check_rs_proto(f_r, ctx))

        if f_r.is_terminal:
            divergence = {
                **ctx,
                "type": "EARLY_TERMINAL",
                "act_index": int(f_c.glob[S.G.ACT_INDEX]),
                "encounter": _encounter_desc(f_c, voc),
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
                "encounter": _encounter_desc(f_c, voc),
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
                "encounter": _encounter_desc(f_c, voc),
                "prev_action": prev_action_desc,
                "details": {
                    "cs_pick": d_c[act_c] if 0 <= act_c < len(d_c) else str(act_c),
                    "cs_only": [d_c[i] for i in range(len(d_c)) if i not in m_cr][:12],
                    "rs_only": [d_r[j] for j in range(len(d_r)) if j not in set(m_cr.values())][:12],
                },
            }
            break

        sk = diff_all_v22(f_c, f_r, diff_counts, diff_examples, ctx)
        ep_diff_keys.update(sk)
        steps += 1
        if not sk:
            zero_diff_steps += 1

        prev_action_desc = d_c[act_c] if 0 <= act_c < len(d_c) else str(act_c)
        raw_r = next(srv.replies(StepCmd(step_id=srv.step_id, action_index=m_cr[act_c])))
        f_r = parse_frame(raw_r)

    if divergence is None and limit == len(raw_steps):
        want_res = 1 if meta["win"] else 2
        if not f_r.is_terminal:
            divergence = {
                "role": role, "seed": meta["seed"], "step": limit, "floor": floor_reached,
                "act_index": -1, "kind": "END", "encounter": "", "prev_action": prev_action_desc,
                "type": "LATE_TERMINAL", "details": {"rs_terminal": False, "cs_win": meta["win"]},
            }
        elif int(f_r.result) != want_res:
            divergence = {
                "role": role, "seed": meta["seed"], "step": limit, "floor": floor_reached,
                "act_index": -1, "kind": "END", "encounter": "", "prev_action": prev_action_desc,
                "type": "TERMINAL_RESULT_MISMATCH", "details": {"rs_result": int(f_r.result), "cs_win": meta["win"]},
            }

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
        "ep_diff_keys": ep_diff_keys,
        "kind_stats": {},
        "kl_diff_sum": {},
        "kl_diff_miss": {},
        "worst_steps": [],
    }


def run_episode_scored(
    role: str,
    meta: dict[str, Any],
    rflags: int,
    raw_steps: list[tuple[bytes, int, int, bytes]],
    assets: rh.Assets,
    pol: Any,
    tok: Any,
    removal: Any,
    max_steps: int,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Replays one episode with batched GPU policy evaluation before every step."""
    voc = assets.vocab
    srv = rh.Server(assets, max_decisions=2000, turn_cap=500)
    cid = voc.id("character", role)
    snum = hl.seed_to_num(meta["seed"])
    raw_r = next(srv.replies(ResetCmd(characters=(cid,), ascension=10, seed=snum, flags=rflags)))
    f_r = parse_frame(raw_r)

    # Saved v2.2 shard logits are raw unmasked pre-ban logits; forced shard actions can bypass CycleBan.
    cb_r = None
    _ = removal

    diff_counts: Counter[tuple[str, str]] = Counter()
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]] = {}
    proto_errs: list[str] = []
    ep_diff_keys: Counter[tuple[str, str]] = Counter()
    kind_stats: dict[str, list[Any]] = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])  # n, hits, sum_kl, max_kl, sum_ld
    kl_diff_sum: Counter[tuple[str, str]] = Counter()
    kl_diff_miss: Counter[tuple[str, str]] = Counter()
    worst_heap: list[tuple[float, int, dict[str, Any]]] = []
    uid_seq = 0

    divergence = None
    prev_action_desc = "<RESET>"
    zero_diff_steps = 0
    steps = 0
    floor_reached = 0
    pending: list[dict[str, Any]] = []

    def flush_pending() -> None:
        nonlocal uid_seq
        if not pending:
            return
        samples = [p["sample"] for p in pending]
        na = np.array([p["nr"] for p in pending], dtype=np.int64)
        out = pol.finish(pol.launch(samples, na))
        for idx, p in enumerate(pending):
            nr = p["nr"]
            z_r = out.logits[idx, :nr]
            z_c, lp_c = _shard_logp(p["lb"])
            m, a_r = _policy_metrics_masked(z_c, lp_c, p["act_c"], z_r, p["m_cr"])
            if m is None or len(z_c) <= 1:
                continue
            t1, kl, ld = m
            ks = kind_stats[p["kind"]]
            ks[0] += 1
            ks[1] += int(t1)
            ks[2] += kl
            if kl > ks[3]:
                ks[3] = kl
            ks[4] += ld
            for k in p["sk"]:
                kl_diff_sum[k] += kl
                if not t1:
                    kl_diff_miss[k] += 1
            if kl > 0.01 or not t1:
                item = {
                    "kl": round(kl, 5),
                    "ld": round(ld, 4),
                    "top1": bool(t1),
                    "role": role,
                    "seed": meta["seed"],
                    "step": p["step"],
                    "floor": p["floor"],
                    "kind": p["kind"],
                    "cs_act": p["cs_act_desc"],
                    "rs_act": p["d_r"][a_r] if 0 <= a_r < len(p["d_r"]) else str(a_r),
                    "diffs": sorted(f"{k[0]}.{k[1]}" for k in p["sk"])[:12],
                }
                uid_seq += 1
                entry = (kl, uid_seq, item)
                if len(worst_heap) < 25:
                    heapq.heappush(worst_heap, entry)
                elif kl > worst_heap[0][0]:
                    heapq.heapreplace(worst_heap, entry)
        pending.clear()

    limit = len(raw_steps) if max_steps <= 0 else min(len(raw_steps), max_steps)
    for st in range(limit):
        rf, act_c, _n_act, lb = raw_steps[st]
        f_c = parse_frame(rf)
        fl_c = int(f_c.glob[S.G.TOTAL_FLOOR])
        kind_c = S.Kind(int(f_c.glob[S.G.KIND])).name
        floor_reached = max(floor_reached, fl_c)
        ctx = {"role": role, "seed": meta["seed"], "step": st, "floor": fl_c, "kind": kind_c}

        if len(proto_errs) < 5:
            proto_errs.extend(check_rs_proto(f_r, ctx))

        if f_r.is_terminal:
            divergence = {
                **ctx,
                "type": "EARLY_TERMINAL",
                "act_index": int(f_c.glob[S.G.ACT_INDEX]),
                "encounter": _encounter_desc(f_c, voc),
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
                "encounter": _encounter_desc(f_c, voc),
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
                "encounter": _encounter_desc(f_c, voc),
                "prev_action": prev_action_desc,
                "details": {
                    "cs_pick": d_c[act_c] if 0 <= act_c < len(d_c) else str(act_c),
                    "cs_only": [d_c[i] for i in range(len(d_c)) if i not in m_cr][:12],
                    "rs_only": [d_r[j] for j in range(len(d_r)) if j not in set(m_cr.values())][:12],
                },
            }
            break

        sk = diff_all_v22(f_c, f_r, diff_counts, diff_examples, ctx)
        ep_diff_keys.update(sk)
        steps += 1
        if not sk:
            zero_diff_steps += 1

        sample_r = tok.encode(f_r)
        if cb_r is not None:
            cb_r.observe(f_r, sample_r)
        act_rs = m_cr[act_c]
        pending.append({
            "sample": sample_r,
            "nr": f_r.n_actions,
            "lb": lb,
            "act_c": act_c,
            "m_cr": m_cr,
            "step": st,
            "floor": fl_c,
            "kind": kind_c,
            "sk": sk,
            "cs_act_desc": d_c[act_c] if 0 <= act_c < len(d_c) else str(act_c),
            "d_r": d_r,
        })
        if cb_r is not None:
            cb_r.record(f_r, act_rs)
        if len(pending) >= batch_size:
            flush_pending()

        prev_action_desc = d_c[act_c] if 0 <= act_c < len(d_c) else str(act_c)
        raw_r = next(srv.replies(StepCmd(step_id=srv.step_id, action_index=act_rs)))
        f_r = parse_frame(raw_r)

    flush_pending()

    if divergence is None and limit == len(raw_steps):
        want_res = 1 if meta["win"] else 2
        if not f_r.is_terminal:
            divergence = {
                "role": role, "seed": meta["seed"], "step": limit, "floor": floor_reached,
                "act_index": -1, "kind": "END", "encounter": "", "prev_action": prev_action_desc,
                "type": "LATE_TERMINAL", "details": {"rs_terminal": False, "cs_win": meta["win"]},
            }
        elif int(f_r.result) != want_res:
            divergence = {
                "role": role, "seed": meta["seed"], "step": limit, "floor": floor_reached,
                "act_index": -1, "kind": "END", "encounter": "", "prev_action": prev_action_desc,
                "type": "TERMINAL_RESULT_MISMATCH", "details": {"rs_result": int(f_r.result), "cs_win": meta["win"]},
            }

    worst_list = [e[2] for e in sorted(worst_heap, key=lambda x: -x[0])]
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
        "ep_diff_keys": ep_diff_keys,
        "kind_stats": dict(kind_stats),
        "kl_diff_sum": kl_diff_sum,
        "kl_diff_miss": kl_diff_miss,
        "worst_steps": worst_list,
    }


_WORKER_ASSETS: rh.Assets | None = None


def _init_cpu_worker(vocab_path: str, catalog_path: str) -> None:
    global _WORKER_ASSETS
    _WORKER_ASSETS = rh.Assets(vocab_path, catalog_path)


def _cpu_worker_task(args: tuple[str, dict[str, Any], int, list[tuple[bytes, int, int, bytes]], int]) -> dict[str, Any]:
    role, meta, rflags, raw_steps, max_steps = args
    assert _WORKER_ASSETS is not None
    return run_episode_cpu(role, meta, rflags, raw_steps, _WORKER_ASSETS, max_steps)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("s12", "s96", "s256", "s1000", "s6000", "custom"))
    parser.add_argument("--tag", default="")
    parser.add_argument("--roles", default="")
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--score-policy", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--cache-key", default="")
    parser.add_argument("--seed-file", default="")
    args = parser.parse_args()

    role_filter = {r.strip().upper() for r in args.roles.split(",") if r.strip()} or None
    seed_map = select_stage_seeds(args.stage, role_filter, args.seed_file)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    cache_key = args.cache_key or (Path(args.seed_file).stem if args.stage == "custom" else args.stage)
    cache_prefix = "full" if args.score_policy else "cpu"
    tag = args.tag or f"{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}"

    spec = tomllib.loads(hl.DEFAULT_CS_CFG.read_text(encoding="utf-8"))
    vocab_path, catalog_path = spec["vocab"], spec["catalog"]

    t0 = time.perf_counter()
    agg_diffs: Counter[tuple[str, str]] = Counter()
    agg_examples: dict[tuple[str, str], list[dict[str, Any]]] = {}
    agg_kl_sum: Counter[tuple[str, str]] = Counter()
    agg_kl_miss: Counter[tuple[str, str]] = Counter()
    agg_kind: dict[str, list[Any]] = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])
    worst_heap: list[tuple[float, int, dict[str, Any]]] = []
    uid_seq = 0
    proto_errs: list[str] = []
    divergences: list[dict[str, Any]] = []
    role_summaries: dict[str, Any] = {}

    if args.score_policy:
        import torch
        from spire.evalpanel import TorchPolicy, load_policy_net

        assets = rh.Assets(vocab_path, catalog_path)
        for role, seeds in seed_map.items():
            ckpt = sorted(hl.CKPT_DIR.glob(f"{role}-*-ema.pt"))[0]
            net, tok, _st, _extra = load_policy_net(ckpt, device="cuda")
            pol = TorchPolicy(net, tok, mode="greedy", use_graphs=False)
            removal = (
                hl.load_rule(assets.vocab, tok.config.removal_ratings)
                if (tok.config.removal_rule and tok.config.removal_ratings)
                else None
            )
            rt0 = time.perf_counter()
            ep_res = []
            cfile = (cache_dir / f"{cache_prefix}_{cache_key}_{role}.pkl") if cache_dir else None
            for meta, rflags, raw_steps in iter_role_episodes(
                role, set(seeds), cache_file=cfile, drop_logits=False
            ):
                res = run_episode_scored(
                    role, meta, rflags, raw_steps, assets, pol, tok, removal, args.max_steps, args.batch_size
                )
                ep_res.append(res)
            del pol, net
            torch.cuda.empty_cache()

            r_steps = sum(e["steps"] for e in ep_res)
            r_zdiv = sum(1 for e in ep_res if e["zero_div"])
            r_zdiff = sum(e["zero_diff_steps"] for e in ep_res)
            r_n = r_hits = 0
            r_kl = r_ld = 0.0
            for e in ep_res:
                proto_errs.extend(e["proto_errs"])
                if e["divergence"] is not None:
                    divergences.append(e["divergence"])
                agg_diffs.update(e["diff_counts"])
                for k, exs in e["diff_examples"].items():
                    dst = agg_examples.setdefault(k, [])
                    for ex in exs:
                        if len(dst) < 4:
                            dst.append(ex)
                agg_kl_sum.update(e["kl_diff_sum"])
                agg_kl_miss.update(e["kl_diff_miss"])
                for kname, (kn, kh, kkl, kmx, kld) in e["kind_stats"].items():
                    ak = agg_kind[kname]
                    ak[0] += kn; ak[1] += kh; ak[2] += kkl
                    if kmx > ak[3]:
                        ak[3] = kmx
                    ak[4] += kld
                    r_n += kn; r_hits += kh; r_kl += kkl; r_ld += kld
                for w in e["worst_steps"]:
                    uid_seq += 1
                    item = (w["kl"], uid_seq, w)
                    if len(worst_heap) < 25:
                        heapq.heappush(worst_heap, item)
                    elif w["kl"] > worst_heap[0][0]:
                        heapq.heapreplace(worst_heap, item)

            t1_pct = (100.0 * r_hits / r_n) if r_n else 0.0
            mean_kl = (r_kl / r_n) if r_n else 0.0
            zdiff_pct = (100.0 * r_zdiff / r_steps) if r_steps else 0.0
            dt = time.perf_counter() - rt0
            role_summaries[role] = {
                "episodes": len(ep_res),
                "target": len(seeds),
                "zero_div": r_zdiv,
                "steps": r_steps,
                "zero_diff_pct": round(zdiff_pct, 2),
                "scored_steps": r_n,
                "top1_hits": r_hits,
                "top1_pct": round(t1_pct, 3),
                "mean_kl": round(mean_kl, 5),
                "mean_ld": round((r_ld / r_n) if r_n else 0.0, 4),
                "elapsed_s": round(dt, 2),
            }
            print(
                f"[{role:11s}] ep={r_zdiv}/{len(ep_res)} steps={r_steps:6d} 0diff={zdiff_pct:5.1f}% "
                f"top1={t1_pct:6.2f}% KL={mean_kl:.5f} proto_err={len(proto_errs)} ({dt:.1f}s)",
                flush=True,
            )
    else:
        workers = max(1, args.workers)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, initializer=_init_cpu_worker, initargs=(vocab_path, catalog_path)
        ) as ex:
            for role, seeds in seed_map.items():
                rt0 = time.perf_counter()
                ep_res = []
                in_flight: list[concurrent.futures.Future] = []
                cfile = (cache_dir / f"{cache_prefix}_{cache_key}_{role}.pkl") if cache_dir else None
                for meta, rflags, raw_steps in iter_role_episodes(
                    role, set(seeds), cache_file=cfile, drop_logits=True
                ):
                    if workers == 1:
                        global _WORKER_ASSETS
                        if _WORKER_ASSETS is None:
                            _init_cpu_worker(vocab_path, catalog_path)
                        ep_res.append(run_episode_cpu(role, meta, rflags, raw_steps, _WORKER_ASSETS, args.max_steps))
                    else:
                        in_flight.append(
                            ex.submit(_cpu_worker_task, (role, meta, rflags, raw_steps, args.max_steps))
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
                zdiff_pct = (100.0 * r_zdiff / r_steps) if r_steps else 0.0
                dt = time.perf_counter() - rt0
                role_summaries[role] = {
                    "episodes": len(ep_res),
                    "target": len(seeds),
                    "zero_div": r_zdiv,
                    "steps": r_steps,
                    "zero_diff_pct": round(zdiff_pct, 2),
                    "elapsed_s": round(dt, 2),
                }
                print(
                    f"[{role:11s}] ep={r_zdiv}/{len(ep_res)} steps={r_steps:7d} 0diff={zdiff_pct:5.1f}% "
                    f"proto_err={len(proto_errs)} ({dt:.1f}s)",
                    flush=True,
                )

    tot_ep = sum(r["episodes"] for r in role_summaries.values())
    tot_target = sum(r["target"] for r in role_summaries.values())
    tot_zdiv = sum(r["zero_div"] for r in role_summaries.values())
    tot_steps = sum(r["steps"] for r in role_summaries.values())
    tot_scored = sum(r.get("scored_steps", 0) for r in role_summaries.values())
    tot_hits = sum(r.get("top1_hits", 0) for r in role_summaries.values())
    tot_kl = sum(kn_s[2] for kn_s in agg_kind.values())
    tot_zdiff = sum(int(round(r["zero_diff_pct"] * r["steps"] / 100.0)) for r in role_summaries.values())
    elapsed = time.perf_counter() - t0

    diff_board = []
    sort_keys = (
        sorted(agg_diffs, key=lambda k: (-agg_kl_sum.get(k, 0.0), -agg_diffs[k]))
        if args.score_policy
        else sorted(agg_diffs, key=lambda k: -agg_diffs[k])
    )
    for k in sort_keys[:40]:
        cnt = agg_diffs[k]
        skl = agg_kl_sum.get(k, 0.0)
        diff_board.append({
            "key": f"{k[0]}.{k[1]}",
            "steps": cnt,
            "pct_steps": round(100.0 * cnt / max(1, tot_steps), 2),
            "sum_kl": round(skl, 4),
            "mean_kl": round(skl / cnt, 5) if cnt else 0.0,
            "top1_misses": agg_kl_miss.get(k, 0),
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

    kind_summary = {}
    for kname, (kn, kh, kkl, kmx, kld) in sorted(agg_kind.items()):
        kind_summary[kname] = {
            "steps": kn,
            "top1_pct": round(100.0 * kh / max(1, kn), 2),
            "mean_kl": round(kkl / max(1, kn), 5),
            "max_kl": round(kmx, 4),
            "mean_ld": round(kld / max(1, kn), 4),
        }

    divergent_seeds: dict[str, list[str]] = {}
    for dv in divergences:
        divergent_seeds.setdefault(dv["role"], []).append(dv["seed"])

    worst_25 = [e[2] for e in sorted(worst_heap, key=lambda x: -x[0])]
    report = {
        "stage": args.stage,
        "tag": tag,
        "score_policy": args.score_policy,
        "elapsed_s": round(elapsed, 2),
        "episodes_target": tot_target,
        "episodes": tot_ep,
        "zero_div": tot_zdiv,
        "zero_div_pct": round(100.0 * tot_zdiv / max(1, tot_ep), 2),
        "steps_checked": tot_steps,
        "zero_diff_pct": round(100.0 * tot_zdiff / max(1, tot_steps), 2),
        "unique_diff_keys_total": len(agg_diffs),
        "proto_error_count": len(proto_errs),
        "proto_errors_sample": proto_errs[:20],
        "scored_steps": tot_scored,
        "top1_pct": round(100.0 * tot_hits / max(1, tot_scored), 3) if tot_scored else None,
        "mean_kl": round(tot_kl / max(1, tot_scored), 5) if tot_scored else None,
        "roles": role_summaries,
        "kind_summary": kind_summary,
        "divergent_seeds": divergent_seeds,
        "divergence_clusters": cluster_rows,
        "divergences": divergences[:100],
        "diff_leaderboard": diff_board,
        "worst_25_steps": worst_25,
    }

    LADDER_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LADDER_DIR / f"{tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== ALIGN LADDER [{args.stage} / {tag}] ({elapsed:.1f}s) ===", flush=True)
    print(
        f"Zero-Div: {tot_zdiv}/{tot_ep} ({report['zero_div_pct']:.2f}%) | Steps: {tot_steps} | "
        f"0-Diff: {report['zero_diff_pct']:.1f}% | ProtoErrs: {len(proto_errs)}",
        flush=True,
    )
    if tot_scored:
        print(f"Policy vs CS_v22: top1={report['top1_pct']:.2f}% | meanKL={report['mean_kl']:.5f}", flush=True)
        for kname, ks in kind_summary.items():
            print(f"  Kind {kname:13s}: n={ks['steps']:6d} top1={ks['top1_pct']:6.2f}% meanKL={ks['mean_kl']:.5f} maxKL={ks['max_kl']:.4f}")
    print("Top Diff Keys:", [(d["key"], d["steps"], d["sum_kl"], d["top1_misses"]) for d in diff_board[:15]])
    if cluster_rows:
        print("Top Divergence Clusters:", cluster_rows[:10])
    print("Report saved:", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
