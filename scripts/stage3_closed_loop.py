"""Stage 3 End-to-End Closed-Loop Win/Loss Parity harness (s12 -> s96 -> s256 -> s1000 -> s6000).

Layer 1: Double-buffered 6-worker parallel CPU Rust rollouts + CUDA-graph policy inference
with zero forced actions, streaming resumable JSONL results per role.
Layer 2: Contamination-free live synchronized CS_sync vs RS_sync (SpireHost.dll vs rust_host)
adjudication on all raw shard disagreements, Stage-1 divergent seeds, and agreeing audit samples,
with solo (batch=1) re-verification whenever any trajectory differs in a chunk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_SPIRENET_PY = os.environ.get("SPIRENET_PY") or str(Path(os.environ.get("SPIRENET_DIR", "spirenet")) / "py")
if Path(_SPIRENET_PY).is_dir() and _SPIRENET_PY not in sys.path:
    sys.path.insert(0, _SPIRENET_PY)

import host_lockstep as hl
import rust_host as rh
import stage2_policy_align as s2
import v22_shard_align as va

from spire import schema as S
from spire.actor import group_ranges
from spire.host import HostProcess
from spire.proto import ResetCmd, StepCmd, parse_frame
from spire.removal import load_rule
from spire.tokenize import Tokenizer

STAGE3_LADDER_DIR = Path(__file__).resolve().parent.parent / "reports/stage3_ladder"
SHARD_ROOT = Path(os.environ.get("SPIRE_SHARD_ROOT", str(hl.DATA_DIR / "trajectories/v2.2")))
STAGE1_DIV_SEEDS: dict[str, tuple[str, ...]] = {
    "IRONCLAD": ("SW68Z6FM7WFN",),
    "REGENT": ("EU9W076Y2P1K",),
    "NECROBINDER": ("0NTEEB4HJVX5",),
    "FOOL": ("L99SSP6FT8W2",),
}


def _audit_hash_hex(role: str, seed: str) -> bytes:
    return hashlib.blake2b(f"stage3-audit:{role}:{seed}".encode("utf-8"), digest_size=8).digest()


def _load_shard_episodes(role: str) -> dict[str, dict[str, Any]]:
    ep_path = SHARD_ROOT / role / "episodes.jsonl"
    out: dict[str, dict[str, Any]] = {}
    for line in ep_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out[str(d["seed"])] = d
    return out


def _load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if "seed" in rec:
                    out[str(rec["seed"])] = rec
            except json.JSONDecodeError:
                continue
    return out


def _rust_env_worker(
    conn: Any,
    vocab_path: str,
    catalog_path: str,
    tok_cfg: Any,
    role: str,
    rflags: int,
    max_decisions: int,
) -> None:
    """Dedicated CPU worker owning up to `slots_per_worker` in-process Rust episodes."""
    assets = rh.Assets(vocab_path, catalog_path)
    tok = Tokenizer(assets.vocab, tok_cfg)
    rem = load_rule(assets.vocab, tok_cfg.removal_ratings) if (tok_cfg.removal_rule and tok_cfg.removal_ratings) else None
    cid = assets.vocab.id("character", role)
    srvs: dict[int, rh.Server] = {}
    cbs: dict[int, Any] = {}
    frames: dict[int, Any] = {}
    steps: dict[int, int] = {}
    floors: dict[int, int] = {}
    guards: dict[int, int] = {}

    while True:
        msg = conn.recv()
        if msg is None:
            break
        cmd = msg[0]
        if cmd == "RESET_BATCH":
            out = []
            reset_slots = []
            reset_frames = []
            for slot, seed in msg[1]:
                srv = rh.Server(assets, max_decisions=max_decisions, turn_cap=500)
                cb = s2.make_cb(tok, rem)
                raw = next(srv.replies(ResetCmd(characters=(cid,), ascension=10, seed=hl.seed_to_num(seed), flags=rflags)))
                f = parse_frame(raw)
                srvs[slot] = srv
                cbs[slot] = cb
                frames[slot] = f
                steps[slot] = 0
                guards[slot] = 0
                if f.is_terminal:
                    floors[slot] = 0
                    out.append((slot, True, int(f.result), 0, 0, 0, None, 0))
                    del srvs[slot], cbs[slot], frames[slot], steps[slot], floors[slot], guards[slot]
                else:
                    floors[slot] = int(f.glob[S.G.TOTAL_FLOOR])
                    reset_slots.append(slot)
                    reset_frames.append(f)
            if reset_frames:
                samps = tok.encode_batch(reset_frames, sort=False).samples(copy=True)
                for slot, f, sc in zip(reset_slots, reset_frames, samps):
                    cbs[slot].observe(f, sc)
                    out.append((slot, False, 0, 0, floors[slot], 0, sc, int(f.n_actions)))
            conn.send(out)

        elif cmd == "STEP_BATCH":
            done_out = []
            live_slots = []
            live_frames = []
            for slot, a in msg[1]:
                f = frames[slot]
                cb = cbs[slot]
                if a in cb.active_bans:
                    guards[slot] += 1
                    cb.observed = None
                else:
                    cb.record(f, a)
                steps[slot] += 1
                srv = srvs[slot]
                raw = next(srv.replies(StepCmd(step_id=srv.step_id, action_index=a)))
                nf = parse_frame(raw)
                frames[slot] = nf
                if nf.is_terminal or steps[slot] >= max_decisions:
                    res = int(nf.result) if nf.is_terminal else 0
                    done_out.append((slot, True, res, steps[slot], floors[slot], guards[slot], None, 0))
                    del srvs[slot], cbs[slot], frames[slot], steps[slot], floors[slot], guards[slot]
                else:
                    floors[slot] = max(floors[slot], int(nf.glob[S.G.TOTAL_FLOOR]))
                    live_slots.append(slot)
                    live_frames.append(nf)
            if live_frames:
                samps = tok.encode_batch(live_frames, sort=False).samples(copy=True)
                for slot, nf, sc in zip(live_slots, live_frames, samps):
                    cbs[slot].observe(nf, sc)
                    done_out.append((slot, False, 0, steps[slot], floors[slot], guards[slot], sc, int(nf.n_actions)))
            conn.send(done_out)


def _gpu_infer_group(
    pol: Any,
    tok: Any,
    ready: list[tuple[int, int, Any, int]],
    min_group: int = 8,
    max_batch: int = 32,
) -> dict[int, list[tuple[int, int]]]:
    """Bucket-sorts ready items, runs CUDA-graph batched inference, returns per-worker (slot, action) list."""
    ordered = sorted(ready, key=lambda x: x[2].n_tokens)
    ntok = np.array([x[2].n_tokens for x in ordered], dtype=np.int64)
    buckets = tok.bucket_of(ntok)
    by_w: dict[int, list[tuple[int, int]]] = {}
    for lo, hi in group_ranges(buckets, min_group=min_group, max_batch=max_batch):
        chunk = ordered[lo:hi]
        samps = [x[2] for x in chunk]
        nas = np.array([x[3] for x in chunk], dtype=np.int64)
        out = pol.finish(pol.launch(samps, nas))
        for idx, (w, slot, _sc, _na) in enumerate(chunk):
            by_w.setdefault(w, []).append((slot, int(out.actions[idx])))
    return by_w


def run_role_rust_closed_loop(
    role: str,
    seeds: list[str],
    out_jsonl: Path,
    vocab_path: str,
    catalog_path: str,
    n_workers: int,
    slots_per_worker: int,
    max_decisions: int,
    max_graphs: int,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Layer 1: Resumable double-buffered 6-worker Rust closed-loop rollout."""
    done_map = _load_jsonl_map(out_jsonl)
    pending = [s for s in seeds if s not in done_map]
    if not pending:
        return done_map, 0.0

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tok_cfg = s2._extract_tok_configs([role])[role]
    ckpt = sorted(hl.CKPT_DIR.glob(f"{role}-*-ema.pt"))[0]

    ctx = mp.get_context("spawn")
    conns: list[Any] = []
    procs: list[Any] = []
    for _ in range(n_workers):
        p_conn, c_conn = ctx.Pipe()
        p = ctx.Process(
            target=_rust_env_worker,
            args=(c_conn, vocab_path, catalog_path, tok_cfg, role, va.V22_FLAGS, max_decisions),
        )
        p.start()
        c_conn.close()
        conns.append(p_conn)
        procs.append(p)

    import torch
    from spire.evalpanel import TorchPolicy, load_policy_net

    net = tok = pol = None
    t0 = time.perf_counter()
    new_steps = 0
    new_wins = 0
    new_done = 0
    caps = 0
    cb_guards_tot = 0

    try:
        net, tok, ver, _extra = load_policy_net(ckpt, device="cuda", weights="ema")
        pol = TorchPolicy(net, tok, mode="greedy", use_graphs=True, max_graphs=max_graphs, version=ver, include_pwin=False)

        use_double = n_workers >= 2 and (n_workers % 2 == 0)
        if use_double:
            mid = n_workers // 2
            groups = [list(range(0, mid)), list(range(mid, n_workers))]
        else:
            groups = [list(range(n_workers))]

        seed_iter = iter(pending)
        slot_seed: dict[tuple[int, int], str] = {}
        grp_state = ["IDLE" for _ in groups]
        grp_in_flight: list[list[int]] = [[] for _ in groups]
        grp_ready: list[list[tuple[int, int, Any, int]]] = [[] for _ in groups]

        fp = open(out_jsonl, "a", encoding="utf-8")
        try:
            def _handle_replies(g: int, ws: list[int], allow_refill: bool) -> None:
                nonlocal new_done, new_wins, caps, cb_guards_tot
                refill_by_w: dict[int, list[tuple[int, str]]] = {}
                for w in ws:
                    for slot, is_done, res, st, fl, grd, sc, na in conns[w].recv():
                        if is_done:
                            sd = slot_seed.pop((w, slot))
                            win = res == 1
                            rec = {
                                "role": role,
                                "seed": sd,
                                "win": win,
                                "result": res,
                                "floor": fl,
                                "steps": st,
                                "cb_guards": grd,
                            }
                            fp.write(json.dumps(rec) + "\n")
                            fp.flush()
                            done_map[sd] = rec
                            new_done += 1
                            new_wins += int(win)
                            if res not in (1, 2):
                                caps += 1
                            cb_guards_tot += grd
                            if new_done % 50 == 0:
                                el = max(time.perf_counter() - t0, 1e-9)
                                print(
                                    f"  [{role:11s}] {len(done_map)}/{len(seeds)} (+{new_done}) | "
                                    f"newWR={new_wins}/{new_done} ({100*new_wins/new_done:.1f}%) | "
                                    f"{new_steps/el:.1f} dec/s ({new_done/el*3600:.0f} g/hr) | "
                                    f"caps={caps} guards={cb_guards_tot}",
                                    flush=True,
                                )
                            if allow_refill:
                                nsd = next(seed_iter, None)
                                if nsd is not None:
                                    slot_seed[(w, slot)] = nsd
                                    refill_by_w.setdefault(w, []).append((slot, nsd))
                        else:
                            grp_ready[g].append((w, slot, sc, na))

                while refill_by_w:
                    r_ws = []
                    for w, batch in refill_by_w.items():
                        conns[w].send(("RESET_BATCH", batch))
                        r_ws.append(w)
                    refill_by_w = {}
                    for w in r_ws:
                        for slot, is_done, res, st, fl, grd, sc, na in conns[w].recv():
                            if is_done:
                                sd = slot_seed.pop((w, slot))
                                win = res == 1
                                rec = {
                                    "role": role,
                                    "seed": sd,
                                    "win": win,
                                    "result": res,
                                    "floor": fl,
                                    "steps": st,
                                    "cb_guards": grd,
                                }
                                fp.write(json.dumps(rec) + "\n")
                                fp.flush()
                                done_map[sd] = rec
                                new_done += 1
                                new_wins += int(win)
                                if res not in (1, 2):
                                    caps += 1
                                cb_guards_tot += grd
                                if allow_refill:
                                    nsd = next(seed_iter, None)
                                    if nsd is not None:
                                        slot_seed[(w, slot)] = nsd
                                        refill_by_w.setdefault(w, []).append((slot, nsd))
                            else:
                                grp_ready[g].append((w, slot, sc, na))

            # Initial fill for every group
            for g, ws in enumerate(groups):
                init_ws = []
                for w in ws:
                    batch = []
                    for s in range(slots_per_worker):
                        sd = next(seed_iter, None)
                        if sd is None:
                            break
                        slot_seed[(w, s)] = sd
                        batch.append((s, sd))
                    if batch:
                        conns[w].send(("RESET_BATCH", batch))
                        init_ws.append(w)
                if init_ws:
                    grp_state[g] = "RESETTING"
                    grp_in_flight[g] = init_ws

            for g in range(len(groups)):
                if grp_state[g] == "RESETTING":
                    _handle_replies(g, grp_in_flight[g], allow_refill=True)
                    grp_in_flight[g] = []
                    grp_state[g] = "IDLE"

            g = 0
            while any(grp_ready) or any(s != "IDLE" for s in grp_state):
                if len(groups) == 1:
                    if grp_ready[0]:
                        by_w = _gpu_infer_group(pol, tok, grp_ready[0], min_group=8, max_batch=32)
                        new_steps += len(grp_ready[0])
                        grp_ready[0] = []
                        step_ws = []
                        for w, pairs in by_w.items():
                            conns[w].send(("STEP_BATCH", pairs))
                            step_ws.append(w)
                        _handle_replies(0, step_ws, allow_refill=True)
                    continue

                if grp_state[g] == "IDLE" and grp_ready[g]:
                    by_w = _gpu_infer_group(pol, tok, grp_ready[g], min_group=8, max_batch=32)
                    new_steps += len(grp_ready[g])
                    grp_ready[g] = []
                    step_ws = []
                    for w, pairs in by_w.items():
                        conns[w].send(("STEP_BATCH", pairs))
                        step_ws.append(w)
                    if step_ws:
                        grp_state[g] = "STEPPING"
                        grp_in_flight[g] = step_ws

                other = 1 - g
                if grp_state[other] != "IDLE":
                    _handle_replies(other, grp_in_flight[other], allow_refill=True)
                    grp_in_flight[other] = []
                    grp_state[other] = "IDLE"

                g = other
                if grp_state[g] == "IDLE" and not grp_ready[g] and grp_state[other] != "IDLE":
                    g = other
        finally:
            fp.close()
    finally:
        for c in conns:
            try:
                c.send(None)
                c.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
        if pol is not None:
            del pol
        if net is not None:
            del net
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    return done_map, dt


def _run_sync_loop(
    chunk_seeds: list[str],
    reset_fn: Callable[[int, str], Any],
    step_fn: Callable[[int, int], Any],
    pol: Any,
    tok: Any,
    rem: Any,
    max_decisions: int,
) -> list[dict[str, Any]]:
    """Shared synchronized closed-loop executor parameterized by host reset/step callables."""
    n = len(chunk_seeds)
    cbs = [s2.make_cb(tok, rem) for _ in range(n)]
    frames = [reset_fn(i, sd) for i, sd in enumerate(chunk_seeds)]
    steps = [0] * n
    floors = [0 if f.is_terminal else int(f.glob[S.G.TOTAL_FLOOR]) for f in frames]
    acts: list[list[int]] = [[] for _ in range(n)]
    guards = [0] * n
    alive = [i for i, f in enumerate(frames) if not f.is_terminal]

    while alive:
        f_batch = [frames[i] for i in alive]
        samps = tok.encode_batch(f_batch, sort=False).samples(copy=False)
        for k, i in enumerate(alive):
            cbs[i].observe(frames[i], samps[k])
        nas = np.array([frames[i].n_actions for i in alive], dtype=np.int64)
        out = pol.finish(pol.launch(samps, nas))
        next_alive = []
        for k, i in enumerate(alive):
            a = int(out.actions[k])
            if a in cbs[i].active_bans:
                guards[i] += 1
                cbs[i].observed = None
            else:
                cbs[i].record(frames[i], a)
            acts[i].append(a)
            steps[i] += 1
            nf = step_fn(i, a)
            frames[i] = nf
            if not nf.is_terminal and steps[i] < max_decisions:
                floors[i] = max(floors[i], int(nf.glob[S.G.TOTAL_FLOOR]))
                next_alive.append(i)
        alive = next_alive

    return [
        {
            "seed": sd,
            "win": bool(frames[i].is_terminal and int(frames[i].result) == 1),
            "result": int(frames[i].result) if frames[i].is_terminal else 0,
            "floor": floors[i],
            "steps": steps[i],
            "acts": acts[i],
            "cb_guards": guards[i],
        }
        for i, sd in enumerate(chunk_seeds)
    ]


def _first_act_diff_step(rc: dict[str, Any], rr: dict[str, Any]) -> int | None:
    ac, ar = rc["acts"], rr["acts"]
    m = min(len(ac), len(ar))
    for t in range(m):
        if ac[t] != ar[t]:
            return t
    if len(ac) != len(ar) or rc["win"] != rr["win"]:
        return m
    return None


def _diagnose_first_closed_loop_diff(
    cs_host: HostProcess,
    role: str,
    seed: str,
    pol: Any,
    tok: Any,
    rem: Any,
    assets: rh.Assets,
    max_decisions: int,
) -> dict[str, Any] | None:
    """Runs 1 solo side-by-side CS vs RS closed-loop run to capture the exact first divergence."""
    voc = assets.vocab
    cid = voc.id("character", role)
    snum = hl.seed_to_num(seed)
    srv = rh.Server(assets, max_decisions=max_decisions, turn_cap=500)
    cb_c = s2.make_cb(tok, rem)
    cb_r = s2.make_cb(tok, rem)
    f_c = cs_host.reset(snum, (cid,), 10, flags=va.V22_FLAGS)
    f_r = parse_frame(next(srv.replies(ResetCmd(characters=(cid,), ascension=10, seed=snum, flags=va.V22_FLAGS))))

    for st in range(max_decisions):
        if f_c.is_terminal or f_r.is_terminal:
            if f_c.is_terminal != f_r.is_terminal or int(f_c.result) != int(f_r.result):
                return {
                    "step": st,
                    "floor": int(f_c.glob[S.G.TOTAL_FLOOR]) if not f_c.is_terminal else -1,
                    "kind": S.Kind(int(f_c.glob[S.G.KIND])).name if not f_c.is_terminal else "END",
                    "reason": "TERMINAL_MISMATCH",
                    "cs_term": bool(f_c.is_terminal),
                    "rs_term": bool(f_r.is_terminal),
                    "cs_res": int(f_c.result) if f_c.is_terminal else -1,
                    "rs_res": int(f_r.result) if f_r.is_terminal else -1,
                }
            return None

        fl_c = int(f_c.glob[S.G.TOTAL_FLOOR])
        kind_c = S.Kind(int(f_c.glob[S.G.KIND])).name
        state_err = hl.check_state_parity(f_c, f_r, voc)
        if state_err:
            return {
                "step": st,
                "floor": fl_c,
                "kind": kind_c,
                "reason": "STATE_DIVERGENCE",
                "state_err": {
                    k: [list(v[0]) if isinstance(v[0], list) else v[0], list(v[1]) if isinstance(v[1], list) else v[1]]
                    for k, v in state_err.items()
                },
            }

        ex_c, rl_c, d_c = hl.build_action_keys(f_c, voc)
        ex_r, rl_r, d_r = hl.build_action_keys(f_r, voc)
        m_cr = hl.match_actions((ex_c, rl_c), (ex_r, rl_r))
        if len(m_cr) != len(ex_c) or len(ex_r) != len(ex_c):
            return {
                "step": st,
                "floor": fl_c,
                "kind": kind_c,
                "reason": "ACTION_SET_MISMATCH",
                "cs_only": [d_c[i] for i in range(len(d_c)) if i not in m_cr][:8],
                "rs_only": [d_r[j] for j in range(len(d_r)) if j not in set(m_cr.values())][:8],
            }

        sc = tok.encode_batch([f_c], sort=False).samples(copy=False)[0]
        sr = tok.encode_batch([f_r], sort=False).samples(copy=False)[0]
        cb_c.observe(f_c, sc)
        cb_r.observe(f_r, sr)
        oc = pol.finish(pol.launch([sc], np.array([f_c.n_actions], dtype=np.int64)))
        or_ = pol.finish(pol.launch([sr], np.array([f_r.n_actions], dtype=np.int64)))
        ac = int(oc.actions[0])
        ar = int(or_.actions[0])

        if m_cr.get(ac) != ar:
            d_cnt: Counter[tuple[str, str]] = Counter()
            sk = va.diff_all_v22(f_c, f_r, d_cnt, {}, {"role": role, "seed": seed, "step": st, "floor": fl_c, "kind": kind_c})
            cb_c.observed = None
            cb_r.observed = None
            return {
                "step": st,
                "floor": fl_c,
                "kind": kind_c,
                "reason": "POLICY_ACTION_FLIP",
                "cs_act": d_c[ac] if 0 <= ac < len(d_c) else str(ac),
                "rs_act": d_r[ar] if 0 <= ar < len(d_r) else str(ar),
                "diff_keys": sorted(f"{k[0]}.{k[1]}" for k in sk)[:15],
            }

        cb_c.record(f_c, ac)
        cb_r.record(f_r, ar)
        f_c = cs_host.step(ac)
        f_r = parse_frame(next(srv.replies(StepCmd(step_id=srv.step_id, action_index=ar))))
    return None


def adjudicate_role_sync(
    role: str,
    adj_seeds: list[str],
    sh_map: dict[str, dict[str, Any]],
    rs_map: dict[str, dict[str, Any]],
    adj_jsonl: Path,
    vocab_path: str,
    catalog_path: str,
    cs_cfg: Any,
    n_cs_hosts: int,
    max_decisions: int,
    max_graphs: int,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Layer 2: Contamination-free live synchronized CS_sync vs RS_sync adjudication."""
    adj_map = _load_jsonl_map(adj_jsonl)
    todo = [s for s in adj_seeds if s not in adj_map]
    if not todo:
        return adj_map, 0.0

    adj_jsonl.parent.mkdir(parents=True, exist_ok=True)
    assets = rh.Assets(vocab_path, catalog_path)
    cid = assets.vocab.id("character", role)
    ckpt = sorted(hl.CKPT_DIR.glob(f"{role}-*-ema.pt"))[0]

    import torch
    from spire.evalpanel import TorchPolicy, load_policy_net

    net = tok = pol = None
    hosts: list[HostProcess] = []
    t0 = time.perf_counter()

    try:
        net, tok, ver, _extra = load_policy_net(ckpt, device="cuda", weights="ema")
        pol = TorchPolicy(net, tok, mode="greedy", use_graphs=True, max_graphs=max_graphs, version=ver, include_pwin=False)
        rem = load_rule(assets.vocab, tok.config.removal_ratings) if tok.config.removal_rule else None

        k_hosts = max(1, min(n_cs_hosts, len(todo)))
        hosts = [HostProcess(cs_cfg) for _ in range(k_hosts)]

        fp = open(adj_jsonl, "a", encoding="utf-8")
        try:
            def _run_one_cs(h: HostProcess, sd: str) -> dict[str, Any]:
                return _run_sync_loop(
                    [sd],
                    lambda _i, s: h.reset(hl.seed_to_num(s), (cid,), 10, flags=va.V22_FLAGS),
                    lambda _i, a: h.step(a),
                    pol,
                    tok,
                    rem,
                    max_decisions,
                )[0]

            def _run_one_rs(sd: str) -> dict[str, Any]:
                srv = rh.Server(assets, max_decisions=max_decisions, turn_cap=500)
                return _run_sync_loop(
                    [sd],
                    lambda _i, s: parse_frame(
                        next(srv.replies(ResetCmd(characters=(cid,), ascension=10, seed=hl.seed_to_num(s), flags=va.V22_FLAGS)))
                    ),
                    lambda _i, a: parse_frame(next(srv.replies(StepCmd(step_id=srv.step_id, action_index=a)))),
                    pol,
                    tok,
                    rem,
                    max_decisions,
                )[0]

            for start in range(0, len(todo), k_hosts):
                chunk = todo[start : start + k_hosts]
                m = len(chunk)
                cs_res = _run_sync_loop(
                    chunk,
                    lambda i, s: hosts[i].reset(hl.seed_to_num(s), (cid,), 10, flags=va.V22_FLAGS),
                    lambda i, a: hosts[i].step(a),
                    pol,
                    tok,
                    rem,
                    max_decisions,
                )
                srvs = [rh.Server(assets, max_decisions=max_decisions, turn_cap=500) for _ in range(m)]
                rs_res = _run_sync_loop(
                    chunk,
                    lambda i, s: parse_frame(
                        next(srvs[i].replies(ResetCmd(characters=(cid,), ascension=10, seed=hl.seed_to_num(s), flags=va.V22_FLAGS)))
                    ),
                    lambda i, a: parse_frame(next(srvs[i].replies(StepCmd(step_id=srvs[i].step_id, action_index=a)))),
                    pol,
                    tok,
                    rem,
                    max_decisions,
                )

                first_divs = [_first_act_diff_step(rc, rr) for rc, rr in zip(cs_res, rs_res)]
                diff_steps = [d for d in first_divs if d is not None]
                earliest_div = min(diff_steps) if diff_steps else None

                for idx, sd in enumerate(chunk):
                    rc = cs_res[idx]
                    rr = rs_res[idx]
                    solo_verified = m == 1
                    if m > 1 and earliest_div is not None:
                        if rc["win"] != rr["win"] or rc["steps"] != rr["steps"] or max(rc["steps"], rr["steps"]) > earliest_div:
                            rc = _run_one_cs(hosts[0], sd)
                            rr = _run_one_rs(sd)
                            solo_verified = True

                    same_traj = (
                        rc["win"] == rr["win"]
                        and rc["steps"] == rr["steps"]
                        and rc["floor"] == rr["floor"]
                        and rc["acts"] == rr["acts"]
                    )
                    sh_w = bool(sh_map[sd]["win"])
                    rs_c_w = bool(rs_map[sd]["win"]) if sd in rs_map else None
                    c_w = bool(rc["win"])
                    r_w = bool(rr["win"])

                    first_diff = None
                    if c_w != r_w:
                        verdict = "TRUE_WIN_MISMATCH"
                        first_diff = _diagnose_first_closed_loop_diff(
                            hosts[0], role, sd, pol, tok, rem, assets, max_decisions
                        )
                    elif c_w == sh_w:
                        verdict = "AGREE_ALL"
                    else:
                        verdict = "BF16_BATCH_JITTER"

                    rec = {
                        "role": role,
                        "seed": sd,
                        "shard_win": sh_w,
                        "rs_closed_win": rs_c_w,
                        "cs_sync_win": c_w,
                        "rs_sync_win": r_w,
                        "cs_sync_floor": rc["floor"],
                        "rs_sync_floor": rr["floor"],
                        "cs_sync_steps": rc["steps"],
                        "rs_sync_steps": rr["steps"],
                        "same_traj": same_traj,
                        "solo_verified": solo_verified,
                        "verdict": verdict,
                        "first_diff": first_diff,
                    }
                    fp.write(json.dumps(rec) + "\n")
                    fp.flush()
                    adj_map[sd] = rec
                    print(
                        f"  [ADJ {role:11s} {sd}] shard={int(sh_w)} rs_cl={int(rs_c_w) if rs_c_w is not None else '-'} "
                        f"CS_sync={int(c_w)}(fl={rc['floor']},st={rc['steps']}) "
                        f"RS_sync={int(r_w)}(fl={rr['floor']},st={rr['steps']}) "
                        f"same_traj={same_traj} solo={solo_verified} -> {verdict}",
                        flush=True,
                    )
        finally:
            fp.close()
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        if pol is not None:
            del pol
        if net is not None:
            del net
        torch.cuda.empty_cache()

    return adj_map, time.perf_counter() - t0


def _pct(num: int, den: int, digits: int = 4) -> float:
    return round(100.0 * num / den, digits) if den > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("s12", "s96", "s256", "s1000", "s6000", "custom"))
    parser.add_argument("--tag", default="")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--roles", default="")
    parser.add_argument("--seed-file", default="")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--slots-per-worker", type=int, default=8)
    parser.add_argument("--max-decisions", type=int, default=4000)
    parser.add_argument("--max-graphs", type=int, default=24)
    parser.add_argument("--adjudicate", choices=("none", "disagreements", "all"), default="disagreements")
    parser.add_argument("--cs-hosts", type=int, default=4)
    parser.add_argument("--audit-agree-per-role", type=int, default=0)
    parser.add_argument("--extra-adjudicate-stage1-divs", action="store_true")
    args = parser.parse_args()

    if args.workers > 1 and args.workers % 2 != 0:
        raise ValueError("--workers must be 1 or an even integer >= 2 for 2-group double buffering")

    role_filter = {r.strip().upper() for r in args.roles.split(",") if r.strip()} or None
    seed_map = va.select_stage_seeds(args.stage, role_filter, args.seed_file)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.stage}_stage3_{time.strftime('%Y%m%d_%H%M%S')}"

    spec = tomllib.loads(hl.DEFAULT_CS_CFG.read_text(encoding="utf-8"))
    vocab_path, catalog_path = spec["vocab"], spec["catalog"]
    cs_cfg = hl.load_host_cfg(hl.DEFAULT_CS_CFG)

    t0 = time.perf_counter()
    certified = args.adjudicate in ("all", "disagreements")

    role_summaries: dict[str, Any] = {}
    raw_disagreement_seeds: dict[str, list[str]] = {}
    true_win_mismatch_details: list[dict[str, Any]] = []

    tot_ep = tot_sh_w = tot_rs_w = tot_caps = tot_guards = 0
    tot_raw_match = tot_raw_mis = 0
    tot_cs_fl = tot_rs_fl = tot_cs_st = tot_rs_st = 0
    tot_adj = tot_dis_adj = tot_s1_adj = tot_aud_adj = 0
    tot_jitter = tot_agree_all = tot_true_mis = tot_same_traj = 0
    tot_aud_match = tot_cs_sh_adj_match = 0

    for role, seeds in seed_map.items():
        sh_map = _load_shard_episodes(role)
        rs_jsonl = run_dir / f"{role}.jsonl"
        rs_map, l1_dt = run_role_rust_closed_loop(
            role=role,
            seeds=seeds,
            out_jsonl=rs_jsonl,
            vocab_path=vocab_path,
            catalog_path=catalog_path,
            n_workers=args.workers,
            slots_per_worker=args.slots_per_worker,
            max_decisions=args.max_decisions,
            max_graphs=args.max_graphs,
        )

        dis_seeds = [s for s in seeds if bool(rs_map[s]["win"]) != bool(sh_map[s]["win"])]
        s1_divs = [s for s in STAGE1_DIV_SEEDS.get(role, ()) if s in seeds] if args.extra_adjudicate_stage1_divs else []
        agree_pool = [s for s in seeds if bool(rs_map[s]["win"]) == bool(sh_map[s]["win"])]
        audit_seeds: list[str] = []
        if args.audit_agree_per_role > 0 and agree_pool:
            audit_seeds = sorted(agree_pool, key=lambda s: _audit_hash_hex(role, s))[: args.audit_agree_per_role]

        if args.adjudicate == "none":
            adj_seeds: list[str] = []
        elif args.adjudicate == "all":
            adj_seeds = list(seeds)
        else:
            seen_a: set[str] = set()
            adj_seeds = []
            for s in (*dis_seeds, *s1_divs, *audit_seeds):
                if s not in seen_a:
                    seen_a.add(s)
                    adj_seeds.append(s)

        adj_jsonl = run_dir / "adjudications" / f"{role}.jsonl"
        adj_map, l2_dt = adjudicate_role_sync(
            role=role,
            adj_seeds=adj_seeds,
            sh_map=sh_map,
            rs_map=rs_map,
            adj_jsonl=adj_jsonl,
            vocab_path=vocab_path,
            catalog_path=catalog_path,
            cs_cfg=cs_cfg,
            n_cs_hosts=args.cs_hosts,
            max_decisions=args.max_decisions,
            max_graphs=args.max_graphs,
        )

        n_r = len(seeds)
        r_sh_w = sum(1 for s in seeds if sh_map[s]["win"])
        r_rs_w = sum(1 for s in seeds if rs_map[s]["win"])
        r_caps = sum(1 for s in seeds if rs_map[s]["result"] not in (1, 2))
        r_guards = sum(int(rs_map[s].get("cb_guards", 0)) for s in seeds)
        r_cs_fl = sum(int(sh_map[s]["total_floor"]) for s in seeds)
        r_rs_fl = sum(int(rs_map[s]["floor"]) for s in seeds)
        r_cs_st = sum(int(sh_map[s]["decisions"]) for s in seeds)
        r_rs_st = sum(int(rs_map[s]["steps"]) for s in seeds)
        r_raw_mis = len(dis_seeds)
        r_raw_match = n_r - r_raw_mis
        if dis_seeds:
            raw_disagreement_seeds[role] = dis_seeds

        r_adj_recs = [adj_map[s] for s in adj_seeds if s in adj_map]
        r_adj_n = len(r_adj_recs)
        r_jitter = sum(1 for rec in r_adj_recs if rec["verdict"] == "BF16_BATCH_JITTER")
        r_agree_all = sum(1 for rec in r_adj_recs if rec["verdict"] == "AGREE_ALL")
        r_true_mis = sum(1 for rec in r_adj_recs if rec["verdict"] == "TRUE_WIN_MISMATCH")
        r_same_traj = sum(1 for rec in r_adj_recs if rec["same_traj"])
        r_cs_sh_match = sum(1 for rec in r_adj_recs if bool(rec["cs_sync_win"]) == bool(rec["shard_win"]))
        r_aud_recs = [adj_map[s] for s in audit_seeds if s in adj_map]
        r_aud_n = len(r_aud_recs)
        r_aud_match = sum(1 for rec in r_aud_recs if rec["verdict"] != "TRUE_WIN_MISMATCH")

        for rec in r_adj_recs:
            if rec["verdict"] == "TRUE_WIN_MISMATCH":
                true_win_mismatch_details.append(rec)

        r_cs_wr = _pct(r_sh_w, n_r, 2)
        r_rs_wr = _pct(r_rs_w, n_r, 2)
        r_wr_delta = round(r_rs_wr - r_cs_wr, 2)
        r_true_match = (n_r - r_true_mis) if certified else None
        r_true_match_pct = _pct(r_true_match, n_r, 4) if r_true_match is not None else None

        role_summaries[role] = {
            "episodes": n_r,
            "cs_shard_wins": r_sh_w,
            "cs_shard_wr_pct": r_cs_wr,
            "rs_closed_wins": r_rs_w,
            "rs_closed_wr_pct": r_rs_wr,
            "wr_delta_pp": r_wr_delta,
            "rs_closed_caps": r_caps,
            "rs_closed_cb_guards": r_guards,
            "mean_floor_cs": round(r_cs_fl / max(1, n_r), 2),
            "mean_floor_rs": round(r_rs_fl / max(1, n_r), 2),
            "mean_steps_cs": round(r_cs_st / max(1, n_r), 1),
            "mean_steps_rs": round(r_rs_st / max(1, n_r), 1),
            "raw_win_matches": r_raw_match,
            "raw_win_mismatches": r_raw_mis,
            "raw_win_match_pct": _pct(r_raw_match, n_r, 4),
            "adjudicated_count": r_adj_n,
            "disagreements_adjudicated": sum(1 for s in dis_seeds if s in adj_map),
            "stage1_divs_adjudicated": sum(1 for s in s1_divs if s in adj_map),
            "agree_audit_adjudicated": r_aud_n,
            "bf16_batch_jitter_count": r_jitter,
            "agree_all_count": r_agree_all,
            "true_win_mismatch_count": r_true_mis,
            "true_win_match_count": r_true_match,
            "true_win_match_pct": r_true_match_pct,
            "same_traj_count": r_same_traj,
            "same_traj_pct": _pct(r_same_traj, r_adj_n, 2) if r_adj_n else None,
            "agree_audit_match_count": r_aud_match if r_aud_n else None,
            "agree_audit_total": r_aud_n,
            "agree_audit_match_pct": _pct(r_aud_match, r_aud_n, 2) if r_aud_n else None,
            "cs_sync_vs_shard_match_count": r_cs_sh_match if r_adj_n else None,
            "cs_sync_vs_shard_match_pct": _pct(r_cs_sh_match, r_adj_n, 2) if r_adj_n else None,
            "l1_elapsed_s": round(l1_dt, 2),
            "l2_elapsed_s": round(l2_dt, 2),
        }

        print(
            f"[{role:11s}] ep={n_r:4d} CS_WR={r_cs_wr:5.2f}% RS_WR={r_rs_wr:5.2f}% (d={r_wr_delta:+.2f}pp) | "
            f"raw={r_raw_match}/{n_r} ({_pct(r_raw_match, n_r, 2):.2f}%) | "
            f"adj={r_adj_n} jitter={r_jitter} true_mis={r_true_mis} "
            f"true={f'{r_true_match}/{n_r}' if r_true_match is not None else '-'} | "
            f"L1={l1_dt:.1f}s L2={l2_dt:.1f}s",
            flush=True,
        )

        tot_ep += n_r
        tot_sh_w += r_sh_w
        tot_rs_w += r_rs_w
        tot_caps += r_caps
        tot_guards += r_guards
        tot_raw_match += r_raw_match
        tot_raw_mis += r_raw_mis
        tot_cs_fl += r_cs_fl
        tot_rs_fl += r_rs_fl
        tot_cs_st += r_cs_st
        tot_rs_st += r_rs_st
        tot_adj += r_adj_n
        tot_dis_adj += sum(1 for s in dis_seeds if s in adj_map)
        tot_s1_adj += sum(1 for s in s1_divs if s in adj_map)
        tot_aud_adj += r_aud_n
        tot_jitter += r_jitter
        tot_agree_all += r_agree_all
        tot_true_mis += r_true_mis
        tot_same_traj += r_same_traj
        tot_aud_match += r_aud_match
        tot_cs_sh_adj_match += r_cs_sh_match

    elapsed = time.perf_counter() - t0
    cs_wr = _pct(tot_sh_w, tot_ep, 2)
    rs_wr = _pct(tot_rs_w, tot_ep, 2)
    wr_delta = round(rs_wr - cs_wr, 2)
    true_match_count = (tot_ep - tot_true_mis) if certified else None
    true_match_pct = _pct(true_match_count, tot_ep, 4) if true_match_count is not None else None

    report = {
        "stage": args.stage,
        "tag": tag,
        "run_dir": str(run_dir),
        "roles_run": list(seed_map.keys()),
        "adjudication_mode": args.adjudicate,
        "certified": certified,
        "elapsed_s": round(elapsed, 2),
        "episodes": tot_ep,
        "cs_shard_wins": tot_sh_w,
        "cs_shard_wr_pct": cs_wr,
        "rs_closed_wins": tot_rs_w,
        "rs_closed_wr_pct": rs_wr,
        "wr_delta_pp": wr_delta,
        "rs_closed_caps": tot_caps,
        "rs_closed_cb_guards": tot_guards,
        "mean_floor_cs": round(tot_cs_fl / max(1, tot_ep), 2),
        "mean_floor_rs": round(tot_rs_fl / max(1, tot_ep), 2),
        "mean_steps_cs": round(tot_cs_st / max(1, tot_ep), 1),
        "mean_steps_rs": round(tot_rs_st / max(1, tot_ep), 1),
        "raw_win_matches": tot_raw_match,
        "raw_win_mismatches": tot_raw_mis,
        "raw_win_match_pct": _pct(tot_raw_match, tot_ep, 4),
        "adjudicated_count": tot_adj,
        "disagreements_adjudicated": tot_dis_adj,
        "stage1_divs_adjudicated": tot_s1_adj,
        "agree_audit_adjudicated": tot_aud_adj,
        "bf16_batch_jitter_count": tot_jitter,
        "agree_all_count": tot_agree_all,
        "true_win_mismatch_count": tot_true_mis,
        "true_win_match_count": true_match_count,
        "true_win_match_pct": true_match_pct,
        "same_traj_count": tot_same_traj,
        "same_traj_pct": _pct(tot_same_traj, tot_adj, 2) if tot_adj else None,
        "agree_audit_match_count": tot_aud_match if tot_aud_adj else None,
        "agree_audit_total": tot_aud_adj,
        "agree_audit_match_pct": _pct(tot_aud_match, tot_aud_adj, 2) if tot_aud_adj else None,
        "cs_sync_vs_shard_match_count": tot_cs_sh_adj_match if tot_adj else None,
        "cs_sync_vs_shard_match_pct": _pct(tot_cs_sh_adj_match, tot_adj, 2) if tot_adj else None,
        "roles": role_summaries,
        "true_win_mismatch_details": true_win_mismatch_details,
        "raw_disagreement_seeds": raw_disagreement_seeds,
    }

    STAGE3_LADDER_DIR.mkdir(parents=True, exist_ok=True)
    out_path = STAGE3_LADDER_DIR / f"{tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== STAGE 3 LADDER [{args.stage} / {tag}] ({elapsed:.1f}s) ===", flush=True)
    print(
        f"Episodes: {tot_ep} | CS_WR={cs_wr:.2f}% RS_WR={rs_wr:.2f}% (delta={wr_delta:+.2f}pp) | "
        f"Caps={tot_caps} Guards={tot_guards}",
        flush=True,
    )
    print(
        f"Raw RS_closed vs Shard: {tot_raw_match}/{tot_ep} ({report['raw_win_match_pct']:.4f}%, mis={tot_raw_mis})",
        flush=True,
    )
    if certified:
        print(
            f"True CS_sync vs RS_sync: {true_match_count}/{tot_ep} ({true_match_pct:.4f}%, true_mis={tot_true_mis}) | "
            f"adj={tot_adj} (jitter={tot_jitter}, agree_all={tot_agree_all}, same_traj={report['same_traj_pct']}%)",
            flush=True,
        )
        if tot_aud_adj:
            print(f"Agreeing Audit: {tot_aud_match}/{tot_aud_adj} ({report['agree_audit_match_pct']:.2f}%)", flush=True)
    print("Report saved:", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
