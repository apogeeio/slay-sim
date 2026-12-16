#!/usr/bin/env python3
"""Dual-protocol lockstep parity and SpireNet evaluation harness: C# SpireHost vs Rust rust_host.

Runs matched A10 episodes across C# (base flags), Rust (base flags), and optionally C# (full v2.2 flags).
At each decision:
1. Checks B-class semantic game state parity (divergences stop the episode with full context).
2. Computes A-class cell-by-cell diffs across globals, 16 core tables, FORECAST, and CALC tables.
3. Scores all frames in a single batched pass through frozen SpireNet v2.2 EMA checkpoints,
   recording top1_match, KL(pi_cs || pi_rs), and centered max_logit_diff.
4. Steps all active hosts with the exact same canonical action driven by C# greedy policy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
_SPIRENET_PY = os.environ.get("SPIRENET_PY") or str(Path(os.environ.get("SPIRENET_DIR", "spirenet")) / "py")
if Path(_SPIRENET_PY).is_dir() and _SPIRENET_PY not in sys.path:
    sys.path.insert(0, _SPIRENET_PY)

import numpy as np  # noqa: E402
import spire.schema as S  # noqa: E402
from spire.actor import canonical_seed  # noqa: E402
from spire.cycle import CycleBan  # noqa: E402
from spire.evalpanel import TorchPolicy, load_policy_net  # noqa: E402
from spire.host import HostConfig, HostProcess  # noqa: E402
from spire.removal import load_rule  # noqa: E402
from spire.schema import Table as T  # noqa: E402
from spire.vocab import Vocab  # noqa: E402

SLAY_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = Path(os.environ.get("SPIRE_WORK_DIR", str(SLAY_DIR)))
SPIRENET_DIR = Path(os.environ.get("SPIRENET_DIR", str(WORK_DIR / "spirenet")))
DATA_DIR = Path(os.environ.get("SLAY_DATA_DIR", str(WORK_DIR / "data")))
PATCHED_ENGINE_DIR = Path(os.environ.get("SPIRE_MENTOR_DIR", str(WORK_DIR / "spire-mentor")))
UPSTREAM_BASE_REV = "bdaa111"
DEFAULT_CS_CFG = Path(os.environ.get("SPIRE_HOST_V22_CFG", str(WORK_DIR / "host_v22.toml")))
DEFAULT_RS_CFG = Path(os.environ.get("SPIRE_HOST_RUST_CFG", str(WORK_DIR / "host_rust.toml")))
CKPT_DIR = Path(os.environ.get("SPIRE_CKPT_DIR", str(DATA_DIR / "checkpoints/v2.2")))
VOCAB_PATH = Path(os.environ.get("SPIRE_VOCAB_PATH", str(SPIRENET_DIR / "host/out/vocab-export/vocab.json")))
TIMELINE_PATH = SLAY_DIR / "reports/parity_timeline.jsonl"
SNAPSHOT_DIR = SLAY_DIR / "reports/lockstep_snapshots"
ENGINE_PATCH_PATH = SLAY_DIR / "reports/engine.patch"

DEFAULT_SUITE: list[tuple[str, str]] = [
    ("IRONCLAD", "VSLYHGFGL9UT"),
    ("IRONCLAD", "PFFHCDAATKDG"),
    ("SILENT", "PFFHCDAATKDG"),
    ("SILENT", "KNR4MQE88L4P"),
    ("DEFECT", "6K751WTZNKE0"),
    ("DEFECT", "06VJPAI8IKNQ"),
    ("REGENT", "NLHWR4VYGBRY"),
    ("REGENT", "VSLYHGFGL9UT"),
    ("NECROBINDER", "1EXCDMZBXCUY"),
    ("NECROBINDER", "VSLYHGFGL9UT"),
    ("FOOL", "BBI6IDI27IVZ"),
    ("FOOL", "SO1FITY29BVN"),
]

TABLE_COL_ENUMS: dict[S.Table, Any] = {
    T.SEATS: S.SeatCol,
    T.CARDS: S.CardCol,
    T.VARS: S.VarCol,
    T.CREATURES: S.CreatureCol,
    T.POWERS: S.PowerCol,
    T.INTENTS: S.IntentCol,
    T.RELICS: S.RelicCol,
    T.POTIONS: S.PotionCol,
    T.ORBS: S.OrbCol,
    T.ARROWS: S.ArrowCol,
    T.MAP_NODES: S.MapNodeCol,
    T.MAP_EDGES: S.MapEdgeCol,
    T.OPTIONS: S.OptionCol,
    T.REFS: S.RefCol,
    T.CELLS: S.CellCol,
    T.ACTIONS: S.ActionCol,
}
assert set(TABLE_COL_ENUMS) == set(S.Table), "TABLE_COL_ENUMS must cover every S.Table"

BASE34_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
DIFF_LOC_EXCLUDE_RE = re.compile(r"^\s*//")


def seed_to_num(seed_str: str) -> int:
    """Converts a canonical STS2 seed string to its integer SeedHelper seed."""
    cs = canonical_seed(seed_str)
    val = 0
    for ch in cs:
        val = val * 34 + BASE34_ALPHABET.index(ch)
    return val


def load_host_cfg(path: Path) -> HostConfig:
    """Loads a HostConfig from a host TOML file."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    h = raw.get("host", raw)
    return HostConfig(
        command=tuple(h["command"]),
        cwd=h.get("cwd"),
        env=h.get("env"),
        transport=h.get("transport", "stdio"),
    )


def vname(voc: Vocab, cat: str, idx: int) -> str:
    """Safely resolves a vocab id to name, falling back to str(idx)."""
    try:
        return voc.name(cat, int(idx))
    except Exception:
        return str(int(idx))


def _living_enemies(frame: Any, voc: Vocab) -> list[tuple[str, int, int, int]]:
    creatures = frame.tables[T.CREATURES]
    out: list[tuple[str, int, int, int]] = []
    for i in range(1, len(creatures)):
        r = creatures[i]
        if int(r[S.CreatureCol.ALIVE]) == 1:
            out.append((
                vname(voc, "monster", int(r[S.CreatureCol.MODEL_ID])),
                int(r[S.CreatureCol.HP]),
                int(r[S.CreatureCol.MAX_HP]),
                int(r[S.CreatureCol.BLOCK]),
            ))
    return out


def _extract_semantic_state(frame: Any, voc: Vocab) -> dict[str, Any]:
    kind = S.Kind(int(frame.glob[S.G.KIND])).name
    seats = frame.tables[T.SEATS]
    s0 = seats[0] if len(seats) > 0 else None
    creatures = frame.tables[T.CREATURES]
    in_combat = (kind == "COMBAT") or len(creatures) > 0
    combat_stats = None
    if s0 is not None and in_combat:
        combat_stats = (
            int(s0[S.SeatCol.ENERGY]),
            int(s0[S.SeatCol.STARS]),
            int(s0[S.SeatCol.BLOCK]),
        )
    cards = frame.tables[T.CARDS]
    hand = [
        (vname(voc, "card", int(r[S.CardCol.CARD_ID])), int(r[S.CardCol.UPGRADE_LEVEL]))
        for r in cards
        if int(r[S.CardCol.ZONE]) == S.Zone.HAND
    ]
    relics = [
        vname(voc, "relic", int(r[S.RelicCol.RELIC_ID]))
        for r in frame.tables[T.RELICS]
        if int(r[S.RelicCol.ZONE]) == S.ItemZone.OWNED
    ]
    return {
        "kind": kind,
        "total_floor": int(frame.glob[S.G.TOTAL_FLOOR]),
        "act": int(frame.glob[S.G.ACT_INDEX]),
        "hp": int(s0[S.SeatCol.HP]) if s0 is not None else -1,
        "max_hp": int(s0[S.SeatCol.MAX_HP]) if s0 is not None else -1,
        "gold": int(s0[S.SeatCol.GOLD]) if s0 is not None else -1,
        "combat_stats": combat_stats,
        "hand": hand,
        "relics": relics,
        "enemies": _living_enemies(frame, voc),
    }


def check_state_parity(f_cs: Any, f_rs: Any, voc: Vocab) -> dict[str, tuple[Any, Any]]:
    """Checks B-class semantic game state parity; returns mismatched fields if any."""
    s1 = _extract_semantic_state(f_cs, voc)
    s2 = _extract_semantic_state(f_rs, voc)
    mismatches: dict[str, tuple[Any, Any]] = {}
    for k in s1:
        if k == "relics":
            if sorted(s1[k]) != sorted(s2[k]):
                mismatches[k] = (s1[k], s2[k])
        elif s1[k] != s2[k]:
            mismatches[k] = (s1[k], s2[k])
    return mismatches


def _diff_array(
    name: str,
    col_enum: Any,
    a: np.ndarray | None,
    b: np.ndarray | None,
    step_keys: set[tuple[str, str]],
    diff_counts: Counter[tuple[str, str]],
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]],
    context: dict[str, Any],
) -> None:
    """Compares two optional 2D integer arrays cell-by-cell and records normalized diff keys."""
    if a is None and b is None:
        return
    if a is None or b is None or a.shape != b.shape:
        k = (name, "SHAPE")
        if k not in step_keys:
            step_keys.add(k)
            diff_counts[k] += 1
            ex = diff_examples.setdefault(k, [])
            if len(ex) < 3:
                ex.append({
                    **context,
                    "cs": None if a is None else list(a.shape),
                    "rs": None if b is None else list(b.shape),
                })
        return
    if a.size == 0 or not (a != b).any():
        return
    rows, cols = np.where(a != b)
    seen_cols: set[int] = set()
    for r_idx, c_idx in zip(rows.tolist(), cols.tolist()):
        try:
            cname = col_enum(c_idx).name
        except Exception:
            cname = f"COL_{c_idx}"
        k = (name, cname)
        if k not in step_keys:
            step_keys.add(k)
            diff_counts[k] += 1
        if c_idx not in seen_cols:
            seen_cols.add(c_idx)
            ex = diff_examples.setdefault(k, [])
            if len(ex) < 3:
                ex.append({
                    **context,
                    "row": r_idx,
                    "cs": int(a[r_idx, c_idx]),
                    "rs": int(b[r_idx, c_idx]),
                })


def diff_frames(
    f_cs: Any,
    f_rs: Any,
    diff_counts: Counter[tuple[str, str]],
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]],
    context: dict[str, Any],
) -> set[tuple[str, str]]:
    """Computes A-class cell-by-cell observation diffs across GLOBAL, 16 tables, FORECAST, CALC."""
    step_keys: set[tuple[str, str]] = set()
    # 1. GLOBAL
    for col in S.G:
        v1, v2 = int(f_cs.glob[col]), int(f_rs.glob[col])
        if v1 != v2:
            k = ("GLOBAL", col.name)
            step_keys.add(k)
            diff_counts[k] += 1
            ex = diff_examples.setdefault(k, [])
            if len(ex) < 3:
                ex.append({**context, "cs": v1, "rs": v2})

    # 2. Core 16 tables
    for t in S.Table:
        _diff_array(
            t.name,
            TABLE_COL_ENUMS[t],
            f_cs.tables[t],
            f_rs.tables[t],
            step_keys,
            diff_counts,
            diff_examples,
            context,
        )

    # 3. FORECAST
    _diff_array("FORECAST", S.ForecastCol, f_cs.forecast, f_rs.forecast, step_keys, diff_counts, diff_examples, context)

    # 4. CALC tables (turn, foe, route)
    _diff_array("CALC_TURN", S.TurnCol, f_cs.turn, f_rs.turn, step_keys, diff_counts, diff_examples, context)
    _diff_array("CALC_FOE", S.FoeCol, f_cs.foe, f_rs.foe, step_keys, diff_counts, diff_examples, context)
    _diff_array("CALC_ROUTE", S.RouteCol, f_cs.route, f_rs.route, step_keys, diff_counts, diff_examples, context)
    return step_keys


def _alive_target_map(frame: Any, voc: Vocab) -> dict[int, tuple[str, int]]:
    """Maps creature row index -> (monster_name, ordinal_among_alive_enemies)."""
    creatures = frame.tables[T.CREATURES]
    alive_idx = 0
    mapping: dict[int, tuple[str, int]] = {}
    for row_idx in range(1, len(creatures)):
        r = creatures[row_idx]
        if int(r[S.CreatureCol.KIND]) == S.CreatureKind.ENEMY and int(r[S.CreatureCol.ALIVE]) == 1:
            mapping[row_idx] = (vname(voc, "monster", int(r[S.CreatureCol.MODEL_ID])), alive_idx)
            alive_idx += 1
    return mapping


def _ref_entity_desc(frame: Any, voc: Vocab, ref_table: int, ref_row: int) -> str:
    """Resolves an option's referenced entity to a canonical name if possible."""
    if ref_table == T.CARDS and 0 <= ref_row < len(frame.tables[T.CARDS]):
        c = frame.tables[T.CARDS][ref_row]
        return f"card:{vname(voc, 'card', int(c[S.CardCol.CARD_ID]))}+u{int(c[S.CardCol.UPGRADE_LEVEL])}"
    if ref_table == T.RELICS and 0 <= ref_row < len(frame.tables[T.RELICS]):
        rl = frame.tables[T.RELICS][ref_row]
        return f"relic:{vname(voc, 'relic', int(rl[S.RelicCol.RELIC_ID]))}"
    if ref_table == T.POTIONS and 0 <= ref_row < len(frame.tables[T.POTIONS]):
        p = frame.tables[T.POTIONS][ref_row]
        return f"potion:{vname(voc, 'potion', int(p[S.PotionCol.POTION_ID]))}"
    return ""


def build_action_keys(frame: Any, voc: Vocab) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[str]]:
    """Returns (exact_keys, relaxed_keys, human_descriptions) for every legal action in frame."""
    acts = frame.tables[T.ACTIONS]
    cards = frame.tables[T.CARDS]
    opts = frame.tables[T.OPTIONS]
    nodes = frame.tables[T.MAP_NODES]
    pots = frame.tables[T.POTIONS]
    cells = frame.tables[T.CELLS]
    tgt_map = _alive_target_map(frame, voc)

    exact_keys: list[tuple[Any, ...]] = []
    relaxed_keys: list[tuple[Any, ...]] = []
    descs: list[str] = []
    occ_counter: Counter[tuple[Any, ...]] = Counter()

    for idx in range(len(acts)):
        r = acts[idx]
        verb = S.Verb(int(r[S.ActionCol.VERB])).name
        st, sr = int(r[S.ActionCol.SRC_TABLE]), int(r[S.ActionCol.SRC_ROW])
        tr = int(r[S.ActionCol.TGT_ROW])
        tgt_key = tgt_map.get(tr, None)
        tgt_desc = f"->{tgt_key[0]}#{tgt_key[1]}" if tgt_key is not None else ""

        if verb == "PLAY_CARD" and st == T.CARDS and 0 <= sr < len(cards):
            c = cards[sr]
            cname = vname(voc, "card", int(c[S.CardCol.CARD_ID]))
            upg = int(c[S.CardCol.UPGRADE_LEVEL])
            hpos = int(c[S.CardCol.POS])
            base_rk = ("PLAY_CARD", cname, upg, tgt_key)
            occ = occ_counter[base_rk]
            occ_counter[base_rk] += 1
            exact_keys.append(("PLAY_CARD", cname, upg, hpos, tgt_key))
            relaxed_keys.append(("PLAY_CARD", cname, upg, occ, tgt_key))
            descs.append(f"PLAY_CARD({cname}{'+1' if upg else ''}@{hpos}{tgt_desc})")
        elif verb in ("SELECT_CARD", "PICK_OFFER_CARD") and st == T.CARDS and 0 <= sr < len(cards):
            c = cards[sr]
            cname = vname(voc, "card", int(c[S.CardCol.CARD_ID]))
            upg = int(c[S.CardCol.UPGRADE_LEVEL])
            zone = S.Zone(int(c[S.CardCol.ZONE])).name
            pos = int(c[S.CardCol.POS])
            base_rk = (verb, cname, upg, zone)
            occ = occ_counter[base_rk]
            occ_counter[base_rk] += 1
            exact_keys.append((verb, cname, upg, zone, pos))
            relaxed_keys.append((verb, cname, upg, zone, occ))
            descs.append(f"{verb}({cname}{'+1' if upg else ''}@{zone}:{pos})")
        elif verb == "CHOOSE_OPTION" and st == T.OPTIONS and 0 <= sr < len(opts):
            o = opts[sr]
            okind = S.OptionKind(int(o[S.OptionCol.KIND])).name
            key_raw = int(o[S.OptionCol.KEY_ID])
            if okind == "EVENT_OPTION":
                okey = vname(voc, "event_option", key_raw)
            else:
                okey = str(key_raw)
            opos = int(o[S.OptionCol.POS])
            rdesc = _ref_entity_desc(frame, voc, int(o[S.OptionCol.REF_TABLE]), int(o[S.OptionCol.REF_ROW]))
            base_rk = ("CHOOSE_OPTION", okind, okey, rdesc)
            occ = occ_counter[base_rk]
            occ_counter[base_rk] += 1
            exact_keys.append(("CHOOSE_OPTION", okind, okey, rdesc, opos))
            relaxed_keys.append(("CHOOSE_OPTION", okind, okey, rdesc, occ))
            suffix = f"({rdesc})" if rdesc else ""
            descs.append(f"CHOOSE_OPTION({okind}:{okey}{suffix}:pos{opos})")
        elif verb == "TRAVEL" and st == T.MAP_NODES and 0 <= sr < len(nodes):
            m = nodes[sr]
            mrow, mcol = int(m[S.MapNodeCol.ROW]), int(m[S.MapNodeCol.COL])
            exact_keys.append(("TRAVEL", mrow, mcol))
            relaxed_keys.append(("TRAVEL", mrow, mcol))
            descs.append(f"TRAVEL(({mrow},{mcol}))")
        elif verb in ("USE_POTION", "DISCARD_POTION") and st == T.POTIONS and 0 <= sr < len(pots):
            p = pots[sr]
            pname = vname(voc, "potion", int(p[S.PotionCol.POTION_ID]))
            slot = int(p[S.PotionCol.SLOT])
            exact_keys.append((verb, pname, slot, tgt_key))
            base_rk = (verb, pname, tgt_key)
            occ = occ_counter[base_rk]
            occ_counter[base_rk] += 1
            relaxed_keys.append((verb, pname, occ, tgt_key))
            descs.append(f"{verb}({pname}:{slot}{tgt_desc})")
        elif verb == "CRYSTAL_CLICK" and st == T.CELLS and 0 <= sr < len(cells):
            cl = cells[sr]
            cx, cy = int(cl[S.CellCol.X]), int(cl[S.CellCol.Y])
            tname = vname(voc, "enum:CrystalSphereToolType", int(r[S.ActionCol.AUX]))
            exact_keys.append(("CRYSTAL_CLICK", cx, cy, tname))
            relaxed_keys.append(("CRYSTAL_CLICK", cx, cy, tname))
            descs.append(f"CRYSTAL_CLICK(({cx},{cy}):{tname})")
        else:
            base_rk = (verb,)
            occ = occ_counter[base_rk]
            occ_counter[base_rk] += 1
            exact_keys.append((verb, occ) if occ else (verb,))
            relaxed_keys.append((verb, occ))
            descs.append(f"{verb}()")

    return exact_keys, relaxed_keys, descs


def match_actions(
    src_keys: tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]],
    dst_keys: tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]],
) -> dict[int, int]:
    """Builds a partial 1-to-1 mapping src_idx -> dst_idx (exact keys first, then relaxed fallback)."""
    src_exact, src_rel = src_keys
    dst_exact, dst_rel = dst_keys
    mapping: dict[int, int] = {}
    used_dst: set[int] = set()

    # Pass 1: exact matches
    dst_by_exact: dict[tuple[Any, ...], list[int]] = {}
    for j, ek in enumerate(dst_exact):
        dst_by_exact.setdefault(ek, []).append(j)
    for i, ek in enumerate(src_exact):
        cands = [j for j in dst_by_exact.get(ek, ()) if j not in used_dst]
        if cands:
            j = cands[0]
            mapping[i] = j
            used_dst.add(j)

    # Pass 2: relaxed matches for unmatched indices
    dst_by_rel: dict[tuple[Any, ...], list[int]] = {}
    for j, rk in enumerate(dst_rel):
        if j not in used_dst:
            dst_by_rel.setdefault(rk, []).append(j)
    for i, rk in enumerate(src_rel):
        if i in mapping:
            continue
        cands = [j for j in dst_by_rel.get(rk, ()) if j not in used_dst]
        if cands:
            j = cands[0]
            mapping[i] = j
            used_dst.add(j)

    return mapping


def _policy_metrics(
    z1: np.ndarray,
    lp1: np.ndarray,
    a1: int,
    z2: np.ndarray,
    lp2: np.ndarray,
    a2: int,
    m_1to2: dict[int, int],
) -> tuple[bool, float, float] | None:
    """Computes (top1_match, kl(p1 || p2), max_centered_logit_diff) if 1-to-1 bijection holds."""
    n1, n2 = len(z1), len(z2)
    if n1 == 0 or n1 != n2 or len(m_1to2) != n1:
        return None
    top1 = (m_1to2.get(a1) == a2)
    idx2 = np.array([m_1to2[i] for i in range(n1)], dtype=np.int64)
    lp1_clipped = np.where(np.isfinite(lp1), np.clip(lp1, -30.0, 0.0), -30.0)
    p1 = np.where(np.isfinite(lp1), np.exp(np.clip(lp1, -40.0, 0.0)), 0.0)
    p1_sum = p1.sum()
    if p1_sum > 0:
        p1 = p1 / p1_sum
    lp2_raw = lp2[idx2]
    lp2_aligned = np.where(np.isfinite(lp2_raw), np.clip(lp2_raw, -30.0, 0.0), -30.0)
    kl = float(np.maximum(0.0, np.sum(p1 * (lp1_clipped - lp2_aligned))))
    z2_al = z2[idx2]
    finite = np.isfinite(z1) & np.isfinite(z2_al)
    if finite.any():
        cz1 = z1[finite] - float(np.mean(z1[finite]))
        cz2 = z2_al[finite] - float(np.mean(z2_al[finite]))
        max_ld = float(np.max(np.abs(cz1 - cz2)))
    else:
        max_ld = 0.0
    return top1, kl, max_ld


def compute_diff_stats() -> tuple[dict[str, int], dict[str, int]]:
    """Computes engine diff LOC (patched vs upstream bdaa111) and bridge LOC."""
    # Engine diff
    res = subprocess.run(
        [
            "git",
            "-C",
            str(PATCHED_ENGINE_DIR),
            "diff",
            "--numstat",
            UPSTREAM_BASE_REV,
            "--",
            "sts2-rs/crates/sts2-core",
            "sts2-rs/crates/sts2-content",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    eng_added = eng_deleted = eng_files = 0
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            eng_added += 0 if parts[0] == "-" else int(parts[0])
            eng_deleted += 0 if parts[1] == "-" else int(parts[1])
            eng_files += 1
    engine_diff = {
        "files": eng_files,
        "added": eng_added,
        "deleted": eng_deleted,
        "total": eng_added + eng_deleted,
    }
    if engine_diff["total"] > 0:
        patch_res = subprocess.run(
            [
                "git",
                "-C",
                str(PATCHED_ENGINE_DIR),
                "diff",
                UPSTREAM_BASE_REV,
                "--",
                "sts2-rs/crates/sts2-core",
                "sts2-rs/crates/sts2-content",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        ENGINE_PATCH_PATH.parent.mkdir(parents=True, exist_ok=True)
        ENGINE_PATCH_PATH.write_text(patch_res.stdout, encoding="utf-8")

    # Bridge LOC
    bridge_files = sorted((SLAY_DIR / "slay_sim/src").glob("*.rs")) + [SLAY_DIR / "scripts/rust_host.py"]
    total_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in bridge_files if p.exists())
    git_res = subprocess.run(
        [
            "git",
            "-C",
            str(SLAY_DIR),
            "diff",
            "--numstat",
            "HEAD",
            "--",
            "scripts/rust_host.py",
            "slay_sim/src",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    g_add = g_del = g_files = 0
    if git_res.returncode == 0:
        for line in git_res.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                g_add += 0 if parts[0] == "-" else int(parts[0])
                g_del += 0 if parts[1] == "-" else int(parts[1])
                g_files += 1
    bridge_diff = {
        "total_loc": total_loc,
        "files": len([p for p in bridge_files if p.exists()]),
        "git_diff_files": g_files,
        "git_added": g_add,
        "git_deleted": g_del,
    }
    return engine_diff, bridge_diff


def run_episode(
    role: str,
    seed_str: str,
    cid: int,
    snum: int,
    cs_base_h: HostProcess,
    rs_h: HostProcess,
    cs_v22_h: HostProcess | None,
    pol: TorchPolicy,
    tok: Any,
    removal: Any,
    base_flags: int,
    v22_flags: int,
    voc: Vocab,
    max_steps: int,
    diff_counts: Counter[tuple[str, str]],
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Runs one lockstep episode and returns per-episode summary metrics."""
    f_b = cs_base_h.reset(characters=(cid,), ascension=10, seed=snum, flags=base_flags)
    f_r = rs_h.reset(characters=(cid,), ascension=10, seed=snum, flags=base_flags)
    f_v = cs_v22_h.reset(characters=(cid,), ascension=10, seed=snum, flags=v22_flags) if cs_v22_h is not None else None

    def _make_cb() -> CycleBan | None:
        if not tok.config.cycle_ban:
            return None
        return CycleBan(
            voc,
            commit_select=tok.config.commit_select,
            removal=removal,
            mode=tok.config.rules_mode,
            mask_dominated_potion_discard=tok.config.mask_dominated_potion_discard,
            mask_reward_relic_before_card=tok.config.mask_reward_relic_before_card,
        )

    cb_b = _make_cb()
    cb_r = _make_cb()
    cb_v = _make_cb() if cs_v22_h is not None else None

    steps = 0
    zero_diff_steps = 0
    top1_base_hits = top1_base_n = 0
    kl_base_sum = ld_base_sum = 0.0
    top1_v22_hits = top1_v22_n = 0
    kl_v22_sum = ld_v22_sum = 0.0
    floor_reached = int(f_b.glob[S.G.TOTAL_FLOOR]) if not f_b.is_terminal else 0
    divergence: dict[str, Any] | None = None
    prev_action_desc = "<RESET>"
    ep_diff_keys: Counter[tuple[str, str]] = Counter()

    for st in range(max_steps):
        if f_b.is_terminal or f_r.is_terminal:
            if f_b.is_terminal and f_r.is_terminal and f_b.result == f_r.result:
                break
            divergence = {
                "type": "TERMINAL_MISMATCH",
                "step": st,
                "floor": floor_reached,
                "prev_action": prev_action_desc,
                "cs_terminal": bool(f_b.is_terminal),
                "cs_result": int(f_b.result),
                "rs_terminal": bool(f_r.is_terminal),
                "rs_result": int(f_r.result),
            }
            break

        fl_b = int(f_b.glob[S.G.TOTAL_FLOOR])
        act_b = int(f_b.glob[S.G.ACT_INDEX])
        kind_b = S.Kind(int(f_b.glob[S.G.KIND])).name
        floor_reached = max(floor_reached, fl_b)

        # B-class state check
        state_err = check_state_parity(f_b, f_r, voc)
        if state_err:
            divergence = {
                "type": "STATE_DIVERGENCE",
                "step": st,
                "floor": fl_b,
                "act": act_b,
                "kind": kind_b,
                "prev_action": prev_action_desc,
                "mismatches": {k: [list(v[0]) if isinstance(v[0], list) else v[0], list(v[1]) if isinstance(v[1], list) else v[1]] for k, v in state_err.items()},
            }
            break

        # A-class cell-by-cell diff
        ctx = {"role": role, "seed": seed_str, "step": st, "floor": fl_b, "kind": kind_b}
        step_keys = diff_frames(f_b, f_r, diff_counts, diff_examples, ctx)
        ep_diff_keys.update(step_keys)
        steps += 1
        if not step_keys:
            zero_diff_steps += 1

        # Canonical action matching
        ex_b, rl_b, d_b = build_action_keys(f_b, voc)
        ex_r, rl_r, d_r = build_action_keys(f_r, voc)
        m_br = match_actions((ex_b, rl_b), (ex_r, rl_r))

        # Policy scoring
        if f_v is not None and not f_v.is_terminal and check_state_parity(f_b, f_v, voc):
            f_v = None
        frames_to_score = [f_b, f_r]
        if f_v is not None and not f_v.is_terminal:
            frames_to_score.append(f_v)
            ex_v, rl_v, d_v = build_action_keys(f_v, voc)
        else:
            ex_v, rl_v, d_v = ex_b, rl_b, d_b

        samples = [tok.encode(fr) for fr in frames_to_score]
        if cb_b is not None:
            cb_b.observe(f_b, samples[0])
        if cb_r is not None:
            cb_r.observe(f_r, samples[1])
        if cb_v is not None and len(samples) == 3 and f_v is not None:
            cb_v.observe(f_v, samples[2])
        na = np.array([fr.n_actions for fr in frames_to_score], dtype=np.int64)
        out = pol.finish(pol.launch(samples, na))

        nb, nr = f_b.n_actions, f_r.n_actions
        a_b, a_r = int(out.actions[0]), int(out.actions[1])
        z_b, z_r = out.logits[0, :nb], out.logits[1, :nr]
        lp_b, lp_r = out.logp_all[0, :nb], out.logp_all[1, :nr]

        m_base = _policy_metrics(z_b, lp_b, a_b, z_r, lp_r, a_r, m_br)
        if m_base is not None:
            t1, kl, ld = m_base
            top1_base_n += 1
            top1_base_hits += int(t1)
            kl_base_sum += kl
            ld_base_sum += ld

        if len(frames_to_score) == 3 and f_v is not None:
            nv = f_v.n_actions
            a_v = int(out.actions[2])
            z_v = out.logits[2, :nv]
            lp_v = out.logp_all[2, :nv]
            m_vr = match_actions((ex_v, rl_v), (ex_r, rl_r))
            m_v = _policy_metrics(z_v, lp_v, a_v, z_r, lp_r, a_r, m_vr)
            if m_v is not None:
                t1v, klv, ldv = m_v
                top1_v22_n += 1
                top1_v22_hits += int(t1v)
                kl_v22_sum += klv
                ld_v22_sum += ldv
            m_bv = match_actions((ex_b, rl_b), (ex_v, rl_v))
            pick_v = m_bv.get(a_b)
            if pick_v is None:
                f_v = None
        else:
            pick_v = None

        drv_desc = d_b[a_b] if 0 <= a_b < len(d_b) else str(a_b)
        pick_b = a_b
        pick_r = m_br.get(a_b)

        if pick_r is None:
            divergence = {
                "type": "ACTION_SET_MISMATCH",
                "step": st,
                "floor": fl_b,
                "act": act_b,
                "kind": kind_b,
                "chosen_cs": drv_desc,
                "prev_action": prev_action_desc,
                "cs_actions": d_b,
                "rs_actions": d_r,
            }
            break

        prev_action_desc = f"st={st} fl={fl_b} {kind_b}: {drv_desc}"
        if cb_b is not None:
            cb_b.record(f_b, pick_b)
        if cb_r is not None:
            cb_r.record(f_r, pick_r)
        if cb_v is not None and f_v is not None and pick_v is not None and not f_v.is_terminal:
            cb_v.record(f_v, pick_v)
        f_b = cs_base_h.step(pick_b)
        f_r = rs_h.step(pick_r)
        if f_v is not None and pick_v is not None and not f_v.is_terminal:
            f_v = cs_v22_h.step(pick_v)
    else:
        divergence = {
            "type": "STEP_CAP_REACHED",
            "step": max_steps,
            "floor": floor_reached,
            "prev_action": prev_action_desc,
        }

    status = "OK" if divergence is None else divergence["type"]
    if divergence is None and f_b.is_terminal:
        status = f"OK({'WIN' if int(f_b.result) == 1 else 'LOSS'})"

    return {
        "role": role,
        "seed": seed_str,
        "steps": steps,
        "floor_reached": floor_reached,
        "zero_div": divergence is None,
        "status": status,
        "zero_diff_steps": zero_diff_steps,
        "zero_diff_pct": (100.0 * zero_diff_steps / steps) if steps else 0.0,
        "top1_base_n": top1_base_n,
        "top1_base_hits": top1_base_hits,
        "top1_base_pct": (100.0 * top1_base_hits / top1_base_n) if top1_base_n else 0.0,
        "kl_base": (kl_base_sum / top1_base_n) if top1_base_n else 0.0,
        "max_ld_base": (ld_base_sum / top1_base_n) if top1_base_n else 0.0,
        "top1_v22_n": top1_v22_n,
        "top1_v22_hits": top1_v22_hits,
        "top1_v22_pct": (100.0 * top1_v22_hits / top1_v22_n) if top1_v22_n else 0.0,
        "kl_v22": (kl_v22_sum / top1_v22_n) if top1_v22_n else 0.0,
        "max_ld_v22": (ld_v22_sum / top1_v22_n) if top1_v22_n else 0.0,
        "n_unique_diff_keys": len(ep_diff_keys),
        "divergence": divergence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="Snapshot / timeline tag (required with --append-timeline)")
    parser.add_argument("--note", default="", help="Human-readable note describing this checkpoint")
    parser.add_argument("--append-timeline", action="store_true", help="Append summary row to reports/parity_timeline.jsonl")
    parser.add_argument("--roles", default="", help="Optional comma-separated subset of characters to run")
    parser.add_argument("--max-steps", type=int, default=1500, help="Max lockstep decisions per episode")
    parser.add_argument("--no-v22-ref", action="store_true", help="Skip 3rd full v2.2 C# host reference")
    args = parser.parse_args()

    if args.append_timeline and not args.tag:
        parser.error("--tag is required when --append-timeline is set")
    tag = args.tag or datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")

    role_filter = {r.strip().upper() for r in args.roles.split(",") if r.strip()}
    suite = [(r, s) for r, s in DEFAULT_SUITE if not role_filter or r in role_filter]
    assert suite, f"No episodes matched --roles={args.roles!r}"

    t0 = time.perf_counter()
    voc = Vocab.load(VOCAB_PATH)
    engine_diff, bridge_diff = compute_diff_stats()

    cs_cfg = load_host_cfg(DEFAULT_CS_CFG)
    rs_cfg = load_host_cfg(DEFAULT_RS_CFG)
    cs_base_h = HostProcess(cs_cfg)
    rs_h = HostProcess(rs_cfg)
    cs_v22_h = None if args.no_v22_ref else HostProcess(cs_cfg)

    diff_counts: Counter[tuple[str, str]] = Counter()
    diff_examples: dict[tuple[str, str], list[dict[str, Any]]] = {}
    ep_results: list[dict[str, Any]] = []
    loaded_pols: dict[str, tuple[TorchPolicy, Any, Any, int, int]] = {}

    try:
        for role, seed_str in suite:
            if role not in loaded_pols:
                ckpt = sorted(CKPT_DIR.glob(f"{role}-*-ema.pt"))[0]
                net, tok, _step, extra = load_policy_net(ckpt, device="cuda")
                pol = TorchPolicy(net, tok, mode="greedy", use_graphs=False)
                v22_flags = int(extra["actor_reset_flags"])
                base_flags = v22_flags & 0x3FF
                removal = (
                    load_rule(voc, tok.config.removal_ratings)
                    if (tok.config.removal_rule and tok.config.removal_ratings)
                    else None
                )
                loaded_pols[role] = (pol, tok, removal, base_flags, v22_flags)
            pol, tok, removal, base_flags, v22_flags = loaded_pols[role]
            cid = voc.id("character", role)
            snum = seed_to_num(seed_str)
            res = run_episode(
                role,
                seed_str,
                cid,
                snum,
                cs_base_h,
                rs_h,
                cs_v22_h,
                pol,
                tok,
                removal,
                base_flags,
                v22_flags,
                voc,
                args.max_steps,
                diff_counts,
                diff_examples,
            )
            ep_results.append(res)
            print(
                f"[{len(ep_results)}/{len(suite)}] {role:11s} {seed_str} st={res['steps']} fl={res['floor_reached']} {res['status']} 0diff={res['zero_diff_pct']:.1f}%",
                flush=True,
            )
    finally:
        cs_base_h.close()
        rs_h.close()
        if cs_v22_h is not None:
            cs_v22_h.close()

    elapsed_s = time.perf_counter() - t0
    tot_steps = sum(e["steps"] for e in ep_results)
    tot_zero_diff = sum(e["zero_diff_steps"] for e in ep_results)
    tot_zero_div = sum(1 for e in ep_results if e["zero_div"])
    mean_floor = sum(e["floor_reached"] for e in ep_results) / len(ep_results)

    t1_b_n = sum(e["top1_base_n"] for e in ep_results)
    t1_b_h = sum(e["top1_base_hits"] for e in ep_results)
    kl_b_mean = sum(e["kl_base"] * e["top1_base_n"] for e in ep_results) / max(1, t1_b_n)
    ld_b_mean = sum(e["max_ld_base"] * e["top1_base_n"] for e in ep_results) / max(1, t1_b_n)

    t1_v_n = sum(e["top1_v22_n"] for e in ep_results)
    t1_v_h = sum(e["top1_v22_hits"] for e in ep_results)
    kl_v_mean = sum(e["kl_v22"] * e["top1_v22_n"] for e in ep_results) / max(1, t1_v_n)
    ld_v_mean = sum(e["max_ld_v22"] * e["top1_v22_n"] for e in ep_results) / max(1, t1_v_n)

    zero_diff_pct = (100.0 * tot_zero_diff / tot_steps) if tot_steps else 0.0
    top1_base_pct = (100.0 * t1_b_h / t1_b_n) if t1_b_n else 0.0
    top1_v22_pct = (100.0 * t1_v_h / t1_v_n) if t1_v_n else 0.0

    leaderboard = [
        {
            "table": k[0],
            "col": k[1],
            "steps": cnt,
            "pct_steps": (100.0 * cnt / tot_steps) if tot_steps else 0.0,
            "examples": diff_examples.get(k, []),
        }
        for k, cnt in diff_counts.most_common()
    ]

    summary = {
        "tag": tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "note": args.note,
        "elapsed_s": round(elapsed_s, 2),
        "n_episodes": len(ep_results),
        "zero_div_episodes": tot_zero_div,
        "mean_floor": round(mean_floor, 2),
        "total_steps": tot_steps,
        "zero_diff_steps": tot_zero_diff,
        "zero_diff_pct": round(zero_diff_pct, 2),
        "unique_diff_keys": len(diff_counts),
        "top1_base_pct": round(top1_base_pct, 2),
        "kl_base": round(kl_b_mean, 5),
        "max_logit_diff_base": round(ld_b_mean, 4),
        "top1_v22_pct": round(top1_v22_pct, 2),
        "kl_v22": round(kl_v_mean, 5),
        "max_logit_diff_v22": round(ld_v_mean, 4),
        "engine_diff": engine_diff,
        "bridge_diff": bridge_diff,
    }

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snap_path = SNAPSHOT_DIR / f"{tag}.json"
    snap_payload = {
        "summary": summary,
        "episodes": ep_results,
        "diff_leaderboard": leaderboard,
    }
    snap_path.write_text(json.dumps(snap_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.append_timeline:
        TIMELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TIMELINE_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, ensure_ascii=False) + "\n")

    # Console report
    print(f"\n=== LOCKSTEP REPORT [{tag}] ({elapsed_s:.1f}s) ===")
    if args.note:
        print(f"Note: {args.note}")
    print(
        f"{'ROLE':11s} {'SEED':12s} {'STEPS':>5s} {'FL':>3s} {'STATUS':19s} "
        f"{'0DIFF%':>6s} {'T1_B%':>6s} {'KL_B':>7s} {'T1_V%':>6s} {'UKEYS':>5s}  DIVERGENCE"
    )
    for e in ep_results:
        div = e["divergence"]
        dsum = "-"
        if div:
            if div["type"] == "STATE_DIVERGENCE":
                mkeys = ",".join(div["mismatches"].keys())
                dsum = f"st={div['step']} fl={div['floor']} {div['kind']} [{mkeys}] after {div['prev_action']}"
            elif div["type"] == "ACTION_SET_MISMATCH":
                dsum = f"st={div['step']} fl={div['floor']} {div['kind']} missing {div['chosen_cs']}"
            else:
                dsum = f"st={div['step']} fl={div['floor']} {div['type']}"
        print(
            f"{e['role']:11s} {e['seed']:12s} {e['steps']:5d} {e['floor_reached']:3d} {e['status']:19s} "
            f"{e['zero_diff_pct']:6.1f} {e['top1_base_pct']:6.1f} {e['kl_base']:7.4f} "
            f"{e['top1_v22_pct']:6.1f} {e['n_unique_diff_keys']:5d}  {dsum}"
        )

    print("\n--- AGGREGATE SUMMARY ---")
    print(
        f"Mean Floor: {mean_floor:.2f}/51 | Zero-Div: {tot_zero_div}/{len(ep_results)} | "
        f"Steps: {tot_steps} | 0-Diff: {zero_diff_pct:.1f}% | Unique (Table,Col) Diffs: {len(diff_counts)}"
    )
    print(
        f"Policy vs CS Base: top1={top1_base_pct:.1f}%  KL={kl_b_mean:.4f}  max_ld={ld_b_mean:.3f} | "
        f"vs CS v2.2: top1={top1_v22_pct:.1f}%  KL={kl_v_mean:.4f}"
    )
    print(
        f"Engine Diff vs {UPSTREAM_BASE_REV}: +{engine_diff['added']}/-{engine_diff['deleted']} ({engine_diff['total']} lines, {engine_diff['files']} files) | "
        f"Bridge LOC: {bridge_diff['total_loc']}"
    )

    print("\n--- TOP 20 (Table, Col) DIFF KEYS ---")
    for item in leaderboard[:20]:
        ex0 = item["examples"][0] if item["examples"] else {}
        print(
            f"  {item['table']:11s}.{item['col']:20s} steps={item['steps']:4d} ({item['pct_steps']:5.1f}%) "
            f"ex={ex0.get('role','')}/{ex0.get('seed','')}@st{ex0.get('step','?')}(fl{ex0.get('floor','?')}) "
            f"cs={ex0.get('cs')} rs={ex0.get('rs')}"
        )
    print(f"\nSnapshot written to: {snap_path}")
    if args.append_timeline:
        print(f"Timeline appended to: {TIMELINE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
