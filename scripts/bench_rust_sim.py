#!/usr/bin/env python3
"""
Verification Gate 2: Pure-CPU Speed & 1-Step Blindfolded Afterstate Benchmark for slay_sim.
"""

from __future__ import annotations

import json
import os
import random
import resource
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import slay_sim

import argparse

CHARS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
ROOT_DIR = Path(__file__).resolve().parent.parent
PANEL_DIR = Path(os.environ["SPIRE_PANEL_DIR"]) if os.environ.get("SPIRE_PANEL_DIR") else None
SO_PATH = Path(slay_sim.__file__)
INFRA_PROFILE = Path(os.environ.get("SPIRE_INFRA_PROFILE", str(ROOT_DIR / "reports/infra_profile.json")))
OUT_JSON = ROOT_DIR / "reports/bench_results.json"


def _synthetic_seeds(char: str, n: int) -> list[str]:
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    rng = random.Random(f"slay_sim:{char}")
    return ["".join(rng.choice(alphabet) for _ in range(12)) for _ in range(n)]


def load_seeds(char: str, n: int, panel_dir: Path | None = None) -> list[str]:
    pdir = panel_dir or PANEL_DIR
    if pdir is not None and (pdir / f"{char}-a10-dev1000.json").is_file():
        return list(json.loads((pdir / f"{char}-a10-dev1000.json").read_text(encoding="utf-8"))["seeds"][:n])
    return _synthetic_seeds(char, n)


def read_vmhwm_kb() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def read_cpu_info() -> dict[str, Any]:
    logical = os.cpu_count() or 1
    model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"model": model, "logical_cpus": logical}


def bench_python_step_batch(all_seeds: list[str], n_envs: int, target_decisions: int = 24000) -> dict[str, Any]:
    rng = random.Random(12345)
    seed_cursor = n_envs
    init_seeds = [all_seeds[i % len(all_seeds)] for i in range(n_envs)]
    chars = ["IRONCLAD"] * n_envs
    vec = slay_sim.VecSim(init_seeds, chars, ascension=10, game_mode="standard", parity_mode=False)

    total_decisions = 0
    total_episodes = 0
    total_wins = 0
    t0 = time.perf_counter()
    batch_calls = 0

    while total_decisions < target_decisions:
        acts = [rng.randrange(1 << 30) for _ in range(n_envs)]
        dones, wons, floors, hps, next_counts = vec.step_batch(acts)
        batch_calls += 1
        total_decisions += n_envs
        done_indices = [i for i, d in enumerate(dones) if d or next_counts[i] == 0]
        if done_indices:
            total_episodes += len(done_indices)
            total_wins += sum(1 for i in done_indices if wons[i])
            new_seeds = []
            for _ in done_indices:
                new_seeds.append(all_seeds[seed_cursor % len(all_seeds)])
                seed_cursor += 1
            vec.reset_indices(done_indices, new_seeds, ["IRONCLAD"] * len(done_indices), ascension=10)

    elapsed = time.perf_counter() - t0
    return {
        "n_envs": n_envs,
        "batch_calls": batch_calls,
        "total_decisions": total_decisions,
        "episodes_finished": total_episodes,
        "elapsed_sec": elapsed,
        "decisions_per_sec": total_decisions / elapsed,
        "us_per_batch": (elapsed * 1e6) / batch_calls,
        "us_per_decision": (elapsed * 1e6) / total_decisions,
    }


def bench_python_peek_afterstates(all_seeds: list[str], target_combat_decisions: int = 500) -> dict[str, Any]:
    rng = random.Random(999)
    res: dict[str, Any] = {}
    for full_snapshot in (False, True):
        latencies_us: list[float] = []
        branch_counts: list[int] = []
        stochastic_actions = 0
        total_actions = 0
        seed_idx = 0
        while len(latencies_us) < target_combat_decisions:
            sim = slay_sim.SimRun(all_seeds[seed_idx % len(all_seeds)], "IRONCLAD", 10, "standard", False)
            seed_idx += 1
            steps = 0
            while not sim.is_over() and steps < 4000 and len(latencies_us) < target_combat_decisions:
                if sim.phase() == "Combat":
                    sim.legal_count()
                    t0 = time.perf_counter()
                    asts = sim.peek_afterstates(steps + 1, full_snapshot)
                    dt_us = (time.perf_counter() - t0) * 1e6
                    latencies_us.append(dt_us)
                    branch_counts.append(len(asts))
                    total_actions += len(asts)
                    stochastic_actions += sum(1 for a in asts if a["is_stochastic"])
                cnt = sim.legal_count()
                if cnt <= 0:
                    break
                sim.step(rng.randrange(cnt))
                steps += 1
        lat_sorted = sorted(latencies_us)
        n = len(lat_sorted)
        mean_us = sum(lat_sorted) / n
        mean_bf = sum(branch_counts) / n
        key = "full_snapshot" if full_snapshot else "compact_summary"
        res[key] = {
            "combat_decisions": n,
            "total_afterstates": total_actions,
            "mean_branching_factor": mean_bf,
            "stochastic_action_frac": stochastic_actions / max(1, total_actions),
            "mean_us_per_decision": mean_us,
            "p50_us_per_decision": lat_sorted[n // 2],
            "p95_us_per_decision": lat_sorted[min(n - 1, int(n * 0.95))],
            "mean_us_per_afterstate": mean_us / max(mean_bf, 1e-9),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel-dir", type=Path, default=PANEL_DIR)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--infra-profile", type=Path, default=INFRA_PROFILE)
    args = ap.parse_args()

    cpu = read_cpu_info()
    iron_500 = load_seeds("IRONCLAD", 500, args.panel_dir)
    iron_200 = iron_500[:200]

    # Warmup JIT/cache/registries
    _ = slay_sim.VecSim.bench_rollouts(iron_500[:16], "IRONCLAD", 10, 4, 10000, False, False)

    # 1. Thread scaling on 500 IRONCLAD A10 games
    thread_counts = sorted({1, 4, 8, 12, 16})
    scaling = []
    best_threads = 1
    best_dps = -1.0
    for nt in thread_counts:
        r = slay_sim.VecSim.bench_rollouts(iron_500, "IRONCLAD", 10, nt, 10000, False, False)
        scaling.append(r)
        print(
            f"[Scaling nt={nt:2d}] games={r['n_games']} dec={r['total_decisions']} "
            f"elapsed={r['elapsed_sec']:.3f}s dec/s={r['decisions_per_sec']:.1f} "
            f"games/s={r['games_per_sec']:.1f} mean_floor={r['mean_floor']:.2f}"
        )
        if r["decisions_per_sec"] > best_dps:
            best_dps = r["decisions_per_sec"]
            best_threads = nt

    # 2. All 6 characters at optimal thread count (200 games each)
    per_char = {}
    for ch in CHARS:
        seeds = load_seeds(ch, 200, args.panel_dir)
        r = slay_sim.VecSim.bench_rollouts(seeds, ch, 10, best_threads, 10000, False, False)
        per_char[ch] = r
        print(
            f"[Char {ch:11s} nt={best_threads:2d}] dec={r['total_decisions']} "
            f"elapsed={r['elapsed_sec']:.3f}s dec/s={r['decisions_per_sec']:.1f} "
            f"games/s={r['games_per_sec']:.1f} mean_floor={r['mean_floor']:.2f}"
        )

    # 3. Python VecSim.step_batch
    py_batch = {
        "N64": bench_python_step_batch(iron_500, 64, 24000),
        "N256": bench_python_step_batch(iron_500, 256, 30000),
    }
    for k, v in py_batch.items():
        print(
            f"[Py VecSim {k}] dec={v['total_decisions']} elapsed={v['elapsed_sec']:.3f}s "
            f"dec/s={v['decisions_per_sec']:.1f} us/dec={v['us_per_decision']:.2f}"
        )

    # 4. Afterstate overhead (Rust 1T & optimal threads + Python peek_afterstates)
    rust_afterstate = {}
    for nt in (1, best_threads):
        base_r = slay_sim.VecSim.bench_rollouts(iron_200, "IRONCLAD", 10, nt, 10000, False, False)
        ast_r = slay_sim.VecSim.bench_rollouts(iron_200, "IRONCLAD", 10, nt, 10000, True, False)
        extra_us_total = max(0.0, ast_r["elapsed_sec"] - base_r["elapsed_sec"]) * 1e6
        extra_us_per_cdec = extra_us_total / max(1, ast_r["combat_decisions"])
        extra_us_per_ast = extra_us_total / max(1, ast_r["total_afterstates"])
        rust_afterstate[f"threads_{nt}"] = {
            "base": base_r,
            "with_afterstates": ast_r,
            "slowdown_ratio": ast_r["elapsed_sec"] / max(base_r["elapsed_sec"], 1e-9),
            "added_us_per_combat_decision": extra_us_per_cdec,
            "added_us_per_afterstate": extra_us_per_ast,
        }
        print(
            f"[Rust Afterstates nt={nt:2d}] base={base_r['elapsed_sec']:.3f}s "
            f"with_ast={ast_r['elapsed_sec']:.3f}s slowdown={ast_r['elapsed_sec']/base_r['elapsed_sec']:.2f}x "
            f"+{extra_us_per_cdec:.2f} us/combat_dec (+{extra_us_per_ast:.2f} us/afterstate)"
        )

    py_afterstate = bench_python_peek_afterstates(iron_200, 500)
    for k, v in py_afterstate.items():
        print(
            f"[Py peek_afterstates {k}] mean={v['mean_us_per_decision']:.1f}us "
            f"p50={v['p50_us_per_decision']:.1f}us p95={v['p95_us_per_decision']:.1f}us "
            f"bf={v['mean_branching_factor']:.2f}"
        )

    # 5. Footprint & SpireHost baseline
    so_bytes = SO_PATH.stat().st_size if SO_PATH.exists() else 0
    vmhwm_kb = read_vmhwm_kb()

    infra_baseline = {}
    if args.infra_profile.exists():
        raw_infra = json.loads(args.infra_profile.read_text(encoding="utf-8"))
        infra_baseline = {
            "host_decisions_per_sec": {
                k: v.get("dec_per_s") for k, v in raw_infra.get("baselines", {}).items()
            },
            "host_step_us": {
                k: v.get("host_us") for k, v in raw_infra.get("baselines", {}).items()
            },
        }

    out = {
        "cpu": cpu,
        "binary_size_bytes": so_bytes,
        "binary_size_mb": round(so_bytes / (1024 * 1024), 2),
        "peak_rss_kb": vmhwm_kb,
        "peak_rss_mb": round(vmhwm_kb / 1024, 2),
        "best_threads": best_threads,
        "thread_scaling": scaling,
        "per_character": per_char,
        "python_step_batch": py_batch,
        "rust_afterstates": rust_afterstate,
        "python_peek_afterstates": py_afterstate,
        "spirehost_baseline": infra_baseline,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBinary size: {out['binary_size_mb']} MB | Peak RSS: {out['peak_rss_mb']} MB")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
