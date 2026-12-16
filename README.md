# slay-sim

Headless Rust simulation bridge (`PyO3` + `rayon`) for **Slay the Spire 2 (`v0.114.0`)**, built on top of [`apogeeio/spire-mentor@v0.114.0-parity`](https://github.com/apogeeio/spire-mentor/tree/v0.114.0-parity) (forked from [`tfriedel/spire-mentor`](https://github.com/tfriedel/spire-mentor)) and wire-compatible with the [`SpireNet`](https://github.com/YuuLuo/spirenet) `SpireHost` observation/action protocol.

基于 MIT 开源 Rust 引擎剥离的无头仿真核与 PyO3 桥接层：在全量 6,000 局（527 万步）A10 对局上与原版 `SpireHost v0.114.0` 达到 **观测 99.90% / 动作 99.9947% / 闭环胜负 99.92%** 三重对齐，纯引擎多线程吞吐 **11.38 万步/秒**。

---

## Verified 6,000-Game Parity & Throughput

All parity gates were verified across **6,000 A10 episodes** (`1,000` per character across all 6 characters, **5,268,746 decision steps**) against `SpireHost v0.114.0` (`sts2.dll`):

| Gate | Metric | Verified Result | Report |
|---|---|---:|---|
| **Stage 1 (Observation Parity)** | Exact zero-diff steps (`0-Diff`) | **99.90%** (`ProtoErrs = 0`) | [stage1_progress.md](reports/stage1_progress.md) |
| **Stage 1 (State Trajectory)** | Zero-divergence episodes (`Zero-Div`) | **5,996 / 6,000 (99.93%)** | [s6000_stage1_summary.json](reports/s6000_stage1_summary.json) |
| **Stage 2 (Policy Equivalence)** | Paired Top-1 agreement (`bf16` / `fp32`) | **99.9947% / 99.9958%** (`meanKL = 1.58e-5`) | [stage2_progress.md](reports/stage2_progress.md) |
| **Stage 2 (Bitwise Equal Audit)** | 6,000 equal-obs audit steps | **100.00%** (`max_ld = 0.0` in `bf16`) | [s6000_stage2_summary.json](reports/s6000_stage2_summary.json) |
| **Stage 3 (Closed-Loop Parity)** | Lockstep win/loss match (`CS_sync vs RS_sync`) | **5,995 / 6,000 (99.9167%)** | [stage3_progress.md](reports/stage3_progress.md) |
| **Stage 3 (Win Rate)** | Rust vs C# `SpireHost` across 6,000 games | **91.67% vs 91.77% (`-0.10 pp`)** | [s6000_stage3_summary.json](reports/s6000_stage3_summary.json) |
| **Pure Engine (`VecSim`, 16T)** | Multi-threaded headless rollout | **113,812 dec/s (2,392 games/s)** | [vecsim_bench_wave9.json](reports/vecsim_bench_wave9.json) |
| **Afterstate Lookahead (8T)** | `VecSim` + full-hand 1-step blindfolded lookahead | **75,571 dec/s · 288,797 afterstates/s** | [vecsim_bench_wave9.json](reports/vecsim_bench_wave9.json) |

---

## Architecture

```text
apogeeio/spire-mentor @ v0.114.0-parity  (headless sts2-core + sts2-content, ~23 MB)
        │
        ▼  PyO3 + rayon (slay_sim/src/{lib.rs, actions.rs, afterstate.rs})
   slay_sim (.abi3.so / .pyd)  ──►  VecSim / blindfolded Afterstate lookahead
        │
        ▼  SpireHost stdio binary frame adapter (scripts/rust_host.py + rust_host_calc.py)
     SpireNet  (vocab / tokenizer / policy inference / RL rollout)
```

### Engine Parity Patch (`reports/engine.patch`)

Our fixes over [`tfriedel/spire-mentor@bdaa111`](https://github.com/tfriedel/spire-mentor) are committed cleanly on [`apogeeio/spire-mentor@v0.114.0-parity`](https://github.com/apogeeio/spire-mentor/tree/v0.114.0-parity) (**51 `.rs` files, +1,740 / -380 lines**, also archived in [reports/engine.patch](reports/engine.patch)):

- **Core state, RNG & run lifecycle** (13 files, `+1,024 / -151`): power appliers, prompt sequencing, Dread/Fool state parity, energy & enchantment hooks.
- **Relic mechanics & status flags** (15 files, `+294 / -46`): `Permafrost`, `Pendulum`, `Kusarigama`, `PhilosophersStone`, channels, event & shop relics.
- **v0.114.0 Monster AI & power surfaces** (7 files, `+235 / -123`): Act 1–3 enemy scripts and legacy power surfaces.
- **Events & potions** (8 files, `+110 / -32`): `CrystalSphere`, Hive/v0.113 events, potion dispatch.
- **Card rules & previews** (8 files, `+77 / -28`): calculated card previews, Defect/Fool/Ironclad/Necrobinder fixes, `mirror_state`.

---

## Quickstart

### 1. Build & Install `slay_sim`

Requires a Rust toolchain (`cargo`, `rustc`) and Python 3.11+ with `numpy` (`zstandard` is only required for shard replay scripts).

```bash
export PYO3_PYTHON="$(which python3)"
cargo build --manifest-path slay_sim/Cargo.toml --release

SITE_DIR=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
install -m755 slay_sim/target/release/libslay_sim.so "$SITE_DIR/slay_sim.abi3.so"
# On macOS use libslay_sim.dylib -> "$SITE_DIR/slay_sim.abi3.so"
```

### 2. Pure-CPU Speed & Afterstate Benchmark (No SpireNet Needed)

```bash
python3 scripts/bench_rust_sim.py
# Optionally pass real SpireNet panels:
# python3 scripts/bench_rust_sim.py --panel-dir /path/to/spirenet/eval/panels
```

### 3. Connect to SpireNet (`rust_host.py`)

Clone [`YuuLuo/spirenet`](https://github.com/YuuLuo/spirenet) and point `PYTHONPATH` to its `py/` directory:

```bash
export SPIRENET_DIR=/path/to/spirenet
export PYTHONPATH="$SPIRENET_DIR/py"

python3 scripts/configure_rust_host.py \
  --vocab-dir "$SPIRENET_DIR/host/vocab" \
  --output host_rust.toml

python3 scripts/check_rust_host.py --host-config host_rust.toml
```

### 4. Multi-Stage Alignment Harnesses

The Stage 1–3 parity verification scripts (`host_lockstep.py`, `v22_shard_align.py`, `stage2_policy_align.py`, `stage3_closed_loop.py`) read paths from environment variables (`SPIRENET_DIR`, `SPIRENET_PY`, `SLAY_DATA_DIR`, `SPIRE_HOST_V22_CFG`, `SPIRE_HOST_RUST_CFG`, `SPIRE_CKPT_DIR`, `SPIRE_PANEL_DIR`).

---

## Repository Layout

- `slay_sim/`: Rust PyO3 + `rayon` bindings (`SimRun`, `VecSim`, 1-step blindfolded afterstates) depending on `apogeeio/spire-mentor@v0.114.0-parity`.
- `scripts/`: SpireNet `SpireHost` stdio adapter (`rust_host.py`, `rust_host_calc.py`), setup/sanity checks (`configure_rust_host.py`, `check_rust_host.py`), benchmark (`bench_rust_sim.py`), and Stage 1–3 parity verification tools.
- `reports/`: Parity progression logs, `s6000` summary JSONs, `vecsim_bench_wave9.json`, `engine.patch`, and standalone interactive figures (`reports/figures/`).

---

## License & Disclaimer

Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for upstream MIT attributions to [`tfriedel/spire-mentor`](https://github.com/tfriedel/spire-mentor) and [`YuuLuo/spirenet`](https://github.com/YuuLuo/spirenet).

*Slay the Spire 2* is the intellectual property of Mega Crit Games, LLC. This repository contains zero game binaries, `.pck` archives, artwork, audio, or localization assets.
