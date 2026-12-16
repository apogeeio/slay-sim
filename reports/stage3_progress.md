# Stage 3 闭环胜率与逐局结果一致性推进账本（目标：`s6000` 裁决真一致 `>= 99.9%`）

| 轮次 (Wave) | 验证集 (`stage/tag`) | CS胜率 / RS胜率 (差值) | 原始逐局一致 (`RS vs Shard`) | 同步裁决真一致 (`CS_sync vs RS_sync`) | `bf16`批抖动 | 真差异局 | 抽检/全轨一致 | 耗时 | 说明 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `s12_stage3_w0` | `s12/s12_stage3_w0` | 83.33% / 83.33% (+0.00pp) | 12/12 (100.00%) | 12/12 (100.0000%) | 0 | 0 | Traj=100.0% | 723.8s | Stage 3 s12 full closed-loop + 12/12 live CS_sync vs RS_sync |
| `s96_stage3_w0` | `s96/s96_stage3_w0` | 91.67% / 90.62% (-1.05pp) | 95/96 (98.96%) | 96/96 (100.0000%) | 1 | 0 | Traj=100.0% | 3838.3s | Stage 3 s96 closed-loop + 96/96 unconditional live CS_sync vs RS_sync |
| `s256_stage3_w0` | `s256/s256_stage3_w0` | 91.02% / 89.45% (-1.57pp) | 252/256 (98.44%) | 256/256 (100.0000%) | 2 | 0 | Traj=100.0% | 1092.7s | Stage 3 s256 closed-loop + live disagreement adjudication |
| `s1000_stage3_w0` | `s1000/s1000_stage3_w0` | 91.70% / 91.10% (-0.60pp) | 986/1000 (98.60%) | 999/1000 (99.9000%) | 5 | 1 | Traj=85.7% | 3067.0s | Stage 3 s1000 closed-loop + live disagreement adjudication |
| `s6000_stage3_final` | `s6000/s6000_stage3_final` | 91.77% / 91.67% (-0.10pp) | 5924/6000 (98.73%) | 5995/6000 (99.9167%) | 35 | 5 | Audit=60/60, Traj=90.7% | 6033.8s | Stage 3 final full s6000 closed-loop + live CS_sync vs RS_sync adjudication |
