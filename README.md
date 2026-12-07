# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL with Variable Squad Count $M \ge 1$, Asymmetric Vantage Points, Bidirectional Multi-Hop Uplink Vision, Learnable Adaptive TTL, Strict Local FOV, Rigid Collision & Main+Exploiter League）**项目（`OBS_VERSION = 6`）。

## 核心机制（v6 / v6.1 / v6.2 按地图缩放视野点升级）
- **按地图尺寸比例缩放的战略视野点（v6.2 新增，保持 `OBS_VERSION = 6` 与 `8m` 上行接收不扩）**：
  - Leader 站入战略视野点时，**侦察视距按 `max(26.0, 0.90 × arena_half)` 缩放**（`40m` 图 **`26.0 m`** / `2.48×` 基础视距、`80m` 图 **`36.0 m`** / `3.43×` 基础视距），**出向发令半径按 `max(16.0, 0.55 × arena_half)` 缩放**（`40m` 图 **`16.0 m`**、`80m` 图 **`22.0 m`**）；
  - **Follower → Leader 上行接收与 Follower 中继半径严格维持 `8.0 m` 不扩**，保留双向多跳侦察回传的非对称博弈；
  - `BattleConfig` 内置 `effective_vantage_leader_vision_radius` / `effective_vantage_leader_comm_radius` 属性及 `float32`/有限性校验；`visualize.py` 回放与关键帧同步渲染高地侦察视距圈（琥珀色虚线环 `VP Vision Ring`）。
- **多地图混合课程学习（v6.1+）**：
  - `ScenarioSpec` 支持在同一训练流程中以 `N:M[@arena_half[:max_steps]]` 语法混合异构战场与编组（例如 `--scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2`），自动按各场景 `arena_half` 触发对应视野点缩放，配套 per-scenario 锚点轮转、脚本对手绑定（`JointTeamPolicy.for_arena_half`）与多地图规范评测签名；
  - 新增可选训练期指挥断链软惩罚 `--cmd-disconnect-penalty`（默认 `0.0`，严格仅作用于训练环境，与评估签名解耦；`ideal_broadcast=True` 或未发令时恒为 `0`），并支持 `--allow-protocol-migration` + `--promote-via-h2h` 安全跨协议晋升；
  - 严格保持 `OBS_VERSION = 6` 观测协议零破坏（v6.0 / v6.1 / v6.2 权重 100% 互通可直连 H2H）。
- **完全解耦的可变小队数 $M \ge 1$（Variable Squad Count & Squad-ID Permutation Equivariance）**：
  - 统一人数口径 **`(1+N)v(1+N)` 与任意小队数 `M >= 1`**：每队 `1` 名上场指挥官（Leader）+ `N` 名跟随者，动态划编为 `M` 个混编小队（支持 `6:2`、`12:3`、`20:4`、`32:4`、`24:6`、`4:1` 等任意 `(N, M)` 组合），**同一套权重无需改架构、零样本跨 $N$、跨 $M$、跨地图尺寸部署**；
  - `LeaderActor` 取消固定 2 路输出，改为**按 `squad_id` 动态自适应 TTL 池化 + Pre-Norm 三重掩码无位置编码小队自注意力（`_MaskedSquadSelfAttention`）+ 共享零偏置路径点解码头**，严格满足小队编号置换等变性（误差 `< 1e-5`）与 `M == 0` / 填充槽梯度零泄露；
  - `TeamSetValue`（CTDE Critic）改为对双方可变长小队特征集合做 DeepSets 置换不变聚合，Leader 槽位不绑定任何小队路径点；
  - `ScriptedLeaderPolicy` 按观测到的规范几何序 `(y DESC, x DESC)` 分配攻防职责，在任意 `M >= 1` 下严格满足小队置换等变与 $C_2$ 中心对称等变；
  - 出生布局同时满足任意 `(N, M)` 无重叠间距（含奇数 $M$ 的 Leader 避让）与**无线电连通约束（`min(0.28·arena_half, 0.72·comm_radius)`）**，确保即使在 `80m×80m M=4` 下开局 10 拍内即可达成 `100%` 多跳指令连通。
- **40m × 40m 标准战场与 80m × 80m 双倍大地图零样本压测**：
  - 标准训练战场 `arena_half = 20.0 m`（`40m×40m`）、`max_steps = 450`；支持 CLI `--arena-half 40.0 --max-steps 900` 无缝切换至 `80m×80m` 双倍地图（面积 4×）；
  - `K ∈ [3, 6]` 个不重叠静态战略视野点（半径 `2.2 m`，对称评估满足精确 $C_2$ 中心对称）。
- **非对称战略视野点 + 双向多跳回传视野 + 可学习自适应 TTL**：
  - Leader 站入视野点时，出向直连发令半径扩至 `max(16.0, 0.55·arena_half)`（`40m → 16.0 m`、`80m → 22.0 m`）、通信惩罚降至 `0.35×`、Leader 直视半径扩至 `max(26.0, 0.90·arena_half)`（`40m → 26.0 m`、`80m → 36.0 m`）；**Follower → Leader 上行接收与 Follower 中继半径严格维持 `8.0 m`**，远程侦察情报仍依赖 Follower 多跳 Gossip 接力回传；
  - 双向敌/友本地信念缓存采用 Max-Timestamp CRDT 合并（单跳/拍、双缓冲防雪崩、确认击杀防复活）；Follower 策略输入严格局限在本地直视 FOV；
  - 宽松缓存硬上限 `max_cache_age = 80` 拍，`LeaderActor` 内置上下文条件化 `ttl_head` 实时输出 `(eff_ttl_ally, eff_ttl_enemy) ∈ [5, 80]` 拍，通过符号安全加权均值 + 对数平移最大池化（`_weighted_masked_mean_max`）实现可微分软衰减过滤（直视目标权重硬锁 `1.0`）。
- **刚性碰撞、持久化联赛对手池与并发 CAS 晋升门禁**：
  - Leader 半径 `0.55 m`、Follower 半径 `0.45 m`，$C_2$ 等变同步 Jacobi 碰撞投影，穿透容差 `≤ 0.01 m`；
  - 仓库维护规范主模型 [`models/best_team_mappo.pt`](models/best_team_mappo.pt) 与精选联赛对手池 [`models/league_pool/`](models/league_pool/)（`manifest.json` + 内容寻址 `.pt`，全三元组 TTL 契约绑定与 CAS H2H 晋升）。

## 实测基准（v6.2 按地图缩放视野点，Colab Tesla T4，48 并行环境）

v6.2 在新视野点规则（`40m`: `26m` 视距 / `16m` 出向发令；`80m`: `36m` 视距 / `22m` 出向发令；上行接收与 Follower 中继恒锁 `8m`）下，从 v6.1 权重热启动完成多地图 Stage 3（36 iters，freeze=16，`--cmd-disconnect-penalty 0.008`）与 1 代 Stage 4 Main+Exploiter 联赛，`gen1_main` 以 48 局多尺度配对 H2H **`79.2%` Score Rate（`+0.515` Margin）**通过 CAS 晋升门禁（`reason = h2h_promoted`，`LeagueSR = 91.7%`，`Score = 2.0280`）。

### 1. 同规则（v6.2 按地图缩放视野点）苹果对苹果对照：旧 v6.1 零样本 vs v6.2 重训后

| 战场与编组 | 性质 | 旧 v6.1 零样本 WR / KO / Margin | v6.2 胜率 (WR) | v6.2 KO 胜率 | v6.2 净血优 | v6.2 均局时 | 站高地率 / 覆盖率 | 自适应 TTL 友 / 敌 | 最大穿透 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`40m` `7v7` (`N=6, M=2`)** | 课程尺度 | — | `54.2%` | `12.5%` | `+0.089` | `263.5t` | `8.9%` / `23.3%` | `33.4` / `26.5` | `0.0010 m` |
| **`40m` `13v13` (`N=12, M=3`)** | 课程尺度 | `94.4%` / `47.2%` / `+0.422` | **83.3%** | **54.2%** | **+0.409** | `242.9t` | `10.4%` / `21.7%` | `35.0` / `27.6` | `0.0051 m` |
| **`40m` `21v21` (`N=20, M=4`)** | 零样本跨 $M$ | — | **75.0%** | **62.5%** | **+0.628** | `234.8t` | `7.8%` / `26.0%` | `34.7` / `27.4` | `0.0080 m` |
| **`80m` `21v21` (`N=20, M=4`)** | **80m 课程目标** | `25.0%` / `5.6%` / `-0.399` | **63.9% (+38.9 pt)** | **30.6% (5.5×)** | **+0.231** | `579.3t` | `2.5%` / `16.4%` | `33.0` / `26.1` | `0.0100 m` |
| **`80m` `33v33` (`N=32, M=4`)** | **80m 零样本 66 人** | `16.7%` / `0.0%` / `-0.402` | **38.9% (+22.2 pt)** | `5.6%` | `-0.328` | `592.9t` | `3.6%` / `12.2%` | `32.9` / `26.1` | `0.0099 m` |
| **`80m` `25v25` (`N=24, M=6`)** | **80m 零样本 $M=6$** | — | **100.0%** | **50.0%** | **+0.728** | — | `1.7%` | — | `0.0020 m` |
| **`40m` `5v5` (`N=4, M=1`)** | 极端单小队零样本 | — | **50.0%** | **33.3%** | `-0.122` | — | **14.5%** | — | `0.0010 m` |

- **核心结论与诚实边界**：
  1. **同协议直连 H2H（v6.2 vs v6.1，双方同处 v6.2 缩放视野点规则、蓝红换边配对）**：
     - **`40m 13v13 M=3`**（16 局）：v6.2 **`100.0%` WR / `87.5%` KO / `+1.050` Margin**（全面横扫 v6.1）；
     - **`40m 21v21 M=4`**（12 局）：v6.2 **`100.0%` WR / `91.7%` KO / `+1.033` Margin**（全面横扫 v6.1）；
     - **`80m 21v21 M=4`**（16 局）：v6.2 **`75.0%` Score Rate / `50.0%` WR / `37.5%` KO / `+0.416` Margin**；
     - **`80m 33v33 M=4`**（12 局）：`50.0%` Score Rate / `25.0%` KO；
  2. **规则杠杆验证（旧 v6.1 零样本对照）**：当视野点扩大至 `36m` 视距 / `22m` 出向发令后，主动抢占高地的脚本锚点实力大增，使不主动占高地（`VP 2.0%–2.6%`）的旧 v6.1 权重在 `80m 21v21 / 33v33` 上骤降至 `25.0% / 16.7%`；经 v6.2 多地图热启动与单代 League 后，`80m 21v21 M=4` 回升至 **`63.9%` WR（`+38.9 pt`，KO 率由 `5.6% → 30.6%` 提升 `5.5×`，对 Balanced 达 `66.7% WR / 50.0% KO / 418.6t`）**，`80m 25v25 M=6` 达成 **`100.0%` 全胜**，`40m 5v5 M=1` 边缘场景由 `16.7% → 50.0%`；
  3. **物理合规与遗留优化空间**：全尺度 Leader 角落滞留率 **`0.00%`**、最大穿透 **`≤ 0.010 m`**；自适应 TTL 保持清晰友/敌分化（`40m` 友 `33.4–35.0t` / 敌 `26.5–27.6t`；`80m` 友 `32.9–33.0t` / 敌 `26.1t`）。诚实边界在于：由于本次热启动关闭了 Stage 3 BC（`--stage3-bc-steps 0`），v6.2 Leader 在 `80m` 下的主动站高地率仍偏低（`2.5%–3.6%`，`40m` 为 `7.8%–14.5%`），尚未完全吃满 `36m / 22m` 高地红利；若后续希望进一步把 `80m` 胜率拉升至 `85%+`，可开启轻度高地 BC 引导或添加显式高地占领激励。

### 2. 联赛对手池 3×3 全循环 H2H 矩阵（`models/league_pool/`，`80m 21v21 M=4` 换边 Score Rate）

| 行 vs 列 | `gen0_main`（S3 基线） | `gen1_exploiter` | `gen1_main`（正式晋升） |
| --- | ---: | ---: | ---: |
| **`gen0_main`** | — | 25.0% | 25.0% |
| **`gen1_exploiter`** | **75.0%** | — | 25.0% |
| **`gen1_main`** | **75.0%** | **75.0%** | — |

- 呈现**严格传递性递进**：`gen1_main > gen1_exploiter > gen0_main`（每级对下级均达 **`75.0%`** Score Rate）。

### 3. CUDA 吞吐与显存基准（Tesla T4，48 并行环境，10 步预热 + 50 步同步计时）

| 场景配置 (`E=48`) | 单步均值耗时 | P50 / P95 | 常驻显存 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| `40m×40m` `21v21 M=4` | `92.57 ms` | `91.22 / 114.61 ms` | `24.00 MiB` | `45.10 MiB` |
| `80m×80m` `21v21 M=4` | `76.78 ms` | `75.10 / 92.84 ms` | `24.00 MiB` | `44.63 MiB` |
| `80m×80m` `33v33 M=4` | `103.03 ms` | `100.85 / 128.44 ms` | `30.31 MiB` | `77.86 MiB` |

## 快速运行
```bash
# 运行全部 58 项核心不变量与回归测试（含按地图缩放视野点、多地图课程、可变小队数 M 置换等变性与全套回归）
python -m unittest discover -s tests -v

# v6.2 多地图混合课程热启动训练（自动触发 40m 26m/16m 与 80m 36m/22m 视野点缩放）
python train.py --stage 3 --init-checkpoint models/best_team_mappo.pt \
  --scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2 --cmd-disconnect-penalty 0.008 \
  --num-envs 48 --rollout-steps 160 --stage3-iters 36 --stage3-freeze-follower-iters 16 \
  --stage3-bc-steps 0 --eval-interval 9 --eval-games 8 --allow-protocol-migration

# 多地图 Stage 4 League 自博弈巩固（保留精选对手池 + CAS H2H 晋升门禁）
python train.py --stage 4 --init-checkpoint models/best_team_mappo.pt \
  --scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2 --cmd-disconnect-penalty 0.008 \
  --num-envs 48 --rollout-steps 160 --league-generations 1 --exploiter-iters 16 \
  --league-main-iters 20 --eval-interval 10 --eval-games 8 --promote-via-h2h

# 标准 40m 多小组泛化评测（含高地 26m 视距圈回放）
python evaluate.py --checkpoint models/best_team_mappo.pt --pool-dir models/league_pool \
  --scales 6:2 12:3 20:4 --replay-scale 12:3 \
  --replay-gif results/battle_v62_40m.gif --keyframes-png results/keyframes_v62_40m.png

# 双倍地图 80m×80m + 双倍小组 M=4 评测与零样本 33v33 压测（含高地 36m 视距圈 / 22m 发令圈回放）
python evaluate.py --checkpoint models/best_team_mappo.pt --arena-half 40.0 --max-steps 900 \
  --scales 20:4 32:4 --ablation-scale 20:4 --replay-scale 20:4 \
  --replay-gif results/battle_v62_80m_m4.gif --keyframes-png results/keyframes_v62_80m_m4.png
```
