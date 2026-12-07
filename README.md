# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL with Variable Squad Count $M \ge 1$, Asymmetric Vantage Points, Bidirectional Multi-Hop Uplink Vision, Learnable Adaptive TTL, Strict Local FOV, Rigid Collision & Main+Exploiter League）**项目（`OBS_VERSION = 6`）。

## 核心机制（v6 / v6.1 多地图课程升级）
- **多地图混合课程学习（v6.1 新增，保持 `OBS_VERSION = 6` 与物理 `8m` 通信半径不变）**：
  - `ScenarioSpec` 支持在同一训练流程中以 `N:M[@arena_half[:max_steps]]` 语法混合异构战场与编组（例如 `--scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2`），配套 per-scenario 锚点轮转、per-scenario 脚本对手绑定（`JointTeamPolicy.for_arena_half`）与多地图规范评测签名；
  - 新增可选训练期指挥断链软惩罚 `--cmd-disconnect-penalty`（默认 `0.0`，严格仅作用于训练环境，与评估签名解耦；`ideal_broadcast=True` 或未发令时恒为 `0`），并支持 `--allow-protocol-migration` + `--promote-via-h2h` 安全跨协议晋升；
  - 严格保持 `8m` 物理电台通信半径与 `OBS_VERSION = 6` 观测协议零破坏（v6.0 与 v6.1 权重 100% 互通可直连 H2H）。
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
  - Leader 站入视野点时，出向直连发令半径 `8.0 m → 16.0 m`、通信惩罚降至 `0.35×`、Leader 直视半径 `10.5 m → 17.0 m`；**Follower → Leader 上行接收半径严格维持 `8.0 m`**，远程侦察情报必须依赖 Follower 多跳 Gossip 接力回传；
  - 双向敌/友本地信念缓存采用 Max-Timestamp CRDT 合并（单跳/拍、双缓冲防雪崩、确认击杀防复活）；Follower 策略输入严格局限在本地直视 FOV；
  - 宽松缓存硬上限 `max_cache_age = 80` 拍，`LeaderActor` 内置上下文条件化 `ttl_head` 实时输出 `(eff_ttl_ally, eff_ttl_enemy) ∈ [5, 80]` 拍，通过符号安全加权均值 + 对数平移最大池化（`_weighted_masked_mean_max`）实现可微分软衰减过滤（直视目标权重硬锁 `1.0`）。
- **刚性碰撞、持久化联赛对手池与并发 CAS 晋升门禁**：
  - Leader 半径 `0.55 m`、Follower 半径 `0.45 m`，$C_2$ 等变同步 Jacobi 碰撞投影，穿透容差 `≤ 0.01 m`；
  - 仓库维护规范主模型 [`models/best_team_mappo.pt`](models/best_team_mappo.pt) 与精选联赛对手池 [`models/league_pool/`](models/league_pool/)（`manifest.json` + 内容寻址 `.pt`，全三元组 TTL 契约绑定与 CAS H2H 晋升）。

## 实测基准（v6.1 vs v6.0，Colab Tesla T4，48 并行环境，固定 `8m` 物理电台通信）

v6.1 在 `40m×40m`（`6:2`, `12:3`）+ `80m×80m`（`20:4@40:900`）多地图混合课程（权重 `1:1:2`）上从 v6.0 权重热启动完成 Stage 3 联合训练与 2 代 Stage 4 Main+Exploiter 联赛。

### 1. v6.0（仅 40m 训练）vs v6.1（40m + 80m 多地图课程）全尺度对照

| 战场与编组 | 性质 | v6.0 胜率 / 净血优 | v6.1 胜率 (WR) | v6.1 KO 胜率 | v6.1 净血优 | v6.1 均局时 | 指令覆盖率 / 均龄 | 自适应 TTL 友 / 敌 | 最大穿透 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`40m` `7v7` (`N=6, M=2`)** | 课程尺度 | `95.8%` / `+0.828` | **87.5%** | `58.3%` | **+0.564** | `219.4t` | `33.0%` / `60.9t` | `38.1` / `31.5` | `0.0010 m` |
| **`40m` `13v13` (`N=12, M=3`)** | 课程尺度 | `95.8%` / `+0.726` | **85.4%** | **77.1%** | **+0.576** | `161.7t` | `35.7%` / `40.8t` | `38.4` / `31.8` | `0.0019 m` |
| **`40m` `21v21` (`N=20, M=4`)** | 零样本跨 $M$ | `91.7%` / `+0.799` | **79.2%** | `60.4%` | **+0.466** | `223.2t` | `38.1%` / `57.3t` | `38.0` / `31.1` | `0.0058 m` |
| **`80m` `21v21` (`N=20, M=4`)** | **80m 课程目标** | `38.9%` / `+0.186` | **86.1% (+47.2 pt)** | `11.1%` | **+0.265** | `751.1t` | `11.5%` / `318.8t` | `36.6` / `28.5` | `0.0022 m` |
| **`80m` `33v33` (`N=32, M=4`)** | **80m 零样本 66 人** | `50.0%` / `-0.029` | **91.7% (+41.7 pt)** | **33.3%** | **+0.452** | `673.6t` | `11.2%` / `285.6t` | `36.1` / `28.2` | `0.0041 m` |
| **`80m` `25v25` (`N=24, M=6`)** | **80m 零样本 $M=6$** | `91.7%` / `+0.657` | **91.7%** | `50.0%` | **+0.822** | — | `7.5%` | — | `0.0013 m` |
| **`40m` `5v5` (`N=4, M=1`)** | 极端单小队零样本 | `33.3%` / `-0.021` | `16.7%` | `16.7%` | `-0.446` | — | `50.0%` | — | `0.0010 m` |

- **核心结论与诚实边界**：
  1. **不改物理通信半径即解决 `80m×80m M=4` 胜率塌方**：`80m 21v21 M=4` 胜率由 **`38.9% → 86.1%`（+47.2 个百分点）**，零样本 66 人 `80m 33v33 M=4` 由 **`50.0% → 91.7%`（+41.7 个百分点，净血优 `-0.029 → +0.452`，KO 胜率 3× 提升至 `33.3%`）**，`80m 25v25 M=6` 稳住 `91.7%` 且净血优升至 `+0.822`；全尺度角落滞留率 **`0.00%`**、最大穿透 **`≤ 0.0058 m`**；
  2. **同协议直连 H2H（v6.1 vs v6.0，蓝红换边配对）**：
     - **`40m 13v13 M=3`**（16 局）：v6.1 对 v6.0 **`87.5%` WR / `87.5%` KO / `+0.646` Margin**（均局 `123.5t`）；
     - **`40m 21v21 M=4`**（12 局）：v6.1 对 v6.0 **`100.0%` WR (12-0) / `100.0%` KO / `+0.967` Margin**（均局 `148.9t`）；
     - **`80m 21v21 / 33v33 M=4`**：双方在固定 `8m` 断链下趋于保守耗局（超时平局 `62.5%–66.7%`，v6.1 Score Rate `43.8% / 33.3%`）；
  3. **因果消融与遗留物理瓶颈**：在 `80m 21v21 M=4` 上，v6.1 的 Local Gossip vs Balanced 为 `66.7% WR / 16.7% KO / +0.101 / 556.5t`，而 Ideal Broadcast 因果对照仍达 **`83.3% WR / 83.3% KO / +0.748 / 319.3t`**；空间审计显示 `t10/t30` 覆盖 `100%` 后至 `t200+` 仍归零（Leader 距友军质心均值 `40.0 m`），说明 `--cmd-disconnect-penalty 0.004` 尚不足以迫使 Leader 深度跟进前线，v6.1 的大幅跃升主要来自长时程多小队自主推进协同，而 `gossip` 与 `ideal` 之间的 KO 率差距是后续增强中继激励的明确方向；
  4. **自适应 TTL 保持清晰友/敌分化**：`40m` 下友 `38.0–38.4t` / 敌 `31.1–31.8t`，`80m` 下自动收紧至友 `36.1–36.6t` / 敌 `28.2–28.5t`。

### 2. 联赛对手池 3×3 全循环 H2H 矩阵（`models/league_pool/`，`80m 21v21 M=4` 换边 Score Rate）

| 行 vs 列 | `gen0_main`（S3 峰值） | `gen1_exploiter` | `gen2_exploiter` |
| --- | ---: | ---: | ---: |
| **`gen0_main`** | — | **62.5%** | 50.0% |
| **`gen1_exploiter`** | 37.5% | — | 37.5% |
| **`gen2_exploiter`** | 50.0% | **62.5%** | — |

- 2 代多地图 League 中 2 代 Exploiter 均达标准入（Gen 1 对当期 Main H2H `45.8%` / AnchorWR `75.0%`；Gen 2 对当期 Main H2H **`79.2%`** / Margin **`+0.529`** / AnchorWR **`87.5%`**）。

### 3. CUDA 吞吐与显存基准（Tesla T4，48 并行环境，10 步预热 + 50 步同步计时）

| 场景配置 (`E=48`) | 单步均值耗时 | P50 / P95 | 常驻显存 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| `40m×40m` `21v21 M=4` | `94.08 ms` | `93.06 / 125.93 ms` | `23.99 MiB` | `43.12 MiB` |
| `80m×80m` `21v21 M=4` | `74.39 ms` | `72.65 / 84.64 ms` | `23.99 MiB` | `42.65 MiB` |
| `80m×80m` `33v33 M=4` | `90.12 ms` | `87.59 / 111.53 ms` | `30.29 MiB` | `75.89 MiB` |

## 快速运行
```bash
# 运行全部 55 项核心不变量与回归测试（含多地图课程、可变小队数 M 置换等变性、梯度隔离与全套 v5/v6/v6.1 回归）
python -m unittest discover -s tests -v

# v6.1 多地图混合课程热启动训练（40m 6:2 + 12:3 与 80m 20:4@40:900，固定 8m 电台通信）
python train.py --stage stage3 --init-checkpoint models/best_team_mappo.pt \
  --scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2 --cmd-disconnect-penalty 0.004 \
  --num-envs 48 --rollout-steps 160 --stage3-iters 60 --stage3-freeze-follower-iters 20 \
  --stage3-bc-steps 0 --eval-interval 12 --eval-games 8 --allow-protocol-migration

# 多地图 Stage 4 League 自博弈巩固（保留精选对手池 + CAS H2H 晋升门禁）
python train.py --stage stage4 --init-checkpoint models/best_team_mappo.pt \
  --scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2 --cmd-disconnect-penalty 0.004 \
  --num-envs 48 --rollout-steps 160 --league-generations 2 --exploiter-iters 16 \
  --league-main-iters 20 --eval-interval 10 --eval-games 8 --promote-via-h2h

# 标准 40m 多小组泛化评测（含零样本 21v21 M=4）+ 联赛对手池 H2H + 导出回放
python evaluate.py --checkpoint models/best_team_mappo.pt --pool-dir models/league_pool \
  --scales 6:2 12:3 20:4 --replay-scale 12:3 \
  --replay-gif results/battle_v61_40m.gif --keyframes-png results/keyframes_v61_40m.png

# 双倍地图 80m×80m + 双倍小组 M=4 评测与零样本 33v33 压测
python evaluate.py --checkpoint models/best_team_mappo.pt --arena-half 40.0 --max-steps 900 \
  --scales 20:4 32:4 --ablation-scale 20:4 --replay-scale 20:4 \
  --replay-gif results/battle_v61_80m_m4.gif --keyframes-png results/keyframes_v61_80m_m4.png
```
