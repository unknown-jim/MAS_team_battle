# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL with Variable Squad Count $M \ge 1$, Asymmetric Vantage Points, Bidirectional Multi-Hop Uplink Vision, Learnable Adaptive TTL, Strict Local FOV, Rigid Collision & Main+Exploiter League）**项目（`OBS_VERSION = 6`）。

## 核心机制（v6）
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

## 实测基准（v6，Colab NVIDIA L4 / Tesla T4，48 并行环境，仅在 `40m×40m` 混合 `6:2` & `12:3` 训练）

### 1. 标准 `40m×40m` 多小队表现 & `80m×80m M=4` 双倍地图双倍小组零样本极限压测

| 战场与编组 | 性质 | 平均胜率 (WR) | KO 胜率 | 净血优 (Margin) | 均局时 (ticks) | 指令覆盖率 (Cov) / 均龄 | 直视敌 / 中继敌 / 中继友 | 自适应 TTL 友 / 敌 | 碰撞回退 / 最大穿透 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`40m` `7v7` (`N=6, M=2`)** | 训练尺度 | **95.8%** | **70.8%** | **+0.828** | `237.4` | `68.2%` / `24.0t` | `1.13` / `0.39` / `0.08` | **`39.1` / `32.8`** | **0.00%** / `0.0010 m` |
| **`40m` `13v13` (`N=12, M=3`)** | 训练尺度 | **95.8%** | **75.0%** | **+0.726** | `180.3` | **`77.0%`** / `13.5t` | `1.93` / `1.20` / `0.14` | **`39.7` / `34.0`** | **0.00%** / `0.0042 m` |
| **`40m` `21v21` (`N=20, M=4`)** | **零样本跨 $M$** | **91.7%** | **72.9%** | **+0.799** | `213.4` | **`76.0%`** / `13.3t` | `3.19` / **`2.71`** / `1.94` | **`40.5` / `34.6`** | **0.00%** / `0.0088 m` |
| **`80m` `25v25` (`N=24, M=6`)** | **零样本大地图+$M=6$** | **91.7%** | **58.3%** | **+0.657** | — | 密集 6 队中继 | — | — | `0.0044 m` |
| **`80m` `21v21` (`N=20, M=4`)** | **零样本双倍图+$M=4$** | **38.9%** | 22.2% | **+0.186** | `677.7` | **`22.2%` / `241.0t`** | `0.75` / `0.46` / `2.69` | **`35.1` / `26.8`** | **0.00%** / `0.0029 m` |
| **`80m` `33v33` (`N=32, M=4`)** | **零样本双倍图+$M=4$** | **50.0%** | 11.1% | `-0.029` | `757.1` | **`10.9%` / `307.4t`** | `0.70` / `0.46` / `2.97` | **`34.6` / `25.8`** | **0.00%** / `0.0053 m` |
| **`40m` `5v5` (`N=4, M=1`)** | 极端单小队零样本 | 33.3% | 33.3% | `-0.021` | — | — | — | — | `0.0010 m` |

- **核心结论——架构零样本泛化成功，双倍地图稀疏 4 队暴露物理通信尺度律**：
  1. **可变小组数 $M$ 架构本身成功泛化**：同一权重在 `40m 21v21 M=4` 达成 **`91.7%` WR / `72.9%` KO / `+0.799` Margin**，在 **`80m 25v25 M=6`** 达成 **`91.7%` WR / `58.3%` KO / `+0.657` Margin**，全尺度角落滞留率均为 **`0.00%`**、碰撞回退率 **`0.00%`**；
  2. **`80m×80m M=4` 掉点的因果锁死**：`80m` 下开局 `tick10` 与 `tick30` 指令覆盖率均为 **`100.0%`**，但进入中后期后固定 `8m` 无线电直连半径相对 `80m` 战场长度比缩减至 `1/10`，4 队分兵拉断多跳中继链，使整局均覆盖率从 `76.0%` 骤降至 `10.9%–22.2%`、指令均龄飙升至 `241–307` 拍；
  3. **配对 Gossip vs Ideal Broadcast 因果消融铁证**（同一权重、同种子换边）：
     - **`40m 13v13 M=3`**（16 局）：Local Gossip **`87.5%` WR/KO**（`+0.706`，Cov `78.5%`，`101.9` 拍）→ Ideal Broadcast **`100.0%` WR/KO**（`+0.809`，Cov `100%`，`94.2` 拍）；
     - **`80m 21v21 M=4`**（12 局）：Local Gossip **`66.7%` WR/KO**（`+0.711`，Cov `43.8%`，CmdAge `165.5t`，`477.3` 拍）→ Ideal Broadcast **`83.3%` WR/KO**（`+0.813`，Cov `100%`，CmdAge `4.5t`，**`283.8` 拍，提速 40.5%**），中继敌/友数分别提升 `3.7×`（`1.17 → 4.37`）与 `3.0×`（`3.27 → 9.77`）。
- **Stage 3 跃升与自适应 TTL 实测**：
  - `Stage 3` 可变 $M$ `LeaderActor` 经两轮零饱和 BC+DAgger（`wp_mse=0.0142, sat=(0%, 0%)`）与 PPO 联合训练后，AnchorWR 达 **`100.0%`（Margin `+0.941`）**，对 Pre-Stage-3 脚本指挥官配对 H2H 在 `7v7 M=2` 达 **`75.0%` WR/KO**，在 `13v13 M=3` 达 **`100.0%` WR/KO（Margin `+0.693`）**；
  - 实时自适应 TTL 保持清晰友/敌分化且随战场尺度动态收缩：`40m 13v13 M=3` 为友 **`37.2`**（p10–p90 `27.5–50.0`）/ 敌 **`32.7`**（`20.2–50.7`）；`80m 21v21 M=4` 自动收紧敌情时效至友 **`35.2`**（`29.1–43.6`）/ 敌 **`26.6`**（`19.1–35.6`）。

### 2. 联赛对手池 3×3 全循环 H2H 矩阵（`models/league_pool/`，`40m 13v13 M=3` 换边 Score Rate）

| 行 vs 列 | `gen0_main`（S3 峰值） | `gen2_exploiter` | `gen3_exploiter` |
| --- | ---: | ---: | ---: |
| **`gen0_main`** | — | 25.0% | 25.0% |
| **`gen2_exploiter`** | **75.0%** | — | **75.0%** |
| **`gen3_exploiter`** | **75.0%** | 25.0% | — |

- 3 代 Main + Exploiter 联赛全部 3 代 Exploiter 均 100% 达标准入（Gen 1/2/3 对当期 Main H2H 分别达 `43.8% / 100.0% / 46.9%`，其中 Gen 3 Exploiter AnchorWR `100.0%`）。

### 3. CUDA 吞吐与显存基准（Tesla T4，48 并行环境，10 步预热 + 50 步同步计时）

| 场景配置 (`E=48`) | 单步均值耗时 | P50 / P95 | 常驻显存 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| `40m×40m` `21v21 M=4` | `85.88 ms` | `87.26 / 96.06 ms` | `23.99 MiB` | `43.12 MiB` |
| `80m×80m` `21v21 M=4` | `88.95 ms` | `84.04 / 113.86 ms` | `23.99 MiB` | `42.65 MiB` |
| `80m×80m` `33v33 M=4` | `89.91 ms` | `88.43 / 100.71 ms` | `30.29 MiB` | `75.89 MiB` |

## 快速运行
```bash
# 运行全部 49 项核心不变量与回归测试（含可变小队数 M 置换等变性、梯度隔离、80m 连通布局与全套 v5/v6 回归）
python -m unittest discover -s tests -v

# 完整四阶段训练（40m 混合 6:2 与 12:3，连续 Stage 1–3 + 3 代 Main+Exploiter League）
python train.py --stage all --scales 6:2 12:3 --num-envs 48 --rollout-steps 160 \
  --stage1-bc-steps 350 --stage1-iters 50 --stage2-iters 50 --stage3-iters 50 \
  --stage3-freeze-follower-iters 20 --stage3-bc-steps 300 --league-generations 3 \
  --exploiter-iters 20 --league-main-iters 30 --eval-interval 10 --eval-games 8

# 标准 40m 多小组泛化评测（含零样本 21v21 M=4）+ 联赛对手池 H2H + 导出回放
python evaluate.py --checkpoint models/best_team_mappo.pt --pool-dir models/league_pool \
  --scales 6:2 12:3 20:4 --replay-scale 12:3 \
  --replay-gif results/battle_v6_40m.gif --keyframes-png results/keyframes_v6_40m.png

# 双倍地图 80m×80m + 双倍小组 M=4 零样本极限压测
python evaluate.py --checkpoint models/best_team_mappo.pt --arena-half 40.0 --max-steps 900 \
  --scales 20:4 32:4 --ablation-scale 20:4 --replay-scale 20:4 \
  --replay-gif results/battle_v6_80m_m4.gif --keyframes-png results/keyframes_v6_80m_m4.png
```
