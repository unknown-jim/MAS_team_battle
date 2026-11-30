# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL on 40m×40m Battlefield with Asymmetric Vantage Points, Bidirectional Multi-Hop Uplink Vision, Learnable Adaptive TTL, Strict Local FOV, Rigid Collision & Main+Exploiter League）**项目（`OBS_VERSION = 5`）。

## 核心机制（v5）
- **40m × 40m 大战场与 450 拍长战局**：`arena_half = 20.0 m`，`max_steps = 450`（45 秒），`K ∈ [3, 6]` 个不重叠静态战略视野点（半径 `2.2 m`，对称评估满足精确 $C_2$ 中心对称）。
- **统一人数口径 `(1+N)v(1+N)`**：每队 `1` 名上场指挥官（Leader，有位置与血量、可被攻击或治疗）+ `N` 名跟随者，均分为 `2` 个混编小队（每小队含攻击手 Attacker + 治疗手 Healer）。
- **非对称战略视野点（Asymmetric Vantage Points，入向不扩距）**：己方存活 Leader 站入任意视野点内时触发三项联动增益：
  1. **出向直连扩距、入向维持 8m**：Leader 向 Follower 发出的下行指令直连半径由 `8.0 m` 扩至 `16.0 m`；但 **Follower → Leader 的上行接收半径严格保持 `8.0 m`**，远程侦察情报必须经由 Follower 多跳 Gossip 接力回传；
  2. **团队通信成本折扣**：团队通信惩罚降至 `0.35×`；
  3. **Leader 局部视野扩展**：Leader 直视半径由 `10.5 m` 扩至 `17.0 m`（无占点加分，胜负纯由 KO 与 450 拍血量裁决决定）。
- **双向友方 + 敌方多跳回传视野（Bidirectional Event-Triggered Gossip Uplink）**：
  - 每名存活单位维护本地敌/友世界系信念缓存 `(pos, vel, hp_frac, alive, obs_tick)`，每拍通过严格局部直视更新，并随事件触发通信（单跳/拍、双缓冲防同拍雪崩、阵亡立即断链）以 Max-Timestamp CRDT 协议合并回传；
  - 支持**阵亡确认广播与防复活（Confirmed Death & Anti-Resurrection）**：确认击杀后立即清除 Leader 目标掩码并拒绝旧时间戳存活重放；无人目击的隐性阵亡由缓存硬上限自动过期；
  - Follower 策略输入（`ally_ctx` / `enemy_ctx` / `skill_cand_feats` / `skill_mask`）严格保持本地直视 FOV，绝不泄露全局信息。
- **宽松缓存硬上限（`max_cache_age = 80` 拍）+ `LeaderActor` 可微分自适应 TTL 门控**：
  - 环境向 Leader 暴露 `LEADER_ENTITY_FEAT_DIM = 12` 维实体特征（末尾两维为 `age_norm` 与当拍直视位 `is_direct_sight`）；
  - `LeaderActor` 内置上下文条件化 `ttl_head`，实时预测两路有效时效 `(eff_ttl_ally, eff_ttl_enemy) ∈ [5, 80]` 拍，并通过符号安全加权均值 + 对数平移最大池化（`_weighted_masked_mean_max`，低精度自动 FP32 累加）完成可微分软衰减聚合，直视目标权重硬锁 `1.0`；
  - `ScriptedLeaderPolicy` 使用精确整数拍截断（`age_ticks ≤ floor(scripted_leader_ttl)`，默认 `35` 拍）无副作用过滤中继目标。
- **刚性碰撞、持久化联赛对手池与并发 CAS 晋升门禁**：
  - Leader 半径 `0.55 m`、Follower 半径 `0.45 m`，采用 $C_2$ 等变同步 Jacobi 碰撞投影 + 墙面截断，穿透容差 `≤ 0.01 m`；
  - 仓库维护规范主模型 [`models/best_team_mappo.pt`](models/best_team_mappo.pt) 与精选 6 快照不可变对手池 [`models/league_pool/`](models/league_pool/)（`manifest.json` + 内容寻址 `<entry_id>_<sha12>.pt`，全三元组 TTL 契约绑定、零 RNG 线程安全双 Actor 校验与 CAS H2H 晋升）。

## 实测基准（v5，Colab NVIDIA A100-SXM4-40GB，48 并行环境）

### 1. 多尺度泛化、零样本扩展与自适应 TTL（规范权重 `models/best_team_mappo.pt`，Stage 4 `gen3_main`）

| 对战规模 | 平均胜率 (WR) | KO 胜率 | 净血优 (Margin) | 直视敌 / 中继敌 (Uplink) | 自适应 TTL 友 / 敌 (ticks) | Leader 视野点占比 | 碰撞回退率 / 最大穿透 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`7v7` (`N=6`)** | **83.3%** | **58.3%** | **+0.410** | `0.64` / `0.26` | **`55.4` / `27.0`** | 13.1% | **0.00%** / `0.0010 m` |
| **`11v11` (`N=10`)** | **100.0%** | **56.2%** | **+0.820** | `0.60` / **`1.44` (2.4×)** | **`57.3` / `27.0`** | 10.3% | **0.00%** / `0.0010 m` |
| **`21v21` (`N=20`，零样本)** | **100.0%** | **70.8%** | **+0.836** | `0.96` / **`4.71` (4.9×)** | **`55.6` / `26.8`** | 10.6% | **0.05%** / `0.0065 m` |

- **涌现出战术非对称自适应 TTL（零人工塑形）**：`LeaderActor` 在 `[5, 80]` 区间内自主分化出**长记友方编队（均 `~56` 拍，`p10–p90 ≈ 38–70` 拍，`std ≈ 10–12` 拍）**与**短滤陈旧敌情（均 `~27` 拍，`p10–p90 ≈ 21–34` 拍，`std ≈ 4.5–5.0` 拍）**；且在单局实测轨迹中与视野点占点状态动态联动（站上视野点拉长记忆、激烈交火时收紧敌情时效）。
- **Stage 3 跃升验证**：从固定 `35` 拍的 Scripted Leader 切换至可学习自适应 TTL 的 `LeaderActor` 后，Anchor 胜率从 `50.0%`（BC-init）一路跃升至 **`100.0%`（Margin `+0.949`）**，对 Pre-Stage-3 脚本指挥官配对 H2H 在 `7v7` 与 `11v11` 均达成 **`100.0%` WR / `100.0%` KO**。

### 2. 联赛对手池 6×6 全循环 H2H 矩阵（`models/league_pool/`，`11v11` 12 局/对换边 Score Rate）

| 行 vs 列 | `gen0_main` | `gen1_main` | `gen2_exp` | `gen2_main` | `gen3_exp` | `gen3_main` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gen0_main`（S3 峰值）** | — | 8.3% | 16.7% | 16.7% | 0.0% | 0.0% |
| **`gen1_main`** | **91.7%** | — | **66.7%** | 33.3% | 0.0% | 50.0% |
| **`gen2_exploiter`** | **83.3%** | 33.3% | — | **83.3%** | 16.7% | 50.0% |
| **`gen2_main`** | **83.3%** | **66.7%** | 16.7% | — | 0.0% | **58.3%** |
| **`gen3_exploiter`** | **100.0%** | **100.0%** | **83.3%** | **100.0%** | — | **66.7%** |
| **`gen3_main`（规范主模型）** | **100.0%** | 50.0% | 50.0% | 41.7% | 33.3% | — |

- 3 代 Main + Exploiter 联赛全部 3 代 Exploiter 达标准入（Gen 1/2/3 对当期 Main H2H 分别达 `43.8% / 56.2% / 100.0%`），池内呈现清晰的代际碾压（`gen1/2/3_main` 对 Stage 3 峰值 `gen0_main` 达 `91.7% / 83.3% / 100.0%`）与非传递博弈（`gen2_exploiter` 克 `gen2_main` `83.3%`，反被 `gen1_main` 以 `66.7%` 反制）。

### 3. 40m 空间诊断、配对通信消融与 A100 硬件开销
- **40m 空间分布（`11v11`，16 局）**：Leader 与 Follower 角落滞留率（`|x|>16m & |y|>16m`）均为 **`0.00%`**，Leader 均距中心 `14.32 m`，碰撞回退率 **`0.00%`**。
- **Local Gossip vs Ideal Broadcast 配对消融（`11v11`，20 局换边）**：
  - **Event-Triggered Gossip（实战多跳回传）**：**`100.0% WR / 100.0% KO`**，净血优 **`+0.920`**，均局时 `168.2` 拍，视野点占点率 **`20.5%`**，均直视敌 `0.91` / 中继敌 `1.81` / 中继友 `0.79`，中继均龄 `27.5` 拍，自适应 TTL **`59.4 / 27.3`** 拍；
  - **Ideal Broadcast（无延迟上界）**：**`100.0% WR / 100.0% KO`**，净血优 `+0.886`，均局时 **`133.6` 拍（快 20.6%）**，视野点占点率 `16.0%`，均中继敌 `3.40` / 中继友 `4.33`，中继均龄 `1.13` 拍。
- **A100 硬件基准（`40m×40m`, `21v21`, `E=48`, 5 步预热 + 30 步 CUDA 同步计时）**：完整 `env.step` 均值 **`40.79 ms`**（P95 **`41.30 ms`**），常驻显存 **`3.51 MiB`**，峰值瞬态显存 **`14.43 MiB`**。

## 快速运行
```bash
# 运行全部 42 项核心不变量与回归测试（40m 几何、碰撞、非对称视野点、双向多跳回传、自适应 TTL、持久化联赛池与 CAS H2H）
python -m unittest discover -s tests -v

# 完整四阶段训练（连续 Stage 1–3 + 3 代 Main+Exploiter League 与持久化池精选）
python train.py --stage all --scales 6 10 --num-envs 48 --rollout-steps 160 \
  --stage1-bc-steps 250 --stage1-iters 40 --stage2-iters 30 --stage3-iters 48 \
  --stage3-freeze-follower-iters 20 --stage3-bc-steps 250 --league-generations 3 \
  --exploiter-iters 30 --league-main-iters 24 --eval-interval 10 --eval-games 8

# 多尺度泛化评测 + 联赛对手池全量 H2H + 导出 40m 2D 动画 GIF 与关键帧
python evaluate.py --checkpoint models/best_team_mappo.pt --pool-dir models/league_pool \
  --scales 6 10 20 --replay-gif results/battle_v5.gif --keyframes-png results/keyframes_v5.png
```
