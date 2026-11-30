# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL on 40m×40m Battlefield with Vantage Points, Strict Local FOV, Rigid Collision, Event-Triggered Gossip & Main+Exploiter League）**项目（`OBS_VERSION = 4`）。

## 核心机制（v4）
- **40m × 40m 大战场（4 倍面积）与 450 拍长战局**：`arena_half = 20.0 m`，`max_steps = 450`（45 秒），按面积等比扩展出生点、侦察巡逻路径与随机视野点分布；`K ∈ [3, 6]` 个不重叠静态战略视野点（半径 `2.2 m`，对称评估满足精确 $C_2$ 中心对称）。
- **统一人数口径 `(1+N)v(1+N)`**：每队 `1` 名上场指挥官（Leader，有位置与血量、可被攻击或治疗）+ `N` 名跟随者，均分为 `2` 个混编小队（每小队含攻击手 Attacker + 治疗手 Healer）。
- **随机战略视野点（Vantage Points）三项联动增益**：己方存活 Leader 站入任意视野点内时同时触发：
  1. **直连通信扩距**：仅 Leader 发出直连边半径由 `8.0 m` 扩至 `16.0 m`（Follower 间多跳中继保持 `8.0 m`）；
  2. **团队通信成本折扣**：团队通信惩罚降至 `0.35×`；
  3. **Leader 局部视野扩展**：Leader 观察半径由 `10.5 m` 扩至 `17.0 m`（无占点加分，胜负纯由 KO 与 450 拍血量裁决决定）。
- **严格局部视野（Strict Local FOV）与刚性碰撞**：Follower 严格仅可见半径 `8.5 m` 内敌友，Leader 严格仅可见 `10.5 m / 17.0 m` 内敌友，无全局视野/全局存活数泄露；Leader 半径 `0.55 m`、Follower 半径 `0.45 m`，采用 $C_2$ 等变同步 Jacobi 碰撞投影 + 墙面半径截断 + 按环境独立早停，提交前严检穿透容差 `≤ 0.01 m`。
- **跨运行持久化联赛对手池（`models/league_pool/`）**：
  - 仓库维护单一主入口权重 [`models/best_team_mappo.pt`](models/best_team_mappo.pt) + 受管不可变对手池 [`models/league_pool/`](models/league_pool/)（`manifest.json` + 4–6 个内容寻址快照 `<entry_id>_<sha12>.pt`）。
  - 写前双 Actor 全参数有限性与零 RNG 校验、全池完整性锁内验活、原子提交 `manifest.json` + 父目录 `fsync`、严格角色配额精选（`max_entries=6`, `max_exploiters=2`）。
- **双轴零倒挂评分 + 并发 CAS H2H 晋升门禁**：
  - 合格（`AnchorWR ≥ floor`，分带 `≥ 1.05`）与不合格（`< floor`，分带 `≤ 0.40`）严格分带，彻底杜绝高平局/高血优不合格模型倒挂；
  - `promote_canonical_via_h2h` 在评测前冻结不可变候选 payload，强制 `base_protocol_signature` 校验 + 严格 `AND` 防遗忘底线 + 锁内 SHA256 CAS 防并发覆盖。
- **四阶段训练与多代 Main + Exploiter 联赛（Stage 4）**：
  - **Stage 1–3**：Follower BC 预热 + PPO → PFSP 自博弈 → Learned Leader 两轮 BC/DAgger + Critic 校准 + 冻结/交替联合 PPO；
  - **Stage 4**：每代冻结当前 Main 训练针对性 **Exploiter**（逐尺度 4:1 Main/Anchor 块调度 + 双重准入门禁 `H2H ≥ 40% & AnchorWR ≥ 50%`）→ 冻结本代 `Eval Panel g`（含本代 Exploiter 与当前 Main 优先席位）→ Main 针对性反制训练（当代 Exploiter 保底抽样 + 退化时 Actors/Critic/3×Adam 完整回滚）→ 池精选与 CAS H2H 晋升。

## 实测基准（v4，Colab NVIDIA A100-SXM4-40GB，48 并行环境）

### 1. 多尺度泛化与零样本扩展（规范权重 `models/best_team_mappo.pt`，Stage 4 `gen2_main`）

| 对战规模 | 平均胜率 (WR) | KO 胜率 | 净血优 (Margin) | 通信尝试率 / 指令覆盖率 | Leader 视野点占点率 | 碰撞回退率 / 最大穿透 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`7v7` (`N=6`)** | **91.7%** | **79.2%** | **+0.767** | 48.0% / 60.3% | 16.1% | **0.00%** / `0.0010 m` |
| **`11v11` (`N=10`)** | **87.5%** | **66.7%** | **+0.732** | 48.3% / 60.6% | 14.4% | **0.00%** / `0.0014 m` |
| **`21v21` (`N=20`，零样本)** | **85.4%** | **66.7%** | **+0.672** | 48.4% / 68.1% | 16.7% | **0.04%** / `0.0090 m` |

### 2. 联赛对手池全循环 H2H 矩阵（`models/league_pool/`，4 精选快照跨 `7v7/11v11/21v21` 均值 Score Rate）

| 行 vs 列 | `gen1_main` (Main) | `gen2_exploiter` (Exp) | `gen2_main` (Main) | `gen4_exploiter` (Exp) |
| --- | ---: | ---: | ---: | ---: |
| **`gen1_main`（S3 峰值）** | — | 33.3% | 35.4% | 33.3% |
| **`gen2_exploiter`** | **66.7%** | — | **54.2%** | **75.0%** |
| **`gen2_main`（规范主模型）** | **64.6%** | 45.8% | — | 33.3% |
| **`gen4_exploiter`** | **66.7%** | 25.0% | **66.7%** | — |

- 联赛池完整涌现**代际进化 + 非传递剪刀石头布生态**：`gen2_main` 相对 Stage 3 峰值 `gen1_main` 取得 **64.6%** 跨尺度胜分率（`11v11` 与零样本 `21v21` 均达 **75.0%**）；`gen4_exploiter` 针对 `gen2_main` 挖出有效克制打法（跨尺度 **66.7%**、训练协议 **100.0%**），同时又被早期 `gen2_exploiter` 以 **75.0%** 反制；Stage 4 完整回滚门禁成功拦截了 Gen 4 Main 反制退化，保住 `91.7%` Anchor 峰值。

### 3. 40m 空间诊断、通信消融与 A100 硬件开销
- **40m 空间分布（`7v7 / 11v11 / 21v21`，各 16 局）**：角落占比（`|x|>16m & |y|>16m`）全部为 **`0.0%`**，单位均距战场中心 **`8.59 m / 8.01 m / 5.94 m`**，碰撞回退率 **`0.0%`**。
- **Local Gossip vs Ideal Broadcast 配对消融（`11v11`，24 局换边）**：Event-Triggered Gossip 为 **75.0% WR / 75.0% KO**（指令覆盖 `71.9%`、均龄 `9.5` 拍、净血优 `+0.562`），Ideal Broadcast 上界为 **91.7% WR / 91.7% KO**（覆盖 `100.0%`、均龄 `4.4` 拍、净血优 `+0.748`）——在 40m 大图上局部通信与视野点扩距构成真实的战术瓶颈。
- **A100 硬件基准（`40m×40m`, `21v21`, `E=48`, 100 步 CUDA 同步计时）**：完整 `env.step` 均值 **`55.42 ms`**（P95 `77.20 ms`），峰值增量显存 **`8.00 MiB`**，最大穿透 **`0.00794 m ≤ 0.01 m`**，碰撞回退率 **`0.0%`**。

## 快速运行
```bash
# 运行全部核心不变量测试（40m 几何、碰撞、局部视野、视野点、上行回传与自适应 TTL、持久化联赛池与 Stage 4）
python -m unittest discover -s tests -v

# 完整四阶段训练（v5 使用独立池与规范输出路径，同时保护既有低版本产物不被误覆盖）
python train.py --stage all --scales 6 10 --num-envs 48 --rollout-steps 128 \
  --stage1-bc-steps 250 --stage1-iters 45 --stage2-iters 65 --stage3-iters 65 \
  --stage3-bc-steps 250 --league-generations 3 --exploiter-iters 22 \
  --league-main-iters 32 --eval-interval 10 --eval-games 12 \
  --canonical-path models/best_team_mappo_v5.pt --pool-dir models/league_pool_v5

# 多尺度泛化评测 + 联赛对手池全量 H2H + 导出 40m 2D 动画 GIF 与关键帧
python evaluate.py --checkpoint models/best_team_mappo_v5.pt --pool-dir models/league_pool_v5 \
  --scales 6 10 20 --replay-gif results/battle_v5.gif --keyframes-png results/keyframes_v5.png
```
