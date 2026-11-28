# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL with Vantage Points, Strict Local FOV, Rigid Collision & Event-Triggered Gossip）**项目（`OBS_VERSION = 3`）。

## 核心机制（v3）
- **统一人数口径 `(1+N)v(1+N)`**：每队 `1` 名上场指挥官（Leader，有位置与血量、可被攻击或治疗）+ `N` 名跟随者，均分为 `2` 个混编小队（每小队含攻击手 Attacker + 治疗手 Healer）。
- **随机战略视野点（Vantage Points）**：每局随机生成 `K ∈ [2, 5]` 个不重叠的静态视野点（半径 `1.6 m`，对称评估下满足精确 $C_2$ 中心对称）。当己方存活 Leader 站入任意视野点内时，同时触发三项增益：
  1. **直连通信扩距**：仅 Leader 发出直连边半径由 `6.5 m` 扩至 `12.0 m`（Follower 间多跳中继仍保持 `6.5 m`）；
  2. **团队通信成本折扣**：团队通信惩罚降至 `0.35×`；
  3. **Leader 局部视野扩展**：Leader 观察半径由 `8.5 m` 扩至 `13.5 m`（无占点加分，胜负仍纯由 KO 与 250 拍血量裁决决定）。
- **严格局部视野（Strict Local FOV）**：Leader 与 Follower 均无任何全局视野或全局存活数泄露——Follower 严格仅可见半径 `7.0 m` 内的敌友，Leader 严格仅可见有效视野（`8.5 m` / 占点 `13.5 m`）内的敌友，无效技能槽 ID 统一置哨兵 `-1` 且技能合法性与局部视野取交集；仅集中式 CTDE Critic 保留全局真值。
- **刚性物理碰撞体积（Rigid-Body Collision）**：Leader 半径 `0.55 m`、Follower 半径 `0.45 m`，采用 $C_2$ 等变同步 Jacobi 碰撞投影 + 墙面半径截断 + 按环境独立早停掩码；每步提交前严格校验穿透容差 `≤ 0.01 m`（极端挤压超预算时单环境回退至步首可行位置并记录 `collision_fallback`），已阵亡单位不阻挡、不推动。
- **两层指挥与事件触发多跳通信**：指挥官每 `10` 拍发布 `2` 个小队战术目标点 `(seq, issued_tick, waypoints)`，经定向通信图 + 双缓冲事件触发 Gossip 中继（阵亡即物理断链；支持 `ideal_broadcast` 配对对照）。
- **三阶段课程 + 双阶段 BC 热启动**：
  - **Stage 1**：Follower BC 热启动（打破严格局部视野下的冷启动逃跑局部最优）+ Critic 预热 + 规则指挥官 PPO；
  - **Stage 2**：PFSP 自博弈对手池（含全字段 schema + 零 RNG 实例化门禁）+ Elo 追踪；
  - **Stage 3**：两轮同分布 **BC + DAgger** 指挥官热启动 → 无裁剪 **Critic-only 校准** → **Phase 3.1 跟随者冻结（Leader-only PPO）** → **Phase 3.2 块间相位翻转的无偏交替联合 PPO**。
- **单算法唯一最优权重落盘**：仓库仅跟踪 [`models/best_team_mappo.pt`](models/best_team_mappo.pt)（原子写入 + 文件锁 + 跨版本 v2 保护门禁 + 评估签名与分数门禁）。

## 实测基准（v3，Colab NVIDIA L4，48 并行环境）

### 1. 多尺度泛化与零样本扩展（唯一规范权重 `models/best_team_mappo.pt`，Stage 3 Learned Leader）

| 对战规模 | 平均胜率 (WR) | KO 胜率 | 净血优 (Margin) | 通信尝试率 / 指令覆盖率 | Leader 视野点占点率 | 碰撞回退率 / 最大穿透 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`7v7` (`N=6`)** | **100.0%** | **91.7%** | **+0.429** | 48.2% / 91.5% | 27.9% | **0.00%** / `0.0010 m` |
| **`11v11` (`N=10`)** | **100.0%** | **95.8%** | **+0.796** | 48.3% / 97.3% | 16.6% | **0.00%** / `0.0029 m` |
| **`21v21` (`N=20`，零样本)** | **81.3%** | **77.1%** | **+0.341** | 47.7% / 94.1% | 19.5% | **0.42%** / `0.0096 m` |

### 2. Stage 3（学习型 Leader）vs Stage 2（脚本 Leader）直面 H2H（每规模 32 局配对换边）
- **`7v7`**：**87.5% WR**（**87.5% KO**，28 胜 2 负 2 平，均值伤害 `867` / 治疗 `151`，回退率 `0.0%`）
- **`11v11`**：**75.0% WR**（**75.0% KO**，24 胜 8 负，均值伤害 `1821` / 治疗 `1083`，回退率 `0.0%`）
- **`21v21`（零样本）**：**84.4% WR**（**84.4% KO**，27 胜 5 负，均值伤害 `3921` / 治疗 `2429`，回退率 `0.52%`）

### 3. 空间行为诊断、通信消融与 L4 硬件开销
- **空间分布（11v11 / 21v21，各 16 局）**：Leader 与 Follower 角落占比（`|x|>7.5 & |y|>7.5`）均为 **`0.0%`**，Follower 平均距中心 **`3.71 m`**（11v11）/ **`4.40 m`**（21v21），彻底打破 v2 的缩角僵局，形成高频中场拉扯与集火 KO。
- **Local Gossip vs Ideal Broadcast 配对对照（11v11，24 局换边）**：Local Gossip 取得 **100.0% WR / 100.0% KO**（指令覆盖率 **96.5%**，净血优 `+0.717`），与 Ideal Broadcast（**100.0% WR / 100.0% KO**，覆盖率 `100.0%`，净血优 `+0.758`）持平。
- **L4 硬件碰撞基准（`21v21`, `E=48`, 42 单位/局，100 步 CUDA 同步计时）**：`_resolve_collisions` 均值 **`21.11 ms`**（P95 `27.21 ms`），完整 `env.step` 均值 **`65.24 ms`**（P95 `94.10 ms`），峰值增量显存 **`5.94 MiB`**（`2.46 → 8.41 MiB`），最大穿透 **`0.00982 m ≤ 0.01 m`**。

## 快速运行
```bash
# 运行全部 28 项核心不变量（碰撞、局部视野、视野点、MAPPO/Stage 3、checkpoint 门禁与渲染）
python -m unittest discover -s tests -v

# 完整三阶段训练（Stage 1 Follower BC + PPO -> Stage 2 PFSP -> Stage 3 Leader BC+DAgger+PPO）
python train.py --stage all --scales 6 10 --num-envs 48 \
  --stage1-bc-steps 250 --stage1-iters 50 --stage2-iters 40 --stage3-iters 50 \
  --stage3-freeze-follower-iters 25 --stage3-bc-steps 300 --stage3-critic-warmup-iters 6 --eval-games 8

# 评测多规模泛化（含 21v21 零样本）+ 导出 2D 战局动画 GIF 与关键帧图
python evaluate.py --checkpoint models/best_team_mappo.pt --scales 6 10 20 \
  --replay-gif results/battle.gif --keyframes-png results/keyframes.png
```
