# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL with Event-Triggered Gossip）**项目。

## 核心机制
- **统一人数口径 `(1+N)v(1+N)`**：每队 `1` 名上场指挥官（Leader，有位置与血量、可被攻击或治疗）+ `N` 名跟随者，均分为 `2` 个混编小队（每小队含攻击手 Attacker + 治疗手 Healer）。
- **两层指挥与事件触发多跳通信**：指挥官每 `10` 拍发布 `2` 个小队战术目标点 `(seq, issued_tick, waypoints)`，经局部通信半径 + 双缓冲事件触发 Gossip 中继（阵亡即物理断链；支持 `ideal_broadcast` 开关配对对照）。
- **规模解耦混合动作**：全部跟随者共享同一套置换不变 Top-K 注意力 Actor（2D 连续移动 + 通信阈值 `theta` + 先筛合法再截 Top-K 的 Entity-Pointer 离散技能头），训练 `7v7 / 11v11` 可零样本泛化至 `21v21`。
- **防刷分势能奖励与限时终局对齐**：250 拍限时对抗赛（斩首/全歼 `±5.0`，超时血量裁决 `±2.5`，均按真终局 `bootstrap=0` 处理），配合严格折扣势能成形 `gamma * (1 - terminated) * D(s') - D(s)` 从数学上消除“自残刷奶”套利。
- **三阶段课程 + Stage 3 可学习指挥官热启动**：
  - **Stage 1**：规则指挥官 + 3 种风格脚本对手，训练跟随者基本战术与事件触发中继；
  - **Stage 2**：PFSP 自博弈对手池 + Elo 追踪；
  - **Stage 3**：两轮同分布 **BC + DAgger** 行为克隆热启动（命令拍时钟严格对齐 + 冻结 PFSP 池长局采样）→ 无裁剪 **Critic-only 校准**（Actor 权重与优化器零扰动）→ **Phase 3.1 跟随者冻结（Leader-only PPO）** → **Phase 3.2 块间相位翻转的无偏交替联合 PPO**。
- **单算法唯一最优权重落盘**：仓库仅跟踪 [`models/best_team_mappo.pt`](models/best_team_mappo.pt)（原子写入 + 文件锁 + 评估签名与分数门禁保护）。

## 实测基准（Colab NVIDIA L4，48 并行环境）

| 模型版本 | `7v7` 胜率 / KO | `11v11` 胜率 / KO | `11v11` 净血优 / 通信率 / 覆盖率 | `21v21` 零样本胜率 / KO |
| --- | ---: | ---: | ---: | ---: |
| **Stage 2 巅峰（`models/best_team_mappo.pt`，Scripted Leader）** | **100.0%** / 66.7% | **100.0%** / 41.7% | +0.936 / 23.9% / 95.6% | **54.2%** / 41.7% |
| **Stage 3 升级版（BC+DAgger+Freeze，Learned Leader）** | **100.0%** / **75.0%** | **100.0%** / **45.8%** | **+0.985** / **23.3%** / **96.3%** | **50.0%** / 41.7% |
| 升级前冷启动 Stage 3（随机 Leader 基线） | 0.0% / 0.0% | 0.0% / 0.0% | -1.000 / — / — | — |

- **`21v21` 训练显存峰值**（`E=48, T=128`）：`260.5 MB` allocated / `442.0 MB` reserved（约 L4 22 GB 的 2%）。
- **`11v11` Local Gossip vs Ideal Broadcast 配对对比**（24 局换边）：Local Gossip 仅用 ~23% 通信尝试率即保持 **100.0%** 胜率与 >95% 最新指令覆盖。

## 快速运行
```bash
# 运行全部 20 项核心不变量与端到端回归测试
python -m unittest discover -s tests -v

# 完整三阶段训练（Stage 1 -> Stage 2 -> Stage 3 BC+DAgger+PPO）
python train.py --stage all --scales 6 10 --num-envs 48 --stage1-iters 60 --stage2-iters 50 --stage3-iters 60 --eval-games 8

# 从已有 Stage 2 权重直接升级训练 Stage 3 可学习指挥官（actor-only warm start）
python train.py --stage 3 --init-checkpoint models/best_team_mappo.pt \
  --scales 6 10 --num-envs 48 --stage3-iters 60 --stage3-freeze-follower-iters 30 \
  --stage3-bc-steps 300 --stage3-critic-warmup-iters 6 --eval-games 8

# 评测多规模泛化（含 21v21 零样本）+ 导出 2D 战局动画 GIF 与关键帧图
python evaluate.py --checkpoint models/best_team_mappo.pt --scales 6 10 20 \
  --replay-gif results/battle.gif --keyframes-png results/keyframes.png
```
