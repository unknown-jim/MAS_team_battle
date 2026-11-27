# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL with Event-Triggered Gossip）**项目。

## 核心机制
- **统一人数口径 `(1+N)v(1+N)`**：每队 `1` 名上场指挥官（Leader，有位置与血量、可被攻击或治疗）+ `N` 名跟随者，均分为 `2` 个混编小队（每小队含攻击手 Attacker + 治疗手 Healer）。
- **两层指挥与事件触发多跳通信**：指挥官每 `10` 拍发布 `2` 个小队战术目标点 `(seq, issued_tick, waypoints)`，经局部通信半径 + 双缓冲事件触发 Gossip 中继（阵亡即物理断链；支持 `ideal_broadcast` 开关配对对照）。
- **规模解耦混合动作**：全部跟随者共享同一套置换不变 Top-K 注意力 Actor（2D 连续移动 + 通信阈值 $\theta$ + 先筛合法再截 Top-K 的 Entity-Pointer 离散技能头），训练 `7v7 / 11v11` 可零样本泛化至 `21v21`。
- **防刷分势能奖励与限时终局对齐**：250 拍限时对抗赛（斩首/全歼 `±5.0`，超时血量裁决 `±2.5`，均按真终局 `bootstrap=0` 处理），配合严格折扣势能成形 $\gamma (1-\text{term}) D(s') - D(s)$ 从数学上消除“自残刷奶”套利。
- **单算法唯一最优权重落盘**：仓库仅跟踪 `models/best_team_mappo.pt`（打包联合 `Follower + Leader` 快照与严格评估签名）。

## 快速运行
```bash
# 运行全部核心不变量与端到端回归测试
python -m unittest discover -s tests -v

# 运行三阶段训练（Stage 1 规则指挥官 -> Stage 2 PFSP 自博弈 -> Stage 3 可学习指挥官）
python train.py --stage all --scales 6 10 --num-envs 32 --stage1-iters 40 --stage2-iters 40 --stage3-iters 40

# 评测多规模泛化（含 21v21 零样本）+ 导出 2D 战局动画 GIF 与关键帧图
python evaluate.py --checkpoint models/best_team_mappo.pt --scales 6 10 20 --replay-gif results/battle.gif --keyframes-png results/keyframes.png
```
