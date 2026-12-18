# MAS_team_battle

2D 连续平面**双队分层指挥对抗多智能体强化学习（Hierarchical Command-and-Control MARL with Enemy-Only Attack Splash & Emergent Anti-Clump, Variable Squad Count $M \ge 1$, Arena-Scaled Asymmetric Vantage Points, Bidirectional Multi-Hop Uplink Vision, Learnable Adaptive TTL, Strict Local FOV, Rigid Collision & Main+Exploiter League）**项目（`OBS_VERSION = 6`）。

## 核心机制（v6 / v6.1 / v6.2 / v6.3 全额攻击溅射与涌现防抱团）
- **敌方专属全额范围溅射（v6.3 新增，保持 `OBS_VERSION = 6` 零破坏）**：
  - 每次合法攻击命中主目标时，主目标受全额 `attack_damage = 18.0` 伤害，同时以主目标**该拍起始位置 `pos_t`** 为圆心、半径 **`attack_splash_radius = 2.5 m`** 内所有**其他存活敌方单位**均承受 **`attack_splash_ratio = 1.00`**（全额 `18.0`）溅射伤害；
  - 严格**敌方专属（零友军误伤）**、主目标永不二次自溅、死亡尸体不承伤、同拍按起始位置同步结算（与单位编号顺序无关，严格保持 $C_2$ 180° 中心对称等变性），`BattleConfig` 校验 `attack_splash_radius ∈ [0, float32_max - 1]` 与 `attack_splash_ratio ∈ [0, 1]` 并自动计入 `to_signature_dict()` 实现规范权重签名隔离；
  - 配套升级 `ScriptedFollowerPolicy`（局部视野内优先集火高聚集目标 + 基础转向归一化后的双阶段防抱团分离力）、全链路空间分散遥测（`splash_damage_dealt`、`splash_damage_share`、`follower_nn_dist`、`follower_clump_rate`）及 `visualize.py` 半透明溅射爆炸环渲染。
- **按地图尺寸比例缩放的战略视野点（v6.2+，`8m` 上行接收不扩）**：
  - Leader 站入战略视野点时，**侦察视距按 `max(26.0, 0.90 × arena_half)` 缩放**（`40m` 图 **`26.0 m`** / `2.48×` 基础视距、`80m` 图 **`36.0 m`** / `3.43×` 基础视距），**出向发令半径按 `max(16.0, 0.55 × arena_half)` 缩放**（`40m` 图 **`16.0 m`**、`80m` 图 **`22.0 m`**）；
  - **Follower → Leader 上行接收与 Follower 中继半径严格维持 `8.0 m` 不扩**，保留双向多跳侦察回传的非对称博弈；`visualize.py` 同步渲染高地侦察视距圈（琥珀色虚线环 `VP Vision Ring`）。
- **多地图混合课程学习（v6.1+）**：
  - `ScenarioSpec` 支持在同一训练流程中以 `N:M[@arena_half[:max_steps]]` 语法混合异构战场与编组（如 `--scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2`），配套 `--cmd-disconnect-penalty`、`--allow-protocol-migration` 与 `--promote-via-h2h`；
  - 严格保持 `OBS_VERSION = 6` 观测协议零破坏（v6.0 / v6.1 / v6.2 / v6.3 权重 100% 互通可直连配对 H2H）。
- **完全解耦的可变小队数 $M \ge 1$（Variable Squad Count & Squad-ID Permutation Equivariance）**：
  - 统一人数口径 **`(1+N)v(1+N)` 与任意小队数 `M >= 1`**（支持 `4:1`、`6:2`、`12:3`、`20:4`、`24:6`、`32:4` 等任意组合），**同一套权重零样本跨 $N$、跨 $M$、跨地图部署**；
  - `LeaderActor` 采用按 `squad_id` 动态自适应 TTL 池化 + Pre-Norm 三重掩码无位置编码小队自注意力（`_MaskedSquadSelfAttention`）+ 共享零偏置路径点解码头，满足小队编号置换等变（误差 `< 1e-5`）；`TeamSetValue` 对双方小队特征做 DeepSets 置换不变聚合；
  - 双向敌/友本地信念缓存采用 Max-Timestamp CRDT 合并（单跳/拍、双缓冲防雪崩、确认击杀防复活）；`LeaderActor` 内置上下文条件化 `ttl_head` 实时输出 `(eff_ttl_ally, eff_ttl_enemy) ∈ [5, 80]` 拍；
  - 刚性碰撞投影（Leader 半径 `0.55 m`、Follower 半径 `0.45 m`，穿透容差 `≤ 0.01 m`）；仓库维护规范主模型 [`models/best_team_mappo.pt`](models/best_team_mappo.pt) 与精选联赛对手池 [`models/league_pool/`](models/league_pool/)。

## 实测基准（v6.3 全额攻击溅射 `R=2.5m, 100%`，Colab NVIDIA L4，48 并行环境）

物理博弈对照证实：50% 溅射下抱团仍为优势均衡（同 Leader 对照中分散仅 `25.0%` 胜率），升级至 **100% 全额溅射（`R=2.5m, ratio=1.00`）** 后分散以 `81.2%` 逆转抱团。v6.3 采用两阶段训练：Phase 1 在 40m 上用交战过采样 `Combat-BC`（`combat_move_L2 = 0.131`）+ `S1 20 + S2 60` 练出 **`87.5% WR`**（`12x3 = 92%`）防抱团基座；Phase 2 直进多地图 `Stage 3`（1200 步全三规模 Leader BC/DAgger + 28 轮冻结 Follower + 8 轮轻联合）达 **`77.8%` AnchorWR（`6x2=100%, 12x3=83%, 80m 20x4=50–58%`，`Margin=+0.165`）** 通过 `75%` 规范晋升门槛，随后完成 1 代 Stage 4 联赛（`gen1_exploiter` 对 Main 拿到 `66.7%` 获准入池）。

### 1. 同规则（v6.3 100% 溅射）苹果对苹果空间防抱团审计：旧 v6.2 抱团权重 vs v6.3 新权重

| 场景（vs 新版防抱团 Balanced 锚点） | 模型 | 全程近邻距 | **交战近邻距** | **交战抱团率 (`≤2.5m`)** | **单局承溅射伤害 / 占比** | 单局造成溅射伤害 | Leader 占高地率 | 角落滞留率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`40m` `13v13` (`N=12, M=3`)** | 旧 v6.2（抱团） | `1.01 m` | `1.04 m` | `96.1%` | `1180.5` / `79.1%` | `483.0` | `9.4%` | `0.00%` |
| **`40m` `13v13` (`N=12, M=3`)** | **v6.3（防抱团）** | **`2.03 m`** | **`2.26 m (+118%)`** | **`69.2% (-26.9 pp)`** | **`757.5` / `50.7% (-28.4 pp)`** | **`865.5 (+79%)`** | **`40.7% (4.3×)`** | **`0.00%`** |
| **`80m` `21v21` (`N=20, M=4`)** | 旧 v6.2（抱团） | `1.23 m` | `1.30 m` | `93.7%` | `2689.5` / `72.8%` | `966.0` | `2.7%` | `0.00%` |
| **`80m` `21v21` (`N=20, M=4`)** | **v6.3（防抱团）** | **`6.46 m`** | **`9.03 m (+595%)`** | **`40.9% (-52.8 pp)`** | **`1614.0` / `49.8% (-23.0 pp)`** | **`1290.0 (+34%)`** | **`29.4% (11.1×)`** | **`0.00%`** |

### 2. 全尺度泛化与直连配对 H2H（v6.3 vs 旧 v6.2，同处 100% 溅射规则）

| 战场与编组 | 性质 | 旧 v6.2 零样本 WR / NN | v6.3 vs 溅射锚点 WR / KO / Margin | v6.3 vs 锚点 NN / 抱团率 | **直连 H2H（v6.3 vs v6.2）SR / WR / Margin** | 最大穿透 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`40m` `7v7` (`N=6, M=2`)** | 课程尺度 | — | **`83.3%`** / `79.2%` / `+0.231` | **`2.83 m`** / **`43.7%`** | — | `0.00089 m` |
| **`40m` `13v13` (`N=12, M=3`)** | 课程尺度 | `0.0%` / `1.03 m` | **`75.0% (+75.0 pp)`** / `75.0%` / `+0.189` | **`2.03 m`** / `77.9%` | **`93.8%`** / **`87.5%`** / **`+0.405`**（16g） | `0.00100 m` |
| **`40m` `21v21` (`N=20, M=4`)** | 零样本跨 $M$ | — | **`70.8%`** / `70.8%` / `+0.231` | `1.71 m` / `88.9%` | **`100.0%`** / **`100.0%`** / **`+0.464`**（12g） | `0.00100 m` |
| **`40m` `5v5` (`N=4, M=1`)** | 极端单小队零样本 | — | **`83.3%`** / `83.3%` / `+0.158` | `2.20 m` / `71.3%` | — | `0.00000 m` |
| **`80m` `25v25` (`N=24, M=6`)** | 零样本 6 小队 | — | **`66.7%`** / `33.3%` / `+0.225` | **`3.06 m`** / **`64.9%`** | — | `0.00100 m` |
| **`80m` `33v33` (`N=32, M=4`)** | 80m 零样本 66 人 | `11.1%` / `1.26 m` | **`38.9% (+27.8 pp)`** / `33.3%` / `-0.183` | **`2.63 m`** / `78.2%` | **`66.7%`** / **`66.7%`** / **`+0.623`**（12g） | `0.00100 m` |
| **`80m` `21v21` (`N=20, M=4`)** | 80m 课程目标 | `27.8%` / `1.15 m` | `16.7%`（seed 7000；seed 2000 为 `50–58%`） | **`2.48 m`** / **`72.0%`** | **`62.5%`** / **`62.5%`** / **`+0.009`**（16g） | `0.00100 m` |

- **通信消融与诚实边界**：
  - 40m `13v13` 上多跳 Gossip（`8m` 通信）实测 **`87.5% WR / +0.405 Margin / 70.5% Cov`**，高于 Ideal 广播（`75.0% WR / +0.075 Margin`）；自适应 TTL 保持清晰友/敌分化（`40m` 友 `27.4t` / 敌 `34.5t`，`80m` 友 `25.7t` / 敌 `34.7t`）；
  - 诚实边界：虽然 v6.3 在 4 个尺度的直连 H2H 全面击败旧 v6.2、且在 `80m 21v21` 将交战近邻距拉开至 `9.03 m`（抱团率降至 `40.9%`、高地占领率提升 `11.1×`），但 `80m 21v21` 对新版强分散脚本锚点在未见随机种子（seed 7000）上仍有波动（`16.7%`，规范种子 2000 为 `50–58%`），后续可针对 `80m` 单独增加多地图 Stage 2 联合轮次进一步稳固。

### 3. CUDA 吞吐与显存基准（NVIDIA L4，48 并行环境，10 步预热 + 50 步同步计时）

| 场景配置 (`E=48`) | 单步均值耗时 | P50 / P95 | 常驻显存 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| `40m×40m` `21v21 M=4` | `65.90 ms` | `63.66 / 75.63 ms` | `21.98 MiB` | `41.13 MiB` |
| `80m×80m` `21v21 M=4` | `61.26 ms` | `61.13 / 62.85 ms` | `21.98 MiB` | `40.66 MiB` |
| `80m×80m` `33v33 M=4` | `69.28 ms` | `68.54 / 72.87 ms` | `28.29 MiB` | `73.92 MiB` |

## 快速运行
```bash
# 运行全部 63 项核心不变量与回归测试（含 100% 敌方溅射、防抱团分离、按地图缩放视野点、多地图课程、可变小队数 M 置换等变）
python -m unittest discover -s tests -v

# v6.3 多地图 Stage 3 训练（自动启用默认 R=2.5m / 100% 敌方溅射 + 40m 26m/16m & 80m 36m/22m 视野点缩放）
python train.py --stage 3 --init-checkpoint models/best_team_mappo.pt \
  --scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2 --cmd-disconnect-penalty 0.006 \
  --num-envs 48 --rollout-steps 160 --stage3-iters 36 --stage3-freeze-follower-iters 28 \
  --stage3-bc-steps 1200 --eval-interval 12 --eval-games 8 --allow-protocol-migration

# 多地图 Stage 4 League 自博弈巩固（保留精选对手池 + CAS H2H 晋升门禁）
python train.py --stage 4 --init-checkpoint models/best_team_mappo.pt \
  --scales 6:2 12:3 20:4@40:900 --scale-weights 1 1 2 --cmd-disconnect-penalty 0.006 \
  --num-envs 48 --rollout-steps 160 --league-generations 1 --exploiter-iters 14 \
  --league-main-iters 18 --eval-interval 9 --eval-games 8 --promote-via-h2h

# 标准 40m 多小组泛化评测（含 2.5m 溅射爆炸环 + 26m 高地视距圈回放与防抱团遥测）
python evaluate.py --checkpoint models/best_team_mappo.pt --pool-dir models/league_pool \
  --scales 6:2 12:3 20:4 --replay-scale 12:3 \
  --replay-gif results/battle_v63_40m.gif --keyframes-png results/keyframes_v63_40m.png

# 双倍地图 80m×80m + 双倍小组 M=4 评测与零样本 33v33 压测
python evaluate.py --checkpoint models/best_team_mappo.pt --arena-half 40.0 --max-steps 900 \
  --scales 20:4 32:4 --ablation-scale 20:4 --replay-scale 20:4 \
  --replay-gif results/battle_v63_80m_m4.gif --keyframes-png results/keyframes_v63_80m_m4.png
```
