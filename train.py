"""Three-stage CTDE-MAPPO trainer for MAS_team_battle.

Stages:
  Stage 1: Scripted Leader vs Scripted Opponents (train FollowerHybridActor + TeamSetValue)
  Stage 2: PFSP Self-Play Pool with Scripted Anchors + Elo tracking
  Stage 3: Unfreeze LeaderActor — alternating on-policy Follower / Leader updates with fresh rollouts
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from mas_battle.config import BattleConfig, DEFAULT_DEVICE, canonical_best_model_path
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.mappo import TeamMAPPOTrainer, save_canonical_team_checkpoint
from mas_battle.scripted import ScriptedLeaderPolicy
from mas_battle.self_play import (
    JointTeamPolicy,
    PFSPOpponentPool,
    compute_canonical_eval_signature,
    evaluate_canonical_team_score,
)


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def collect_on_policy_rollout(
    env: BatchedTeamBattleEnv,
    trainer: TeamMAPPOTrainer,
    opponent: JointTeamPolicy,
    *,
    rollout_steps: int,
    leader_kind: str,
    scripted_leader: ScriptedLeaderPolicy,
    learner_team: int = 0,
    seed: Optional[int] = None,
    reset_env: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Collect a strictly on-policy rollout for `learner_team` using `auto_reset=False`.

    When `reset_env=False` (default), continues from the environment's current ongoing
    episodes so multi-rollout trajectories naturally reach max_steps (e.g. 250) timeouts.
    """
    opp_team = 1 - learner_team
    obs = env.reset(seed=seed, symmetric=True) if reset_env else env.get_observations()
    T = int(rollout_steps)
    E = env.num_envs
    device = env.device

    buf: Dict[str, List[torch.Tensor]] = defaultdict(list)
    wins = 0.0
    losses = 0.0
    draws = 0.0
    ep_count = 0
    comm_sum = 0.0
    cov_sum = 0.0
    heal_sum = 0.0
    dmg_sum = 0.0

    trainer.follower_actor.eval()
    trainer.leader_actor.eval()

    for step_idx in range(T):
        # Predict V(s_t) for learner team
        v_t = trainer.predict_value(obs, learner_team)  # (E,)

        # Learner follower action
        f_out = trainer.follower_actor.act(
            obs["follower_self"][:, learner_team],
            obs["ally_ctx"][:, learner_team],
            obs["enemy_ctx"][:, learner_team],
            obs["skill_cand_feats"][:, learner_team],
            obs["skill_mask"][:, learner_team],
            deterministic=False,
            ideal_broadcast=env.cfg.ideal_broadcast,
        )
        # Learner leader action
        if leader_kind == "learned":
            l_out = trainer.leader_actor.act(
                obs["leader_self"][:, learner_team],
                obs["leader_ally_feats"][:, learner_team],
                obs["leader_ally_mask"][:, learner_team],
                obs["leader_enemy_feats"][:, learner_team],
                obs["leader_enemy_mask"][:, learner_team],
                obs["cmd_active"][:, learner_team],
                deterministic=False,
            )
            l_move = l_out["move"]
            l_wp = l_out["waypoints"]
            l_pre_move = l_out["pre_move"]
            l_pre_wp = l_out["pre_wp"]
            l_lp_move = l_out["logp_move"]
            l_lp_wp = l_out["logp_wp"]
        else:
            l_move, l_wp = scripted_leader.act(obs, learner_team)
            l_pre_move = torch.zeros(E, 2, device=device)
            l_pre_wp = torch.zeros(E, 4, device=device)
            l_lp_move = torch.zeros(E, device=device)
            l_lp_wp = torch.zeros(E, device=device)

        # Opponent action
        opp_out = opponent.act(obs, opp_team, deterministic=False)

        # Assemble (E, 2, ...) tensors
        if learner_team == 0:
            f_move = torch.stack([f_out["move"], opp_out["follower_move"]], dim=1)
            f_theta = torch.stack([f_out["theta"], opp_out["follower_theta"]], dim=1)
            f_skill = torch.stack([f_out["skill_slot"], opp_out["follower_skill"]], dim=1)
            all_l_move = torch.stack([l_move, opp_out["leader_move"]], dim=1)
            all_l_wp = torch.stack([l_wp, opp_out["leader_wp"]], dim=1)
        else:
            f_move = torch.stack([opp_out["follower_move"], f_out["move"]], dim=1)
            f_theta = torch.stack([opp_out["follower_theta"], f_out["theta"]], dim=1)
            f_skill = torch.stack([opp_out["follower_skill"], f_out["skill_slot"]], dim=1)
            all_l_move = torch.stack([opp_out["leader_move"], l_move], dim=1)
            all_l_wp = torch.stack([opp_out["leader_wp"], l_wp], dim=1)

        # Store step-start observations & actions BEFORE env.step
        buf["follower_self"].append(obs["follower_self"][:, learner_team].clone())
        buf["ally_ctx"].append(obs["ally_ctx"][:, learner_team].clone())
        buf["enemy_ctx"].append(obs["enemy_ctx"][:, learner_team].clone())
        buf["skill_cand_feats"].append(obs["skill_cand_feats"][:, learner_team].clone())
        buf["skill_mask"].append(obs["skill_mask"][:, learner_team].clone())
        buf["follower_alive"].append(obs["follower_alive"][:, learner_team].clone())
        buf["leader_alive"].append(obs["leader_alive"][:, learner_team].clone())
        buf["cmd_active"].append(obs["cmd_active"][:, learner_team].clone())

        buf["leader_self"].append(obs["leader_self"][:, learner_team].clone())
        buf["leader_ally_feats"].append(obs["leader_ally_feats"][:, learner_team].clone())
        buf["leader_ally_mask"].append(obs["leader_ally_mask"][:, learner_team].clone())
        buf["leader_enemy_feats"].append(obs["leader_enemy_feats"][:, learner_team].clone())
        buf["leader_enemy_mask"].append(obs["leader_enemy_mask"][:, learner_team].clone())

        buf["critic_self_entities"].append(obs["critic_self_entities"][:, learner_team].clone())
        buf["critic_self_mask"].append(obs["critic_self_mask"][:, learner_team].clone())
        buf["critic_opp_entities"].append(obs["critic_opp_entities"][:, learner_team].clone())
        buf["critic_opp_mask"].append(obs["critic_opp_mask"][:, learner_team].clone())
        buf["critic_global"].append(obs["critic_global"][:, learner_team].clone())

        buf["pre_move"].append(f_out["pre_move"].clone())
        buf["theta"].append(f_out["theta"].clone())
        buf["skill_slot"].append(f_out["skill_slot"].clone())
        buf["old_logp"].append(f_out["logp"].clone())

        buf["leader_pre_move"].append(l_pre_move.clone())
        buf["leader_pre_wp"].append(l_pre_wp.clone())
        buf["leader_old_logp_move"].append(l_lp_move.clone())
        buf["leader_old_logp_wp"].append(l_lp_wp.clone())

        buf["values"].append(v_t)

        # Advance environment (auto_reset=False so next_obs is exact pre-reset s_{t+1}!)
        next_obs, rewards, terminated, info = env.step(f_move, f_theta, f_skill, all_l_move, all_l_wp)
        next_v = trainer.predict_value(next_obs, learner_team)

        buf["rewards"].append(rewards[:, learner_team].clone())
        buf["next_values"].append(next_v)
        buf["terminated"].append(terminated.clone())
        buf["done"].append(terminated.clone())

        comm_sum += float(info["comm_attempt_rate"][:, learner_team].mean().item())
        cov_sum += float(info["cmd_coverage"][:, learner_team].mean().item())
        heal_sum += float(info["healing_done"][:, learner_team].mean().item())
        dmg_sum += float(info["damage_dealt"][:, learner_team].mean().item())

        if terminated.any():
            done_ids = torch.nonzero(terminated, as_tuple=False).flatten()
            w_done = info["winner"][done_ids]
            wins += float((w_done == learner_team).sum().item())
            losses += float((w_done == opp_team).sum().item())
            draws += float((w_done == -1).sum().item())
            ep_count += int(done_ids.numel())
            next_obs = env.reset(env_ids=done_ids, symmetric=True)

        obs = next_obs

    batch = {k: torch.stack(v, dim=0) for k, v in buf.items()}
    rollout_stats = {
        "episodes": float(ep_count),
        "wins": float(wins),
        "losses": float(losses),
        "draws": float(draws),
        "score_rate": float((wins + 0.5 * draws) / max(1, ep_count)),
        "comm_attempt_rate": comm_sum / max(1, T),
        "cmd_coverage": cov_sum / max(1, T),
        "healing_per_step": heal_sum / max(1, T),
        "damage_per_step": dmg_sum / max(1, T),
    }
    return batch, rollout_stats


def run_training(
    *,
    stage: str = "all",
    scales: Tuple[int, ...] = (6, 10),
    num_envs: int = 32,
    rollout_steps: int = 128,
    stage1_iters: int = 40,
    stage2_iters: int = 40,
    stage3_iters: int = 40,
    eval_interval: int = 10,
    eval_games_per_anchor: int = 6,
    ideal_broadcast: bool = False,
    hidden_dim: int = 128,
    seed: int = 11,
    device: str | torch.device = DEFAULT_DEVICE,
    out_dir: Optional[str] = None,
    canonical_path: Optional[str] = None,
    cfg: Optional[BattleConfig] = None,
) -> Dict[str, object]:
    """Run Stage 1, 2, and/or 3 training with multi-scale alternation and canonical checkpointing."""
    set_global_seed(seed)
    dev = torch.device(device)
    battle_cfg = cfg if cfg is not None else BattleConfig(ideal_broadcast=ideal_broadcast, hidden_dim=hidden_dim)
    trainer = TeamMAPPOTrainer(battle_cfg, device=dev)
    scripted_leader = ScriptedLeaderPolicy("balanced")
    pool = PFSPOpponentPool(battle_cfg.hidden_dim, battle_cfg.num_heads, seed=seed + 7)

    # Pre-build persistent envs per scale (auto_reset=False for exact bootstrap & cross-rollout continuation)
    envs = {}
    for n in scales:
        e_obj = BatchedTeamBattleEnv(num_followers=int(n), num_envs=num_envs, config=battle_cfg, device=dev, auto_reset=False)
        e_obj.reset(seed=seed * 100 + int(n), symmetric=True)
        envs[int(n)] = e_obj
    scale_list = [int(n) for n in scales]

    out_root = Path(out_dir) if out_dir else Path("results") / f"run_seed{seed}_{int(time.time())}"
    out_root.mkdir(parents=True, exist_ok=True)
    canon_file = canonical_path or canonical_best_model_path()
    eval_sig = compute_canonical_eval_signature(
        battle_cfg, scales=tuple(scale_list), games_per_anchor=eval_games_per_anchor, seed=2000
    )

    learner_elo = 1000.0
    history: List[dict] = []
    global_iter = 0
    best_snapshot_info = {"score": -1e9, "stage": 0, "iter": 0, "leader_kind": "scripted"}
    best_follower_state = None
    best_leader_state = None
    best_leader_kind = "scripted"

    # Keep the SAME opponent bound to each persistent scale env across continuation rollouts
    # until a full match horizon completes, then reset cleanly when switching opponent (no mid-match swap!)
    rollouts_per_opp_block = max(1, (battle_cfg.max_steps + rollout_steps - 1) // rollout_steps)
    active_opp_per_scale: Dict[int, Optional[Tuple[object, JointTeamPolicy, int]]] = {n: None for n in scale_list}

    stages_to_run = (1, 2, 3) if stage == "all" else (int(stage),)
    stage_iter_map = {1: int(stage1_iters), 2: int(stage2_iters), 3: int(stage3_iters)}

    t0 = time.time()
    for st in stages_to_run:
        n_iters = stage_iter_map[st]
        leader_kind = "learned" if st == 3 else "scripted"
        print(f"\n=== Stage {st} ({'Learned Leader' if leader_kind == 'learned' else 'Scripted Leader'}) | {n_iters} iters ===", flush=True)

        # Reset active opponent bindings & envs at stage boundary so every match is pure within-stage
        for n in scale_list:
            active_opp_per_scale[n] = None

        if st == 2 and not any(not e.is_anchor for e in pool.entries):
            pool.add_snapshot(
                "s1_end", trainer.follower_actor, leader_kind="scripted",
                initial_elo=learner_elo, eval_signature=eval_sig,
            )
        if st == 3:
            pool.add_snapshot(
                "s2_end", trainer.follower_actor, leader_kind="scripted",
                initial_elo=learner_elo, eval_signature=eval_sig,
            )

        for local_i in range(1, n_iters + 1):
            global_iter += 1
            if st < 3:
                n_cur = scale_list[(global_iter - 1) % len(scale_list)]
            else:
                # Decouple scale cycling from Follower/Leader alternation so BOTH get every scale!
                n_cur = scale_list[((local_i - 1) // 2) % len(scale_list)]
            env = envs[n_cur]
            # Keep learner on team 0 during multi-rollout continuation (exact 180-deg symmetry proven in env tests;
            # paired evaluation swaps sides 50/50)
            learner_team = 0

            # Bind one opponent per scale for a full match block (rollouts_per_opp_block); reset cleanly on opponent switch
            bound = active_opp_per_scale[n_cur]
            if bound is None or bound[2] >= rollouts_per_opp_block:
                if st == 1:
                    anchors = [e for e in pool.entries if e.is_anchor]
                    opp_entry = anchors[(global_iter - 1) % len(anchors)]
                    opp_policy = pool.materialize(opp_entry, device=dev, ideal_broadcast=battle_cfg.ideal_broadcast)
                else:
                    opp_entry, opp_policy = pool.sample_opponent(device=dev, ideal_broadcast=battle_cfg.ideal_broadcast)
                reset_now = True
                used_count = 1
            else:
                opp_entry, opp_policy, prev_used = bound
                reset_now = False
                used_count = prev_used + 1
            active_opp_per_scale[n_cur] = (opp_entry, opp_policy, used_count)

            if st < 3:
                batch, rstats = collect_on_policy_rollout(
                    env, trainer, opp_policy,
                    rollout_steps=rollout_steps,
                    leader_kind="scripted",
                    scripted_leader=scripted_leader,
                    learner_team=learner_team,
                    seed=seed * 10000 + global_iter,
                    reset_env=reset_now,
                )
                ustats = trainer.update_follower(batch)
                lstats = None
            else:
                # Strict alternating on-policy updates (P1-7): fresh rollout per updated module
                update_leader_turn = (local_i % 2 == 0)
                batch, rstats = collect_on_policy_rollout(
                    env, trainer, opp_policy,
                    rollout_steps=rollout_steps,
                    leader_kind="learned",
                    scripted_leader=scripted_leader,
                    learner_team=learner_team,
                    seed=seed * 10000 + global_iter,
                    reset_env=reset_now,
                )
                if update_leader_turn:
                    lstats = trainer.update_leader(batch)
                    ustats = None
                else:
                    ustats = trainer.update_follower(batch)
                    lstats = None

            if rstats["episodes"] > 0:
                learner_elo = pool.record_result(
                    opp_entry, rstats["wins"] + 0.5 * rstats["draws"], int(rstats["episodes"]), learner_elo
                )

            # Periodically add snapshot to PFSP pool in Stage 2/3
            if st in (2, 3) and (local_i % max(1, eval_interval) == 0):
                pool.add_snapshot(
                    f"s{st}_i{local_i}",
                    trainer.follower_actor,
                    leader_actor=trainer.leader_actor if leader_kind == "learned" else None,
                    leader_kind=leader_kind,
                    initial_elo=learner_elo,
                    eval_signature=eval_sig,
                )

            # Periodic anchor evaluation & best tracking
            if local_i == n_iters or (local_i % max(1, eval_interval) == 0):
                cur_policy = JointTeamPolicy(
                    policy_id=f"s{st}_i{local_i}",
                    leader_kind=leader_kind,
                    follower_kind="learned",
                    leader_actor=trainer.leader_actor if leader_kind == "learned" else None,
                    follower_actor=trainer.follower_actor,
                    scripted_leader=scripted_leader if leader_kind == "scripted" else None,
                    ideal_broadcast=battle_cfg.ideal_broadcast,
                )
                ev = evaluate_canonical_team_score(
                    cur_policy,
                    cfg=battle_cfg,
                    scales=tuple(scale_list),
                    games_per_anchor=eval_games_per_anchor,
                    seed=2000,
                    device=dev,
                )
                rec = {
                    "stage": st,
                    "stage_iter": local_i,
                    "iter": global_iter,
                    "N": n_cur,
                    "leader_kind": leader_kind,
                    "elo": float(learner_elo),
                    "anchor_win_rate": float(ev["anchor_win_rate"]),
                    "anchor_score_rate": float(ev["anchor_score_rate"]),
                    "canonical_score": float(ev["score"]),
                    "mean_hp_margin": float(ev["mean_hp_margin"]),
                    "comm_attempt_rate": float(ev["mean_comm_attempt_rate"]),
                    "cmd_coverage": float(ev["mean_cmd_coverage"]),
                    "rollout_wr": float(rstats["score_rate"]),
                    "follower_kl": float(ustats["approx_kl"]) if ustats else 0.0,
                    "leader_move_kl": float(lstats["move_kl"]) if lstats else 0.0,
                    "leader_wp_kl": float(lstats["wp_kl"]) if lstats else 0.0,
                    "elapsed_sec": float(time.time() - t0),
                }
                history.append(rec)
                print(
                    f"[S{st} {local_i:3d}/{n_iters} | N={n_cur:2d}] "
                    f"AnchorWR={rec['anchor_win_rate']*100:5.1f}% | Margin={rec['mean_hp_margin']:+.3f} | "
                    f"Elo={rec['elo']:6.1f} | Comm={rec['comm_attempt_rate']*100:4.1f}% | "
                    f"Cov={rec['cmd_coverage']*100:5.1f}% | t={rec['elapsed_sec']:.1f}s",
                    flush=True,
                )

                if float(ev["score"]) > best_snapshot_info["score"]:
                    best_snapshot_info = {
                        "score": float(ev["score"]),
                        "stage": st,
                        "iter": global_iter,
                        "leader_kind": leader_kind,
                        "eval": ev,
                    }
                    best_follower_state = {k: v.detach().cpu().clone() for k, v in trainer.follower_actor.state_dict().items()}
                    best_leader_state = (
                        {k: v.detach().cpu().clone() for k, v in trainer.leader_actor.state_dict().items()}
                        if leader_kind == "learned"
                        else None
                    )
                    best_leader_kind = leader_kind

                # Save stage-end checkpoint in out_dir
                if local_i == n_iters:
                    stage_ckpt = out_root / f"stage{st}_model.pt"
                    save_canonical_team_checkpoint(
                        str(stage_ckpt),
                        trainer.follower_actor,
                        leader_actor=trainer.leader_actor if leader_kind == "learned" else None,
                        leader_kind=leader_kind,
                        score=float(ev["score"]),
                        eval_signature=str(ev["eval_signature"]),
                        metrics=rec,
                        allow_eval_signature_replace=True,
                    )

    # Restore peak weights and atomically update single canonical best checkpoint in repo
    canon_res = None
    if best_follower_state is not None:
        trainer.follower_actor.load_state_dict(best_follower_state, strict=True)
        if best_leader_kind == "learned" and best_leader_state is not None:
            trainer.leader_actor.load_state_dict(best_leader_state, strict=True)
        ev_best = best_snapshot_info["eval"]
        canon_res = save_canonical_team_checkpoint(
            canon_file,
            trainer.follower_actor,
            leader_actor=trainer.leader_actor if best_leader_kind == "learned" else None,
            leader_kind=best_leader_kind,
            score=float(ev_best["score"]),
            eval_signature=str(ev_best["eval_signature"]),
            metrics={
                "anchor_win_rate": float(ev_best["anchor_win_rate"]),
                "anchor_score_rate": float(ev_best["anchor_score_rate"]),
                "mean_hp_margin": float(ev_best["mean_hp_margin"]),
                "mean_comm_attempt_rate": float(ev_best["mean_comm_attempt_rate"]),
                "mean_cmd_coverage": float(ev_best["mean_cmd_coverage"]),
                "best_stage": int(best_snapshot_info["stage"]),
                "best_iter": int(best_snapshot_info["iter"]),
                "seed": int(seed),
            },
        )
        print(f"Canonical checkpoint result: {canon_res}", flush=True)

    summary = {
        "seed": seed,
        "scales": scale_list,
        "ideal_broadcast": battle_cfg.ideal_broadcast,
        "best_stage": best_snapshot_info["stage"],
        "best_iter": best_snapshot_info["iter"],
        "best_leader_kind": best_leader_kind,
        "best_score": best_snapshot_info["score"],
        "final_elo": learner_elo,
        "canonical_result": canon_res,
        "history": history,
    }
    (out_root / "training_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description="Train MAS_team_battle 3-stage CTDE-MAPPO")
    p.add_argument("--stage", default="all", choices=("1", "2", "3", "all"))
    p.add_argument("--scales", type=int, nargs="+", default=[6, 10])
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--stage1-iters", type=int, default=40)
    p.add_argument("--stage2-iters", type=int, default=40)
    p.add_argument("--stage3-iters", type=int, default=40)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--eval-games", type=int, default=6)
    p.add_argument("--ideal-broadcast", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default=str(DEFAULT_DEVICE))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--canonical-path", default=None)
    args = p.parse_args()

    run_training(
        stage=args.stage,
        scales=tuple(args.scales),
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        stage1_iters=args.stage1_iters,
        stage2_iters=args.stage2_iters,
        stage3_iters=args.stage3_iters,
        eval_interval=args.eval_interval,
        eval_games_per_anchor=args.eval_games,
        ideal_broadcast=args.ideal_broadcast,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
        device=args.device,
        out_dir=args.out_dir,
        canonical_path=args.canonical_path,
    )


if __name__ == "__main__":
    main()
