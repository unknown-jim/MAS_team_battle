"""Three-stage CTDE-MAPPO trainer for MAS_team_battle.

Stages:
  Stage 1: Scripted Leader vs Scripted Opponents (train FollowerHybridActor + TeamSetValue)
  Stage 2: PFSP Self-Play Pool with Scripted Anchors + Elo tracking
  Stage 3: Learned LeaderActor upgrade pipeline:
           - Actor-only warm-start contract (`--init-checkpoint` or Stage 2 handoff)
           - Two-round on-distribution BC + DAgger warm-start from ScriptedLeader
           - Critic-only calibration (`update_value_only`, actors untouched)
           - Phase 3.1: Follower-frozen Leader-only PPO warmup
           - Phase 3.2: Horizon-unbiased alternating on-policy Leader / Follower PPO
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from dataclasses import replace
import json
import numbers
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from mas_battle.config import (
    BattleConfig,
    DEFAULT_DEVICE,
    DEFAULT_TRAIN_SCALES,
    ENTITY_FEAT_DIM,
    FOLLOWER_SELF_DIM,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    LEADER_ENTITY_FEAT_DIM,
    LEADER_SELF_DIM,
    LEADER_SQUAD_FEAT_DIM,
    MAX_VANTAGE_POINTS,
    OBS_VERSION,
    ScenarioSpec,
    VANTAGE_FEAT_DIM,
    canonical_best_model_path,
    canonical_league_pool_dir,
    normalize_scale_specs,
    normalize_scenario_specs,
    scale_key,
)
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.league import (
    MANIFEST_VERSION,
    curate_league_pool,
    load_league_pool_into_pfsp,
    read_league_pool_entries,
    save_league_pool_entry,
    stage_verified_pool_entries_into_pfsp,
)
from mas_battle.mappo import (
    CheckpointSchemaMismatchError,
    TeamMAPPOTrainer,
    _read_file_bytes_exact,
    _validate_checkpoint_payload_bytes,
    compute_team_gae,
    inspect_canonical_checkpoint,
    load_team_checkpoint_dict_for_training,
    load_team_checkpoint_for_training,
    promote_canonical_via_h2h,
    save_canonical_team_checkpoint,
    save_stage_checkpoint,
)
from mas_battle.networks import FollowerHybridActor, LeaderActor
from mas_battle.scripted import ScriptedFollowerPolicy, ScriptedLeaderPolicy
from mas_battle.self_play import (
    JointTeamPolicy,
    PFSPOpponentPool,
    compute_base_protocol_signature,
    compute_canonical_eval_signature,
    evaluate_canonical_team_score,
    evaluate_matchup,
)


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _summarize_ttl_samples(
    chunks: List[np.ndarray],
    min_adaptive_ttl: float,
    max_cache_age: int,
) -> Optional[dict]:
    if not chunks:
        return None
    arr = np.concatenate(chunks, axis=0)
    if arr.size == 0:
        return None
    lo = float(min_adaptive_ttl)
    hi = float(max_cache_age)
    band = 0.05 * (hi - lo)
    edge_frac = float(np.mean((arr <= lo + band) | (arr >= hi - band)))
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "edge_frac": edge_frac,
        "count": int(arr.size),
    }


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
    return_ttl_raw: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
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
    ttl_ally_chunks: List[np.ndarray] = []
    ttl_enemy_chunks: List[np.ndarray] = []
    relayed_age_chunks: List[np.ndarray] = []

    trainer.follower_actor.eval()
    trainer.leader_actor.eval()

    for _ in range(T):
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
        M = env.num_squads
        if leader_kind == "learned":
            l_out = trainer.leader_actor.act(
                obs["leader_self"][:, learner_team],
                obs["leader_ally_feats"][:, learner_team],
                obs["leader_ally_mask"][:, learner_team],
                obs["leader_ally_squad_idx"][:, learner_team],
                obs["leader_enemy_feats"][:, learner_team],
                obs["leader_enemy_mask"][:, learner_team],
                obs["leader_vantage_feats"][:, learner_team],
                obs["leader_vantage_mask"][:, learner_team],
                obs["leader_squad_feats"][:, learner_team],
                obs["leader_squad_mask"][:, learner_team],
                obs["cmd_active"][:, learner_team],
                deterministic=False,
            )
            l_move = l_out["move"]
            l_wp = l_out["waypoints"]
            l_pre_move = l_out["pre_move"]
            l_pre_wp = l_out["pre_wp"]
            l_lp_move = l_out["logp_move"]
            l_lp_wp = l_out["logp_wp"]
            l_lp_wp_sq = l_out["logp_wp_sq"]
            l_al_now = obs["leader_alive"][:, learner_team]
            if l_al_now.any():
                ttl_ally_chunks.append(l_out["eff_ttl_ally"][l_al_now].detach().cpu().numpy())
                ttl_enemy_chunks.append(l_out["eff_ttl_enemy"][l_al_now].detach().cpu().numpy())
        else:
            l_move, l_wp = scripted_leader.act(obs, learner_team)
            l_pre_move = torch.zeros(E, 2, device=device)
            l_pre_wp = torch.zeros(E, M, 2, device=device)
            l_lp_move = torch.zeros(E, device=device)
            l_lp_wp = torch.zeros(E, device=device)
            l_lp_wp_sq = torch.zeros(E, M, device=device)

        # Collect decision-tick strictly network-uplinked slot age distribution for alive Leader (P1-7 + P2-3)
        l_al_mask = obs["leader_alive"][:, learner_team].unsqueeze(-1)
        la_rel_m = (
            l_al_mask
            & obs["leader_ally_mask"][:, learner_team]
            & (obs["leader_ally_feats"][:, learner_team, :, 11] <= 0.5)
            & env.bel_ally_from_uplink[:, learner_team, 0]
        )
        le_rel_m = (
            l_al_mask
            & obs["leader_enemy_mask"][:, learner_team]
            & (obs["leader_enemy_feats"][:, learner_team, :, 11] <= 0.5)
            & env.bel_enemy_from_uplink[:, learner_team, 0]
        )
        if la_rel_m.any():
            relayed_age_chunks.append((obs["leader_ally_feats"][:, learner_team, :, 10][la_rel_m] * float(env.cfg.max_cache_age)).detach().cpu().numpy())
        if le_rel_m.any():
            relayed_age_chunks.append((obs["leader_enemy_feats"][:, learner_team, :, 10][le_rel_m] * float(env.cfg.max_cache_age)).detach().cpu().numpy())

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
        buf["leader_ally_squad_idx"].append(obs["leader_ally_squad_idx"][:, learner_team].clone())
        buf["leader_enemy_feats"].append(obs["leader_enemy_feats"][:, learner_team].clone())
        buf["leader_enemy_mask"].append(obs["leader_enemy_mask"][:, learner_team].clone())
        buf["leader_vantage_feats"].append(obs["leader_vantage_feats"][:, learner_team].clone())
        buf["leader_vantage_mask"].append(obs["leader_vantage_mask"][:, learner_team].clone())
        buf["leader_squad_feats"].append(obs["leader_squad_feats"][:, learner_team].clone())
        buf["leader_squad_mask"].append(obs["leader_squad_mask"][:, learner_team].clone())

        buf["critic_self_entities"].append(obs["critic_self_entities"][:, learner_team].clone())
        buf["critic_self_mask"].append(obs["critic_self_mask"][:, learner_team].clone())
        buf["critic_opp_entities"].append(obs["critic_opp_entities"][:, learner_team].clone())
        buf["critic_opp_mask"].append(obs["critic_opp_mask"][:, learner_team].clone())
        buf["critic_self_squads"].append(obs["critic_self_squads"][:, learner_team].clone())
        buf["critic_self_squad_mask"].append(obs["critic_self_squad_mask"][:, learner_team].clone())
        buf["critic_opp_squads"].append(obs["critic_opp_squads"][:, learner_team].clone())
        buf["critic_opp_squad_mask"].append(obs["critic_opp_squad_mask"][:, learner_team].clone())
        buf["critic_global"].append(obs["critic_global"][:, learner_team].clone())
        buf["critic_vantage_feats"].append(obs["critic_vantage_feats"][:, learner_team].clone())
        buf["critic_vantage_mask"].append(obs["critic_vantage_mask"][:, learner_team].clone())

        buf["pre_move"].append(f_out["pre_move"].clone())
        buf["theta"].append(f_out["theta"].clone())
        buf["skill_slot"].append(f_out["skill_slot"].clone())
        buf["old_logp"].append(f_out["logp"].clone())

        buf["leader_pre_move"].append(l_pre_move.clone())
        buf["leader_pre_wp"].append(l_pre_wp.clone())
        buf["leader_old_logp_move"].append(l_lp_move.clone())
        buf["leader_old_logp_wp"].append(l_lp_wp.clone())
        buf["leader_old_logp_wp_sq"].append(l_lp_wp_sq.clone())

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

    ttl_ally_arr = np.concatenate(ttl_ally_chunks, axis=0) if ttl_ally_chunks else None
    ttl_enemy_arr = np.concatenate(ttl_enemy_chunks, axis=0) if ttl_enemy_chunks else None
    rel_age_arr = np.concatenate(relayed_age_chunks, axis=0) if relayed_age_chunks else None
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
        "leader_ttl_ally_stats": _summarize_ttl_samples(ttl_ally_chunks, env.cfg.min_adaptive_ttl, env.cfg.max_cache_age),
        "leader_ttl_enemy_stats": _summarize_ttl_samples(ttl_enemy_chunks, env.cfg.min_adaptive_ttl, env.cfg.max_cache_age),
        "relayed_age_p50": float(np.percentile(rel_age_arr, 50)) if rel_age_arr is not None else None,
        "relayed_age_p90": float(np.percentile(rel_age_arr, 90)) if rel_age_arr is not None else None,
        "relayed_slot_count": int(rel_age_arr.size) if rel_age_arr is not None else 0,
    }
    if return_ttl_raw:
        rollout_stats["_raw_ttl_ally"] = ttl_ally_arr
        rollout_stats["_raw_ttl_enemy"] = ttl_enemy_arr
        rollout_stats["_raw_relayed_ages"] = rel_age_arr
    return batch, rollout_stats


def _pad_last_two_dims_entity(
    feats: torch.Tensor,  # (B, K, D)
    mask: torch.Tensor,   # (B, K) bool
    target_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cur_k = int(feats.shape[1])
    if cur_k == target_k:
        return feats, mask
    pad_k = target_k - cur_k
    B, _, D = feats.shape
    f_pad = torch.zeros((B, pad_k, D), dtype=feats.dtype, device=feats.device)
    m_pad = torch.zeros((B, pad_k), dtype=torch.bool, device=mask.device)
    return torch.cat([feats, f_pad], dim=1), torch.cat([mask, m_pad], dim=1)


def _pad_dim1_constant(tensor: torch.Tensor, target_k: int, fill_value: int | float) -> torch.Tensor:
    cur_k = int(tensor.shape[1])
    if cur_k == target_k:
        return tensor
    pad_k = target_k - cur_k
    pad_shape = (tensor.shape[0], pad_k, *tensor.shape[2:])
    pad = torch.full(pad_shape, fill_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, pad], dim=1)


def _concat_bc_datasets(datasets: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Concatenate multi-(N, M) Leader BC datasets safely, aligning global (max_n, max_a, max_m) even when empty."""
    if not datasets:
        raise ValueError("_concat_bc_datasets requires at least one dataset")
    max_n = max(int(d["leader_ally_feats"].shape[1]) for d in datasets)
    max_a = max(int(d["leader_enemy_feats"].shape[1]) for d in datasets)
    max_m = max(int(d["leader_squad_feats"].shape[1]) for d in datasets)

    aligned: List[Dict[str, torch.Tensor]] = []
    for d in datasets:
        laf, lam = _pad_last_two_dims_entity(d["leader_ally_feats"], d["leader_ally_mask"], max_n)
        lasq = _pad_dim1_constant(d["leader_ally_squad_idx"], max_n, -1)
        lef, lem = _pad_last_two_dims_entity(d["leader_enemy_feats"], d["leader_enemy_mask"], max_a)
        lsqf, lsqm = _pad_last_two_dims_entity(d["leader_squad_feats"], d["leader_squad_mask"], max_m)
        tw = _pad_dim1_constant(d["target_wp"], max_m, 0.0)
        aligned.append({
            "leader_self": d["leader_self"],
            "leader_ally_feats": laf,
            "leader_ally_mask": lam,
            "leader_ally_squad_idx": lasq,
            "leader_enemy_feats": lef,
            "leader_enemy_mask": lem,
            "leader_vantage_feats": d["leader_vantage_feats"],
            "leader_vantage_mask": d["leader_vantage_mask"],
            "leader_squad_feats": lsqf,
            "leader_squad_mask": lsqm,
            "cmd_active": d["cmd_active"],
            "target_move": d["target_move"],
            "target_wp": tw,
        })

    non_empty = [d for d in aligned if d["leader_self"].shape[0] > 0]
    if not non_empty:
        return aligned[0]
    keys = list(non_empty[0].keys())
    return {k: torch.cat([d[k] for d in non_empty], dim=0) for k in keys}


def _lookup_scale_env(
    envs: Dict[object, BatchedTeamBattleEnv],
    sc: ScenarioSpec | Tuple[int, int] | int,
    m: Optional[int] = None,
) -> BatchedTeamBattleEnv:
    if isinstance(sc, ScenarioSpec):
        if sc in envs:
            return envs[sc]
        n_val, m_val = sc.num_followers, sc.num_squads
    elif isinstance(sc, tuple) and len(sc) == 2:
        n_val, m_val = int(sc[0]), int(sc[1])
    else:
        n_val = int(sc)
        m_val = int(m) if m is not None else 2
    env = None
    if (n_val, m_val) in envs:
        env = envs[(n_val, m_val)]
    elif n_val in envs:
        env = envs[n_val]
        if int(env.num_squads) != int(m_val):
            raise ValueError(f"Env keyed by N={n_val} has num_squads={env.num_squads}, expected M={m_val}")
    if env is not None:
        if isinstance(sc, ScenarioSpec):
            if float(env.cfg.arena_half) != sc.arena_half or int(env.cfg.max_steps) != sc.max_steps:
                raise ValueError(
                    f"Legacy env keyed for (N={n_val}, M={m_val}) has map ({env.cfg.arena_half}, {env.cfg.max_steps}), "
                    f"expected ({sc.arena_half}, {sc.max_steps})"
                )
        return env
    raise KeyError(f"No environment registered for scenario {sc!r}")


@torch.no_grad()
def collect_leader_bc_dataset(
    envs: Dict[object, BatchedTeamBattleEnv],
    scale_list: List[int | str | Tuple[int, int] | ScenarioSpec],
    trainer: TeamMAPPOTrainer,
    pool: PFSPOpponentPool,
    expert_leader: ScriptedLeaderPolicy,
    *,
    rollout_steps: int,
    rollouts_per_opp_block: int,
    use_learned_leader: bool,
    ideal_broadcast: bool,
    seed: int,
    blocks_per_scale: int = 2,
    base_cfg: Optional[BattleConfig] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Collect multi-(N, M) / multi-map, full-horizon BC / DAgger transitions without mutating PFSP stats."""
    cfg_ref = base_cfg if base_cfg is not None else next(iter(envs.values())).cfg
    norm_scenarios = normalize_scenario_specs(scale_list, base_cfg=cfg_ref)
    max_n = max(sc.num_followers for sc in norm_scenarios)
    max_a = 1 + max_n
    max_m = max(sc.num_squads for sc in norm_scenarios)
    frozen_entries = list(pool.entries)
    local_rng = np.random.default_rng(int(seed))

    trainer.follower_actor.eval()
    trainer.leader_actor.eval()

    chunks: Dict[str, List[torch.Tensor]] = defaultdict(list)
    by_scale: Dict[str, int] = {
        sc.key(base_arena_half=cfg_ref.arena_half, base_max_steps=cfg_ref.max_steps): 0
        for sc in norm_scenarios
    }
    anchor_rows = 0
    snapshot_rows = 0
    early_rows = 0
    late_rows = 0
    cmd_rows = 0
    block_counter = 0

    for sc in norm_scenarios:
        n, m = sc.num_followers, sc.num_squads
        env = _lookup_scale_env(envs, sc)
        dev = env.device
        half_horizon = max(1, env.cfg.max_steps // 2)
        sk = sc.key(base_arena_half=cfg_ref.arena_half, base_max_steps=cfg_ref.max_steps)
        exp_l_sc = (
            expert_leader
            if float(expert_leader.arena_half) == float(env.cfg.arena_half)
            else ScriptedLeaderPolicy(
                expert_leader.style,
                arena_half=env.cfg.arena_half,
                max_cache_age=expert_leader.max_cache_age,
                scripted_leader_ttl=expert_leader.scripted_leader_ttl,
            )
        )
        sc_rollouts_per_block = max(
            1,
            int(rollouts_per_opp_block)
            if int(env.cfg.max_steps) == int(cfg_ref.max_steps)
            else max(int(rollouts_per_opp_block), (int(env.cfg.max_steps) + int(rollout_steps) - 1) // int(rollout_steps)),
        )

        # Sample opponents from the frozen pool using exact PFSP probabilities (anchor_prob + win-rate weighting)
        chosen_entries = [
            pool.sample_entry_readonly(frozen_entries, local_rng)
            for _ in range(max(1, int(blocks_per_scale)))
        ]

        for entry in chosen_entries:
            block_counter += 1
            opp_policy = pool.materialize(
                entry, device=dev, ideal_broadcast=ideal_broadcast, arena_half=env.cfg.arena_half
            )
            for pos_in_block in range(sc_rollouts_per_block):
                obs = (
                    env.reset(seed=int(seed) * 97 + block_counter * 13 + n * 7 + m, symmetric=True)
                    if pos_in_block == 0
                    else env.get_observations()
                )
                for _ in range(int(rollout_steps)):
                    # Step-start masks & expert labels BEFORE env.step
                    alive = obs["leader_alive"][:, 0]
                    cmd_act = obs["cmd_active"][:, 0]
                    exp_move, exp_wp = exp_l_sc.act(obs, 0)

                    if alive.any():
                        a_idx = alive.nonzero(as_tuple=False).flatten()
                        ls = obs["leader_self"][a_idx, 0].detach().cpu()
                        laf, lam = _pad_last_two_dims_entity(
                            obs["leader_ally_feats"][a_idx, 0].detach().cpu(),
                            obs["leader_ally_mask"][a_idx, 0].detach().cpu(),
                            max_n,
                        )
                        lasq = _pad_dim1_constant(
                            obs["leader_ally_squad_idx"][a_idx, 0].detach().cpu(),
                            max_n,
                            -1,
                        )
                        lef, lem = _pad_last_two_dims_entity(
                            obs["leader_enemy_feats"][a_idx, 0].detach().cpu(),
                            obs["leader_enemy_mask"][a_idx, 0].detach().cpu(),
                            max_a,
                        )
                        # Fixed-capacity vantage tensors (MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM) — never padded by N!
                        lvf = obs["leader_vantage_feats"][a_idx, 0].detach().cpu()
                        lvm = obs["leader_vantage_mask"][a_idx, 0].detach().cpu()
                        lsqf, lsqm = _pad_last_two_dims_entity(
                            obs["leader_squad_feats"][a_idx, 0].detach().cpu(),
                            obs["leader_squad_mask"][a_idx, 0].detach().cpu(),
                            max_m,
                        )
                        ca = cmd_act[a_idx].detach().cpu()
                        tm = exp_move[a_idx].detach().cpu()
                        tw = _pad_dim1_constant(exp_wp[a_idx].detach().cpu(), max_m, 0.0)

                        chunks["leader_self"].append(ls)
                        chunks["leader_ally_feats"].append(laf)
                        chunks["leader_ally_mask"].append(lam)
                        chunks["leader_ally_squad_idx"].append(lasq)
                        chunks["leader_enemy_feats"].append(lef)
                        chunks["leader_enemy_mask"].append(lem)
                        chunks["leader_vantage_feats"].append(lvf)
                        chunks["leader_vantage_mask"].append(lvm)
                        chunks["leader_squad_feats"].append(lsqf)
                        chunks["leader_squad_mask"].append(lsqm)
                        chunks["cmd_active"].append(ca)
                        chunks["target_move"].append(tm)
                        chunks["target_wp"].append(tw)

                        cnt = int(a_idx.numel())
                        by_scale[sk] += cnt
                        cmd_rows += int(ca.sum().item())
                        if entry.is_anchor:
                            anchor_rows += cnt
                        else:
                            snapshot_rows += cnt
                        step_vals = env.step_count[a_idx]
                        early_cnt = int((step_vals < half_horizon).sum().item())
                        early_rows += early_cnt
                        late_rows += cnt - early_cnt

                    # Execute behavior policy (Round 1: expert leader; Round 2 DAgger: stochastic learned leader)
                    f_out = trainer.follower_actor.act(
                        obs["follower_self"][:, 0],
                        obs["ally_ctx"][:, 0],
                        obs["enemy_ctx"][:, 0],
                        obs["skill_cand_feats"][:, 0],
                        obs["skill_mask"][:, 0],
                        deterministic=False,
                        ideal_broadcast=ideal_broadcast,
                    )
                    if use_learned_leader:
                        l_out = trainer.leader_actor.act(
                            obs["leader_self"][:, 0],
                            obs["leader_ally_feats"][:, 0],
                            obs["leader_ally_mask"][:, 0],
                            obs["leader_ally_squad_idx"][:, 0],
                            obs["leader_enemy_feats"][:, 0],
                            obs["leader_enemy_mask"][:, 0],
                            obs["leader_vantage_feats"][:, 0],
                            obs["leader_vantage_mask"][:, 0],
                            obs["leader_squad_feats"][:, 0],
                            obs["leader_squad_mask"][:, 0],
                            obs["cmd_active"][:, 0],
                            deterministic=False,
                        )
                        l_move = l_out["move"]
                        l_wp = l_out["waypoints"]
                    else:
                        l_move = exp_move
                        l_wp = exp_wp

                    opp_out = opp_policy.act(obs, 1, deterministic=False)
                    f_move = torch.stack([f_out["move"], opp_out["follower_move"]], dim=1)
                    f_theta = torch.stack([f_out["theta"], opp_out["follower_theta"]], dim=1)
                    f_skill = torch.stack([f_out["skill_slot"], opp_out["follower_skill"]], dim=1)
                    all_l_move = torch.stack([l_move, opp_out["leader_move"]], dim=1)
                    all_l_wp = torch.stack([l_wp, opp_out["leader_wp"]], dim=1)

                    next_obs, _, terminated, _ = env.step(f_move, f_theta, f_skill, all_l_move, all_l_wp)
                    if terminated.any():
                        done_ids = torch.nonzero(terminated, as_tuple=False).flatten()
                        next_obs = env.reset(env_ids=done_ids, symmetric=True)
                    obs = next_obs

    if chunks["leader_self"]:
        dataset = {k: torch.cat(v, dim=0) for k, v in chunks.items()}
    else:
        dataset = {
            "leader_self": torch.zeros((0, LEADER_SELF_DIM), dtype=torch.float32),
            "leader_ally_feats": torch.zeros((0, max_n, LEADER_ENTITY_FEAT_DIM), dtype=torch.float32),
            "leader_ally_mask": torch.zeros((0, max_n), dtype=torch.bool),
            "leader_ally_squad_idx": torch.full((0, max_n), -1, dtype=torch.long),
            "leader_enemy_feats": torch.zeros((0, max_a, LEADER_ENTITY_FEAT_DIM), dtype=torch.float32),
            "leader_enemy_mask": torch.zeros((0, max_a), dtype=torch.bool),
            "leader_vantage_feats": torch.zeros((0, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM), dtype=torch.float32),
            "leader_vantage_mask": torch.zeros((0, MAX_VANTAGE_POINTS), dtype=torch.bool),
            "leader_squad_feats": torch.zeros((0, max_m, LEADER_SQUAD_FEAT_DIM), dtype=torch.float32),
            "leader_squad_mask": torch.zeros((0, max_m), dtype=torch.bool),
            "cmd_active": torch.zeros((0,), dtype=torch.bool),
            "target_move": torch.zeros((0, 2), dtype=torch.float32),
            "target_wp": torch.zeros((0, max_m, 2), dtype=torch.float32),
        }

    diag = {
        "alive_rows": int(dataset["leader_self"].shape[0]),
        "cmd_rows": int(cmd_rows),
        "by_scale": by_scale,
        "anchor_rows": int(anchor_rows),
        "snapshot_rows": int(snapshot_rows),
        "early_rows": int(early_rows),
        "late_rows": int(late_rows),
    }
    return dataset, diag


@torch.no_grad()
def collect_follower_bc_dataset(
    envs: Dict[object, BatchedTeamBattleEnv],
    scale_list: List[int | str | Tuple[int, int] | ScenarioSpec],
    pool: PFSPOpponentPool,
    expert_leader: ScriptedLeaderPolicy,
    expert_follower: ScriptedFollowerPolicy,
    *,
    rollout_steps: int,
    rollouts_per_opp_block: int,
    ideal_broadcast: bool,
    seed: int,
    blocks_per_scale: int = 2,
    base_cfg: Optional[BattleConfig] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Collect multi-(N, M) / multi-map on-distribution Follower BC demonstrations from ScriptedFollowerPolicy."""
    cfg_ref = base_cfg if base_cfg is not None else next(iter(envs.values())).cfg
    norm_scenarios = normalize_scenario_specs(scale_list, base_cfg=cfg_ref)
    frozen_entries = [e for e in pool.entries if e.is_anchor]
    if not frozen_entries:
        frozen_entries = list(pool.entries)
    local_rng = np.random.default_rng(int(seed))

    chunks: Dict[str, List[torch.Tensor]] = defaultdict(list)
    by_scale: Dict[str, int] = {
        sc.key(base_arena_half=cfg_ref.arena_half, base_max_steps=cfg_ref.max_steps): 0
        for sc in norm_scenarios
    }
    block_counter = 0

    for sc in norm_scenarios:
        n, m = sc.num_followers, sc.num_squads
        env = _lookup_scale_env(envs, sc)
        dev = env.device
        sk = sc.key(base_arena_half=cfg_ref.arena_half, base_max_steps=cfg_ref.max_steps)
        exp_l_sc = (
            expert_leader
            if float(expert_leader.arena_half) == float(env.cfg.arena_half)
            else ScriptedLeaderPolicy(
                expert_leader.style,
                arena_half=env.cfg.arena_half,
                max_cache_age=expert_leader.max_cache_age,
                scripted_leader_ttl=expert_leader.scripted_leader_ttl,
            )
        )
        exp_f_sc = (
            expert_follower
            if (
                float(expert_follower.arena_half) == float(env.cfg.arena_half)
                and float(expert_follower.attack_splash_radius) == float(env.cfg.attack_splash_radius)
                and float(expert_follower.attack_splash_ratio) == float(env.cfg.attack_splash_ratio)
            )
            else ScriptedFollowerPolicy(
                expert_follower.style,
                arena_half=env.cfg.arena_half,
                attack_splash_radius=env.cfg.attack_splash_radius,
                attack_splash_ratio=env.cfg.attack_splash_ratio,
            )
        )
        sc_rollouts_per_block = max(
            1,
            int(rollouts_per_opp_block)
            if int(env.cfg.max_steps) == int(cfg_ref.max_steps)
            else max(int(rollouts_per_opp_block), (int(env.cfg.max_steps) + int(rollout_steps) - 1) // int(rollout_steps)),
        )
        for b_i in range(max(1, int(blocks_per_scale))):
            block_counter += 1
            entry = frozen_entries[(b_i + int(local_rng.integers(0, len(frozen_entries)))) % len(frozen_entries)]
            opp_policy = pool.materialize(
                entry, device=dev, ideal_broadcast=ideal_broadcast, arena_half=env.cfg.arena_half
            )
            obs = env.reset(seed=int(seed) * 1009 + block_counter * 17 + int(n) * 7 + int(m), symmetric=True)
            for _ in range(sc_rollouts_per_block):
                for _ in range(int(rollout_steps)):
                    f_move, f_theta, f_skill = exp_f_sc.act(obs, team=0)
                    l_move, l_wp = exp_l_sc.act(obs, team=0)
                    r_act = opp_policy.act(obs, team=1, deterministic=False)

                    alive_f = obs["follower_alive"][:, 0]  # (E, N)
                    if alive_f.any():
                        cnt = int(alive_f.sum().item())
                        by_scale[sk] += cnt
                        chunks["follower_self"].append(obs["follower_self"][:, 0][alive_f].detach().cpu())
                        chunks["ally_ctx"].append(obs["ally_ctx"][:, 0][alive_f].detach().cpu())
                        chunks["enemy_ctx"].append(obs["enemy_ctx"][:, 0][alive_f].detach().cpu())
                        chunks["skill_cand_feats"].append(obs["skill_cand_feats"][:, 0][alive_f].detach().cpu())
                        chunks["skill_mask"].append(obs["skill_mask"][:, 0][alive_f].detach().cpu())
                        chunks["target_move"].append(f_move[alive_f].detach().cpu())
                        chunks["target_theta"].append(f_theta[alive_f].detach().cpu())
                        chunks["target_skill"].append(f_skill[alive_f].detach().cpu())

                    obs, _, terminated, _ = env.step(
                        torch.stack([f_move, r_act["follower_move"]], dim=1),
                        torch.stack([f_theta, r_act["follower_theta"]], dim=1),
                        torch.stack([f_skill, r_act["follower_skill"]], dim=1),
                        torch.stack([l_move, r_act["leader_move"]], dim=1),
                        torch.stack([l_wp, r_act["leader_wp"]], dim=1),
                    )
                    if terminated.any():
                        done_ids = torch.nonzero(terminated, as_tuple=False).flatten()
                        obs = env.reset(env_ids=done_ids)

    if chunks["follower_self"]:
        dataset = {k: torch.cat(v, dim=0) for k, v in chunks.items()}
    else:
        dataset = {
            "follower_self": torch.zeros((0, FOLLOWER_SELF_DIM), dtype=torch.float32),
            "ally_ctx": torch.zeros((0, K_CTX_ALLIES, ENTITY_FEAT_DIM), dtype=torch.float32),
            "enemy_ctx": torch.zeros((0, K_CTX_ENEMIES, ENTITY_FEAT_DIM), dtype=torch.float32),
            "skill_cand_feats": torch.zeros((0, K_SKILL_CANDS, ENTITY_FEAT_DIM), dtype=torch.float32),
            "skill_mask": torch.zeros((0, 1 + K_SKILL_CANDS), dtype=torch.bool),
            "target_move": torch.zeros((0, 2), dtype=torch.float32),
            "target_theta": torch.zeros((0,), dtype=torch.float32),
            "target_skill": torch.zeros((0,), dtype=torch.long),
        }
    return dataset, {"alive_rows": int(dataset["follower_self"].shape[0]), "by_scale": by_scale}


def _build_frozen_eval_panel(
    pool: PFSPOpponentPool,
    *,
    device: torch.device,
    ideal_broadcast: bool,
    max_panel: int = 6,
    priority_ids: Tuple[str, ...] = (),
) -> List[Tuple[str, str, JointTeamPolicy]]:
    """Freeze a deterministic, diverse in-memory evaluation panel from current learned pool entries.

    Deduplicates strictly by `(policy_id, sha256)` — NEVER compares dataclass instances holding tensors.
    Guarantees seats for `priority_ids` (e.g., current-generation Exploiter & frozen Main reference).
    """
    learned = [e for e in pool.entries if not e.is_anchor]
    if not learned:
        return []
    by_id = {e.policy_id: e for e in learned}
    exploiters = sorted(
        [e for e in learned if e.role == "exploiter"],
        key=lambda e: (int(e.generation), float(e.elo), e.policy_id),
        reverse=True,
    )
    mains = sorted(
        [e for e in learned if e.role != "exploiter"],
        key=lambda e: (int(e.generation), float(e.elo), e.policy_id),
        reverse=True,
    )

    selected = []
    seen_ids = set()
    seen_sha_roles = set()

    def _try_add(entry) -> bool:
        if len(selected) >= max_panel:
            return False
        if entry.policy_id in seen_ids:
            return False
        if entry.sha256 and (entry.sha256, entry.role) in seen_sha_roles:
            return False
        selected.append(entry)
        seen_ids.add(entry.policy_id)
        if entry.sha256:
            seen_sha_roles.add((entry.sha256, entry.role))
        return True

    # 1) Guaranteed seats for current-generation priority entries (e.g. newly admitted Exploiter & main_ref)
    for pid in priority_ids:
        if pid and pid in by_id:
            _try_add(by_id[pid])
    # 2) Up to 2 total exploiters (newest / highest Elo)
    exp_count = sum(1 for s in selected if s.role == "exploiter")
    for e in exploiters:
        if exp_count >= 2 or len(selected) >= max_panel:
            break
        if _try_add(e):
            exp_count += 1
    # 3) Diverse mains (latest -> earliest -> highest Elo)
    for e in mains:
        if len(selected) >= max_panel:
            break
        _try_add(e)
    # 4) Remaining exploiters only if panel still has room
    for e in exploiters:
        if len(selected) >= max_panel:
            break
        _try_add(e)

    panel: List[Tuple[str, str, JointTeamPolicy]] = []
    for e in selected:
        pol = pool.materialize(e, device=device, ideal_broadcast=ideal_broadcast)
        tok = e.sha256[:12] if e.sha256 else e.policy_id
        panel.append((str(e.policy_id), str(tok), pol))
    return panel


def _snapshot_opt_state_with_devices(opt: torch.optim.Optimizer) -> Tuple[dict, Dict[Tuple[int, str], str]]:
    """Deep-copy optimizer state_dict onto CPU while recording each tensor's exact original device (e.g. CPU `step`)."""
    raw = opt.state_dict()
    dev_map: Dict[Tuple[int, str], str] = {}
    cpu_state: Dict[int, dict] = {}
    for pid, p_st in raw.get("state", {}).items():
        if isinstance(p_st, dict):
            c_st = {}
            for sk, sv in p_st.items():
                if isinstance(sv, torch.Tensor):
                    dev_map[(pid, sk)] = str(sv.device)
                    c_st[sk] = sv.detach().cpu().clone()
                else:
                    c_st[sk] = copy.deepcopy(sv)
            cpu_state[pid] = c_st
        else:
            cpu_state[pid] = copy.deepcopy(p_st)
    return {"state": cpu_state, "param_groups": copy.deepcopy(raw.get("param_groups", []))}, dev_map


def _restore_opt_state_with_devices(opt: torch.optim.Optimizer, saved: Tuple[dict, Dict[Tuple[int, str], str]]):
    """Restore optimizer state_dict placing every tensor back onto its exact original device."""
    state_dict_cpu, dev_map = saved
    opt.load_state_dict(copy.deepcopy(state_dict_cpu))
    # Map param objects back to their numeric index in param_groups to restore original device placement (e.g. Adam CPU `step`)
    id_to_idx: Dict[int, int] = {}
    idx = 0
    for pg in opt.param_groups:
        for p in pg["params"]:
            if id(p) not in id_to_idx:
                id_to_idx[id(p)] = idx
                idx += 1
    for p, p_st in opt.state.items():
        pid = id_to_idx.get(id(p))
        if pid is None or not isinstance(p_st, dict):
            continue
        for sk, sv in p_st.items():
            if isinstance(sv, torch.Tensor):
                orig_dev = dev_map.get((pid, sk))
                if orig_dev is not None and str(sv.device) != orig_dev:
                    p_st[sk] = sv.to(torch.device(orig_dev))


def _snapshot_full_trainer_state(trainer: TeamMAPPOTrainer) -> dict:
    """Deep-copy actors, critic, and all three optimizers onto CPU preserving exact tensor devices."""
    return {
        "follower_actor": {k: v.detach().cpu().clone() for k, v in trainer.follower_actor.state_dict().items()},
        "leader_actor": {k: v.detach().cpu().clone() for k, v in trainer.leader_actor.state_dict().items()},
        "value_net": {k: v.detach().cpu().clone() for k, v in trainer.value_net.state_dict().items()},
        "follower_opt": _snapshot_opt_state_with_devices(trainer.follower_opt),
        "leader_opt": _snapshot_opt_state_with_devices(trainer.leader_opt),
        "value_opt": _snapshot_opt_state_with_devices(trainer.value_opt),
    }


def _restore_full_trainer_state(trainer: TeamMAPPOTrainer, snap: dict):
    """Restore actors, critic, and all three optimizers cleanly with exact original tensor device placement."""
    trainer.follower_actor.load_state_dict(snap["follower_actor"], strict=True)
    trainer.leader_actor.load_state_dict(snap["leader_actor"], strict=True)
    trainer.value_net.load_state_dict(snap["value_net"], strict=True)
    _restore_opt_state_with_devices(trainer.follower_opt, snap["follower_opt"])
    _restore_opt_state_with_devices(trainer.leader_opt, snap["leader_opt"])
    _restore_opt_state_with_devices(trainer.value_opt, snap["value_opt"])


def run_training(
    *,
    stage: str = "all",
    scales: Tuple[int | str | Tuple[int, int] | ScenarioSpec, ...] = DEFAULT_TRAIN_SCALES,
    scale_weights: Optional[Tuple[int, ...]] = None,
    arena_half: Optional[float] = None,
    max_steps: Optional[int] = None,
    cmd_disconnect_penalty: float = 0.0,
    num_envs: int = 32,
    rollout_steps: int = 128,
    stage1_iters: int = 40,
    stage2_iters: int = 40,
    stage3_iters: int = 40,
    eval_interval: int = 10,
    eval_games_per_anchor: int = 8,
    ideal_broadcast: bool = False,
    hidden_dim: int = 128,
    seed: int = 11,
    device: str | torch.device = DEFAULT_DEVICE,
    out_dir: Optional[str] = None,
    canonical_path: Optional[str] = None,
    cfg: Optional[BattleConfig] = None,
    init_checkpoint: Optional[str] = None,
    stage1_bc_steps: int = 0,
    stage1_bc_blocks_per_scale: int = 2,
    stage1_critic_warmup_iters: int = 4,
    stage3_bc_steps: int = 200,
    stage3_bc_blocks_per_scale: int = 2,
    stage3_critic_warmup_iters: int = 4,
    stage3_freeze_follower_iters: Optional[int] = None,
    stage3_leader_lr: float = 1e-4,
    stage3_follower_lr_scale: float = 0.3,
    stage3_leader_entropy_coef: float = 0.004,
    force_stage3_bc: bool = False,
    # Stage 4 League + Exploiter + Persistent Pool options
    pool_dir: Optional[str] = None,
    pool_max_entries: int = 6,
    pool_max_exploiters: int = 2,
    league_generations: int = 0,
    exploiter_iters: int = 20,
    exploiter_critic_warmup_iters: int = 3,
    league_main_iters: int = 30,
    league_eval_games: int = 8,
    league_min_exploiter_prob: float = 0.35,
    exploiter_min_h2h: float = 0.40,
    exploiter_min_anchor: float = 0.50,
    promote_via_h2h: bool = False,
    h2h_promotion_games: int = 16,
    promote_min_anchor_floor: float = 0.75,
    allow_schema_upgrade: bool = False,
    allow_protocol_migration: bool = False,
) -> Dict[str, object]:
    """Run Stage 1, 2, 3, and/or 4 (Main+Exploiter League) training with canonical checkpointing.

    Entry contract for `--init-checkpoint`:
    Actor-only warm start. Loads strictly validated Follower (and Leader if `leader_kind=='learned'`)
    weights into fresh optimizers & freshly initialized TeamSetValue critic.
    """
    dev = torch.device(device)
    if cfg is not None:
        battle_cfg = cfg
    else:
        cfg_kwargs: Dict[str, object] = {
            "ideal_broadcast": ideal_broadcast,
            "hidden_dim": hidden_dim,
            "cmd_disconnect_penalty": cmd_disconnect_penalty,
        }
        if arena_half is not None:
            cfg_kwargs["arena_half"] = arena_half
        if max_steps is not None:
            cfg_kwargs["max_steps"] = max_steps
        battle_cfg = BattleConfig(**cfg_kwargs)
    eval_cfg = replace(battle_cfg, cmd_disconnect_penalty=0.0)

    if stage == "all":
        stages_to_run = (1, 2, 3, 4) if int(league_generations) > 0 else (1, 2, 3)
    else:
        stages_to_run = (int(stage),)
    if 4 in stages_to_run and int(league_generations) <= 0:
        league_generations = 1
    stage_iter_map = {1: int(stage1_iters), 2: int(stage2_iters), 3: int(stage3_iters), 4: int(league_main_iters)}

    out_root = Path(out_dir) if out_dir else Path("results") / f"run_seed{seed}_{int(time.time())}"

    # Resolve default persistent pool_dir BEFORE seeding so both pool and init_checkpoint are frozen & validated first!
    pool_dir_explicit = pool_dir is not None
    if pool_dir is None:
        effective_pool_dir: Optional[str] = canonical_league_pool_dir() if (4 in stages_to_run) else None
    elif str(pool_dir).strip() == "":
        effective_pool_dir = None
    else:
        effective_pool_dir = str(pool_dir)

    # P2-6: Single-read freeze & full two-actor finite validation of BOTH init_checkpoint AND effective_pool_dir
    # STRICTLY BEFORE set_global_seed() or trainer creation (guarantees ZERO CPU RNG mutation on any rejection!)
    frozen_init_ckpt: Optional[dict] = None
    if init_checkpoint:
        raw_init_bytes = _read_file_bytes_exact(str(init_checkpoint))
        frozen_init_ckpt = _validate_checkpoint_payload_bytes(
            raw_init_bytes,
            expected_max_cache_age=battle_cfg.max_cache_age,
            expected_min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
            expected_scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
        )
        del raw_init_bytes
        if frozen_init_ckpt.get("hidden_dim") != int(battle_cfg.hidden_dim) or frozen_init_ckpt.get("num_heads") != int(battle_cfg.num_heads):
            raise ValueError(
                f"Checkpoint architecture (hidden_dim={frozen_init_ckpt.get('hidden_dim')}, num_heads={frozen_init_ckpt.get('num_heads')}) "
                f"does not match training config (hidden_dim={battle_cfg.hidden_dim}, num_heads={battle_cfg.num_heads})"
            )
        if frozen_init_ckpt.get("leader_kind") == "learned" and any(s < 3 for s in stages_to_run):
            raise ValueError(
                "A learned-leader init_checkpoint can only warm-start --stage 3 or --stage 4 "
                "(Stages 1/2 use a scripted leader and would invalidate the learned-leader handoff contract)."
            )
    if stages_to_run == (4,) and (frozen_init_ckpt is None or frozen_init_ckpt.get("leader_kind") != "learned"):
        raise ValueError(
            "Stage 4 (--stage 4) requires a learned-leader v6 --init-checkpoint "
            "(or run --stage all --league-generations G)."
        )

    preloaded_pool_pairs: List[Tuple[dict, dict]] = []
    if effective_pool_dir:
        # Bare CLI (`pool_dir is None`) read-only pre-check BEFORE touching any lock file in a
        # potentially read-only repo directory: if default repo pool holds a frozen older obs_version
        # archive (e.g. v4), isolate Stage 4 to out_root/league_pool without locking or modifying it!
        # Explicit `--pool-dir` ALWAYS validates directly and raises strictly.
        if not pool_dir_explicit:
            m_file = Path(effective_pool_dir) / "manifest.json"
            if m_file.is_file() and not m_file.is_symlink():
                legacy_obs = None
                _unset = object()
                bad_manifest_version = _unset
                try:
                    m_raw = json.loads(m_file.read_text(encoding="utf-8"))
                    if isinstance(m_raw, dict):
                        m_mv = m_raw.get("manifest_version")
                        m_obs = m_raw.get("obs_version")
                        if isinstance(m_mv, bool) or not isinstance(m_mv, int) or m_mv != int(MANIFEST_VERSION):
                            bad_manifest_version = m_mv
                        elif isinstance(m_obs, int) and not isinstance(m_obs, bool) and m_obs < int(OBS_VERSION):
                            legacy_obs = m_obs
                except (OSError, ValueError, TypeError):
                    legacy_obs = None
                    bad_manifest_version = _unset
                if bad_manifest_version is not _unset:
                    raise ValueError(
                        f"Unsupported league manifest_version at {effective_pool_dir}: "
                        f"got {bad_manifest_version!r}, expected {MANIFEST_VERSION}"
                    )
                if legacy_obs is not None:
                    legacy_dir = effective_pool_dir
                    effective_pool_dir = str(out_root / "league_pool")
                    print(
                        f"[LeaguePool] Default repo pool {legacy_dir} holds frozen legacy obs_version={legacy_obs} "
                        f"(< {OBS_VERSION}); isolating Stage 4 pool to {effective_pool_dir}",
                        flush=True,
                    )
        # Validate effective_pool_dir directly so any error in the isolated dir propagates unmodified!
        preloaded_pool_pairs = read_league_pool_entries(effective_pool_dir)
        for rec_p, ckpt_p in preloaded_pool_pairs:
            if int(ckpt_p["hidden_dim"]) != int(battle_cfg.hidden_dim) or int(ckpt_p["num_heads"]) != int(battle_cfg.num_heads):
                raise ValueError(
                    f"League pool entry {rec_p['entry_id']!r} dims ({ckpt_p['hidden_dim']}, {ckpt_p['num_heads']}) "
                    f"do not match training config ({battle_cfg.hidden_dim}, {battle_cfg.num_heads})"
                )
            if (
                int(ckpt_p["max_cache_age"]) != int(battle_cfg.max_cache_age)
                or float(ckpt_p["min_adaptive_ttl"]) != float(battle_cfg.min_adaptive_ttl)
                or float(ckpt_p["scripted_leader_ttl"]) != float(battle_cfg.scripted_leader_ttl)
            ):
                raise CheckpointSchemaMismatchError(
                    f"League pool entry {rec_p['entry_id']!r} TTL contract "
                    f"({ckpt_p['max_cache_age']}, {ckpt_p['min_adaptive_ttl']!r}, {ckpt_p['scripted_leader_ttl']!r}) "
                    f"does not match training config ({battle_cfg.max_cache_age}, {battle_cfg.min_adaptive_ttl!r}, {battle_cfg.scripted_leader_ttl!r})"
                )
        rec_p = None
        ckpt_p = None

    set_global_seed(seed)
    trainer = TeamMAPPOTrainer(battle_cfg, device=dev)
    pool = PFSPOpponentPool(
        battle_cfg.hidden_dim,
        battle_cfg.num_heads,
        seed=seed + 7,
        arena_half=battle_cfg.arena_half,
        max_cache_age=battle_cfg.max_cache_age,
        min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
        scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
        attack_splash_radius=battle_cfg.attack_splash_radius,
        attack_splash_ratio=battle_cfg.attack_splash_ratio,
    )

    loaded_pool_entries: List[dict] = []
    if preloaded_pool_pairs:
        loaded_pool_entries = stage_verified_pool_entries_into_pfsp(preloaded_pool_pairs, pool, pin_loaded=True)
        print(
            f"[LeaguePool] Loaded {len(loaded_pool_entries)} persisted entries from {effective_pool_dir}: "
            f"{[e['entry_id'] for e in loaded_pool_entries]}",
            flush=True,
        )
    # Release preloaded pool tensors immediately now that PFSP owns its clean clones
    preloaded_pool_pairs.clear()
    del preloaded_pool_pairs

    # Strict actor-only warm start from the ALREADY-FROZEN & validated checkpoint dict (never re-reads disk!)
    init_info = None
    active_scripted_style = "balanced"
    leader_already_initialized = False
    if frozen_init_ckpt is not None:
        init_info = load_team_checkpoint_dict_for_training(
            frozen_init_ckpt,
            battle_cfg,
            trainer.follower_actor,
            trainer.leader_actor,
            source_label=str(init_checkpoint),
        )
        # Release frozen init checkpoint tensors immediately now that trainer owns its loaded weights
        frozen_init_ckpt = None
        active_scripted_style = str(init_info["leader_style"])
        leader_already_initialized = (init_info["leader_kind"] == "learned")
        print(
            f"[Init] Loaded actor-only warm start from {init_info['path']} "
            f"(leader_kind={init_info['leader_kind']}, style={active_scripted_style}, "
            f"score={init_info['canonical_score']}, sig={init_info['eval_signature']})",
            flush=True,
        )

    scripted_leader = ScriptedLeaderPolicy(
        active_scripted_style,
        arena_half=battle_cfg.arena_half,
        max_cache_age=battle_cfg.max_cache_age,
        scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
    )

    # Pre-build persistent envs per scenario `(N, M, arena_half, max_steps)` (auto_reset=False for exact continuation)
    scale_list: List[ScenarioSpec] = list(normalize_scenario_specs(scales, base_cfg=battle_cfg))
    scale_idx_map: Dict[ScenarioSpec, int] = {sc: idx for idx, sc in enumerate(scale_list)}
    if scale_weights is not None:
        if len(scale_weights) != len(scale_list):
            raise ValueError(
                f"scale_weights length ({len(scale_weights)}) must match scales length ({len(scale_list)})"
            )
        weighted_schedule: List[ScenarioSpec] = []
        for sc, w in zip(scale_list, scale_weights):
            if isinstance(w, (bool, np.bool_)) or not isinstance(w, numbers.Integral) or int(w) < 1:
                raise ValueError(f"Each scale_weight must be a positive integer, got {w!r}")
            weighted_schedule.extend([sc] * int(w))
    else:
        weighted_schedule = list(scale_list)

    def _sc_key(sc: ScenarioSpec) -> str:
        return sc.key(base_arena_half=eval_cfg.arena_half, base_max_steps=eval_cfg.max_steps)

    def _fmt_per_sc(ev_dict: dict) -> str:
        wrs = ev_dict.get("per_scale_win_rate") or {}
        covs = ev_dict.get("per_scale_cmd_coverage") or {}
        if len(wrs) <= 1:
            return ""
        parts = []
        for k, wr in wrs.items():
            if k in covs:
                parts.append(f"{k}:{wr*100:.0f}%/{covs[k]*100:.0f}%")
            else:
                parts.append(f"{k}:{wr*100:.0f}%")
        return " | by_sc={" + ", ".join(parts) + "}"

    envs: Dict[ScenarioSpec, BatchedTeamBattleEnv] = {}
    scripted_leader_by_sc: Dict[ScenarioSpec, ScriptedLeaderPolicy] = {}
    rollouts_per_opp_block_by_sc: Dict[ScenarioSpec, int] = {}
    for s_idx, sc in enumerate(scale_list):
        sc_train_cfg = sc.config_for(battle_cfg)
        e_obj = BatchedTeamBattleEnv(
            num_followers=sc.num_followers,
            num_squads=sc.num_squads,
            num_envs=num_envs,
            config=sc_train_cfg,
            device=dev,
            auto_reset=False,
        )
        e_obj.reset(seed=seed * 100 + sc.num_followers * 13 + sc.num_squads + s_idx * 31, symmetric=True)
        envs[sc] = e_obj
        scripted_leader_by_sc[sc] = ScriptedLeaderPolicy(
            active_scripted_style,
            arena_half=sc.arena_half,
            max_cache_age=battle_cfg.max_cache_age,
            scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
        )
        rollouts_per_opp_block_by_sc[sc] = max(1, (sc.max_steps + rollout_steps - 1) // rollout_steps)

    out_root.mkdir(parents=True, exist_ok=True)
    canon_file = canonical_path or canonical_best_model_path()

    # Prevent stage snapshots in out_root from ever colliding with canonical_path:
    # 1) Check the literal directory entry (parent.resolve() + raw leaf name) so dangling symlinks are caught,
    #    because os.replace() replaces the symlink directory entry itself.
    # 2) Use authoritative os.path.samefile() whenever both parent dirs exist, and compare the 4 reserved
    #    stage snapshot names case-insensitively inside that same parent directory.
    out_root_resolved = out_root.resolve()
    canon_raw = Path(canon_file)
    canon_raw_parent = canon_raw.parent.resolve()
    canon_resolved = canon_raw.resolve()
    reserved_stage_names = ("stage1_model.pt", "stage2_model.pt", "stage3_model.pt", "stage3_best_model.pt", "stage4_model.pt")
    reserved_lower = {name.lower() for name in reserved_stage_names}

    def _same_dir(dir_a: Path, dir_b: Path) -> bool:
        if dir_a.exists() and dir_b.exists():
            try:
                return os.path.samefile(dir_a, dir_b)
            except OSError:
                return False
        return dir_a == dir_b

    collides = (
        (_same_dir(canon_raw_parent, out_root_resolved) and (canon_raw.name.lower() in reserved_lower))
        or (_same_dir(canon_resolved.parent, out_root_resolved) and (canon_resolved.name.lower() in reserved_lower))
    )
    if not collides and canon_resolved.exists():
        for name in reserved_stage_names:
            cand = out_root_resolved / name
            if cand.exists():
                try:
                    if os.path.samefile(canon_resolved, cand):
                        collides = True
                        break
                except OSError:
                    pass
    if collides:
        raise ValueError(
            f"canonical_path ({canon_file}) must not collide with reserved stage snapshot files in out_dir ({out_root})"
        )

    eval_sig = compute_canonical_eval_signature(
        eval_cfg, scales=tuple(scale_list), games_per_anchor=eval_games_per_anchor, seed=2000
    )

    existing_canon = inspect_canonical_checkpoint(canon_file)
    if existing_canon is not None:
        sig_match = (str(existing_canon.get("eval_signature", "")) == eval_sig)
        print(
            f"[Canonical] target_sig={eval_sig} | existing_sig={existing_canon.get('eval_signature')} "
            f"(match={sig_match}) | existing_score={existing_canon.get('canonical_score')} "
            f"| existing_leader={existing_canon.get('leader_kind')}",
            flush=True,
        )
    else:
        print(f"[Canonical] target_sig={eval_sig} | no existing canonical checkpoint at {canon_file}", flush=True)

    learner_elo = 1000.0
    history: List[dict] = []
    global_iter = 0
    best_snapshot_info: Dict[str, object] = {
        "score": -1e9,
        "qualified": False,
        "stage": 0,
        "iter": 0,
        "leader_kind": "scripted",
        "leader_style": active_scripted_style,
    }
    best_follower_state = None
    best_leader_state = None
    best_leader_kind = "scripted"
    best_leader_style = active_scripted_style

    # Track Stage 3's own peak independently so stage3_best_model.pt and H2H are preserved even in --stage all
    s3_best_info: Dict[str, object] = {"score": -1e9, "qualified": False, "iter": 0, "stage_iter": 0}
    s3_best_follower_state = None
    s3_best_leader_state = None

    def _is_better_eval(ev_dict: dict, prev_info: dict) -> bool:
        sc = float(ev_dict["score"])
        prev_sc = float(prev_info["score"])
        if prev_sc <= -1e8:
            return True
        if "qualified" in ev_dict:
            q_new = 1 if bool(ev_dict["qualified"]) else 0
            q_prev = 1 if bool(prev_info.get("qualified", False)) else 0
            return (q_new, sc) > (q_prev, prev_sc)
        return sc > prev_sc

    def _record_best_if_improved(ev_dict: dict, st_id: int, it_id: int, st_it_id: int, l_kind: str, l_style: str):
        nonlocal best_snapshot_info, best_follower_state, best_leader_state, best_leader_kind, best_leader_style
        nonlocal s3_best_info, s3_best_follower_state, s3_best_leader_state
        sc = float(ev_dict["score"])
        q_flag = bool(ev_dict.get("qualified", False))
        if _is_better_eval(ev_dict, best_snapshot_info):
            best_snapshot_info = {
                "score": sc,
                "qualified": q_flag,
                "stage": int(st_id),
                "iter": int(it_id),
                "leader_kind": str(l_kind),
                "leader_style": str(l_style),
                "eval": ev_dict,
            }
            best_follower_state = {k: v.detach().cpu().clone() for k, v in trainer.follower_actor.state_dict().items()}
            best_leader_state = (
                {k: v.detach().cpu().clone() for k, v in trainer.leader_actor.state_dict().items()}
                if l_kind == "learned"
                else None
            )
            best_leader_kind = str(l_kind)
            best_leader_style = str(l_style)
        if st_id == 3 and l_kind == "learned" and _is_better_eval(ev_dict, s3_best_info):
            s3_best_info = {
                "score": sc,
                "qualified": q_flag,
                "iter": int(it_id),
                "stage_iter": int(st_it_id),
                "eval": ev_dict,
            }
            s3_best_follower_state = {k: v.detach().cpu().clone() for k, v in trainer.follower_actor.state_dict().items()}
            s3_best_leader_state = {k: v.detach().cpu().clone() for k, v in trainer.leader_actor.state_dict().items()}

    # Keep the SAME opponent bound to each persistent scenario env across continuation rollouts
    # until that scenario's full match horizon completes, then reset cleanly when switching opponent!
    rollouts_per_opp_block = max(1, (battle_cfg.max_steps + rollout_steps - 1) // rollout_steps)
    active_opp_per_scale: Dict[ScenarioSpec, Optional[Tuple[object, JointTeamPolicy, int]]] = {s: None for s in scale_list}
    block_idx_per_scale: Dict[ScenarioSpec, int] = {s: -1 for s in scale_list}

    stage3_prep_info: Optional[dict] = None
    stage3_vs_ref: Optional[dict] = None
    stage4_league_report: Optional[dict] = None
    s2_ref_policy: Optional[JointTeamPolicy] = None
    base_sig = compute_base_protocol_signature(
        eval_cfg, scales=tuple(scale_list), games_per_anchor=eval_games_per_anchor, seed=2000
    )

    t0 = time.time()
    for st in stages_to_run:
        if st == 4:
            continue  # Stage 4 executes cleanly after Stage 3 peak restoration below!
        n_iters = stage_iter_map[st]
        leader_kind = "learned" if st == 3 else "scripted"
        print(f"\n=== Stage {st} ({'Learned Leader' if leader_kind == 'learned' else 'Scripted Leader'}) | {n_iters} iters ===", flush=True)

        # Reset active opponent bindings at stage boundary so every match is pure within-stage
        for n in scale_list:
            active_opp_per_scale[n] = None
            block_idx_per_scale[n] = -1

        if st == 1 and int(stage1_bc_steps) > 0 and init_checkpoint is None:
            expert_follower = ScriptedFollowerPolicy(
                active_scripted_style,
                arena_half=battle_cfg.arena_half,
                attack_splash_radius=battle_cfg.attack_splash_radius,
                attack_splash_ratio=battle_cfg.attack_splash_ratio,
            )
            f_ds, f_diag = collect_follower_bc_dataset(
                envs, scale_list, pool, scripted_leader, expert_follower,
                rollout_steps=rollout_steps,
                rollouts_per_opp_block=rollouts_per_opp_block,
                ideal_broadcast=battle_cfg.ideal_broadcast,
                seed=seed * 19 + 53,
                blocks_per_scale=stage1_bc_blocks_per_scale,
                base_cfg=battle_cfg,
            )
            f_bc = trainer.train_follower_bc(f_ds, num_steps=int(stage1_bc_steps))
            print(
                f"[S1 Follower-BC] rows={f_diag['alive_rows']} | move_mse={f_bc['move_mse']:.4f} "
                f"| skill_acc={f_bc['skill_acc']*100:5.1f}% | comm_mse={f_bc['comm_mse']:.4f} "
                f"| std={f_bc['move_std_mean']:.2f}",
                flush=True,
            )
            # Brief Critic-only warmup on the BC-initialized Follower so Stage 1 iter 1 has calibrated advantages
            if int(stage1_critic_warmup_iters) > 0:
                anchors_only = [e for e in pool.entries if e.is_anchor]
                s1_rng = np.random.default_rng(seed * 23 + 7)
                for cw_i in range(int(stage1_critic_warmup_iters)):
                    sc_cw = weighted_schedule[cw_i % len(weighted_schedule)]
                    opp_cw = pool.materialize(
                        anchors_only[int(s1_rng.integers(0, len(anchors_only)))],
                        device=dev,
                        ideal_broadcast=battle_cfg.ideal_broadcast,
                        arena_half=sc_cw.arena_half,
                    )
                    cw_batch, _ = collect_on_policy_rollout(
                        envs[sc_cw], trainer, opp_cw,
                        rollout_steps=rollout_steps, leader_kind="scripted",
                        scripted_leader=scripted_leader_by_sc[sc_cw], seed=seed * 101 + cw_i, reset_env=True,
                    )
                    trainer.update_value_only(cw_batch)
            # Reset envs cleanly before Stage 1 PPO begins
            for s_idx, sc in enumerate(scale_list):
                envs[sc].reset(seed=seed * 100 + sc.num_followers * 13 + sc.num_squads + s_idx * 31, symmetric=True)
            ev_s1_bc = evaluate_canonical_team_score(
                JointTeamPolicy(
                    "s1_bc_init", "scripted", "learned",
                    follower_actor=trainer.follower_actor,
                    scripted_leader=scripted_leader,
                    ideal_broadcast=battle_cfg.ideal_broadcast,
                ),
                cfg=eval_cfg, scales=tuple(scale_list),
                games_per_anchor=eval_games_per_anchor, seed=2000, device=dev,
            )
            _record_best_if_improved(ev_s1_bc, 1, global_iter, 0, "scripted", active_scripted_style)
            history.append({
                "stage": 1,
                "stage_iter": 0,
                "iter": global_iter,
                "phase": "bc_init",
                "scale": _sc_key(scale_list[0]),
                "N": scale_list[0].num_followers,
                "M": scale_list[0].num_squads,
                "leader_kind": "scripted",
                "anchor_win_rate": float(ev_s1_bc["anchor_win_rate"]),
                "anchor_score_rate": float(ev_s1_bc["anchor_score_rate"]),
                "per_scale_win_rate": dict(ev_s1_bc["per_scale_win_rate"]),
                "per_scale_cmd_coverage": dict(ev_s1_bc.get("per_scale_cmd_coverage") or {}),
                "mean_hp_margin": float(ev_s1_bc["mean_hp_margin"]),
                "canonical_score": float(ev_s1_bc["score"]),
                "elo": float(learner_elo),
                "comm_attempt_rate": float(ev_s1_bc["mean_comm_attempt_rate"]),
                "cmd_coverage": float(ev_s1_bc["mean_cmd_coverage"]),
                "elapsed_s": float(time.time() - t0),
            })
            print(
                f"[S1   0/{n_iters} | BC-init] "
                f"AnchorWR={ev_s1_bc['anchor_win_rate']*100:5.1f}% | Margin={ev_s1_bc['mean_hp_margin']:+.3f} "
                f"| Score={ev_s1_bc['score']:.4f} | Comm={ev_s1_bc['mean_comm_attempt_rate']*100:4.1f}% "
                f"| Cov={ev_s1_bc['mean_cmd_coverage']*100:5.1f}%{_fmt_per_sc(ev_s1_bc)} | t={time.time()-t0:.1f}s",
                flush=True,
            )

        if st == 2 and not any(not e.is_anchor for e in pool.entries):
            pool.add_snapshot(
                "s1_end", trainer.follower_actor, leader_kind="scripted",
                leader_style=active_scripted_style,
                initial_elo=learner_elo, eval_signature=eval_sig,
            )

        freeze_iters = 0
        follower_lr_scaled = False
        if st == 3:
            # Register pre-Stage-3 team snapshot using its TRUE leader_kind/style
            ref_kind = "learned" if leader_already_initialized else "scripted"
            pool.add_snapshot(
                "s3_init_ref",
                trainer.follower_actor,
                leader_actor=trainer.leader_actor if ref_kind == "learned" else None,
                leader_kind=ref_kind,
                leader_style=active_scripted_style,
                initial_elo=learner_elo,
                eval_signature=eval_sig,
            )
            s2_ref_policy = pool.materialize(pool.entries[-1], device=dev, ideal_broadcast=battle_cfg.ideal_broadcast)

            trainer.leader_entropy_coef = float(stage3_leader_entropy_coef)
            bc_report: Dict[str, object] = {"ran": False}
            if int(stage3_bc_steps) > 0 and (force_stage3_bc or not leader_already_initialized):
                r1_steps = (int(stage3_bc_steps) + 1) // 2
                r2_steps = int(stage3_bc_steps) - r1_steps

                ds1, d1_info = collect_leader_bc_dataset(
                    envs, scale_list, trainer, pool, scripted_leader,
                    rollout_steps=rollout_steps,
                    rollouts_per_opp_block=rollouts_per_opp_block,
                    use_learned_leader=False,
                    ideal_broadcast=battle_cfg.ideal_broadcast,
                    seed=seed * 31 + 101,
                    blocks_per_scale=stage3_bc_blocks_per_scale,
                    base_cfg=battle_cfg,
                )
                bc_r1 = trainer.train_leader_bc(ds1, num_steps=r1_steps)
                bc_report = {"ran": True, "round1_data": d1_info, "round1_bc": bc_r1}
                print(
                    f"[S3 BC-R1] rows={d1_info['alive_rows']} (cmd={d1_info['cmd_rows']}, "
                    f"early={d1_info['early_rows']}, late={d1_info['late_rows']}) | "
                    f"move_mse={bc_r1['move_mse']:.4f} | wp_mse={bc_r1['wp_mse']:.4f} | "
                    f"std=({bc_r1['move_std_mean']:.2f},{bc_r1['wp_std_mean']:.2f})",
                    flush=True,
                )

                if r2_steps > 0:
                    ds2, d2_info = collect_leader_bc_dataset(
                        envs, scale_list, trainer, pool, scripted_leader,
                        rollout_steps=rollout_steps,
                        rollouts_per_opp_block=rollouts_per_opp_block,
                        use_learned_leader=True,
                        ideal_broadcast=battle_cfg.ideal_broadcast,
                        seed=seed * 31 + 202,
                        blocks_per_scale=stage3_bc_blocks_per_scale,
                        base_cfg=battle_cfg,
                    )
                    ds_agg = _concat_bc_datasets([ds1, ds2])
                    bc_r2 = trainer.train_leader_bc(ds_agg, num_steps=r2_steps)
                    bc_report["round2_data"] = d2_info
                    bc_report["round2_bc"] = bc_r2
                    print(
                        f"[S3 BC-R2 DAgger] rows={d2_info['alive_rows']} (cmd={d2_info['cmd_rows']}, "
                        f"early={d2_info['early_rows']}, late={d2_info['late_rows']}) | "
                        f"move_mse={bc_r2['move_mse']:.4f} | wp_mse={bc_r2['wp_mse']:.4f} | "
                        f"std=({bc_r2['move_std_mean']:.2f},{bc_r2['wp_std_mean']:.2f}) | "
                        f"sat=({bc_r2['move_sat_rate']*100:.1f}%,{bc_r2['wp_sat_rate']*100:.1f}%)",
                        flush=True,
                    )

            # Always recreate leader_opt fresh at stage3_leader_lr before Critic warmup & PPO
            trainer.reset_leader_optimizer(lr=stage3_leader_lr)

            # Phase 3b: Critic-only calibration (unclipped MSE, actors strictly untouched, no Elo writes)
            critic_report: Dict[str, object] = {"iters": 0}
            if int(stage3_critic_warmup_iters) > 0:
                # Collect ONE fixed held-out rollout & fixed multi-step return target per scale BEFORE warmup,
                # retaining ONLY the 7 critic input tensors + fixed target (released immediately after warmup!)
                def _run_critic_warmup() -> Dict[str, object]:
                    warm_opp_per_scale: Dict[ScenarioSpec, Optional[Tuple[object, JointTeamPolicy, int]]] = {s: None for s in scale_list}
                    frozen_pool = list(pool.entries)
                    warm_rng = np.random.default_rng(seed * 53 + 7)
                    heldout_probes: Dict[str, Tuple[torch.Tensor, ...]] = {}
                    probe_rng = np.random.default_rng(seed * 61 + 3)
                    for ps_idx, ps in enumerate(scale_list):
                        pn, pm = ps.num_followers, ps.num_squads
                        p_entry = pool.sample_entry_readonly(frozen_pool, probe_rng)
                        p_opp = pool.materialize(
                            p_entry, device=dev, ideal_broadcast=battle_cfg.ideal_broadcast, arena_half=ps.arena_half
                        )
                        p_batch, _ = collect_on_policy_rollout(
                            envs[ps], trainer, p_opp,
                            rollout_steps=rollout_steps,
                            leader_kind="learned",
                            scripted_leader=scripted_leader_by_sc[ps],
                            learner_team=0,
                            seed=(seed * 61 + 3) * 17 + pn * 13 + pm + ps_idx * 37,
                            reset_env=True,
                        )
                        p_adv, p_fixed_ret = compute_team_gae(
                            p_batch["rewards"], p_batch["values"], p_batch["next_values"],
                            p_batch["terminated"], p_batch["done"],
                            gamma=battle_cfg.gamma, gae_lambda=1.0,
                        )
                        T_p, E_p = p_fixed_ret.shape
                        N_p = T_p * E_p
                        heldout_probes[_sc_key(ps)] = (
                            p_batch["critic_self_entities"].reshape(N_p, *p_batch["critic_self_entities"].shape[2:]).detach(),
                            p_batch["critic_self_mask"].reshape(N_p, -1).detach(),
                            p_batch["critic_opp_entities"].reshape(N_p, *p_batch["critic_opp_entities"].shape[2:]).detach(),
                            p_batch["critic_opp_mask"].reshape(N_p, -1).detach(),
                            p_batch["critic_self_squads"].reshape(N_p, *p_batch["critic_self_squads"].shape[2:]).detach(),
                            p_batch["critic_self_squad_mask"].reshape(N_p, -1).detach(),
                            p_batch["critic_opp_squads"].reshape(N_p, *p_batch["critic_opp_squads"].shape[2:]).detach(),
                            p_batch["critic_opp_squad_mask"].reshape(N_p, -1).detach(),
                            p_batch["critic_global"].reshape(N_p, -1).detach(),
                            p_batch["critic_vantage_feats"].reshape(N_p, *p_batch["critic_vantage_feats"].shape[2:]).detach(),
                            p_batch["critic_vantage_mask"].reshape(N_p, -1).detach(),
                            p_fixed_ret.reshape(N_p).detach(),
                        )
                        del p_batch, p_adv, p_fixed_ret

                    @torch.no_grad()
                    def _eval_fixed_heldout_mse() -> Dict[str, float]:
                        out_mse: Dict[str, float] = {}
                        for pn_str, (s_ent, s_m, o_ent, o_m, s_sq, s_sqm, o_sq, o_sqm, g_feat, v_feat, v_m, p_ret_flat) in heldout_probes.items():
                            N_p = int(p_ret_flat.shape[0])
                            preds = []
                            for st_i in range(0, N_p, 512):
                                en_i = min(N_p, st_i + 512)
                                preds.append(
                                    trainer.value_net(
                                        s_ent[st_i:en_i], s_m[st_i:en_i], o_ent[st_i:en_i], o_m[st_i:en_i],
                                        s_sq[st_i:en_i], s_sqm[st_i:en_i], o_sq[st_i:en_i], o_sqm[st_i:en_i],
                                        g_feat[st_i:en_i], v_feat[st_i:en_i], v_m[st_i:en_i],
                                    )
                                )
                            pred_v = torch.cat(preds, dim=0)
                            out_mse[pn_str] = float(((pred_v - p_ret_flat) ** 2).mean().item())
                        return out_mse

                    heldout_before = _eval_fixed_heldout_mse()
                    mse_befores, mse_afters = [], []
                    warm_terms = 0.0
                    for w_i in range(int(stage3_critic_warmup_iters)):
                        w_s = weighted_schedule[w_i % len(weighted_schedule)]
                        w_bound = warm_opp_per_scale[w_s]
                        if w_bound is None or w_bound[2] >= rollouts_per_opp_block_by_sc[w_s]:
                            w_entry = pool.sample_entry_readonly(frozen_pool, warm_rng)
                            w_opp = pool.materialize(
                                w_entry, device=dev, ideal_broadcast=battle_cfg.ideal_broadcast, arena_half=w_s.arena_half
                            )
                            w_reset = True
                            w_used = 1
                        else:
                            w_entry, w_opp, w_prev = w_bound
                            w_reset = False
                            w_used = w_prev + 1
                        warm_opp_per_scale[w_s] = (w_entry, w_opp, w_used)

                        w_batch, _ = collect_on_policy_rollout(
                            envs[w_s], trainer, w_opp,
                            rollout_steps=rollout_steps,
                            leader_kind="learned",
                            scripted_leader=scripted_leader_by_sc[w_s],
                            learner_team=0,
                            seed=seed * 7000 + w_i,
                            reset_env=w_reset,
                        )
                        c_st = trainer.update_value_only(w_batch, clip_value=False)
                        mse_befores.append(c_st["mse_before"])
                        mse_afters.append(c_st["mse_after"])
                        warm_terms += c_st["terminals"]

                    heldout_after = _eval_fixed_heldout_mse()
                    heldout_probes.clear()
                    return {
                        "iters": int(stage3_critic_warmup_iters),
                        "train_mse_before_mean": float(np.mean(mse_befores)),
                        "train_mse_after_mean": float(np.mean(mse_afters)),
                        "heldout_mse_before_by_scale": heldout_before,
                        "heldout_mse_after_by_scale": heldout_after,
                        "heldout_mse_before_mean": float(np.mean(list(heldout_before.values()))),
                        "heldout_mse_after_mean": float(np.mean(list(heldout_after.values()))),
                        "terminals": float(warm_terms),
                    }

                critic_report = _run_critic_warmup()
                print(
                    f"[S3 Critic-Warmup] iters={critic_report['iters']} | "
                    f"heldout_mse: {critic_report['heldout_mse_before_mean']:.4f} -> {critic_report['heldout_mse_after_mean']:.4f} | "
                    f"by_scale_after={critic_report['heldout_mse_after_by_scale']} | terminals={int(critic_report['terminals'])}",
                    flush=True,
                )

            # Reset persistent opponent bindings cleanly before Stage 3 PPO iter 1
            for n in scale_list:
                active_opp_per_scale[n] = None
                block_idx_per_scale[n] = -1

            freeze_iters = (
                n_iters // 2
                if stage3_freeze_follower_iters is None
                else max(0, min(n_iters, int(stage3_freeze_follower_iters)))
            )

            # Post-BC / post-warmup baseline evaluation (stage=3, stage_iter=0)
            bc_policy = JointTeamPolicy(
                policy_id="s3_bc_init",
                leader_kind="learned",
                follower_kind="learned",
                leader_actor=trainer.leader_actor,
                follower_actor=trainer.follower_actor,
                ideal_broadcast=battle_cfg.ideal_broadcast,
            )
            ev0 = evaluate_canonical_team_score(
                bc_policy,
                cfg=eval_cfg,
                scales=tuple(scale_list),
                games_per_anchor=eval_games_per_anchor,
                seed=2000,
                device=dev,
            )
            rec0 = {
                "stage": 3,
                "stage_iter": 0,
                "iter": global_iter,
                "phase": "bc_init",
                "N": scale_list[0].num_followers,
                "M": scale_list[0].num_squads,
                "scale": _sc_key(scale_list[0]),
                "leader_kind": "learned",
                "elo": float(learner_elo),
                "anchor_win_rate": float(ev0["anchor_win_rate"]),
                "anchor_score_rate": float(ev0["anchor_score_rate"]),
                "per_scale_win_rate": dict(ev0["per_scale_win_rate"]),
                "per_scale_cmd_coverage": dict(ev0.get("per_scale_cmd_coverage") or {}),
                "canonical_score": float(ev0["score"]),
                "mean_hp_margin": float(ev0["mean_hp_margin"]),
                "comm_attempt_rate": float(ev0["mean_comm_attempt_rate"]),
                "cmd_coverage": float(ev0["mean_cmd_coverage"]),
                "rollout_wr": None,
                "follower_ppo_calls": 0,
                "follower_updates": 0,
                "follower_opt_steps": 0,
                "follower_kl": None,
                "follower_early_stop_rate": None,
                "leader_ppo_calls": 0,
                "leader_updates": 0,
                "leader_opt_steps": 0,
                "leader_move_kl": None,
                "leader_wp_kl": None,
                "leader_early_stop_rate": None,
                "elapsed_sec": float(time.time() - t0),
            }
            history.append(rec0)
            _record_best_if_improved(ev0, 3, global_iter, 0, "learned", active_scripted_style)
            print(
                f"[S3   0/{n_iters} | BC-init] "
                f"AnchorWR={rec0['anchor_win_rate']*100:5.1f}% | Margin={rec0['mean_hp_margin']:+.3f} | "
                f"Score={rec0['canonical_score']:.4f} | Comm={rec0['comm_attempt_rate']*100:4.1f}% | "
                f"Cov={rec0['cmd_coverage']*100:5.1f}%{_fmt_per_sc(ev0)} | freeze={freeze_iters}/{n_iters} | t={rec0['elapsed_sec']:.1f}s",
                flush=True,
            )
            stage3_prep_info = {
                "bc": bc_report,
                "critic_warmup": critic_report,
                "freeze_follower_iters": int(freeze_iters),
                "post_bc_eval": {
                    "anchor_win_rate": float(ev0["anchor_win_rate"]),
                    "per_scale_win_rate": dict(ev0["per_scale_win_rate"]),
                    "per_scale_cmd_coverage": dict(ev0.get("per_scale_cmd_coverage") or {}),
                    "mean_hp_margin": float(ev0["mean_hp_margin"]),
                    "canonical_score": float(ev0["score"]),
                },
            }
            # If stage3_iters == 0, still atomically overwrite stage3_model.pt so reused out_dir never keeps stale files
            if n_iters == 0:
                save_stage_checkpoint(
                    str(out_root / "stage3_model.pt"),
                    trainer.follower_actor,
                    leader_actor=trainer.leader_actor,
                    leader_kind="learned",
                    leader_style=active_scripted_style,
                    score=float(ev0["score"]),
                    eval_signature=str(ev0["eval_signature"]),
                    base_protocol_signature=base_sig,
                    metrics=rec0,
                    max_cache_age=battle_cfg.max_cache_age,
                    min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
                    scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
                )

        # Per-eval-window PPO diagnostic accumulators:
        # separates ppo_calls (attempts), updates (calls with >=1 opt step), total opt_steps, and KL/early_stop
        win_f_kls: List[float] = []
        win_f_es: List[float] = []
        win_f_opt_steps: List[int] = []
        win_l_move_kls: List[float] = []
        win_l_wp_kls: List[float] = []
        win_l_es: List[float] = []
        win_l_opt_steps: List[int] = []

        for local_i in range(1, n_iters + 1):
            global_iter += 1
            if st < 3:
                n_cur = weighted_schedule[(global_iter - 1) % len(weighted_schedule)]
                phase_tag = f"s{st}"
            elif local_i <= freeze_iters:
                n_cur = weighted_schedule[(local_i - 1) % len(weighted_schedule)]
                phase_tag = "leader_only"
            else:
                if not follower_lr_scaled:
                    trainer.set_follower_lr_scale(stage3_follower_lr_scale)
                    follower_lr_scaled = True
                joint_i = local_i - freeze_iters
                n_cur = weighted_schedule[((joint_i - 1) // 2) % len(weighted_schedule)]
                phase_tag = "joint"

            env = envs[n_cur]
            learner_team = 0

            # Bind one opponent per scenario for a full match block (rollouts_per_opp_block_by_sc); reset cleanly on switch
            bound = active_opp_per_scale[n_cur]
            if bound is None or bound[2] >= rollouts_per_opp_block_by_sc[n_cur]:
                block_idx_per_scale[n_cur] += 1
                if st == 1:
                    anchors = [e for e in pool.entries if e.is_anchor]
                    anchor_idx = (block_idx_per_scale[n_cur] + scale_idx_map[n_cur]) % len(anchors)
                    opp_entry = anchors[anchor_idx]
                    opp_policy = pool.materialize(
                        opp_entry, device=dev, ideal_broadcast=battle_cfg.ideal_broadcast, arena_half=n_cur.arena_half
                    )
                else:
                    opp_entry, opp_policy = pool.sample_opponent(
                        device=dev, ideal_broadcast=battle_cfg.ideal_broadcast, arena_half=n_cur.arena_half
                    )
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
                    scripted_leader=scripted_leader_by_sc[n_cur],
                    learner_team=learner_team,
                    seed=seed * 10000 + global_iter,
                    reset_env=reset_now,
                )
                ustats = trainer.update_follower(batch)
                lstats = None
            else:
                if local_i <= freeze_iters:
                    update_leader_turn = True
                else:
                    # Horizon-unbiased alternation: parity flips across consecutive opponent blocks so
                    # Leader and Follower each cover block-start and block-tail states equally on every scale!
                    pos_in_block = used_count - 1
                    update_leader_turn = ((block_idx_per_scale[n_cur] + pos_in_block) % 2 == 0)

                batch, rstats = collect_on_policy_rollout(
                    env, trainer, opp_policy,
                    rollout_steps=rollout_steps,
                    leader_kind="learned",
                    scripted_leader=scripted_leader_by_sc[n_cur],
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

            if ustats is not None:
                win_f_kls.append(float(ustats["approx_kl"]))
                win_f_es.append(float(ustats["early_stopped"]))
                win_f_opt_steps.append(int(ustats.get("opt_steps", 0.0)))
            if lstats is not None:
                win_l_move_kls.append(float(lstats["move_kl"]))
                win_l_wp_kls.append(float(lstats["wp_kl"]))
                win_l_es.append(float(lstats["early_stopped"]))
                win_l_opt_steps.append(int(lstats.get("opt_steps", 0.0)))

            if rstats["episodes"] > 0:
                learner_elo = pool.record_result(
                    opp_entry, rstats["wins"] + 0.5 * rstats["draws"], int(rstats["episodes"]), learner_elo
                )

            # Periodic anchor evaluation FIRST, then quality-gated PFSP snapshot admission & best tracking
            is_eval_step = (local_i == n_iters) or (local_i % max(1, eval_interval) == 0)
            if is_eval_step:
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
                    cfg=eval_cfg,
                    scales=tuple(scale_list),
                    games_per_anchor=eval_games_per_anchor,
                    seed=2000,
                    device=dev,
                )
                rec = {
                    "stage": st,
                    "stage_iter": local_i,
                    "iter": global_iter,
                    "phase": phase_tag,
                    "N": int(n_cur.num_followers),
                    "M": int(n_cur.num_squads),
                    "arena_half": float(n_cur.arena_half),
                    "scale": _sc_key(n_cur),
                    "leader_kind": leader_kind,
                    "elo": float(learner_elo),
                    "anchor_win_rate": float(ev["anchor_win_rate"]),
                    "anchor_score_rate": float(ev["anchor_score_rate"]),
                    "per_scale_win_rate": dict(ev["per_scale_win_rate"]),
                    "per_scale_cmd_coverage": dict(ev.get("per_scale_cmd_coverage") or {}),
                    "canonical_score": float(ev["score"]),
                    "mean_hp_margin": float(ev["mean_hp_margin"]),
                    "comm_attempt_rate": float(ev["mean_comm_attempt_rate"]),
                    "cmd_coverage": float(ev["mean_cmd_coverage"]),
                    "rollout_wr": float(rstats["score_rate"]),
                    "follower_ppo_calls": int(len(win_f_kls)),
                    "follower_updates": int(sum(1 for s in win_f_opt_steps if s > 0)),
                    "follower_opt_steps": int(sum(win_f_opt_steps)),
                    "follower_kl": float(np.mean(win_f_kls)) if win_f_kls else None,
                    "follower_early_stop_rate": float(np.mean(win_f_es)) if win_f_es else None,
                    "leader_ppo_calls": int(len(win_l_move_kls)),
                    "leader_updates": int(sum(1 for s in win_l_opt_steps if s > 0)),
                    "leader_opt_steps": int(sum(win_l_opt_steps)),
                    "leader_move_kl": float(np.mean(win_l_move_kls)) if win_l_move_kls else None,
                    "leader_wp_kl": float(np.mean(win_l_wp_kls)) if win_l_wp_kls else None,
                    "leader_early_stop_rate": float(np.mean(win_l_es)) if win_l_es else None,
                    "rollout_ttl_ally_stats": rstats.get("leader_ttl_ally_stats"),
                    "rollout_ttl_enemy_stats": rstats.get("leader_ttl_enemy_stats"),
                    "rollout_relayed_age_p50": rstats.get("relayed_age_p50"),
                    "rollout_relayed_age_p90": rstats.get("relayed_age_p90"),
                    "rollout_relayed_slot_count": int(rstats.get("relayed_slot_count", 0)),
                    "elapsed_sec": float(time.time() - t0),
                }
                win_f_kls.clear()
                win_f_es.clear()
                win_f_opt_steps.clear()
                win_l_move_kls.clear()
                win_l_wp_kls.clear()
                win_l_es.clear()
                win_l_opt_steps.clear()

                history.append(rec)
                print(
                    f"[S{st} {local_i:3d}/{n_iters} | {phase_tag:11s} | {_sc_key(n_cur):>4s}] "
                    f"AnchorWR={rec['anchor_win_rate']*100:5.1f}% | Margin={rec['mean_hp_margin']:+.3f} | "
                    f"Score={rec['canonical_score']:.4f} | Elo={rec['elo']:6.1f} | "
                    f"Comm={rec['comm_attempt_rate']*100:4.1f}% | Cov={rec['cmd_coverage']*100:5.1f}%{_fmt_per_sc(ev)} | t={rec['elapsed_sec']:.1f}s",
                    flush=True,
                )

                _record_best_if_improved(ev, st, global_iter, local_i, leader_kind, active_scripted_style)

                # Admit periodic PFSP snapshot AFTER evaluation (Stage 3 gated per-scale to avoid pool collapse)
                if st in (2, 3) and (local_i % max(1, eval_interval) == 0):
                    admit_snapshot = True
                    if st == 3:
                        per_scale_ok = all(float(wr) >= 0.5 for wr in ev["per_scale_win_rate"].values())
                        admit_snapshot = per_scale_ok and (float(ev["anchor_win_rate"]) >= 0.6)
                    if admit_snapshot:
                        pool.add_snapshot(
                            f"s{st}_i{local_i}",
                            trainer.follower_actor,
                            leader_actor=trainer.leader_actor if leader_kind == "learned" else None,
                            leader_kind=leader_kind,
                            leader_style=active_scripted_style,
                            initial_elo=learner_elo,
                            eval_signature=eval_sig,
                        )

                # Unconditionally and atomically save true stage-end weights to out_root
                if local_i == n_iters:
                    stage_ckpt = out_root / f"stage{st}_model.pt"
                    save_stage_checkpoint(
                        str(stage_ckpt),
                        trainer.follower_actor,
                        leader_actor=trainer.leader_actor if leader_kind == "learned" else None,
                        leader_kind=leader_kind,
                        leader_style=active_scripted_style,
                        score=float(ev["score"]),
                        eval_signature=str(ev["eval_signature"]),
                        base_protocol_signature=base_sig,
                        metrics=rec,
                        max_cache_age=battle_cfg.max_cache_age,
                        min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
                        scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
                    )

    # Always preserve Stage 3's own peak checkpoint and H2H comparison (even if Stage 2 won overall canonical)
    if s3_best_follower_state is not None and s3_best_leader_state is not None:
        trainer.follower_actor.load_state_dict(s3_best_follower_state, strict=True)
        trainer.leader_actor.load_state_dict(s3_best_leader_state, strict=True)
        ev_s3 = s3_best_info["eval"]
        save_stage_checkpoint(
            str(out_root / "stage3_best_model.pt"),
            trainer.follower_actor,
            leader_actor=trainer.leader_actor,
            leader_kind="learned",
            leader_style=active_scripted_style,
            score=float(ev_s3["score"]),
            eval_signature=str(ev_s3["eval_signature"]),
            base_protocol_signature=base_sig,
            metrics={
                "anchor_win_rate": float(ev_s3["anchor_win_rate"]),
                "mean_hp_margin": float(ev_s3["mean_hp_margin"]),
                "best_stage": 3,
                "best_iter": int(s3_best_info["iter"]),
                "best_stage_iter": int(s3_best_info["stage_iter"]),
            },
            max_cache_age=battle_cfg.max_cache_age,
            min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
            scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
        )
        if s2_ref_policy is not None:
            s3_best_pol = JointTeamPolicy(
                policy_id="stage3_best",
                leader_kind="learned",
                follower_kind="learned",
                leader_actor=trainer.leader_actor,
                follower_actor=trainer.follower_actor,
                ideal_broadcast=battle_cfg.ideal_broadcast,
            )
            h2h_by_scale = {}
            for s_idx, sc in enumerate(scale_list):
                sc_eval_cfg = sc.config_for(eval_cfg)
                res_h2h = evaluate_matchup(
                    s3_best_pol.for_arena_half(sc_eval_cfg.arena_half),
                    s2_ref_policy.for_arena_half(sc_eval_cfg.arena_half),
                    num_followers=sc.num_followers,
                    num_squads=sc.num_squads,
                    num_games=max(2, eval_games_per_anchor),
                    cfg=sc_eval_cfg,
                    device=dev,
                    seed=2900 + 31 * s_idx,
                    deterministic=True,
                    swap_sides=True,
                )
                h2h_by_scale[_sc_key(sc)] = {
                    "N": int(sc.num_followers),
                    "M": int(sc.num_squads),
                    "arena_half": float(sc.arena_half),
                    "max_steps": int(sc.max_steps),
                    "win_rate": float(res_h2h["win_rate"]),
                    "score_rate": float(res_h2h["score_rate"]),
                    "ko_win_rate": float(res_h2h["ko_win_rate"]),
                    "mean_hp_margin": float(res_h2h["mean_hp_margin"]),
                    "games": int(res_h2h["games"]),
                }
            stage3_vs_ref = h2h_by_scale
            print(f"Stage 3 Peak vs Pre-Stage-3 Ref H2H: {stage3_vs_ref}", flush=True)

    # === Stage 4: Multi-Generation Main + Exploiter League Self-Play ===
    if 4 in stages_to_run:
        # Allocate collision-free cross-run generation numbers so consecutive runs on the same pool_dir never collide!
        base_gen = max((int(e.generation) for e in pool.entries if not e.is_anchor), default=-1) + 1
        print(
            f"\n=== Stage 4 (Main + Exploiter League) | {league_generations} gens "
            f"(gen_start={base_gen}, exploiter={exploiter_iters}, main={league_main_iters}, pool={effective_pool_dir}) ===",
            flush=True,
        )
        # Ensure Stage 4 starts strictly from learned-leader Stage 3 peak (or learned init_checkpoint)
        if s3_best_follower_state is not None and s3_best_leader_state is not None:
            trainer.follower_actor.load_state_dict(s3_best_follower_state, strict=True)
            trainer.leader_actor.load_state_dict(s3_best_leader_state, strict=True)

        # Archive pre-Stage-4 learned Main (gen{base_gen}_main) into pool and persistent effective_pool_dir
        gen0_id = f"gen{base_gen}_main"
        ev_gen0 = evaluate_canonical_team_score(
            JointTeamPolicy(
                gen0_id, "learned", "learned",
                leader_actor=trainer.leader_actor, follower_actor=trainer.follower_actor,
                ideal_broadcast=battle_cfg.ideal_broadcast,
            ),
            cfg=eval_cfg, scales=tuple(scale_list),
            games_per_anchor=eval_games_per_anchor, seed=2000, device=dev,
        )
        gen0_sha = ""
        if effective_pool_dir:
            g0_rec = save_league_pool_entry(
                effective_pool_dir, gen0_id, trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                leader_style=active_scripted_style, role="main_snapshot", generation=base_gen,
                elo=learner_elo, anchor_win_rate=float(ev_gen0["anchor_win_rate"]),
                score=float(ev_gen0["score"]), eval_signature=str(ev_gen0["eval_signature"]),
                base_protocol_signature=base_sig,
                max_cache_age=battle_cfg.max_cache_age,
                min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
                scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
            )
            gen0_sha = str(g0_rec["sha256"])
        current_main_id = pool.add_snapshot(
            gen0_id, trainer.follower_actor,
            leader_actor=trainer.leader_actor, leader_kind="learned",
            leader_style=active_scripted_style, initial_elo=learner_elo,
            eval_signature=str(ev_gen0["eval_signature"]),
            role="main_snapshot", generation=base_gen, sha256=gen0_sha, pinned=True,
        )

        # Ensure Main uses stabilized Stage 3/4 learning rates (fresh leader Adam)
        trainer.leader_entropy_coef = float(stage3_leader_entropy_coef)
        trainer.reset_leader_optimizer(lr=float(stage3_leader_lr))
        trainer.set_follower_lr_scale(float(stage3_follower_lr_scale))

        gen_reports: List[dict] = []
        s4_best_f = {k: v.detach().cpu().clone() for k, v in trainer.follower_actor.state_dict().items()}
        s4_best_l = {k: v.detach().cpu().clone() for k, v in trainer.leader_actor.state_dict().items()}
        s4_best_ev = ev_gen0

        for rel_gen in range(1, int(league_generations) + 1):
            gen_num = base_gen + rel_gen
            print(f"\n--- League Generation {rel_gen}/{league_generations} (global gen={gen_num}) ---", flush=True)
            # Freeze full trainer snapshot (actors + critic + all 3 optimizers) before Exploiter & Main phases
            main_ref_snap = _snapshot_full_trainer_state(trainer)
            main_ref_f = main_ref_snap["follower_actor"]
            main_ref_l = main_ref_snap["leader_actor"]
            with torch.device("meta"):
                _mf = FollowerHybridActor(hidden_dim=battle_cfg.hidden_dim, num_heads=battle_cfg.num_heads, init_weights=False)
                _ml = LeaderActor(
                    hidden_dim=battle_cfg.hidden_dim,
                    num_heads=battle_cfg.num_heads,
                    max_cache_age=battle_cfg.max_cache_age,
                    min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
                    scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
                    init_weights=False,
                )
            ref_f_mod = _mf.to_empty(device="cpu")
            ref_l_mod = _ml.to_empty(device="cpu")
            ref_f_mod.load_state_dict(main_ref_f, strict=True)
            ref_l_mod.load_state_dict(main_ref_l, strict=True)
            ref_f_mod = ref_f_mod.to(dev).eval()
            ref_l_mod = ref_l_mod.to(dev).eval()
            main_ref_pol = JointTeamPolicy(
                policy_id=f"main_gen{gen_num - 1}_ref",
                leader_kind="learned", follower_kind="learned",
                leader_actor=ref_l_mod, follower_actor=ref_f_mod,
                ideal_broadcast=battle_cfg.ideal_broadcast,
            )

            # Phase 4A: Train Exploiter g targeting frozen main_ref_pol (per-scale 4:1 = 80/20 block mix + full stats)
            exp_trainer = TeamMAPPOTrainer(battle_cfg, device=dev)
            exp_trainer.follower_actor.load_state_dict(main_ref_f, strict=True)
            exp_trainer.leader_actor.load_state_dict(main_ref_l, strict=True)
            exp_trainer.leader_entropy_coef = float(stage3_leader_entropy_coef)
            exp_trainer.reset_leader_optimizer(lr=float(stage3_leader_lr))
            exp_trainer.set_follower_lr_scale(float(stage3_follower_lr_scale))

            # Brief Exploiter Critic-only warmup against frozen Main (actors untouched)
            for cw_i in range(int(exploiter_critic_warmup_iters)):
                sc_cw = weighted_schedule[cw_i % len(weighted_schedule)]
                cw_b, _ = collect_on_policy_rollout(
                    envs[sc_cw], exp_trainer, main_ref_pol,
                    rollout_steps=rollout_steps, leader_kind="learned",
                    scripted_leader=scripted_leader_by_sc[sc_cw], seed=seed * 8000 + gen_num * 100 + cw_i, reset_env=True,
                )
                exp_trainer.update_value_only(cw_b, clip_value=False)

            exp_anchors = [e for e in pool.entries if e.is_anchor]
            exp_bound: Dict[ScenarioSpec, Optional[Tuple[str, JointTeamPolicy, int, bool]]] = {s: None for s in scale_list}
            exp_block_idx: Dict[ScenarioSpec, int] = {s: -1 for s in scale_list}
            exp_scale_stats: Dict[str, dict] = {
                _sc_key(sc): {
                    "N": int(sc.num_followers),
                    "M": int(sc.num_squads),
                    "arena_half": float(sc.arena_half),
                    "max_steps": int(sc.max_steps),
                    "main_blocks": 0,
                    "anchor_blocks": 0,
                    "main_steps": 0,
                    "anchor_steps": 0,
                    "main_episodes": 0,
                    "anchor_episodes": 0,
                    "episodes": 0,
                    "main_truncated_tail_steps": 0,
                    "anchor_truncated_tail_steps": 0,
                    "truncated_tail_steps": 0,
                }
                for sc in scale_list
            }

            exp_ttl_ally_chunks: List[np.ndarray] = []
            exp_ttl_enemy_chunks: List[np.ndarray] = []
            exp_relayed_age_chunks: List[np.ndarray] = []
            for e_i in range(1, int(exploiter_iters) + 1):
                s_cur = weighted_schedule[((e_i - 1) // 2) % len(weighted_schedule)]
                st_cur = exp_scale_stats[_sc_key(s_cur)]
                eb = exp_bound[s_cur]
                if eb is None or eb[2] >= rollouts_per_opp_block_by_sc[s_cur]:
                    if eb is not None:
                        tail_delta = int(envs[s_cur].step_count.sum().item())
                        st_cur["truncated_tail_steps"] += tail_delta
                        if eb[3]:
                            st_cur["main_truncated_tail_steps"] += tail_delta
                        else:
                            st_cur["anchor_truncated_tail_steps"] += tail_delta
                    exp_block_idx[s_cur] += 1
                    # Per-scale 5-block 80/20 cycle: blocks 0,1,3,4=Main, block 2=Anchor
                    # (guarantees exact 4:1 over full 5-block cycles AND non-zero Anchor exposure on default 20-iter runs!)
                    is_main_block = ((exp_block_idx[s_cur] % 5) != 2)
                    if is_main_block:
                        opp_tag, opp_pol = "main_ref", main_ref_pol
                        st_cur["main_blocks"] += 1
                    else:
                        a_entry = exp_anchors[st_cur["anchor_blocks"] % len(exp_anchors)]
                        opp_tag = a_entry.policy_id
                        opp_pol = pool.materialize(
                            a_entry, device=dev, ideal_broadcast=battle_cfg.ideal_broadcast, arena_half=s_cur.arena_half
                        )
                        st_cur["anchor_blocks"] += 1
                    e_reset, e_used = True, 1
                else:
                    opp_tag, opp_pol, prev_u, is_main_block = eb
                    e_reset, e_used = False, prev_u + 1
                exp_bound[s_cur] = (opp_tag, opp_pol, e_used, is_main_block)

                e_batch, e_rstats = collect_on_policy_rollout(
                    envs[s_cur], exp_trainer, opp_pol,
                    rollout_steps=rollout_steps, leader_kind="learned",
                    scripted_leader=scripted_leader_by_sc[s_cur], seed=seed * 9000 + gen_num * 500 + e_i, reset_env=e_reset,
                    return_ttl_raw=True,
                )
                if e_rstats.get("_raw_ttl_ally") is not None:
                    exp_ttl_ally_chunks.append(e_rstats["_raw_ttl_ally"])
                if e_rstats.get("_raw_ttl_enemy") is not None:
                    exp_ttl_enemy_chunks.append(e_rstats["_raw_ttl_enemy"])
                if e_rstats.get("_raw_relayed_ages") is not None:
                    exp_relayed_age_chunks.append(e_rstats["_raw_relayed_ages"])
                step_count_delta = int(rollout_steps * num_envs)
                ep_delta = int(e_rstats["episodes"])
                st_cur["episodes"] += ep_delta
                if is_main_block:
                    st_cur["main_steps"] += step_count_delta
                    st_cur["main_episodes"] += ep_delta
                else:
                    st_cur["anchor_steps"] += step_count_delta
                    st_cur["anchor_episodes"] += ep_delta
                if ((exp_block_idx[s_cur] + (e_used - 1)) % 2 == 0):
                    exp_trainer.update_leader(e_batch)
                else:
                    exp_trainer.update_follower(e_batch)

            # Settle unfinished prefix steps at end of Phase 4A across all scales (attributed to Main vs Anchor)
            for s_end in scale_list:
                eb_end = exp_bound[s_end]
                if eb_end is not None:
                    tail_end = int(envs[s_end].step_count.sum().item())
                    sk_end = _sc_key(s_end)
                    exp_scale_stats[sk_end]["truncated_tail_steps"] += tail_end
                    if eb_end[3]:
                        exp_scale_stats[sk_end]["main_truncated_tail_steps"] += tail_end
                    else:
                        exp_scale_stats[sk_end]["anchor_truncated_tail_steps"] += tail_end

            exp_main_blocks = sum(v["main_blocks"] for v in exp_scale_stats.values())
            exp_anchor_blocks = sum(v["anchor_blocks"] for v in exp_scale_stats.values())
            exp_episodes = sum(v["episodes"] for v in exp_scale_stats.values())
            exp_trunc_tail_steps = sum(v["truncated_tail_steps"] for v in exp_scale_stats.values())

            # Evaluate Exploiter vs Main_ref (H2H) AND vs Scripted Anchors (strict admission gate!)
            exp_entry_id = f"gen{gen_num}_exploiter"
            exp_pol = JointTeamPolicy(
                policy_id=exp_entry_id,
                leader_kind="learned", follower_kind="learned",
                leader_actor=exp_trainer.leader_actor, follower_actor=exp_trainer.follower_actor,
                ideal_broadcast=battle_cfg.ideal_broadcast,
            )
            exp_anchor_ev = evaluate_canonical_team_score(
                exp_pol, cfg=eval_cfg, scales=tuple(scale_list),
                games_per_anchor=eval_games_per_anchor, seed=2000, device=dev,
            )
            exp_h2h_srs, exp_h2h_wrs, exp_h2h_mgs = [], [], []
            for s_idx, sc in enumerate(scale_list):
                sc_eval_cfg = sc.config_for(eval_cfg)
                rh = evaluate_matchup(
                    exp_pol, main_ref_pol,
                    num_followers=sc.num_followers, num_squads=sc.num_squads, num_games=max(2, league_eval_games),
                    cfg=sc_eval_cfg, device=dev, seed=3100 + gen_num * 100 + 19 * s_idx,
                    deterministic=True, swap_sides=True,
                )
                exp_h2h_srs.append(float(rh["score_rate"]))
                exp_h2h_wrs.append(float(rh["win_rate"]))
                exp_h2h_mgs.append(float(rh["mean_hp_margin"]))
            exp_h2h_sr = float(np.mean(exp_h2h_srs))
            exp_h2h_wr = float(np.mean(exp_h2h_wrs))
            exp_h2h_mg = float(np.mean(exp_h2h_mgs))
            exp_awr = float(exp_anchor_ev["anchor_win_rate"])
            exp_admitted = (exp_h2h_sr >= float(exploiter_min_h2h)) and (exp_awr >= float(exploiter_min_anchor))
            print(
                f"[S4 Gen {gen_num} Exploiter] H2H_vs_Main={exp_h2h_sr*100:5.1f}% (WR={exp_h2h_wr*100:5.1f}%, "
                f"Margin={exp_h2h_mg:+.3f}) | AnchorWR={exp_awr*100:5.1f}% | "
                f"blocks={exp_main_blocks}M/{exp_anchor_blocks}A | ep={exp_episodes} | admitted={exp_admitted}",
                flush=True,
            )

            exp_sha = ""
            active_exp_id = ""
            if exp_admitted:
                if effective_pool_dir:
                    exp_rec = save_league_pool_entry(
                        effective_pool_dir, exp_entry_id, exp_trainer.follower_actor,
                        leader_actor=exp_trainer.leader_actor, leader_kind="learned",
                        leader_style=active_scripted_style, role="exploiter", generation=gen_num,
                        elo=learner_elo + 50.0 * (exp_h2h_sr - 0.5),
                        anchor_win_rate=exp_awr, league_score_rate=exp_h2h_sr,
                        score=float(exp_anchor_ev["score"]),
                        eval_signature=str(exp_anchor_ev["eval_signature"]),
                        base_protocol_signature=base_sig,
                        max_cache_age=battle_cfg.max_cache_age,
                        min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
                        scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
                    )
                    exp_sha = str(exp_rec["sha256"])
                active_exp_id = pool.add_snapshot(
                    exp_entry_id, exp_trainer.follower_actor,
                    leader_actor=exp_trainer.leader_actor, leader_kind="learned",
                    leader_style=active_scripted_style,
                    initial_elo=learner_elo + 50.0 * (exp_h2h_sr - 0.5),
                    eval_signature=str(exp_anchor_ev["eval_signature"]),
                    role="exploiter", generation=gen_num, sha256=exp_sha, pinned=True,
                )

            # Phase 4B: Freeze immutable Eval Panel g (guaranteeing current-gen Exploiter & current Main seats!)
            prio_panel_ids = (active_exp_id, current_main_id) if (exp_admitted and active_exp_id) else (current_main_id,)
            eval_panel_g = _build_frozen_eval_panel(
                pool, device=dev, ideal_broadcast=battle_cfg.ideal_broadcast,
                max_panel=6, priority_ids=prio_panel_ids,
            )
            ev_gen_base = evaluate_canonical_team_score(
                main_ref_pol, cfg=eval_cfg, scales=tuple(scale_list),
                games_per_anchor=eval_games_per_anchor, seed=2000, device=dev,
                league_opponents=eval_panel_g, league_games_per_opp=max(2, league_eval_games),
            )
            gen_best_snap = main_ref_snap
            gen_best_ev = ev_gen_base
            gen_best_iter = 0
            gen_improved = False
            print(
                f"[S4 Gen {gen_num} Main 0/{league_main_iters} | baseline] "
                f"AnchorWR={ev_gen_base['anchor_win_rate']*100:5.1f}% | "
                f"LeagueSR={(ev_gen_base['league_score_rate'] or 0.0)*100:5.1f}% | "
                f"Score={ev_gen_base['score']:.4f} | panel={len(eval_panel_g)}{_fmt_per_sc(ev_gen_base)}",
                flush=True,
            )

            # Counter-train Main against enriched PFSP pool (guaranteed direct exposure to current-gen Exploiter!)
            for n in scale_list:
                active_opp_per_scale[n] = None
                block_idx_per_scale[n] = -1

            prio_exp_id = active_exp_id if (exp_admitted and active_exp_id) else None
            prio_exp_prob = min(0.25, float(league_min_exploiter_prob)) if exp_admitted else 0.0

            for m_i in range(1, int(league_main_iters) + 1):
                global_iter += 1
                n_cur = weighted_schedule[((m_i - 1) // 2) % len(weighted_schedule)]
                env = envs[n_cur]
                bound = active_opp_per_scale[n_cur]
                if bound is None or bound[2] >= rollouts_per_opp_block_by_sc[n_cur]:
                    opp_entry, opp_policy = pool.sample_opponent(
                        device=dev, ideal_broadcast=battle_cfg.ideal_broadcast,
                        min_exploiter_prob=float(league_min_exploiter_prob),
                        priority_entry_id=prio_exp_id,
                        priority_prob=prio_exp_prob,
                        arena_half=n_cur.arena_half,
                    )
                    reset_now, used_count = True, 1
                    block_idx_per_scale[n_cur] += 1
                else:
                    opp_entry, opp_policy, prev_used = bound
                    reset_now, used_count = False, prev_used + 1
                active_opp_per_scale[n_cur] = (opp_entry, opp_policy, used_count)

                m_batch, m_rstats = collect_on_policy_rollout(
                    env, trainer, opp_policy,
                    rollout_steps=rollout_steps, leader_kind="learned",
                    scripted_leader=scripted_leader_by_sc[n_cur], seed=seed * 12000 + gen_num * 1000 + m_i,
                    reset_env=reset_now,
                )
                if ((block_idx_per_scale[n_cur] + (used_count - 1)) % 2 == 0):
                    trainer.update_leader(m_batch)
                else:
                    trainer.update_follower(m_batch)

                if m_rstats["episodes"] > 0:
                    learner_elo = pool.record_result(
                        opp_entry, m_rstats["wins"] + 0.5 * m_rstats["draws"], int(m_rstats["episodes"]), learner_elo
                    )

                is_m_eval = (m_i == int(league_main_iters)) or (m_i % max(1, eval_interval) == 0)
                if is_m_eval:
                    cur_m_pol = JointTeamPolicy(
                        policy_id=f"s4_g{gen_num}_i{m_i}",
                        leader_kind="learned", follower_kind="learned",
                        leader_actor=trainer.leader_actor, follower_actor=trainer.follower_actor,
                        ideal_broadcast=battle_cfg.ideal_broadcast,
                    )
                    ev_m = evaluate_canonical_team_score(
                        cur_m_pol, cfg=eval_cfg, scales=tuple(scale_list),
                        games_per_anchor=eval_games_per_anchor, seed=2000, device=dev,
                        league_opponents=eval_panel_g, league_games_per_opp=max(2, league_eval_games),
                    )
                    rec_m = {
                        "stage": 4,
                        "generation": int(gen_num),
                        "stage_iter": int(m_i),
                        "iter": int(global_iter),
                        "phase": f"league_g{gen_num}",
                        "N": int(n_cur.num_followers),
                        "M": int(n_cur.num_squads),
                        "arena_half": float(n_cur.arena_half),
                        "scale": _sc_key(n_cur),
                        "leader_kind": "learned",
                        "elo": float(learner_elo),
                        "anchor_win_rate": float(ev_m["anchor_win_rate"]),
                        "anchor_score_rate": float(ev_m["anchor_score_rate"]),
                        "per_scale_win_rate": dict(ev_m["per_scale_win_rate"]),
                        "per_scale_cmd_coverage": dict(ev_m.get("per_scale_cmd_coverage") or {}),
                        "league_win_rate": ev_m["league_win_rate"],
                        "league_score_rate": ev_m["league_score_rate"],
                        "qualified": bool(ev_m["qualified"]),
                        "canonical_score": float(ev_m["score"]),
                        "mean_hp_margin": float(ev_m["mean_hp_margin"]),
                        "comm_attempt_rate": float(ev_m["mean_comm_attempt_rate"]),
                        "cmd_coverage": float(ev_m["mean_cmd_coverage"]),
                        "rollout_ttl_ally_stats": m_rstats.get("leader_ttl_ally_stats"),
                        "rollout_ttl_enemy_stats": m_rstats.get("leader_ttl_enemy_stats"),
                        "rollout_relayed_age_p50": m_rstats.get("relayed_age_p50"),
                        "rollout_relayed_age_p90": m_rstats.get("relayed_age_p90"),
                        "rollout_relayed_slot_count": int(m_rstats.get("relayed_slot_count", 0)),
                        "elapsed_sec": float(time.time() - t0),
                    }
                    history.append(rec_m)
                    print(
                        f"[S4 Gen {gen_num} {m_i:3d}/{league_main_iters} | {_sc_key(n_cur):>4s}] "
                        f"AnchorWR={rec_m['anchor_win_rate']*100:5.1f}% | "
                        f"LeagueSR={(rec_m['league_score_rate'] or 0.0)*100:5.1f}% | "
                        f"Score={rec_m['canonical_score']:.4f} | Elo={rec_m['elo']:6.1f}{_fmt_per_sc(ev_m)} | t={rec_m['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                    if (1 if bool(ev_m["qualified"]) else 0, float(ev_m["score"])) > (
                        1 if bool(gen_best_ev["qualified"]) else 0, float(gen_best_ev["score"])
                    ):
                        gen_best_snap = _snapshot_full_trainer_state(trainer)
                        gen_best_ev = ev_m
                        gen_best_iter = int(m_i)
                        gen_improved = True

            # Phase 4C: Restore FULL peak/baseline trainer state (actors + critic + all 3 optimizers!) on any regression
            if gen_best_iter != int(league_main_iters):
                _restore_full_trainer_state(trainer, gen_best_snap)
            s4_best_f = {k: v.clone() for k, v in gen_best_snap["follower_actor"].items()}
            s4_best_l = {k: v.clone() for k, v in gen_best_snap["leader_actor"].items()}
            s4_best_ev = gen_best_ev

            new_main_id = f"gen{gen_num}_main"
            new_main_pol = JointTeamPolicy(
                policy_id=new_main_id,
                leader_kind="learned", follower_kind="learned",
                leader_actor=trainer.leader_actor, follower_actor=trainer.follower_actor,
                ideal_broadcast=battle_cfg.ideal_broadcast,
            )
            vs_prev_h2h = {}
            vs_exp_h2h = None
            for s_idx, sc in enumerate(scale_list):
                sc_eval_cfg = sc.config_for(eval_cfg)
                r_vp = evaluate_matchup(
                    new_main_pol, main_ref_pol,
                    num_followers=sc.num_followers, num_squads=sc.num_squads, num_games=max(2, league_eval_games),
                    cfg=sc_eval_cfg, device=dev, seed=4100 + gen_num * 100 + 19 * s_idx,
                    deterministic=True, swap_sides=True,
                )
                vs_prev_h2h[_sc_key(sc)] = {
                    "N": int(sc.num_followers),
                    "M": int(sc.num_squads),
                    "arena_half": float(sc.arena_half),
                    "max_steps": int(sc.max_steps),
                    "win_rate": float(r_vp["win_rate"]),
                    "score_rate": float(r_vp["score_rate"]),
                    "mean_hp_margin": float(r_vp["mean_hp_margin"]),
                }
            if exp_admitted:
                vs_exp_h2h = {}
                for s_idx, sc in enumerate(scale_list):
                    sc_eval_cfg = sc.config_for(eval_cfg)
                    r_ve = evaluate_matchup(
                        new_main_pol, exp_pol,
                        num_followers=sc.num_followers, num_squads=sc.num_squads, num_games=max(2, league_eval_games),
                        cfg=sc_eval_cfg, device=dev, seed=4500 + gen_num * 100 + 19 * s_idx,
                        deterministic=True, swap_sides=True,
                    )
                    vs_exp_h2h[_sc_key(sc)] = {
                        "N": int(sc.num_followers),
                        "M": int(sc.num_squads),
                        "arena_half": float(sc.arena_half),
                        "max_steps": int(sc.max_steps),
                        "win_rate": float(r_ve["win_rate"]),
                        "score_rate": float(r_ve["score_rate"]),
                        "mean_hp_margin": float(r_ve["mean_hp_margin"]),
                    }

            if gen_improved:
                m_sha = ""
                if effective_pool_dir:
                    m_rec = save_league_pool_entry(
                        effective_pool_dir, new_main_id, trainer.follower_actor,
                        leader_actor=trainer.leader_actor, leader_kind="learned",
                        leader_style=active_scripted_style, role="main_snapshot", generation=gen_num,
                        elo=learner_elo, anchor_win_rate=float(gen_best_ev["anchor_win_rate"]),
                        league_score_rate=gen_best_ev["league_score_rate"],
                        score=float(gen_best_ev["score"]),
                        eval_signature=str(gen_best_ev["eval_signature"]),
                        base_protocol_signature=base_sig,
                        max_cache_age=battle_cfg.max_cache_age,
                        min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
                        scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
                    )
                    m_sha = str(m_rec["sha256"])
                current_main_id = pool.add_snapshot(
                    new_main_id, trainer.follower_actor,
                    leader_actor=trainer.leader_actor, leader_kind="learned",
                    leader_style=active_scripted_style, initial_elo=learner_elo,
                    eval_signature=str(gen_best_ev["eval_signature"]),
                    role="main_snapshot", generation=gen_num, sha256=m_sha, pinned=True,
                )

            # Keep in-memory pool bounded & synced with exact disk curation quotas (unpins old generations cleanly!)
            keep_mem_ids = tuple(x for x in (current_main_id, active_exp_id if exp_admitted else "") if x)
            pool.curate_in_memory(
                max_entries=int(pool_max_entries),
                max_exploiters=int(pool_max_exploiters),
                keep_ids=keep_mem_ids,
            )

            exp_ttl_ally_gen = _summarize_ttl_samples(exp_ttl_ally_chunks, battle_cfg.min_adaptive_ttl, battle_cfg.max_cache_age)
            exp_ttl_enemy_gen = _summarize_ttl_samples(exp_ttl_enemy_chunks, battle_cfg.min_adaptive_ttl, battle_cfg.max_cache_age)
            exp_relayed_all = np.concatenate(exp_relayed_age_chunks, axis=0) if exp_relayed_age_chunks else None
            gen_reports.append({
                "generation": int(gen_num),
                "exploiter_admitted": bool(exp_admitted),
                "exploiter_h2h_score_rate": exp_h2h_sr,
                "exploiter_h2h_win_rate": exp_h2h_wr,
                "exploiter_anchor_win_rate": exp_awr,
                "exploiter_blocks": {
                    "main": exp_main_blocks,
                    "anchor": exp_anchor_blocks,
                    "episodes": exp_episodes,
                    "truncated_tail_steps": exp_trunc_tail_steps,
                    "by_scale": exp_scale_stats,
                },
                "exploiter_ttl_ally_stats": exp_ttl_ally_gen,
                "exploiter_ttl_enemy_stats": exp_ttl_enemy_gen,
                "exploiter_relayed_age_p50": float(np.percentile(exp_relayed_all, 50)) if exp_relayed_all is not None else None,
                "exploiter_relayed_age_p90": float(np.percentile(exp_relayed_all, 90)) if exp_relayed_all is not None else None,
                "exploiter_relayed_slot_count": int(exp_relayed_all.size) if exp_relayed_all is not None else 0,
                "main_improved": bool(gen_improved),
                "main_best_iter": int(gen_best_iter),
                "main_baseline_score": float(ev_gen_base["score"]),
                "main_best_score": float(gen_best_ev["score"]),
                "main_anchor_win_rate": float(gen_best_ev["anchor_win_rate"]),
                "main_league_score_rate": gen_best_ev["league_score_rate"],
                "main_vs_prev_h2h": vs_prev_h2h,
                "main_vs_exploiter_h2h": vs_exp_h2h,
            })

        # Save Stage 4 final model snapshot & curate persistent effective_pool_dir
        save_stage_checkpoint(
            str(out_root / "stage4_model.pt"),
            trainer.follower_actor,
            leader_actor=trainer.leader_actor,
            leader_kind="learned",
            leader_style=active_scripted_style,
            score=float(s4_best_ev["score"]),
            eval_signature=str(s4_best_ev["eval_signature"]),
            base_protocol_signature=base_sig,
            metrics={"anchor_win_rate": float(s4_best_ev["anchor_win_rate"]), "league_score_rate": s4_best_ev.get("league_score_rate")},
            max_cache_age=battle_cfg.max_cache_age,
            min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
            scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
        )
        curation_res = None
        if effective_pool_dir:
            curation_res = curate_league_pool(
                effective_pool_dir, max_entries=int(pool_max_entries), max_exploiters=int(pool_max_exploiters)
            )
            print(f"[LeaguePool] Curated {effective_pool_dir}: {curation_res}", flush=True)

        stage4_league_report = {
            "pool_dir": effective_pool_dir,
            "generations": gen_reports,
            "curation": curation_res,
            "loaded_initial_entries": [e["entry_id"] for e in loaded_pool_entries],
        }
        # Point canonical promotion candidate at Stage 4 peak weights!
        best_follower_state = s4_best_f
        best_leader_state = s4_best_l
        best_leader_kind = "learned"
        best_leader_style = active_scripted_style
        best_snapshot_info = {
            "score": float(s4_best_ev["score"]),
            "stage": 4,
            "iter": int(global_iter),
            "leader_kind": "learned",
            "leader_style": active_scripted_style,
            "eval": s4_best_ev,
        }

    # Restore overall peak weights and atomically update single canonical best checkpoint in repo
    canon_res = None
    if best_follower_state is not None:
        trainer.follower_actor.load_state_dict(best_follower_state, strict=True)
        if best_leader_kind == "learned" and best_leader_state is not None:
            trainer.leader_actor.load_state_dict(best_leader_state, strict=True)
        ev_best = best_snapshot_info["eval"]
        canon_metrics = {
            "anchor_win_rate": float(ev_best["anchor_win_rate"]),
            "anchor_score_rate": float(ev_best["anchor_score_rate"]),
            "league_score_rate": ev_best.get("league_score_rate"),
            "mean_hp_margin": float(ev_best["mean_hp_margin"]),
            "mean_comm_attempt_rate": float(ev_best["mean_comm_attempt_rate"]),
            "mean_cmd_coverage": float(ev_best["mean_cmd_coverage"]),
            "best_stage": int(best_snapshot_info["stage"]),
            "best_iter": int(best_snapshot_info["iter"]),
            "seed": int(seed),
        }
        if promote_via_h2h or (4 in stages_to_run):
            canon_res = promote_canonical_via_h2h(
                canon_file,
                trainer.follower_actor,
                leader_actor=trainer.leader_actor if best_leader_kind == "learned" else None,
                leader_kind=best_leader_kind,
                leader_style=best_leader_style,
                cfg=eval_cfg,
                scales=tuple(scale_list),
                games_per_anchor=eval_games_per_anchor,
                h2h_games_per_scale=max(2, int(h2h_promotion_games)),
                seed=2000,
                device=dev,
                score=float(ev_best["score"]),
                eval_signature=str(ev_best["eval_signature"]),
                base_protocol_signature=str(ev_best.get("base_protocol_signature", base_sig)),
                metrics=canon_metrics,
                min_anchor_floor=float(promote_min_anchor_floor),
                allow_schema_upgrade=bool(allow_schema_upgrade),
                allow_protocol_migration=bool(allow_protocol_migration),
            )
        else:
            canon_res = save_canonical_team_checkpoint(
                canon_file,
                trainer.follower_actor,
                leader_actor=trainer.leader_actor if best_leader_kind == "learned" else None,
                leader_kind=best_leader_kind,
                leader_style=best_leader_style,
                score=float(ev_best["score"]),
                eval_signature=str(ev_best["eval_signature"]),
                base_protocol_signature=str(ev_best.get("base_protocol_signature", base_sig)),
                metrics=canon_metrics,
                anchor_win_rate=float(ev_best["anchor_win_rate"]),
                min_anchor_floor=float(promote_min_anchor_floor),
                allow_schema_upgrade=bool(allow_schema_upgrade),
                max_cache_age=battle_cfg.max_cache_age,
                min_adaptive_ttl=battle_cfg.min_adaptive_ttl,
                scripted_leader_ttl=battle_cfg.scripted_leader_ttl,
            )
        print(f"Canonical checkpoint result: {canon_res}", flush=True)

    summary = {
        "seed": seed,
        "scales": [[int(sc.num_followers), int(sc.num_squads)] for sc in scale_list],
        "scenarios": [
            {
                "key": _sc_key(sc),
                "N": int(sc.num_followers),
                "M": int(sc.num_squads),
                "arena_half": float(sc.arena_half),
                "max_steps": int(sc.max_steps),
            }
            for sc in scale_list
        ],
        "cmd_disconnect_penalty": float(battle_cfg.cmd_disconnect_penalty),
        "ideal_broadcast": battle_cfg.ideal_broadcast,
        "init_checkpoint": init_info,
        "stage3_prep": stage3_prep_info,
        "stage3_vs_ref_h2h": stage3_vs_ref,
        "stage4_league": stage4_league_report,
        "best_stage": best_snapshot_info["stage"],
        "best_iter": best_snapshot_info["iter"],
        "best_leader_kind": best_leader_kind,
        "best_leader_style": best_leader_style,
        "best_score": best_snapshot_info["score"],
        "final_elo": learner_elo,
        "canonical_result": canon_res,
        "history": history,
    }
    (out_root / "training_history.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description="Train MAS_team_battle v6 4-stage CTDE-MAPPO + League")
    p.add_argument("--stage", default="all", choices=("1", "2", "3", "4", "all"))
    p.add_argument("--scales", nargs="+", default=["6:2", "12:3"])
    p.add_argument("--scale-weights", nargs="+", type=int, default=None)
    p.add_argument("--arena-half", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--cmd-disconnect-penalty", type=float, default=0.0)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--stage1-iters", type=int, default=40)
    p.add_argument("--stage2-iters", type=int, default=40)
    p.add_argument("--stage3-iters", type=int, default=40)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--eval-games", type=int, default=8)
    p.add_argument("--ideal-broadcast", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default=str(DEFAULT_DEVICE))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--canonical-path", default=None)
    p.add_argument("--init-checkpoint", default=None)
    p.add_argument("--stage1-bc-steps", type=int, default=250)
    p.add_argument("--stage1-bc-blocks-per-scale", type=int, default=2)
    p.add_argument("--stage1-critic-warmup-iters", type=int, default=4)
    p.add_argument("--stage3-bc-steps", type=int, default=200)
    p.add_argument("--stage3-bc-blocks-per-scale", type=int, default=2)
    p.add_argument("--stage3-critic-warmup-iters", type=int, default=4)
    p.add_argument("--stage3-freeze-follower-iters", type=int, default=None)
    p.add_argument("--stage3-leader-lr", type=float, default=1e-4)
    p.add_argument("--stage3-follower-lr-scale", type=float, default=0.3)
    p.add_argument("--stage3-leader-entropy-coef", type=float, default=0.004)
    p.add_argument("--force-stage3-bc", action="store_true")
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--pool-max-entries", type=int, default=6)
    p.add_argument("--pool-max-exploiters", type=int, default=2)
    p.add_argument("--league-generations", type=int, default=2)
    p.add_argument("--exploiter-iters", type=int, default=20)
    p.add_argument("--exploiter-critic-warmup-iters", type=int, default=3)
    p.add_argument("--league-main-iters", type=int, default=30)
    p.add_argument("--league-eval-games", type=int, default=8)
    p.add_argument("--promote-via-h2h", action="store_true")
    p.add_argument("--h2h-promotion-games", type=int, default=16)
    p.add_argument("--promote-min-anchor-floor", type=float, default=0.75)
    p.add_argument("--allow-schema-upgrade", action="store_true")
    p.add_argument("--allow-protocol-migration", action="store_true")
    args = p.parse_args()

    run_training(
        stage=args.stage,
        scales=tuple(args.scales),
        scale_weights=tuple(args.scale_weights) if args.scale_weights is not None else None,
        arena_half=args.arena_half,
        max_steps=args.max_steps,
        cmd_disconnect_penalty=args.cmd_disconnect_penalty,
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
        init_checkpoint=args.init_checkpoint,
        stage1_bc_steps=args.stage1_bc_steps,
        stage1_bc_blocks_per_scale=args.stage1_bc_blocks_per_scale,
        stage1_critic_warmup_iters=args.stage1_critic_warmup_iters,
        stage3_bc_steps=args.stage3_bc_steps,
        stage3_bc_blocks_per_scale=args.stage3_bc_blocks_per_scale,
        stage3_critic_warmup_iters=args.stage3_critic_warmup_iters,
        stage3_freeze_follower_iters=args.stage3_freeze_follower_iters,
        stage3_leader_lr=args.stage3_leader_lr,
        stage3_follower_lr_scale=args.stage3_follower_lr_scale,
        stage3_leader_entropy_coef=args.stage3_leader_entropy_coef,
        force_stage3_bc=args.force_stage3_bc,
        pool_dir=args.pool_dir,
        pool_max_entries=args.pool_max_entries,
        pool_max_exploiters=args.pool_max_exploiters,
        league_generations=args.league_generations,
        exploiter_iters=args.exploiter_iters,
        exploiter_critic_warmup_iters=args.exploiter_critic_warmup_iters,
        league_main_iters=args.league_main_iters,
        league_eval_games=args.league_eval_games,
        promote_via_h2h=args.promote_via_h2h,
        h2h_promotion_games=args.h2h_promotion_games,
        promote_min_anchor_floor=args.promote_min_anchor_floor,
        allow_schema_upgrade=args.allow_schema_upgrade,
        allow_protocol_migration=args.allow_protocol_migration,
    )


if __name__ == "__main__":
    main()
