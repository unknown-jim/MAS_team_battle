"""Joint team policy wrapper, immutable snapshots, PFSP self-play pool, and Elo rating."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import (
    BattleConfig,
    DEFAULT_DEVICE,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    MAX_VANTAGE_POINTS,
    OBS_LAYOUT,
    OBS_VERSION,
)
from .env import BatchedTeamBattleEnv
from .mappo import _module_weights_loadable, _read_team_checkpoint, _valid_arch_dims, _validate_actor_buffers
from .networks import FollowerHybridActor, LeaderActor
from .scripted import ScriptedFollowerPolicy, ScriptedLeaderPolicy


@dataclass
class JointTeamPolicy:
    """Unified team controller (works identically for team=0 Blue or team=1 Red)."""

    policy_id: str
    leader_kind: str  # "scripted" | "learned"
    follower_kind: str  # "scripted" | "learned"
    leader_actor: Optional[LeaderActor] = None
    follower_actor: Optional[FollowerHybridActor] = None
    scripted_leader: Optional[ScriptedLeaderPolicy] = None
    scripted_follower: Optional[ScriptedFollowerPolicy] = None
    ideal_broadcast: bool = False

    def __post_init__(self):
        if self.leader_kind == "scripted" and self.scripted_leader is None:
            self.scripted_leader = ScriptedLeaderPolicy("balanced")
        if self.follower_kind == "scripted" and self.scripted_follower is None:
            self.scripted_follower = ScriptedFollowerPolicy("balanced")

    @torch.no_grad()
    def act(
        self,
        obs: Dict[str, torch.Tensor],
        team: int,
        *,
        deterministic: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if self.follower_kind == "learned":
            assert self.follower_actor is not None
            f_out = self.follower_actor.act(
                obs["follower_self"][:, team],
                obs["ally_ctx"][:, team],
                obs["enemy_ctx"][:, team],
                obs["skill_cand_feats"][:, team],
                obs["skill_mask"][:, team],
                deterministic=deterministic,
                ideal_broadcast=self.ideal_broadcast,
            )
            f_move = f_out["move"]
            f_theta = f_out["theta"]
            f_skill = f_out["skill_slot"]
        else:
            assert self.scripted_follower is not None
            f_move, f_theta, f_skill = self.scripted_follower.act(obs, team)
            f_out = {}

        if self.leader_kind == "learned":
            assert self.leader_actor is not None
            l_out = self.leader_actor.act(
                obs["leader_self"][:, team],
                obs["leader_ally_feats"][:, team],
                obs["leader_ally_mask"][:, team],
                obs["leader_enemy_feats"][:, team],
                obs["leader_enemy_mask"][:, team],
                obs["leader_vantage_feats"][:, team],
                obs["leader_vantage_mask"][:, team],
                obs["cmd_active"][:, team],
                deterministic=deterministic,
            )
            l_move = l_out["move"]
            l_wp = l_out["waypoints"]
        else:
            assert self.scripted_leader is not None
            l_move, l_wp = self.scripted_leader.act(obs, team)
            l_out = {}

        return {
            "follower_move": f_move,
            "follower_theta": f_theta,
            "follower_skill": f_skill,
            "leader_move": l_move,
            "leader_wp": l_wp,
            "f_raw": f_out,
            "l_raw": l_out,
        }

    @classmethod
    def scripted(
        cls,
        style: str = "balanced",
        policy_id: Optional[str] = None,
        arena_half: float = BattleConfig.arena_half,
    ) -> "JointTeamPolicy":
        return cls(
            policy_id=policy_id or f"scripted_{style}",
            leader_kind="scripted",
            follower_kind="scripted",
            scripted_leader=ScriptedLeaderPolicy(style, arena_half=arena_half),
            scripted_follower=ScriptedFollowerPolicy(style, arena_half=arena_half),
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        *,
        device: torch.device | str = DEFAULT_DEVICE,
        ideal_broadcast: bool = False,
        policy_id: Optional[str] = None,
        arena_half: float = BattleConfig.arena_half,
    ) -> "JointTeamPolicy":
        ckpt = _read_team_checkpoint(path, map_location=device)
        dev = torch.device(device)
        h = ckpt.get("hidden_dim")
        nh = ckpt.get("num_heads")
        if not _valid_arch_dims(h, nh):
            raise ValueError(f"Invalid checkpoint dims: hidden_dim={h!r}, num_heads={nh!r}")
        l_kind = ckpt.get("leader_kind")
        if l_kind not in ("scripted", "learned"):
            raise ValueError(f"Invalid checkpoint leader_kind: {l_kind!r}")
        if "leader_style" not in ckpt:
            raise ValueError(f"Checkpoint missing required metadata key 'leader_style': {path}")
        l_style = ckpt.get("leader_style")
        if l_style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Invalid checkpoint leader_style: {l_style!r}")

        f_actor = FollowerHybridActor(hidden_dim=h, num_heads=nh).to(dev)
        if not _module_weights_loadable(ckpt["follower"], f_actor):
            raise ValueError(f"Checkpoint follower weights failed strict validation: {path}")
        f_actor.load_state_dict(ckpt["follower"], strict=True)
        f_actor.eval()

        l_actor = None
        s_leader = None
        if l_kind == "learned":
            l_actor = LeaderActor(hidden_dim=h).to(dev)
            if not _module_weights_loadable(ckpt.get("leader"), l_actor):
                raise ValueError(f"Checkpoint leader weights failed strict validation: {path}")
            l_actor.load_state_dict(ckpt["leader"], strict=True)
            l_actor.eval()
        else:
            s_leader = ScriptedLeaderPolicy(str(l_style), arena_half=arena_half)

        return cls(
            policy_id=policy_id or f"ckpt_{l_kind}",
            leader_kind=l_kind,
            follower_kind="learned",
            leader_actor=l_actor,
            follower_actor=f_actor,
            scripted_leader=s_leader,
            ideal_broadcast=ideal_broadcast,
        )


@dataclass
class PFSPPoolEntry:
    policy_id: str
    leader_kind: str
    follower_kind: str
    follower_state: Optional[dict]
    leader_state: Optional[dict]
    leader_style: str = "balanced"
    follower_style: str = "balanced"
    elo: float = 1000.0
    wins_against: float = 0.0
    games_against: int = 0
    is_anchor: bool = False
    schema: Optional[dict] = None
    eval_signature: str = ""
    role: str = "main_snapshot"   # "anchor" | "main_snapshot" | "exploiter"
    generation: int = 0
    sha256: str = ""
    pinned: bool = False


class PFSPOpponentPool:
    """Prioritized Fictitious Self-Play pool with anchor retention and Elo ratings."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        max_snapshots: int = 12,
        anchor_prob: float = 0.25,
        seed: int = 42,
        arena_half: float = BattleConfig.arena_half,
    ):
        if not _valid_arch_dims(hidden_dim, num_heads):
            raise ValueError(f"Invalid pool dims: hidden_dim={hidden_dim!r}, num_heads={num_heads!r}")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.max_snapshots = int(max_snapshots)
        self.anchor_prob = float(anchor_prob)
        self.arena_half = float(arena_half)
        self.rng = np.random.default_rng(seed)
        self.entries: List[PFSPPoolEntry] = []

        # Always include 3 scripted anchors to prevent catastrophic forgetting
        for style in ("balanced", "aggressive", "defensive"):
            self.entries.append(
                PFSPPoolEntry(
                    policy_id=f"anchor_scripted_{style}",
                    leader_kind="scripted",
                    follower_kind="scripted",
                    follower_state=None,
                    leader_state=None,
                    leader_style=style,
                    follower_style=style,
                    elo=1000.0,
                    is_anchor=True,
                    role="anchor",
                    pinned=True,
                )
            )

    def _expected_snapshot_schema(self, leader_kind: str) -> dict:
        return {
            "algorithm": "TEAM_MAPPO",
            "obs_version": int(OBS_VERSION),
            "obs_layout": str(OBS_LAYOUT),
            "hidden_dim": int(self.hidden_dim),
            "num_heads": int(self.num_heads),
            "k_ctx_allies": int(K_CTX_ALLIES),
            "k_ctx_enemies": int(K_CTX_ENEMIES),
            "k_skill_cands": int(K_SKILL_CANDS),
            "max_vantage_points": int(MAX_VANTAGE_POINTS),
            "leader_kind": str(leader_kind),
        }

    @staticmethod
    def _schema_exact_match(actual: object, expected: dict) -> bool:
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            return False
        return all(type(actual[k]) is type(v) and actual[k] == v for k, v in expected.items())

    def add_snapshot(
        self,
        policy_id: str,
        follower_actor: FollowerHybridActor,
        *,
        leader_actor: Optional[LeaderActor] = None,
        leader_kind: str = "scripted",
        leader_style: str = "balanced",
        initial_elo: float = 1000.0,
        schema: Optional[dict] = None,
        eval_signature: str = "",
        role: str = "main_snapshot",
        generation: int = 0,
        sha256: str = "",
        pinned: bool = False,
    ):
        if role not in ("main_snapshot", "exploiter"):
            raise ValueError(f"Invalid snapshot role: {role!r}")
        if leader_kind not in ("scripted", "learned"):
            raise ValueError(f"Invalid snapshot leader_kind: {leader_kind!r}")
        if leader_style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Invalid snapshot leader_style: {leader_style!r}")
        if leader_kind == "learned" and leader_actor is None:
            raise ValueError("leader_actor is required when leader_kind='learned'")
        if int(follower_actor.hidden_dim) != self.hidden_dim or int(follower_actor.num_heads) != self.num_heads:
            raise ValueError("follower_actor dimensions do not match PFSP pool")
        if leader_kind == "learned" and int(leader_actor.hidden_dim) != self.hidden_dim:
            raise ValueError("leader_actor hidden_dim does not match PFSP pool")

        expected_schema = self._expected_snapshot_schema(leader_kind)
        if schema is not None:
            if not self._schema_exact_match(schema, expected_schema):
                raise ValueError(
                    f"Incompatible PFSP snapshot schema: got {schema!r}, expected exact match to {expected_schema!r}"
                )

        f_state = {k: v.detach().cpu().clone() for k, v in follower_actor.state_dict().items()}
        l_state = (
            {k: v.detach().cpu().clone() for k, v in leader_actor.state_dict().items()}
            if leader_kind == "learned" and leader_actor is not None
            else None
        )
        _validate_actor_buffers(f_state, l_state, leader_kind=leader_kind)
        sha_str = str(sha256)
        if sha_str:
            for existing in self.entries:
                if (not existing.is_anchor) and existing.sha256 == sha_str:
                    existing.elo = float(initial_elo)
                    existing.pinned = existing.pinned or bool(pinned)
                    return

        entry = PFSPPoolEntry(
            policy_id=policy_id,
            leader_kind=leader_kind,
            follower_kind="learned",
            follower_state=f_state,
            leader_state=l_state,
            leader_style=leader_style,
            elo=float(initial_elo),
            is_anchor=False,
            schema=dict(schema) if schema is not None else expected_schema,
            eval_signature=str(eval_signature),
            role=str(role),
            generation=int(generation),
            sha256=sha_str,
            pinned=bool(pinned),
        )
        self.entries.append(entry)
        # Role-aware eviction: NEVER evict anchors or pinned entries; prefer evicting oldest unpinned main_snapshot first
        non_anchors = [e for e in self.entries if not e.is_anchor]
        if len(non_anchors) > self.max_snapshots:
            evictable_mains = [e for e in non_anchors if (not e.pinned) and e.role == "main_snapshot"]
            evictable_exps = [e for e in non_anchors if (not e.pinned) and e.role == "exploiter"]
            if evictable_mains:
                self.entries.remove(evictable_mains[0])
            elif evictable_exps:
                self.entries.remove(evictable_exps[0])

    def sample_entry_readonly(
        self,
        entries_view: List[PFSPPoolEntry],
        rng: np.random.Generator,
        *,
        min_exploiter_prob: float = 0.0,
    ) -> PFSPPoolEntry:
        """Sample an opponent entry using PFSP probabilities without mutating pool RNG or stats.

        When `min_exploiter_prob > 0` and exploiter entries exist in `entries_view`, guarantees at least
        `min_exploiter_prob` sampling mass directly on exploiters so Main counter-training cannot dilute
        fresh exploiters behind large historical Main pools.
        """
        anchors = [e for e in entries_view if e.is_anchor]
        learned = [e for e in entries_view if not e.is_anchor]
        exploiters = [e for e in learned if e.role == "exploiter"]

        u = float(rng.random())
        eff_exp_prob = max(0.0, min(1.0 - self.anchor_prob, float(min_exploiter_prob))) if exploiters else 0.0
        if not learned or u < self.anchor_prob:
            candidates = anchors
        elif u < self.anchor_prob + eff_exp_prob:
            candidates = exploiters
        else:
            candidates = learned

        weights = []
        for e in candidates:
            wr = (e.wins_against + 1.0) / (e.games_against + 2.0)
            weights.append((1.0 - wr + 0.15) ** 2)
        probs = np.asarray(weights, dtype=np.float64)
        probs = probs / probs.sum()
        return candidates[int(rng.choice(len(candidates), p=probs))]

    def sample_opponent(
        self,
        device: torch.device | str,
        ideal_broadcast: bool = False,
        *,
        min_exploiter_prob: float = 0.0,
    ) -> Tuple[PFSPPoolEntry, JointTeamPolicy]:
        chosen = self.sample_entry_readonly(self.entries, self.rng, min_exploiter_prob=min_exploiter_prob)
        return chosen, self.materialize(chosen, device=device, ideal_broadcast=ideal_broadcast)

    def materialize(self, entry: PFSPPoolEntry, device: torch.device | str, ideal_broadcast: bool = False) -> JointTeamPolicy:
        dev = torch.device(device)
        if entry.leader_kind not in ("scripted", "learned"):
            raise ValueError(f"Invalid PFSP entry leader_kind: {entry.leader_kind!r}")
        if entry.leader_style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Invalid PFSP entry leader_style: {entry.leader_style!r}")
        if entry.follower_kind == "scripted":
            if entry.schema is not None:
                raise ValueError(f"Scripted PFSP anchor {entry.policy_id!r} must not carry a learned schema: {entry.schema!r}")
            if entry.follower_style not in ("balanced", "aggressive", "defensive"):
                raise ValueError(f"Invalid PFSP entry follower_style: {entry.follower_style!r}")
            return JointTeamPolicy.scripted(entry.follower_style, policy_id=entry.policy_id, arena_half=self.arena_half)
        if entry.follower_kind != "learned":
            raise ValueError(f"Invalid PFSP entry follower_kind: {entry.follower_kind!r}")

        # Validate schema and actor buffers strictly BEFORE instantiating any Actor (zero RNG side-effect on reject!)
        expected_schema = self._expected_snapshot_schema(entry.leader_kind)
        if not self._schema_exact_match(entry.schema, expected_schema):
            raise ValueError(
                f"Cannot materialize incompatible PFSP entry {entry.policy_id!r}: "
                f"schema={entry.schema!r} does not match {expected_schema!r}"
            )
        _validate_actor_buffers(entry.follower_state, entry.leader_state, leader_kind=entry.leader_kind)

        with torch.device("meta"):
            tmp_f = FollowerHybridActor(hidden_dim=self.hidden_dim, num_heads=self.num_heads, init_weights=False)
        f_actor = tmp_f.to_empty(device="cpu")
        assert entry.follower_state is not None
        if not _module_weights_loadable(entry.follower_state, f_actor):
            raise ValueError(f"PFSP entry {entry.policy_id!r} follower weights failed validation")
        f_actor.load_state_dict(entry.follower_state, strict=True)
        f_actor = f_actor.to(dev)
        f_actor.eval()

        l_actor = None
        s_leader = None
        if entry.leader_kind == "learned":
            with torch.device("meta"):
                tmp_l = LeaderActor(hidden_dim=self.hidden_dim, init_weights=False)
            l_actor = tmp_l.to_empty(device="cpu")
            assert entry.leader_state is not None
            if not _module_weights_loadable(entry.leader_state, l_actor):
                raise ValueError(f"PFSP entry {entry.policy_id!r} leader weights failed validation")
            l_actor.load_state_dict(entry.leader_state, strict=True)
            l_actor = l_actor.to(dev)
            l_actor.eval()
        else:
            s_leader = ScriptedLeaderPolicy(entry.leader_style, arena_half=self.arena_half)

        return JointTeamPolicy(
            policy_id=entry.policy_id,
            leader_kind=entry.leader_kind,
            follower_kind="learned",
            leader_actor=l_actor,
            follower_actor=f_actor,
            scripted_leader=s_leader,
            ideal_broadcast=ideal_broadcast,
        )

    def record_result(self, entry: PFSPPoolEntry, learner_wins: float, total_games: int, learner_elo: float, k_factor: float = 24.0) -> float:
        if total_games <= 0:
            return learner_elo
        entry.wins_against += float(learner_wins)
        entry.games_against += int(total_games)
        score = float(learner_wins) / float(total_games)
        expected = 1.0 / (1.0 + 10.0 ** ((entry.elo - learner_elo) / 400.0))
        new_learner_elo = learner_elo + k_factor * (score - expected)
        entry.elo = entry.elo + k_factor * ((1.0 - score) - (1.0 - expected))
        return new_learner_elo


@torch.no_grad()
def evaluate_matchup(
    blue_policy: JointTeamPolicy,
    red_policy: JointTeamPolicy,
    *,
    num_followers: int = 6,
    num_games: int = 16,
    cfg: Optional[BattleConfig] = None,
    device: torch.device | str = DEFAULT_DEVICE,
    seed: int = 1000,
    deterministic: bool = True,
    swap_sides: bool = True,
    record_replay_first: bool = False,
) -> Dict[str, object]:
    """Evaluate blue_policy vs red_policy with exact paired side-swapping (eliminates any spawn bias)."""
    c = cfg if cfg is not None else BattleConfig()
    dev = torch.device(device)
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")
    if swap_sides and (num_games % 2 != 0):
        raise ValueError(
            f"swap_sides=True requires an even num_games >= 2 for exact paired side-swapping, got {num_games}"
        )
    half_games = num_games // 2 if swap_sides else num_games
    rem_games = num_games - half_games if swap_sides else 0

    sides_plan = [(blue_policy, red_policy, half_games, False)]
    if rem_games > 0:
        sides_plan.append((red_policy, blue_policy, rem_games, True))

    p0_wins = 0.0
    p0_ko_wins = 0.0
    p0_losses = 0.0
    draws = 0.0
    total_games = 0
    ep_lengths = []
    hp_margins = []
    comm_attempts = []
    comm_deliveries = []
    cmd_coverages = []
    cmd_ages = []
    wp_dists = []
    heal_totals = []
    dmg_totals = []
    vantage_rates = []
    col_fallback_rates = []
    max_pen_all = 0.0
    replay_frames = []

    for p_blue, p_red, n_g, swapped in sides_plan:
        env = BatchedTeamBattleEnv(num_followers=num_followers, num_envs=n_g, config=c, device=dev, auto_reset=False)
        obs = env.reset(seed=seed, symmetric=True)
        finished = torch.zeros(n_g, dtype=torch.bool, device=dev)
        p0_team = 1 if swapped else 0

        if record_replay_first and not swapped:
            replay_frames.append(env.snapshot_frame(0))

        # Per-env accumulators while alive (includes terminal step; divided by steps_taken)
        sum_comm_att = torch.zeros(n_g, device=dev)
        sum_comm_del = torch.zeros(n_g, device=dev)
        sum_cov = torch.zeros(n_g, device=dev)
        sum_age = torch.zeros(n_g, device=dev)
        sum_wp = torch.zeros(n_g, device=dev)
        sum_heal = torch.zeros(n_g, device=dev)
        sum_dmg = torch.zeros(n_g, device=dev)
        sum_vp = torch.zeros(n_g, device=dev)
        sum_col_fb = torch.zeros(n_g, device=dev)
        steps_taken = torch.zeros(n_g, device=dev)
        final_winner = torch.full((n_g,), -1, dtype=torch.long, device=dev)
        final_ko = torch.zeros(n_g, dtype=torch.bool, device=dev)
        final_margin = torch.zeros(n_g, device=dev)

        for _ in range(c.max_steps):
            if finished.all():
                break
            b_act = p_blue.act(obs, team=0, deterministic=deterministic)
            r_act = p_red.act(obs, team=1, deterministic=deterministic)

            f_move = torch.stack([b_act["follower_move"], r_act["follower_move"]], dim=1)
            f_theta = torch.stack([b_act["follower_theta"], r_act["follower_theta"]], dim=1)
            f_skill = torch.stack([b_act["follower_skill"], r_act["follower_skill"]], dim=1)
            l_move = torch.stack([b_act["leader_move"], r_act["leader_move"]], dim=1)
            l_wp = torch.stack([b_act["leader_wp"], r_act["leader_wp"]], dim=1)

            obs, _, terminated, info = env.step(f_move, f_theta, f_skill, l_move, l_wp)
            active = ~finished
            af = active.to(torch.float32)
            steps_taken += af
            sum_comm_att += info["comm_attempt_rate"][:, p0_team] * af
            sum_comm_del += info["comm_delivery_rate"][:, p0_team] * af
            sum_cov += info["cmd_coverage"][:, p0_team] * af
            sum_age += info["mean_cmd_age"][:, p0_team] * af
            sum_wp += info["mean_wp_dist"][:, p0_team] * af
            sum_heal += info["healing_done"][:, p0_team] * af
            sum_dmg += info["damage_dealt"][:, p0_team] * af
            sum_vp += info["leader_on_vantage"][:, p0_team] * af
            sum_col_fb += info["collision_fallback"].to(torch.float32) * af
            if active.any():
                act_pen = info["max_penetration"][active]
                if not bool(torch.isfinite(act_pen).all().item()):
                    max_pen_all = float("inf")
                elif math.isfinite(max_pen_all):
                    max_pen_all = max(max_pen_all, float(act_pen.max().item()))

            newly_done = active & terminated
            if newly_done.any():
                final_winner = torch.where(newly_done, info["winner"], final_winner)
                final_ko = torch.where(newly_done, info["ko_done"], final_ko)
                margin_p0 = info["team_hp_margin"] if p0_team == 0 else -info["team_hp_margin"]
                final_margin = torch.where(newly_done, margin_p0, final_margin)
                finished = finished | newly_done

            if record_replay_first and not swapped and (not finished[0].item() or newly_done[0].item()):
                replay_frames.append(env.snapshot_frame(0))

        p0_w = (final_winner == p0_team)
        p0_l = (final_winner == (1 - p0_team))
        d_m = (final_winner == -1)

        p0_wins += float(p0_w.sum().item())
        p0_ko_wins += float((p0_w & final_ko).sum().item())
        p0_losses += float(p0_l.sum().item())
        draws += float(d_m.sum().item())
        total_games += n_g

        denom = steps_taken.clamp(min=1.0)
        ep_lengths.extend(steps_taken.cpu().tolist())
        hp_margins.extend(final_margin.cpu().tolist())
        comm_attempts.extend((sum_comm_att / denom).cpu().tolist())
        comm_deliveries.extend((sum_comm_del / denom).cpu().tolist())
        cmd_coverages.extend((sum_cov / denom).cpu().tolist())
        cmd_ages.extend((sum_age / denom).cpu().tolist())
        wp_dists.extend((sum_wp / denom).cpu().tolist())
        heal_totals.extend(sum_heal.cpu().tolist())
        dmg_totals.extend(sum_dmg.cpu().tolist())
        vantage_rates.extend((sum_vp / denom).cpu().tolist())
        col_fallback_rates.extend((sum_col_fb / denom).cpu().tolist())

    win_rate = p0_wins / max(1, total_games)
    score_rate = (p0_wins + 0.5 * draws) / max(1, total_games)
    return {
        "games": int(total_games),
        "wins": float(p0_wins),
        "ko_wins": float(p0_ko_wins),
        "losses": float(p0_losses),
        "draws": float(draws),
        "win_rate": float(win_rate),
        "score_rate": float(score_rate),
        "ko_win_rate": float(p0_ko_wins / max(1, total_games)),
        "mean_ep_len": float(np.mean(ep_lengths)),
        "mean_hp_margin": float(np.mean(hp_margins)),
        "mean_comm_attempt_rate": float(np.mean(comm_attempts)),
        "mean_comm_delivery_rate": float(np.mean(comm_deliveries)),
        "mean_cmd_coverage": float(np.mean(cmd_coverages)),
        "mean_cmd_age": float(np.mean(cmd_ages)),
        "mean_wp_dist": float(np.mean(wp_dists)),
        "mean_healing_done": float(np.mean(heal_totals)),
        "mean_damage_dealt": float(np.mean(dmg_totals)),
        "mean_leader_vantage_rate": float(np.mean(vantage_rates)),
        "collision_fallback_rate": float(np.mean(col_fallback_rates)),
        "max_penetration": float(max_pen_all),
        "replay_frames": replay_frames,
    }


def compute_base_protocol_signature(
    cfg: BattleConfig,
    scales: Tuple[int, ...] = (6, 10),
    games_per_anchor: int = 8,
    seed: int = 2000,
) -> str:
    """Hash of base environment, scales, seeds, and scripted anchor version (independent of league panel)."""
    payload = {
        "cfg": cfg.to_signature_dict(),
        "scales": [int(s) for s in scales],
        "games_per_anchor": int(games_per_anchor),
        "seed": int(seed),
        "anchors": ["balanced", "aggressive", "defensive"],
        "scripted_anchor_version": "v4_40m_midfield_scout",
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    return f"battle_v1:{digest}:N={'-'.join(map(str, scales))}:g={games_per_anchor}:s={seed}"


def compute_canonical_eval_signature(
    cfg: BattleConfig,
    scales: Tuple[int, ...] = (6, 10),
    games_per_anchor: int = 8,
    seed: int = 2000,
    *,
    league_panel_ids: Optional[List[str]] = None,
    league_games_per_opp: int = 8,
) -> str:
    base_sig = compute_base_protocol_signature(cfg, scales=scales, games_per_anchor=games_per_anchor, seed=seed)
    if not league_panel_ids:
        return base_sig
    panel_payload = {"panel": [str(x) for x in league_panel_ids], "league_games_per_opp": int(league_games_per_opp)}
    p_digest = hashlib.sha256(json.dumps(panel_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    return f"{base_sig}:panel={p_digest}:lg={int(league_games_per_opp)}"


@torch.no_grad()
def evaluate_canonical_team_score(
    policy: JointTeamPolicy,
    *,
    cfg: Optional[BattleConfig] = None,
    scales: Tuple[int, ...] = (6, 10),
    games_per_anchor: int = 8,
    seed: int = 2000,
    device: torch.device | str = DEFAULT_DEVICE,
    league_opponents: Optional[List[Tuple[str, str, JointTeamPolicy]]] = None,
    league_games_per_opp: int = 8,
    anchor_floor: float = 0.70,
) -> Dict[str, object]:
    """Deterministic dual-axis benchmark (scripted non-forgetting floor + optional frozen League panel).

    Qualification is strictly separated from ranking so a model failing `anchor_win_rate >= anchor_floor`
    can NEVER outrank a qualified model regardless of tie/draw score rate or HP margin.
    """
    c = cfg if cfg is not None else BattleConfig()
    anchors = ("balanced", "aggressive", "defensive")
    score_rates = []
    win_rates = []
    hp_margins = []
    comm_rates = []
    coverages = []
    per_scale_win_rate: Dict[int, float] = {}

    for s_idx, n in enumerate(scales):
        scale_wrs = []
        for a_idx, style in enumerate(anchors):
            opp = JointTeamPolicy.scripted(style, arena_half=c.arena_half)
            res = evaluate_matchup(
                policy, opp,
                num_followers=n,
                num_games=games_per_anchor,
                cfg=c,
                device=device,
                seed=seed + 100 * s_idx + 17 * a_idx,
                deterministic=True,
                swap_sides=True,
            )
            score_rates.append(res["score_rate"])
            win_rates.append(res["win_rate"])
            scale_wrs.append(res["win_rate"])
            hp_margins.append(res["mean_hp_margin"])
            comm_rates.append(res["mean_comm_attempt_rate"])
            coverages.append(res["mean_cmd_coverage"])
        per_scale_win_rate[int(n)] = float(np.mean(scale_wrs))

    mean_sr = float(np.mean(score_rates))
    mean_wr = float(np.mean(win_rates))
    mean_margin = float(np.mean(hp_margins))
    qualified = bool(mean_wr >= float(anchor_floor))
    base_sig = compute_base_protocol_signature(c, scales=scales, games_per_anchor=games_per_anchor, seed=seed)

    # Optional frozen League Benchmark Panel (breaks 100% scripted anchor saturation!)
    league_panel_tokens: List[str] = []
    per_league_opp: Dict[str, dict] = {}
    league_win_rate: Optional[float] = None
    league_score_rate: Optional[float] = None
    league_hp_margin: Optional[float] = None
    league_min_win_rate: Optional[float] = None

    if league_opponents:
        l_wrs, l_srs, l_margins = [], [], []
        for o_idx, (opp_id, opp_hash, opp_pol) in enumerate(league_opponents):
            league_panel_tokens.append(f"{opp_id}:{opp_hash}")
            opp_s_wrs, opp_s_srs, opp_s_margins = [], [], []
            for s_idx, n in enumerate(scales):
                res_l = evaluate_matchup(
                    policy, opp_pol,
                    num_followers=n,
                    num_games=league_games_per_opp,
                    cfg=c,
                    device=device,
                    seed=seed + 5000 + 100 * s_idx + 23 * o_idx,
                    deterministic=True,
                    swap_sides=True,
                )
                opp_s_wrs.append(float(res_l["win_rate"]))
                opp_s_srs.append(float(res_l["score_rate"]))
                opp_s_margins.append(float(res_l["mean_hp_margin"]))
            owr = float(np.mean(opp_s_wrs))
            osr = float(np.mean(opp_s_srs))
            omg = float(np.mean(opp_s_margins))
            per_league_opp[str(opp_id)] = {
                "sha256": str(opp_hash),
                "win_rate": owr,
                "score_rate": osr,
                "mean_hp_margin": omg,
            }
            l_wrs.append(owr)
            l_srs.append(osr)
            l_margins.append(omg)

        league_win_rate = float(np.mean(l_wrs))
        league_score_rate = float(np.mean(l_srs))
        league_hp_margin = float(np.mean(l_margins))
        league_min_win_rate = float(min(l_wrs))

        # Strictly disjoint bands: qualified in [~0.95, ~2.15], disqualified in [~-0.15, ~0.45] -> zero inversion!
        if qualified:
            canonical_score = (
                1.0
                + 0.35 * mean_sr
                + 0.65 * league_score_rate
                + 0.05 * (0.35 * mean_margin + 0.65 * league_hp_margin)
            )
        else:
            canonical_score = 0.35 * mean_sr + 0.05 * mean_margin
    else:
        canonical_score = mean_sr + 0.05 * mean_margin

    eval_sig = compute_canonical_eval_signature(
        c,
        scales=scales,
        games_per_anchor=games_per_anchor,
        seed=seed,
        league_panel_ids=league_panel_tokens if league_panel_tokens else None,
        league_games_per_opp=league_games_per_opp,
    )
    return {
        "score": float(canonical_score),
        "qualified": qualified,
        "anchor_floor": float(anchor_floor),
        "anchor_score_rate": mean_sr,
        "anchor_win_rate": mean_wr,
        "per_scale_win_rate": per_scale_win_rate,
        "mean_hp_margin": mean_margin,
        "mean_comm_attempt_rate": float(np.mean(comm_rates)),
        "mean_cmd_coverage": float(np.mean(coverages)),
        "league_win_rate": league_win_rate,
        "league_score_rate": league_score_rate,
        "league_hp_margin": league_hp_margin,
        "league_min_win_rate": league_min_win_rate,
        "per_league_opp": per_league_opp,
        "base_protocol_signature": base_sig,
        "eval_signature": eval_sig,
    }
