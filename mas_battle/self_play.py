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
    DEFAULT_NUM_SQUADS,
    ENTITY_FEAT_DIM,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    LEADER_ENTITY_FEAT_DIM,
    LEADER_SELF_DIM,
    LEADER_SQUAD_FEAT_DIM,
    MAX_VANTAGE_POINTS,
    OBS_LAYOUT,
    OBS_VERSION,
    ScenarioSpec,
    normalize_scale_specs,
    normalize_scenario_specs,
    scale_key,
    scenario_key,
)
from .env import BatchedTeamBattleEnv
from .mappo import (
    CheckpointSchemaMismatchError,
    _is_finite_real,
    _is_strict_int,
    _module_weights_loadable,
    _read_team_checkpoint,
    _resolve_ttl_contract,
    _valid_arch_dims,
    _valid_ttl_contract,
    _validate_actor_buffers,
    _validate_actor_state_dicts_zero_rng,
    _validate_team_checkpoint_dict,
)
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

    def for_arena_half(self, arena_half: float) -> "JointTeamPolicy":
        """Return a view whose scripted components match `arena_half` (zero-copy no-op for pure learned teams)."""
        ah = float(arena_half)
        need_l = self.leader_kind == "scripted" and self.scripted_leader is not None and float(self.scripted_leader.arena_half) != ah
        need_f = self.follower_kind == "scripted" and self.scripted_follower is not None and float(self.scripted_follower.arena_half) != ah
        if not need_l and not need_f:
            return self
        new_sl = (
            ScriptedLeaderPolicy(
                self.scripted_leader.style,
                arena_half=ah,
                max_cache_age=self.scripted_leader.max_cache_age,
                scripted_leader_ttl=self.scripted_leader.scripted_leader_ttl,
            )
            if need_l
            else self.scripted_leader
        )
        new_sf = (
            ScriptedFollowerPolicy(
                self.scripted_follower.style,
                arena_half=ah,
                attack_splash_radius=self.scripted_follower.attack_splash_radius,
                attack_splash_ratio=self.scripted_follower.attack_splash_ratio,
            )
            if need_f
            else self.scripted_follower
        )
        return JointTeamPolicy(
            policy_id=self.policy_id,
            leader_kind=self.leader_kind,
            follower_kind=self.follower_kind,
            leader_actor=self.leader_actor,
            follower_actor=self.follower_actor,
            scripted_leader=new_sl,
            scripted_follower=new_sf,
            ideal_broadcast=self.ideal_broadcast,
        )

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
                obs["leader_ally_squad_idx"][:, team],
                obs["leader_enemy_feats"][:, team],
                obs["leader_enemy_mask"][:, team],
                obs["leader_vantage_feats"][:, team],
                obs["leader_vantage_mask"][:, team],
                obs["leader_squad_feats"][:, team],
                obs["leader_squad_mask"][:, team],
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
        *,
        max_cache_age: int = BattleConfig.max_cache_age,
        scripted_leader_ttl: Optional[float] = None,
        attack_splash_radius: float = BattleConfig.attack_splash_radius,
        attack_splash_ratio: float = BattleConfig.attack_splash_ratio,
    ) -> "JointTeamPolicy":
        if not _is_strict_int(max_cache_age) or not (1 <= max_cache_age <= 1_000_000):
            raise ValueError(f"max_cache_age must be an int in [1, 1_000_000], got {max_cache_age!r}")
        if scripted_leader_ttl is not None and not _is_finite_real(scripted_leader_ttl):
            raise ValueError(f"scripted_leader_ttl must be finite real, got {scripted_leader_ttl!r}")
        eff_sttl = (
            min(float(BattleConfig.scripted_leader_ttl), float(max_cache_age))
            if scripted_leader_ttl is None
            else float(scripted_leader_ttl)
        )
        return cls(
            policy_id=policy_id or f"scripted_{style}",
            leader_kind="scripted",
            follower_kind="scripted",
            scripted_leader=ScriptedLeaderPolicy(
                style,
                arena_half=arena_half,
                max_cache_age=max_cache_age,
                scripted_leader_ttl=eff_sttl,
            ),
            scripted_follower=ScriptedFollowerPolicy(
                style,
                arena_half=arena_half,
                attack_splash_radius=attack_splash_radius,
                attack_splash_ratio=attack_splash_ratio,
            ),
        )

    @classmethod
    def from_checkpoint_dict(
        cls,
        ckpt: dict,
        *,
        device: torch.device | str = DEFAULT_DEVICE,
        ideal_broadcast: bool = False,
        policy_id: Optional[str] = None,
        arena_half: float = BattleConfig.arena_half,
        source_label: str = "<ckpt>",
        expected_max_cache_age: Optional[int] = None,
        expected_min_adaptive_ttl: Optional[float] = None,
        expected_scripted_leader_ttl: Optional[float] = None,
        scripted_leader_ttl: Optional[float] = None,
    ) -> "JointTeamPolicy":
        """Materialize a JointTeamPolicy from an already-validated checkpoint dict with ZERO CPU RNG mutation."""
        dev = torch.device(device)
        if (
            expected_scripted_leader_ttl is not None
            and scripted_leader_ttl is not None
            and (
                not _is_finite_real(expected_scripted_leader_ttl)
                or not _is_finite_real(scripted_leader_ttl)
                or float(expected_scripted_leader_ttl) != float(scripted_leader_ttl)
            )
        ):
            raise CheckpointSchemaMismatchError(
                f"Conflicting scripted_leader_ttl arguments: expected={expected_scripted_leader_ttl!r} vs alias={scripted_leader_ttl!r}"
            )
        eff_exp_scripted = (
            expected_scripted_leader_ttl if expected_scripted_leader_ttl is not None else scripted_leader_ttl
        )
        # Unified schema, obs_version, obs_layout, entity dim, TTL 3-tuple, and actor-buffer validation BEFORE any load!
        _validate_team_checkpoint_dict(
            ckpt,
            expected_max_cache_age=expected_max_cache_age,
            expected_min_adaptive_ttl=expected_min_adaptive_ttl,
            expected_scripted_leader_ttl=eff_exp_scripted,
            source_label=source_label,
        )
        h = ckpt.get("hidden_dim")
        nh = ckpt.get("num_heads")
        if not _valid_arch_dims(h, nh):
            raise ValueError(f"Invalid checkpoint dims: hidden_dim={h!r}, num_heads={nh!r}")
        l_kind = str(ckpt["leader_kind"])
        l_style = str(ckpt["leader_style"])
        ckpt_max_age = int(ckpt["max_cache_age"])
        ckpt_min_ttl = float(ckpt["min_adaptive_ttl"])
        ckpt_scripted_ttl = float(ckpt["scripted_leader_ttl"])

        # P1-2: Pre-validate BOTH actors' weights in full BEFORE allocating/loading either returned actor!
        _validate_actor_state_dicts_zero_rng(
            ckpt.get("follower"),
            ckpt.get("leader"),
            hidden_dim=h,
            num_heads=nh,
            leader_kind=l_kind,
            max_cache_age=ckpt_max_age,
            min_adaptive_ttl=ckpt_min_ttl,
            scripted_leader_ttl=ckpt_scripted_ttl,
        )

        with torch.device("meta"):
            tmp_f = FollowerHybridActor(hidden_dim=int(h), num_heads=int(nh), init_weights=False)
        f_actor = tmp_f.to_empty(device="cpu").to(dtype=torch.float32)
        f_actor.load_state_dict(ckpt["follower"], strict=True)
        f_actor = f_actor.to(dev)
        f_actor.eval()

        l_actor = None
        s_leader = None
        if l_kind == "learned":
            with torch.device("meta"):
                tmp_l = LeaderActor(
                    hidden_dim=int(h),
                    num_heads=int(nh),
                    max_cache_age=ckpt_max_age,
                    min_adaptive_ttl=ckpt_min_ttl,
                    scripted_leader_ttl=ckpt_scripted_ttl,
                    init_weights=False,
                )
            l_actor = tmp_l.to_empty(device="cpu").to(dtype=torch.float32)
            l_actor.load_state_dict(ckpt["leader"], strict=True)
            l_actor = l_actor.to(dev)
            l_actor.eval()
        else:
            s_leader = ScriptedLeaderPolicy(
                l_style,
                arena_half=arena_half,
                max_cache_age=ckpt_max_age,
                scripted_leader_ttl=ckpt_scripted_ttl,
            )

        return cls(
            policy_id=policy_id or f"ckpt_{l_kind}",
            leader_kind=l_kind,
            follower_kind="learned",
            leader_actor=l_actor,
            follower_actor=f_actor,
            scripted_leader=s_leader,
            ideal_broadcast=ideal_broadcast,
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
        expected_max_cache_age: Optional[int] = None,
        expected_min_adaptive_ttl: Optional[float] = None,
        expected_scripted_leader_ttl: Optional[float] = None,
        scripted_leader_ttl: Optional[float] = None,
    ) -> "JointTeamPolicy":
        if (
            expected_scripted_leader_ttl is not None
            and scripted_leader_ttl is not None
            and (
                not _is_finite_real(expected_scripted_leader_ttl)
                or not _is_finite_real(scripted_leader_ttl)
                or float(expected_scripted_leader_ttl) != float(scripted_leader_ttl)
            )
        ):
            raise CheckpointSchemaMismatchError(
                f"Conflicting scripted_leader_ttl arguments: expected={expected_scripted_leader_ttl!r} vs alias={scripted_leader_ttl!r}"
            )
        eff_exp_scripted = (
            expected_scripted_leader_ttl if expected_scripted_leader_ttl is not None else scripted_leader_ttl
        )
        ckpt = _read_team_checkpoint(
            path,
            map_location="cpu",
            expected_max_cache_age=expected_max_cache_age,
            expected_min_adaptive_ttl=expected_min_adaptive_ttl,
            expected_scripted_leader_ttl=eff_exp_scripted,
        )
        return cls.from_checkpoint_dict(
            ckpt,
            device=device,
            ideal_broadcast=ideal_broadcast,
            policy_id=policy_id,
            arena_half=arena_half,
            source_label=str(path),
            expected_max_cache_age=expected_max_cache_age,
            expected_min_adaptive_ttl=expected_min_adaptive_ttl,
            expected_scripted_leader_ttl=eff_exp_scripted,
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
        max_cache_age: int = BattleConfig.max_cache_age,
        min_adaptive_ttl: float = BattleConfig.min_adaptive_ttl,
        scripted_leader_ttl: Optional[float] = None,
        attack_splash_radius: float = BattleConfig.attack_splash_radius,
        attack_splash_ratio: float = BattleConfig.attack_splash_ratio,
    ):
        if not _valid_arch_dims(hidden_dim, num_heads):
            raise ValueError(f"Invalid pool dims: hidden_dim={hidden_dim!r}, num_heads={num_heads!r}")
        eff_sttl = (
            min(float(BattleConfig.scripted_leader_ttl), float(max_cache_age))
            if (scripted_leader_ttl is None and isinstance(max_cache_age, int) and not isinstance(max_cache_age, bool) and max_cache_age >= 1)
            else scripted_leader_ttl
        )
        if not _valid_ttl_contract(max_cache_age, min_adaptive_ttl, eff_sttl):
            raise ValueError(
                f"Invalid pool TTL contract: max_cache_age={max_cache_age!r}, "
                f"min_adaptive_ttl={min_adaptive_ttl!r}, scripted_leader_ttl={scripted_leader_ttl!r}"
            )
        f32_max = float(np.finfo(np.float32).max)
        if not _is_finite_real(attack_splash_radius) or float(attack_splash_radius) < 0.0 or float(attack_splash_radius) > (f32_max - 1.0):
            raise ValueError(f"Invalid pool attack_splash_radius: {attack_splash_radius!r}")
        if not _is_finite_real(attack_splash_ratio) or not (0.0 <= float(attack_splash_ratio) <= 1.0):
            raise ValueError(f"Invalid pool attack_splash_ratio: {attack_splash_ratio!r}")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.max_snapshots = int(max_snapshots)
        self.anchor_prob = float(anchor_prob)
        self.arena_half = float(arena_half)
        self.max_cache_age = int(max_cache_age)
        self.min_adaptive_ttl = float(min_adaptive_ttl)
        self.scripted_leader_ttl = float(eff_sttl)
        self.attack_splash_radius = float(attack_splash_radius) + 0.0
        self.attack_splash_ratio = float(attack_splash_ratio) + 0.0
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
            "entity_feat_dim": int(ENTITY_FEAT_DIM),
            "leader_self_dim": int(LEADER_SELF_DIM),
            "leader_entity_feat_dim": int(LEADER_ENTITY_FEAT_DIM),
            "leader_squad_feat_dim": int(LEADER_SQUAD_FEAT_DIM),
            "max_vantage_points": int(MAX_VANTAGE_POINTS),
            "max_cache_age": int(self.max_cache_age),
            "min_adaptive_ttl": float(self.min_adaptive_ttl),
            "scripted_leader_ttl": float(self.scripted_leader_ttl),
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
        if leader_kind == "learned":
            if int(leader_actor.hidden_dim) != self.hidden_dim:
                raise ValueError("leader_actor hidden_dim does not match PFSP pool")
            if int(leader_actor.num_heads) != self.num_heads:
                raise ValueError("leader_actor num_heads does not match PFSP pool")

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
        _validate_actor_buffers(
            f_state,
            l_state,
            leader_kind=leader_kind,
            num_heads=self.num_heads,
            max_cache_age=self.max_cache_age,
            min_adaptive_ttl=self.min_adaptive_ttl,
            scripted_leader_ttl=self.scripted_leader_ttl,
        )
        sha_str = str(sha256)
        if not sha_str:
            from .mappo import _weights_digest_sha256
            sha_str = _weights_digest_sha256(f_state, l_state, leader_kind)

        # 1) Deduplicate identical (sha256, role) so distinct roles (e.g. main_snapshot vs exploiter)
        #    NEVER clobber each other's role or break priority_entry_id lookup when weights happen to match.
        for existing in self.entries:
            if (not existing.is_anchor) and existing.sha256 == sha_str and existing.role == str(role):
                existing.elo = float(initial_elo)
                existing.generation = max(int(existing.generation), int(generation))
                existing.pinned = existing.pinned or bool(pinned)
                return existing.policy_id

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
        # 2) If same logical policy_id already exists with different weights, replace in place (mirror disk pool)
        replaced_idx = None
        for idx, existing in enumerate(self.entries):
            if (not existing.is_anchor) and existing.policy_id == policy_id:
                replaced_idx = idx
                break
        if replaced_idx is not None:
            self.entries[replaced_idx] = entry
        else:
            self.entries.append(entry)

        # 3) Strictly enforce max_snapshots cap (unpinned first, then oldest pinned non-anchor if still over cap)
        self._enforce_capacity()
        return entry.policy_id

    def _enforce_capacity(self):
        non_anchors = [e for e in self.entries if not e.is_anchor]
        while len(non_anchors) > self.max_snapshots:
            evictable_mains = [e for e in non_anchors if (not e.pinned) and e.role == "main_snapshot"]
            evictable_exps = [e for e in non_anchors if (not e.pinned) and e.role == "exploiter"]
            if evictable_mains:
                victim = evictable_mains[0]
            elif evictable_exps:
                victim = evictable_exps[0]
            else:
                # Even if all entries are pinned, strictly honor max_snapshots by dropping oldest non-anchor
                victim = sorted(non_anchors, key=lambda e: (int(e.generation), float(e.elo), e.policy_id))[0]
            self.entries = [e for e in self.entries if e is not victim]
            non_anchors = [e for e in self.entries if not e.is_anchor]

    def curate_in_memory(self, *, max_entries: int = 6, max_exploiters: int = 2, keep_ids: Tuple[str, ...] = ()):
        """Apply the same stratified curation policy to in-memory learned snapshots as the persistent disk pool."""
        anchors = [e for e in self.entries if e.is_anchor]
        learned = [e for e in self.entries if not e.is_anchor]
        if not learned:
            return
        keep_id_set = set(keep_ids)
        exploiters = sorted(
            [e for e in learned if e.role == "exploiter"],
            key=lambda e: (1 if e.policy_id in keep_id_set else 0, int(e.generation), float(e.elo), e.policy_id),
            reverse=True,
        )[: max(0, int(max_exploiters))]
        main_cap = max(0, int(max_entries) - len(exploiters))
        mains = [e for e in learned if e.role != "exploiter"]
        mains_by_gen = sorted(mains, key=lambda e: (int(e.generation), e.policy_id))
        kept_mains: List[PFSPPoolEntry] = []
        seen_main_ids = set()
        # Preserve explicitly requested keep_ids first
        for e in mains:
            if e.policy_id in keep_id_set and len(kept_mains) < main_cap:
                kept_mains.append(e)
                seen_main_ids.add(e.policy_id)
        if mains_by_gen and len(kept_mains) < main_cap and mains_by_gen[-1].policy_id not in seen_main_ids:
            kept_mains.append(mains_by_gen[-1])
            seen_main_ids.add(mains_by_gen[-1].policy_id)
        if len(mains_by_gen) >= 2 and len(kept_mains) < main_cap and mains_by_gen[0].policy_id not in seen_main_ids:
            kept_mains.append(mains_by_gen[0])
            seen_main_ids.add(mains_by_gen[0].policy_id)
        rem = sorted(
            [e for e in mains_by_gen if e.policy_id not in seen_main_ids],
            key=lambda e: (float(e.elo), int(e.generation), e.policy_id),
            reverse=True,
        )
        for e in rem:
            if len(kept_mains) >= main_cap:
                break
            kept_mains.append(e)
            seen_main_ids.add(e.policy_id)
        # Unpin older entries after curation so future snapshots can rotate cleanly
        final_learned = kept_mains + exploiters
        for e in final_learned:
            e.pinned = (e.policy_id in keep_id_set)
        self.entries = anchors + final_learned

    def sample_entry_readonly(
        self,
        entries_view: List[PFSPPoolEntry],
        rng: np.random.Generator,
        *,
        min_exploiter_prob: float = 0.0,
        priority_entry_id: Optional[str] = None,
        priority_prob: float = 0.0,
    ) -> PFSPPoolEntry:
        """Sample an opponent entry using PFSP probabilities without mutating pool RNG or stats.

        Supports BOTH:
        - `priority_entry_id` + `priority_prob`: guarantees direct exposure to the CURRENT-generation
          newly admitted Exploiter regardless of how many historical Exploiters live in the pool.
        - `min_exploiter_prob`: guarantees combined Exploiter sampling mass (including priority entry).
        """
        anchors = [e for e in entries_view if e.is_anchor]
        learned = [e for e in entries_view if not e.is_anchor]
        exploiters = [e for e in learned if e.role == "exploiter"]
        priority_entry = None
        if priority_entry_id:
            for e in learned:
                if e.policy_id == priority_entry_id:
                    priority_entry = e
                    break

        u = float(rng.random())
        non_anchor_budget = max(0.0, 1.0 - self.anchor_prob)
        eff_prio_prob = max(0.0, min(non_anchor_budget, float(priority_prob))) if priority_entry is not None else 0.0
        eff_exp_total = max(eff_prio_prob, min(non_anchor_budget, float(min_exploiter_prob))) if exploiters else eff_prio_prob
        other_exp_prob = max(0.0, eff_exp_total - eff_prio_prob) if exploiters else 0.0

        if not learned or u < self.anchor_prob:
            candidates = anchors
        elif priority_entry is not None and u < self.anchor_prob + eff_prio_prob:
            return priority_entry
        elif exploiters and u < self.anchor_prob + eff_prio_prob + other_exp_prob:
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
        priority_entry_id: Optional[str] = None,
        priority_prob: float = 0.0,
        arena_half: Optional[float] = None,
    ) -> Tuple[PFSPPoolEntry, JointTeamPolicy]:
        chosen = self.sample_entry_readonly(
            self.entries,
            self.rng,
            min_exploiter_prob=min_exploiter_prob,
            priority_entry_id=priority_entry_id,
            priority_prob=priority_prob,
        )
        return chosen, self.materialize(chosen, device=device, ideal_broadcast=ideal_broadcast, arena_half=arena_half)

    def materialize(
        self,
        entry: PFSPPoolEntry,
        device: torch.device | str,
        ideal_broadcast: bool = False,
        *,
        arena_half: Optional[float] = None,
    ) -> JointTeamPolicy:
        dev = torch.device(device)
        eff_ah = self.arena_half if arena_half is None else float(arena_half)
        if entry.leader_kind not in ("scripted", "learned"):
            raise ValueError(f"Invalid PFSP entry leader_kind: {entry.leader_kind!r}")
        if entry.leader_style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Invalid PFSP entry leader_style: {entry.leader_style!r}")
        if entry.follower_kind == "scripted":
            if entry.schema is not None:
                raise ValueError(f"Scripted PFSP anchor {entry.policy_id!r} must not carry a learned schema: {entry.schema!r}")
            if entry.follower_style not in ("balanced", "aggressive", "defensive"):
                raise ValueError(f"Invalid PFSP entry follower_style: {entry.follower_style!r}")
            return JointTeamPolicy.scripted(
                entry.follower_style,
                policy_id=entry.policy_id,
                arena_half=eff_ah,
                max_cache_age=self.max_cache_age,
                scripted_leader_ttl=self.scripted_leader_ttl,
                attack_splash_radius=self.attack_splash_radius,
                attack_splash_ratio=self.attack_splash_ratio,
            )
        if entry.follower_kind != "learned":
            raise ValueError(f"Invalid PFSP entry follower_kind: {entry.follower_kind!r}")

        # Validate schema and actor buffers strictly BEFORE instantiating any Actor (zero RNG side-effect on reject!)
        expected_schema = self._expected_snapshot_schema(entry.leader_kind)
        if not self._schema_exact_match(entry.schema, expected_schema):
            raise ValueError(
                f"Cannot materialize incompatible PFSP entry {entry.policy_id!r}: "
                f"schema={entry.schema!r} does not match {expected_schema!r}"
            )
        _validate_actor_buffers(
            entry.follower_state,
            entry.leader_state,
            leader_kind=entry.leader_kind,
            num_heads=self.num_heads,
            max_cache_age=self.max_cache_age,
            min_adaptive_ttl=self.min_adaptive_ttl,
            scripted_leader_ttl=self.scripted_leader_ttl,
        )
        _validate_actor_state_dicts_zero_rng(
            entry.follower_state,
            entry.leader_state,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            leader_kind=entry.leader_kind,
            max_cache_age=self.max_cache_age,
            min_adaptive_ttl=self.min_adaptive_ttl,
            scripted_leader_ttl=self.scripted_leader_ttl,
        )

        with torch.device("meta"):
            tmp_f = FollowerHybridActor(hidden_dim=self.hidden_dim, num_heads=self.num_heads, init_weights=False)
        assert entry.follower_state is not None
        f_actor = tmp_f.to_empty(device="cpu").to(dtype=torch.float32)
        f_actor.load_state_dict(entry.follower_state, strict=True)
        f_actor = f_actor.to(dev)
        f_actor.eval()

        l_actor = None
        s_leader = None
        if entry.leader_kind == "learned":
            with torch.device("meta"):
                tmp_l = LeaderActor(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    max_cache_age=self.max_cache_age,
                    min_adaptive_ttl=self.min_adaptive_ttl,
                    scripted_leader_ttl=self.scripted_leader_ttl,
                    init_weights=False,
                )
            assert entry.leader_state is not None
            l_actor = tmp_l.to_empty(device="cpu").to(dtype=torch.float32)
            l_actor.load_state_dict(entry.leader_state, strict=True)
            l_actor = l_actor.to(dev)
            l_actor.eval()
        else:
            s_leader = ScriptedLeaderPolicy(
                entry.leader_style,
                arena_half=eff_ah,
                max_cache_age=self.max_cache_age,
                scripted_leader_ttl=self.scripted_leader_ttl,
            )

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
    num_squads: int = DEFAULT_NUM_SQUADS,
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
    splash_dmg_totals = []
    nn_dists = []
    clump_rates = []
    vantage_rates = []
    col_fallback_rates = []
    uplink_del_rates = []
    team_uplink_del_rates = []
    direct_enemies_list = []
    relayed_enemies_list = []
    cached_local_enemies_list = []
    relayed_allies_list = []
    total_relayed_age_sum = 0.0
    total_relayed_slot_count = 0.0
    ttl_ally_samples: List[np.ndarray] = []
    ttl_enemy_samples: List[np.ndarray] = []
    max_pen_all = 0.0
    replay_frames = []

    for p_blue, p_red, n_g, swapped in sides_plan:
        env = BatchedTeamBattleEnv(
            num_followers=num_followers,
            num_squads=num_squads,
            num_envs=n_g,
            config=c,
            device=dev,
            auto_reset=False,
        )
        obs = env.reset(seed=seed, symmetric=True)
        finished = torch.zeros(n_g, dtype=torch.bool, device=dev)
        p0_team = 1 if swapped else 0

        if record_replay_first and not swapped:
            replay_frames.append(env.snapshot_frame(0))

        # Per-env accumulators while alive (includes terminal step; divided by steps_taken)
        sum_comm_att = torch.zeros(n_g, device=dev)
        sum_comm_del = torch.zeros(n_g, device=dev)
        sum_up_del = torch.zeros(n_g, device=dev)
        sum_team_up_del = torch.zeros(n_g, device=dev)
        sum_dir_e = torch.zeros(n_g, device=dev)
        sum_rel_e = torch.zeros(n_g, device=dev)
        sum_loc_e = torch.zeros(n_g, device=dev)
        sum_rel_a = torch.zeros(n_g, device=dev)
        sum_cov = torch.zeros(n_g, device=dev)
        sum_age = torch.zeros(n_g, device=dev)
        sum_wp = torch.zeros(n_g, device=dev)
        sum_heal = torch.zeros(n_g, device=dev)
        sum_dmg = torch.zeros(n_g, device=dev)
        sum_splash_dmg = torch.zeros(n_g, device=dev)
        sum_nn_dist = torch.zeros(n_g, device=dev)
        sum_clump_rate = torch.zeros(n_g, device=dev)
        pair_steps_taken = torch.zeros(n_g, device=dev)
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

            active_pre = ~finished
            p0_act = r_act if swapped else b_act
            l_raw = p0_act.get("l_raw") or {}
            l_alive_pre = active_pre & obs["leader_alive"][:, p0_team]
            if "eff_ttl_ally" in l_raw and "eff_ttl_enemy" in l_raw and l_alive_pre.any():
                ttl_ally_samples.append(l_raw["eff_ttl_ally"][l_alive_pre].detach().cpu().numpy())
                ttl_enemy_samples.append(l_raw["eff_ttl_enemy"][l_alive_pre].detach().cpu().numpy())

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
            sum_up_del += info["leader_uplink_delivery_rate"][:, p0_team] * af
            sum_team_up_del += info["team_uplink_delivery_rate"][:, p0_team] * af
            sum_dir_e += info["leader_direct_enemy_count"][:, p0_team] * af
            sum_rel_e += info["leader_relayed_enemy_count"][:, p0_team] * af
            sum_loc_e += info["leader_cached_local_enemy_count"][:, p0_team] * af
            sum_rel_a += info["leader_relayed_ally_count"][:, p0_team] * af
            total_relayed_age_sum += float((info["leader_relayed_age_sum"][:, p0_team] * af).sum().item())
            total_relayed_slot_count += float((info["leader_relayed_slot_count"][:, p0_team] * af).sum().item())
            sum_cov += info["cmd_coverage"][:, p0_team] * af
            sum_age += info["mean_cmd_age"][:, p0_team] * af
            sum_wp += info["mean_wp_dist"][:, p0_team] * af
            sum_heal += info["healing_done"][:, p0_team] * af
            sum_dmg += info["damage_dealt"][:, p0_team] * af
            sum_splash_dmg += info["splash_damage_dealt"][:, p0_team] * af
            pf = info["has_follower_pair"][:, p0_team] * af
            pair_steps_taken += pf
            sum_nn_dist += info["follower_nn_dist"][:, p0_team] * pf
            sum_clump_rate += info["follower_clump_rate"][:, p0_team] * pf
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
                fr = env.snapshot_frame(0)
                b_lraw = b_act.get("l_raw") or {}
                if "eff_ttl_ally" in b_lraw and "eff_ttl_enemy" in b_lraw:
                    fr["blue_eff_ttl_ally"] = float(b_lraw["eff_ttl_ally"][0].item())
                    fr["blue_eff_ttl_enemy"] = float(b_lraw["eff_ttl_enemy"][0].item())
                replay_frames.append(fr)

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
        uplink_del_rates.extend((sum_up_del / denom).cpu().tolist())
        team_uplink_del_rates.extend((sum_team_up_del / denom).cpu().tolist())
        direct_enemies_list.extend((sum_dir_e / denom).cpu().tolist())
        relayed_enemies_list.extend((sum_rel_e / denom).cpu().tolist())
        cached_local_enemies_list.extend((sum_loc_e / denom).cpu().tolist())
        relayed_allies_list.extend((sum_rel_a / denom).cpu().tolist())
        cmd_coverages.extend((sum_cov / denom).cpu().tolist())
        cmd_ages.extend((sum_age / denom).cpu().tolist())
        wp_dists.extend((sum_wp / denom).cpu().tolist())
        heal_totals.extend(sum_heal.cpu().tolist())
        dmg_totals.extend(sum_dmg.cpu().tolist())
        splash_dmg_totals.extend(sum_splash_dmg.cpu().tolist())
        valid_pair_ep = pair_steps_taken > 0.5
        if bool(valid_pair_ep.any().item()):
            p_denom = pair_steps_taken[valid_pair_ep]
            nn_dists.extend((sum_nn_dist[valid_pair_ep] / p_denom).cpu().tolist())
            clump_rates.extend((sum_clump_rate[valid_pair_ep] / p_denom).cpu().tolist())
        vantage_rates.extend((sum_vp / denom).cpu().tolist())
        col_fallback_rates.extend((sum_col_fb / denom).cpu().tolist())

    win_rate = p0_wins / max(1, total_games)
    score_rate = (p0_wins + 0.5 * draws) / max(1, total_games)

    def _ttl_stats(chunks: List[np.ndarray]) -> Optional[dict]:
        if not chunks:
            return None
        arr = np.concatenate(chunks, axis=0)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "count": int(arr.size),
        }

    ttl_ally_stat = _ttl_stats(ttl_ally_samples)
    ttl_enemy_stat = _ttl_stats(ttl_enemy_samples)
    mean_relayed_age = (
        float(total_relayed_age_sum / total_relayed_slot_count)
        if total_relayed_slot_count > 0.0
        else None
    )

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
        "mean_uplink_delivery_rate": float(np.mean(uplink_del_rates)),
        "mean_leader_uplink_delivery_rate": float(np.mean(uplink_del_rates)),
        "mean_team_uplink_delivery_rate": float(np.mean(team_uplink_del_rates)),
        "mean_direct_enemies": float(np.mean(direct_enemies_list)),
        "mean_relayed_enemies": float(np.mean(relayed_enemies_list)),
        "mean_cached_local_enemies": float(np.mean(cached_local_enemies_list)),
        "mean_relayed_allies": float(np.mean(relayed_allies_list)),
        "mean_relayed_age": mean_relayed_age,
        "total_relayed_slots": int(round(total_relayed_slot_count)),
        "mean_leader_ttl_ally": None if ttl_ally_stat is None else ttl_ally_stat["mean"],
        "mean_leader_ttl_enemy": None if ttl_enemy_stat is None else ttl_enemy_stat["mean"],
        "leader_ttl_ally_stats": ttl_ally_stat,
        "leader_ttl_enemy_stats": ttl_enemy_stat,
        "mean_cmd_coverage": float(np.mean(cmd_coverages)),
        "mean_cmd_age": float(np.mean(cmd_ages)),
        "mean_wp_dist": float(np.mean(wp_dists)),
        "mean_healing_done": float(np.mean(heal_totals)),
        "mean_damage_dealt": float(np.mean(dmg_totals)),
        "mean_splash_damage_dealt": float(np.mean(splash_dmg_totals)),
        "splash_damage_share": float(np.sum(splash_dmg_totals) / max(1e-6, float(np.sum(dmg_totals)))),
        "mean_follower_nn_dist": float(np.mean(nn_dists)) if nn_dists else 0.0,
        "mean_follower_clump_rate": float(np.mean(clump_rates)) if clump_rates else 0.0,
        "mean_leader_vantage_rate": float(np.mean(vantage_rates)),
        "collision_fallback_rate": float(np.mean(col_fallback_rates)),
        "max_penetration": float(max_pen_all),
        "replay_frames": replay_frames,
    }


def compute_base_protocol_signature(
    cfg: BattleConfig,
    scales: Tuple[int | str | Tuple[int, int] | ScenarioSpec, ...] = ((6, 2), (12, 3)),
    games_per_anchor: int = 8,
    seed: int = 2000,
) -> str:
    """Hash of base environment, `(N, M)` or multi-map scenarios, seeds, and scripted anchor version."""
    norm_scenarios = normalize_scenario_specs(scales, base_cfg=cfg)
    all_base_map = all(
        sc.arena_half == float(cfg.arena_half) and sc.max_steps == int(cfg.max_steps)
        for sc in norm_scenarios
    )
    payload = {
        "cfg": cfg.to_signature_dict(),
        "scales": [[int(sc.num_followers), int(sc.num_squads)] for sc in norm_scenarios],
        "games_per_anchor": int(games_per_anchor),
        "seed": int(seed),
        "anchors": ["balanced", "aggressive", "defensive"],
        "scripted_anchor_version": "v6_40m_varsquads_uplink_ttl_scout",
    }
    if not all_base_map:
        payload["scenarios"] = [
            [int(sc.num_followers), int(sc.num_squads), repr(float(sc.arena_half)), int(sc.max_steps)]
            for sc in norm_scenarios
        ]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    sc_str = "-".join(
        sc.key(base_arena_half=cfg.arena_half, base_max_steps=cfg.max_steps) for sc in norm_scenarios
    )
    return f"battle_v1:{digest}:NM={sc_str}:g={games_per_anchor}:s={seed}"


SCORE_FORMULA_VERSION = "v4_disjoint_dual_axis_v2"


def _policy_weight_digest_short(policy: JointTeamPolicy) -> str:
    """Compute a deterministic 16-hex identity over BOTH actors / scripted styles (never solely mutable policy_id)."""
    if policy.follower_kind == "learned" and policy.follower_actor is not None:
        from .mappo import _weights_digest_sha256
        f_st = policy.follower_actor.state_dict()
        l_st = policy.leader_actor.state_dict() if (policy.leader_kind == "learned" and policy.leader_actor is not None) else None
        base_hex = _weights_digest_sha256(f_st, l_st, policy.leader_kind)
        if policy.leader_kind == "scripted":
            s_style = policy.scripted_leader.style if policy.scripted_leader is not None else "none"
            s_ah = repr(float(policy.scripted_leader.arena_half)) if policy.scripted_leader is not None else "none"
            s_mca = int(policy.scripted_leader.max_cache_age) if policy.scripted_leader is not None else -1
            s_ttl = repr(float(policy.scripted_leader.scripted_leader_ttl)) if policy.scripted_leader is not None else "none"
            return hashlib.sha256(f"{base_hex}:sl={s_style}:ah={s_ah}:mca={s_mca}:ttl={s_ttl}".encode("utf-8")).hexdigest()[:16]
        return base_hex[:16]
    s_l_style = policy.scripted_leader.style if policy.scripted_leader is not None else "none"
    s_l_ah = repr(float(policy.scripted_leader.arena_half)) if policy.scripted_leader is not None else "none"
    s_l_mca = int(policy.scripted_leader.max_cache_age) if policy.scripted_leader is not None else -1
    s_l_ttl = repr(float(policy.scripted_leader.scripted_leader_ttl)) if policy.scripted_leader is not None else "none"
    s_f_style = policy.scripted_follower.style if policy.scripted_follower is not None else "none"
    s_f_ah = repr(float(policy.scripted_follower.arena_half) + 0.0) if policy.scripted_follower is not None else "none"
    s_f_sr = repr(float(policy.scripted_follower.attack_splash_radius) + 0.0) if policy.scripted_follower is not None else "none"
    s_f_srat = repr(float(policy.scripted_follower.attack_splash_ratio) + 0.0) if policy.scripted_follower is not None else "none"
    return hashlib.sha256(
        f"scripted:{policy.leader_kind}:{s_l_style}:ah={s_l_ah}:mca={s_l_mca}:ttl={s_l_ttl}:{policy.follower_kind}:{s_f_style}:fah={s_f_ah}:sr={s_f_sr}:srat={s_f_srat}:{policy.policy_id}".encode("utf-8")
    ).hexdigest()[:16]


def compute_canonical_eval_signature(
    cfg: BattleConfig,
    scales: Tuple[int | str | Tuple[int, int] | ScenarioSpec, ...] = ((6, 2), (12, 3)),
    games_per_anchor: int = 8,
    seed: int = 2000,
    *,
    league_panel_ids: Optional[List[str]] = None,
    league_games_per_opp: int = 8,
    anchor_floor: float = 0.70,
) -> str:
    if isinstance(anchor_floor, (bool, np.bool_)) or not isinstance(anchor_floor, (int, float, np.number)) or not math.isfinite(float(anchor_floor)) or not (0.0 <= float(anchor_floor) <= 1.0):
        raise ValueError(f"anchor_floor must be finite in [0, 1], got {anchor_floor!r}")
    norm_scenarios = normalize_scenario_specs(scales, base_cfg=cfg)
    base_sig = compute_base_protocol_signature(cfg, scales=norm_scenarios, games_per_anchor=games_per_anchor, seed=seed)
    meta_payload = {
        "formula": SCORE_FORMULA_VERSION,
        "anchor_floor": repr(float(anchor_floor)),
        "panel": [str(x) for x in league_panel_ids] if league_panel_ids else [],
        "league_games_per_opp": int(league_games_per_opp) if league_panel_ids else 0,
    }
    p_digest = hashlib.sha256(json.dumps(meta_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    if not league_panel_ids:
        return f"{base_sig}:ev={p_digest}"
    return f"{base_sig}:panel={p_digest}:lg={int(league_games_per_opp)}"


@torch.no_grad()
def evaluate_canonical_team_score(
    policy: JointTeamPolicy,
    *,
    cfg: Optional[BattleConfig] = None,
    scales: Tuple[int | str | Tuple[int, int] | ScenarioSpec, ...] = ((6, 2), (12, 3)),
    games_per_anchor: int = 8,
    seed: int = 2000,
    device: torch.device | str = DEFAULT_DEVICE,
    league_opponents: Optional[List[Tuple[str, str, JointTeamPolicy]]] = None,
    league_games_per_opp: int = 8,
    anchor_floor: float = 0.70,
) -> Dict[str, object]:
    """Deterministic dual-axis benchmark (scripted non-forgetting floor + optional frozen League panel).

    Qualification is strictly separated from ranking BOTH with AND without a league panel:
    - Qualified (`anchor_win_rate >= anchor_floor`): score >= 1.05 (disjoint upper band)
    - Disqualified (`anchor_win_rate < anchor_floor`): score <= 0.40 (disjoint lower band)
    A model failing `anchor_win_rate >= anchor_floor` can NEVER outrank a qualified model regardless
    of draw-heavy score_rate or HP margin.
    """
    c = cfg if cfg is not None else BattleConfig()
    norm_scenarios = normalize_scenario_specs(scales, base_cfg=c)
    if isinstance(games_per_anchor, (bool, np.bool_)) or int(games_per_anchor) < 2 or (int(games_per_anchor) % 2 != 0):
        raise ValueError(f"games_per_anchor must be an even integer >= 2, got {games_per_anchor!r}")
    if isinstance(anchor_floor, (bool, np.bool_)) or not isinstance(anchor_floor, (int, float, np.number)) or not math.isfinite(float(anchor_floor)) or not (0.0 <= float(anchor_floor) <= 1.0):
        raise ValueError(f"anchor_floor must be finite in [0, 1], got {anchor_floor!r}")
    anchors = ("balanced", "aggressive", "defensive")
    score_rates = []
    win_rates = []
    hp_margins = []
    comm_rates = []
    coverages = []
    per_scale_win_rate: Dict[str, float] = {}
    per_scale_cmd_coverage: Dict[str, float] = {}
    per_scale_hp_margin: Dict[str, float] = {}

    for s_idx, sc in enumerate(norm_scenarios):
        sc_cfg = sc.config_for(c)
        sc_k = sc.key(base_arena_half=c.arena_half, base_max_steps=c.max_steps)
        pol_sc = policy.for_arena_half(sc_cfg.arena_half)
        scale_wrs = []
        scale_covs = []
        scale_mgs = []
        for a_idx, style in enumerate(anchors):
            opp = JointTeamPolicy.scripted(
                style,
                arena_half=sc_cfg.arena_half,
                max_cache_age=sc_cfg.max_cache_age,
                scripted_leader_ttl=sc_cfg.scripted_leader_ttl,
                attack_splash_radius=sc_cfg.attack_splash_radius,
                attack_splash_ratio=sc_cfg.attack_splash_ratio,
            )
            res = evaluate_matchup(
                pol_sc, opp,
                num_followers=sc.num_followers,
                num_squads=sc.num_squads,
                num_games=games_per_anchor,
                cfg=sc_cfg,
                device=device,
                seed=seed + 100 * s_idx + 17 * a_idx,
                deterministic=True,
                swap_sides=True,
            )
            score_rates.append(res["score_rate"])
            win_rates.append(res["win_rate"])
            scale_wrs.append(res["win_rate"])
            hp_margins.append(res["mean_hp_margin"])
            scale_mgs.append(res["mean_hp_margin"])
            comm_rates.append(res["mean_comm_attempt_rate"])
            coverages.append(res["mean_cmd_coverage"])
            scale_covs.append(res["mean_cmd_coverage"])
        per_scale_win_rate[sc_k] = float(np.mean(scale_wrs))
        per_scale_cmd_coverage[sc_k] = float(np.mean(scale_covs))
        per_scale_hp_margin[sc_k] = float(np.mean(scale_mgs))

    mean_sr = float(np.mean(score_rates))
    mean_wr = float(np.mean(win_rates))
    mean_margin = float(np.mean(hp_margins))
    clamped_anchor_margin = max(-1.0, min(1.0, mean_margin))
    qualified = bool(mean_wr >= float(anchor_floor))
    base_sig = compute_base_protocol_signature(c, scales=norm_scenarios, games_per_anchor=games_per_anchor, seed=seed)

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
            # Always bind panel token to actual weight digest (never solely a reusable policy_id)
            weight_tok = _policy_weight_digest_short(opp_pol)
            league_panel_tokens.append(f"{opp_id}:{weight_tok}")
            opp_s_wrs, opp_s_srs, opp_s_margins = [], [], []
            for s_idx, sc in enumerate(norm_scenarios):
                sc_cfg = sc.config_for(c)
                res_l = evaluate_matchup(
                    policy.for_arena_half(sc_cfg.arena_half),
                    opp_pol.for_arena_half(sc_cfg.arena_half),
                    num_followers=sc.num_followers,
                    num_squads=sc.num_squads,
                    num_games=league_games_per_opp,
                    cfg=sc_cfg,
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
                "sha256": str(opp_hash or weight_tok),
                "weight_digest": weight_tok,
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
        clamped_league_margin = max(-1.0, min(1.0, league_hp_margin))

        # Strictly disjoint bands: qualified in [1.05, 2.15], disqualified in [-0.05, 0.40] -> zero inversion!
        if qualified:
            canonical_score = (
                1.10
                + 0.35 * mean_sr
                + 0.65 * league_score_rate
                + 0.05 * (0.35 * clamped_anchor_margin + 0.65 * clamped_league_margin)
            )
        else:
            canonical_score = 0.35 * mean_sr + 0.05 * clamped_anchor_margin
    else:
        # Strictly disjoint bands EVEN WITHOUT a league panel (qualified >= 1.05 > disqualified <= 0.40)!
        if qualified:
            canonical_score = 1.10 + 0.85 * mean_sr + 0.05 * clamped_anchor_margin
        else:
            canonical_score = 0.35 * mean_sr + 0.05 * clamped_anchor_margin

    eval_sig = compute_canonical_eval_signature(
        c,
        scales=norm_scenarios,
        games_per_anchor=games_per_anchor,
        seed=seed,
        league_panel_ids=league_panel_tokens if league_panel_tokens else None,
        league_games_per_opp=league_games_per_opp,
        anchor_floor=anchor_floor,
    )
    return {
        "score": float(canonical_score),
        "qualified": qualified,
        "anchor_floor": float(anchor_floor),
        "anchor_score_rate": mean_sr,
        "anchor_win_rate": mean_wr,
        "per_scale_win_rate": per_scale_win_rate,
        "per_scale_cmd_coverage": per_scale_cmd_coverage,
        "per_scale_hp_margin": per_scale_hp_margin,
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
