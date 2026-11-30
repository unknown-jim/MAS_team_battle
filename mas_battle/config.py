"""Configuration, role/squad assignment, and canonical checkpoint paths (v3: vantage points, strict FOV, collision)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
import numbers
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Role IDs
ROLE_LEADER = 0
ROLE_ATTACKER = 1
ROLE_HEALER = 2

# Observation & network layout schema version
OBS_VERSION = 5
OBS_LAYOUT = "v5_40m_hier_et_gossip_ptr_vantage_fov_collision_league_uplink_ttl"

# Fixed feature dimensions (completely decoupled from follower count N and vantage count K)
NUM_SQUADS = 2
K_CTX_ALLIES = 6
K_CTX_ENEMIES = 6
K_SKILL_CANDS = 6
MAX_VANTAGE_POINTS = 6
VANTAGE_FEAT_DIM = 5

# Follower self: original 21 local features + 3 canonical nearest-vantage features (rel_x, rel_y, dist)
FOLLOWER_SELF_DIM = 24
ENTITY_FEAT_DIM = 10
# Leader entity feats: 10 base entity channels + age_norm + is_direct_sight
LEADER_ENTITY_FEAT_DIM = 12
# Leader self: 15 purely local/self features (NO global alive counts!)
LEADER_SELF_DIM = 15
CRITIC_ENTITY_DIM = 15
# Critic global: original 16 + self_leader_on_vantage + opp_leader_on_vantage
CRITIC_GLOBAL_DIM = 18


def assign_squads_and_roles(num_followers: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Deterministically assign N >= 4 followers into M=2 mixed (Attacker + Healer) squads.

    Returns:
        roles: length-(1+N) tuple where index 0 is ROLE_LEADER and indices 1..N are ATTACKER/HEALER.
        squads: length-(1+N) tuple where index 0 is -1 and indices 1..N are 0 (Alpha) or 1 (Bravo).
    """
    n = int(num_followers)
    if n < 4:
        raise ValueError(f"num_followers must be >= 4 to form 2 mixed squads, got {num_followers}")

    squad0_size = (n + 1) // 2
    squad1_size = n - squad0_size
    roles = [ROLE_LEADER]
    squads = [-1]

    for squad_id, sz in ((0, squad0_size), (1, squad1_size)):
        num_healers = max(1, min(sz - 1, round(sz / 3.0)))
        num_attackers = sz - num_healers
        roles.extend([ROLE_ATTACKER] * num_attackers)
        roles.extend([ROLE_HEALER] * num_healers)
        squads.extend([squad_id] * sz)

    return tuple(roles), tuple(squads)


def canonical_best_model_path(models_dir: str | Path | None = None) -> str:
    """Return the single canonical repository checkpoint path for MAPPO team policy."""
    if models_dir is None:
        env_dir = os.getenv("CANONICAL_MODELS_DIR", "").strip()
        root = Path(env_dir) if env_dir else (REPO_ROOT / "models")
    else:
        root = Path(models_dir)
    return str(root / "best_team_mappo.pt")


def canonical_league_pool_dir(models_dir: str | Path | None = None) -> str:
    """Return the curated persistent league opponent pool directory."""
    if models_dir is None:
        env_dir = os.getenv("CANONICAL_MODELS_DIR", "").strip()
        root = Path(env_dir) if env_dir else (REPO_ROOT / "models")
    else:
        root = Path(models_dir)
    return str(root / "league_pool")


def deterministic_vantage_fallback_points(
    count: int,
    arena_half: float,
    vantage_radius: float,
) -> Tuple[Tuple[float, float], ...]:
    """Build a deterministic C_2-symmetric vantage layout of `count` points inside arena bounds.

    Scales proportionally with `arena_half` (both large 40m arenas and compact arenas) and
    includes a 15°-rotated regular hexagon fallback for K=6 tight arenas.
    """
    ah = float(arena_half)
    lim = ah - float(vantage_radius)
    min_sep = 2.0 * float(vantage_radius) + 1.0
    # Primary column-pair symmetric layout scaled proportionally to arena_half
    rx = min(lim, max(0.45 * ah, min_sep))
    ry = min(lim, max(0.60 * ah, min_sep))
    fb_reps = ((rx, -ry), (rx, 0.0), (rx, ry))
    pts = [(0.0, 0.0)] if (count % 2 == 1) else []
    for px, py in fb_reps[: (count // 2)]:
        pts.append((px, py))
        pts.append((-px, -py))
    cand = tuple(pts[:count])
    if _vantage_layout_feasible(cand, ah, vantage_radius):
        return cand

    # Compact tight-arena C_2-symmetric fallbacks:
    # 1) Exact square corners for K=4 (feasible whenever min_sep/2 <= lim, e.g. ah=5.0, r=2.2)
    if count == 4:
        c_sq = min(lim, max(0.5 * min_sep + 1e-3, 0.55 * lim))
        sq_cand = ((c_sq, c_sq), (-c_sq, -c_sq), (c_sq, -c_sq), (-c_sq, c_sq))
        if _vantage_layout_feasible(sq_cand, ah, vantage_radius):
            return sq_cand

    # 2) Exact regular polygon circumradius fallback (2*num_pairs vertices, optional center for odd K)
    if count >= 2:
        num_pairs = count // 2
        has_center = (count % 2 == 1)
        poly_r_min = min_sep / max(1e-6, 2.0 * math.sin(math.pi / (2.0 * num_pairs)))
        if has_center:
            poly_r_min = max(poly_r_min, min_sep)
        for angle_deg in (45.0, 15.0, 0.0, 30.0):
            base_rad = math.radians(angle_deg)
            # Compute max axis-aligned scale allowed by box [-lim, lim]^2 at this rotation
            max_proj = max(
                max(abs(math.cos(base_rad + (math.pi * p_i) / float(num_pairs))),
                    abs(math.sin(base_rad + (math.pi * p_i) / float(num_pairs))))
                for p_i in range(num_pairs)
            )
            r_cap = lim / max(1e-6, max_proj)
            if poly_r_min > r_cap + 1e-6:
                continue
            ring_r = min(r_cap, max(poly_r_min + 1e-3, 0.70 * r_cap))
            ring_pts = [(0.0, 0.0)] if has_center else []
            for p_i in range(num_pairs):
                theta = base_rad + (math.pi * p_i) / float(num_pairs)
                px = ring_r * math.cos(theta)
                py = ring_r * math.sin(theta)
                ring_pts.append((px, py))
                ring_pts.append((-px, -py))
            ring_cand = tuple(ring_pts[:count])
            if _vantage_layout_feasible(ring_cand, ah, vantage_radius):
                return ring_cand

    return cand


def _vantage_layout_feasible(
    pts: Tuple[Tuple[float, float], ...],
    arena_half: float,
    vantage_radius: float,
) -> bool:
    lim = float(arena_half) - float(vantage_radius) + 1e-6
    min_sep = 2.0 * float(vantage_radius) + 1.0 - 1e-6
    for x, y in pts:
        if abs(x) > lim or abs(y) > lim:
            return False
    for i in range(len(pts)):
        xi, yi = pts[i]
        for j in range(i + 1, len(pts)):
            xj, yj = pts[j]
            if ((xi - xj) ** 2 + (yi - yj) ** 2) ** 0.5 < min_sep:
                return False
    return True


@dataclass(frozen=True)
class BattleConfig:
    # Arena & timing (v4: 40m x 40m large battlefield, 45s match)
    arena_half: float = 20.0
    dt: float = 0.1
    max_steps: int = 450
    leader_cmd_interval: int = 10

    # Unit stats & rigid collision radii
    leader_max_hp: float = 220.0
    leader_max_speed: float = 1.8
    leader_dv_scale: float = 1.2
    leader_radius: float = 0.55

    attacker_max_hp: float = 100.0
    attacker_max_speed: float = 2.5
    attacker_dv_scale: float = 1.5
    attack_range: float = 3.5
    attack_damage: float = 18.0

    healer_max_hp: float = 110.0
    healer_max_speed: float = 2.4
    healer_dv_scale: float = 1.5
    heal_range: float = 4.0
    heal_amount: float = 15.0

    follower_radius: float = 0.45
    collision_max_iters: int = 32
    collision_tol: float = 1e-2
    collision_early_exit_tol: float = 1e-3

    skill_cooldown: int = 3

    # Strict local vision, strategic vantage points & event-triggered multi-hop gossip (scaled for 40m x 40m)
    vision_radius: float = 8.5
    leader_vision_radius: float = 10.5
    comm_radius: float = 8.0

    vantage_min_count: int = 3
    vantage_max_count: int = 6
    vantage_radius: float = 2.2
    vantage_leader_comm_radius: float = 16.0
    vantage_leader_vision_radius: float = 17.0
    vantage_comm_cost_scale: float = 0.35

    ideal_broadcast: bool = False
    theta_min: float = 0.05
    theta_max: float = 0.50
    comm_cooldown: int = 1
    cmd_relay_weight: float = 0.35
    new_neighbor_boost: float = 0.25
    max_silent_steps: int = 15

    # v5: Bidirectional ally+enemy uplink vision gossip & Leader adaptive TTL
    max_cache_age: int = 80
    min_adaptive_ttl: float = 5.0
    scripted_leader_ttl: float = 35.0
    uplink_enemy_weight: float = 0.36
    uplink_ally_weight: float = 0.20
    uplink_refresh_ticks: int = 4

    # Reward & RL discount
    gamma: float = 0.99
    gae_lambda: float = 0.95
    hp_potential_scale: float = 2.0
    leader_hp_weight: float = 1.0
    ko_win_reward: float = 5.0
    timeout_win_reward: float = 2.5
    comm_penalty: float = 0.015

    # Network & PPO defaults
    hidden_dim: int = 128
    num_heads: int = 4
    actor_microbatch_rows: int = 4096

    def __post_init__(self):
        # Strictly validate & canonicalize all declared scalar fields by default type:
        # - int fields reject booleans and non-integers (e.g. max_steps=3.5), canonicalizing np.integer -> int
        # - float fields reject booleans and non-finite values, canonicalizing int/np.floating -> Python float
        # - bool fields reject non-booleans, canonicalizing np.bool_ -> Python bool
        for f in fields(self):
            val = getattr(self, f.name)
            default_val = f.default
            if isinstance(default_val, bool):
                if not isinstance(val, (bool, np.bool_)):
                    raise ValueError(f"BattleConfig.{f.name} must be a bool, got {val!r}")
                object.__setattr__(self, f.name, bool(val))
            elif isinstance(default_val, int):
                if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Integral):
                    raise ValueError(f"BattleConfig.{f.name} must be an integer, got {val!r}")
                object.__setattr__(self, f.name, int(val))
            elif isinstance(default_val, float):
                if (
                    isinstance(val, (bool, np.bool_))
                    or not isinstance(val, numbers.Real)
                    or not math.isfinite(float(val))
                ):
                    raise ValueError(f"BattleConfig.{f.name} must be a finite real number, got {val!r}")
                object.__setattr__(self, f.name, float(val))
            elif not isinstance(val, (bool, np.bool_)) and isinstance(val, numbers.Real):
                if not math.isfinite(float(val)):
                    raise ValueError(f"BattleConfig.{f.name} must be finite, got {val!r}")
        if isinstance(self.hidden_dim, bool) or not isinstance(self.hidden_dim, int) or self.hidden_dim <= 0 or (self.hidden_dim % 2 != 0):
            raise ValueError(f"hidden_dim must be a positive even integer, got {self.hidden_dim!r}")
        if isinstance(self.num_heads, bool) or not isinstance(self.num_heads, int) or self.num_heads <= 0 or (self.hidden_dim % self.num_heads != 0):
            raise ValueError(f"hidden_dim ({self.hidden_dim}) must be divisible by positive num_heads ({self.num_heads})")
        if self.arena_half <= 2.0:
            raise ValueError(f"arena_half must be > 2.0, got {self.arena_half}")
        if self.leader_radius <= 0.0 or self.follower_radius <= 0.0:
            raise ValueError("leader_radius and follower_radius must be positive")
        if max(self.leader_radius, self.follower_radius) >= self.arena_half - 0.5:
            raise ValueError("unit collision radius too large for arena_half")
        if self.collision_max_iters < 1 or self.collision_tol <= 0.0 or self.collision_early_exit_tol < 0.0:
            raise ValueError("collision_max_iters must be >= 1, collision_tol > 0, and collision_early_exit_tol >= 0")
        if self.vantage_min_count < 1 or self.vantage_min_count > self.vantage_max_count or self.vantage_max_count > MAX_VANTAGE_POINTS:
            raise ValueError(
                f"vantage counts must satisfy 1 <= min ({self.vantage_min_count}) <= "
                f"max ({self.vantage_max_count}) <= MAX_VANTAGE_POINTS ({MAX_VANTAGE_POINTS})"
            )
        if self.vantage_radius <= 0.0 or self.vantage_radius >= self.arena_half - 0.5:
            raise ValueError(f"Invalid vantage_radius {self.vantage_radius} for arena_half {self.arena_half}")
        for cnt in range(self.vantage_min_count, self.vantage_max_count + 1):
            fb_pts = deterministic_vantage_fallback_points(cnt, self.arena_half, self.vantage_radius)
            if len(fb_pts) != cnt or not _vantage_layout_feasible(fb_pts, self.arena_half, self.vantage_radius):
                raise ValueError(
                    f"Infeasible vantage configuration: count={cnt}, arena_half={self.arena_half}, "
                    f"vantage_radius={self.vantage_radius}"
                )
        if self.vantage_leader_comm_radius < self.comm_radius:
            raise ValueError("vantage_leader_comm_radius must be >= comm_radius")
        if self.vantage_leader_vision_radius < self.leader_vision_radius:
            raise ValueError("vantage_leader_vision_radius must be >= leader_vision_radius")
        if not (0.0 <= self.vantage_comm_cost_scale <= 1.0):
            raise ValueError(f"vantage_comm_cost_scale must be in [0, 1], got {self.vantage_comm_cost_scale}")
        if self.attack_range > self.vision_radius or self.heal_range > self.vision_radius:
            raise ValueError(
                f"skill ranges (attack={self.attack_range}, heal={self.heal_range}) "
                f"must not exceed follower vision_radius ({self.vision_radius})"
            )
        if isinstance(self.max_cache_age, bool) or not isinstance(self.max_cache_age, int) or self.max_cache_age < 1 or self.max_cache_age > 1_000_000:
            raise ValueError(f"max_cache_age must be an int in [1, 1_000_000], got {self.max_cache_age!r}")
        if (
            isinstance(self.min_adaptive_ttl, bool)
            or not isinstance(self.min_adaptive_ttl, numbers.Real)
            or not math.isfinite(float(self.min_adaptive_ttl))
            or not (0.0 < float(self.min_adaptive_ttl) < float(self.max_cache_age))
        ):
            raise ValueError(
                f"min_adaptive_ttl must satisfy 0 < min_adaptive_ttl ({self.min_adaptive_ttl!r}) "
                f"< max_cache_age ({self.max_cache_age!r})"
            )
        if (
            isinstance(self.scripted_leader_ttl, bool)
            or not isinstance(self.scripted_leader_ttl, numbers.Real)
            or not math.isfinite(float(self.scripted_leader_ttl))
            or not (0.0 < float(self.scripted_leader_ttl) <= float(self.max_cache_age))
        ):
            raise ValueError(
                f"scripted_leader_ttl must satisfy 0 < scripted_leader_ttl ({self.scripted_leader_ttl!r}) "
                f"<= max_cache_age ({self.max_cache_age!r})"
            )
        if self.uplink_enemy_weight < 0.0 or self.uplink_ally_weight < 0.0:
            raise ValueError("uplink_enemy_weight and uplink_ally_weight must be >= 0")
        if isinstance(self.uplink_refresh_ticks, bool) or not isinstance(self.uplink_refresh_ticks, int) or self.uplink_refresh_ticks < 1:
            raise ValueError(f"uplink_refresh_ticks must be an int >= 1, got {self.uplink_refresh_ticks!r}")

    def to_signature_dict(self) -> dict:
        out = {}
        for f in fields(self):
            val = getattr(self, f.name)
            default_val = f.default
            if isinstance(default_val, bool):
                if not isinstance(val, (bool, np.bool_)):
                    raise ValueError(f"BattleConfig.{f.name} must be a bool for signature, got {val!r}")
                out[f.name] = bool(val)
            elif isinstance(default_val, int):
                if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Integral):
                    raise ValueError(f"BattleConfig.{f.name} must be an integer for signature, got {val!r}")
                out[f.name] = int(val)
            elif isinstance(default_val, float):
                if (
                    isinstance(val, (bool, np.bool_))
                    or not isinstance(val, numbers.Real)
                    or not math.isfinite(float(val))
                ):
                    raise ValueError(f"BattleConfig.{f.name} must be a finite real for signature, got {val!r}")
                out[f.name] = repr(float(val))
            elif isinstance(val, (bool, np.bool_)):
                out[f.name] = bool(val)
            elif isinstance(val, numbers.Integral):
                out[f.name] = int(val)
            elif isinstance(val, numbers.Real):
                if not math.isfinite(float(val)):
                    raise ValueError(f"BattleConfig.{f.name} must be finite for signature, got {val!r}")
                out[f.name] = repr(float(val))
            else:
                out[f.name] = val
        out["obs_version"] = OBS_VERSION
        out["obs_layout"] = OBS_LAYOUT
        out["k_ctx_allies"] = K_CTX_ALLIES
        out["k_ctx_enemies"] = K_CTX_ENEMIES
        out["k_skill_cands"] = K_SKILL_CANDS
        out["leader_entity_feat_dim"] = LEADER_ENTITY_FEAT_DIM
        out["max_vantage_points"] = MAX_VANTAGE_POINTS
        out["vantage_feat_dim"] = VANTAGE_FEAT_DIM
        return out
