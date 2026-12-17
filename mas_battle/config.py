"""Configuration, role/squad assignment, and canonical checkpoint paths (v3: vantage points, strict FOV, collision)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import math
import numbers
import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Role IDs
ROLE_LEADER = 0
ROLE_ATTACKER = 1
ROLE_HEALER = 2

# Observation & network layout schema version
OBS_VERSION = 6
OBS_LAYOUT = "v6_40m_hier_et_gossip_ptr_vantage_fov_collision_league_uplink_ttl_varsquads"

# Fixed feature dimensions (completely decoupled from follower count N, squad count M, and vantage count K)
DEFAULT_NUM_SQUADS = 2
NUM_SQUADS = DEFAULT_NUM_SQUADS  # Default fallback ONLY; never used as a network/tensor shape dimension!
K_CTX_ALLIES = 6
K_CTX_ENEMIES = 6
K_SKILL_CANDS = 6
MAX_VANTAGE_POINTS = 6
VANTAGE_FEAT_DIM = 5

# Follower self: 24 strictly local, squad-ID-permutation-invariant features
FOLLOWER_SELF_DIM = 24
# Follower entity context: 9 geometric/role/range + same_squad (ch 9) + valid_f (ch 10, always last)
ENTITY_FEAT_DIM = 11
# Leader entity feats: 10 base entity channels (ch 6 = is_attacker for allies / is_leader for enemies) + age_norm + is_direct_sight
LEADER_ENTITY_FEAT_DIM = 12
# Leader self: 12 purely local/self features (fixed squad waypoints moved to variable-M leader_squad_feats!)
LEADER_SELF_DIM = 12
# Per-squad Leader token features (strictly local: current wp, rel_wp, dist, has_cmd, static roster frac, valid)
LEADER_SQUAD_FEAT_DIM = 8
CRITIC_ENTITY_DIM = 15
# Critic global: 11 squad-count-invariant global scalars (squad waypoints moved to variable-M critic_*_squads!)
CRITIC_GLOBAL_DIM = 11
# Per-squad centralized critic features: wp (2), alive_frac (1), mean_hp (1), alive_centroid (2)
CRITIC_SQUAD_DIM = 6

DEFAULT_TRAIN_SCALES: Tuple[Tuple[int, int], ...] = ((6, 2), (12, 3))
DEFAULT_EVAL_SCALES: Tuple[Tuple[int, int], ...] = ((6, 2), (12, 3), (20, 4))


def assign_squads_and_roles(
    num_followers: int,
    num_squads: int = DEFAULT_NUM_SQUADS,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Deterministically assign N >= 2*M followers into M >= 1 mixed (Attacker + Healer) squads.

    Returns:
        roles: length-(1+N) tuple where index 0 is ROLE_LEADER and indices 1..N are ATTACKER/HEALER.
        squads: length-(1+N) tuple where index 0 is -1 and indices 1..N are in 0..M-1.
    """
    if isinstance(num_squads, (bool, np.bool_)) or not isinstance(num_squads, numbers.Integral):
        raise ValueError(f"num_squads must be a positive integer, got {num_squads!r}")
    m = int(num_squads)
    if m < 1:
        raise ValueError(f"num_squads must be >= 1, got {num_squads!r}")

    if isinstance(num_followers, (bool, np.bool_)) or not isinstance(num_followers, numbers.Integral):
        raise ValueError(f"num_followers must be an integer >= 2*num_squads, got {num_followers!r}")
    n = int(num_followers)
    if n < 2 * m:
        raise ValueError(
            f"num_followers ({num_followers}) must be >= 2 * num_squads ({2 * m}) to form {m} mixed squad(s)"
        )

    base = n // m
    rem = n % m
    roles = [ROLE_LEADER]
    squads = [-1]

    for squad_id in range(m):
        sz = base + (1 if squad_id < rem else 0)
        num_healers = max(1, min(sz - 1, round(sz / 3.0)))
        num_attackers = sz - num_healers
        roles.extend([ROLE_ATTACKER] * num_attackers)
        roles.extend([ROLE_HEALER] * num_healers)
        squads.extend([squad_id] * sz)

    return tuple(roles), tuple(squads)


def parse_scale_spec(
    spec: int | str | Tuple[int, int] | Sequence[int],
    *,
    default_num_squads: int = DEFAULT_NUM_SQUADS,
) -> Tuple[int, int]:
    """Parse a single scale specification (`N`, `'N'`, `'N:M'`, or `(N, M)`) into a validated `(N, M)` tuple."""
    if isinstance(default_num_squads, (bool, np.bool_)) or not isinstance(default_num_squads, numbers.Integral) or int(default_num_squads) < 1:
        raise ValueError(f"default_num_squads must be a positive integer, got {default_num_squads!r}")
    def_m = int(default_num_squads)

    if isinstance(spec, (bool, np.bool_)):
        raise ValueError(f"Invalid boolean scale spec: {spec!r}")
    if isinstance(spec, numbers.Integral):
        n, m = int(spec), def_m
    elif isinstance(spec, str):
        s = spec.strip()
        if not s:
            raise ValueError("Empty scale spec string")
        if ":" in s:
            parts = s.split(":")
            if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
                raise ValueError(f"Invalid scale spec {spec!r}; expected 'N' or 'N:M'")
            n, m = int(parts[0].strip()), int(parts[1].strip())
        elif "x" in s.lower():
            parts = s.lower().split("x")
            if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
                raise ValueError(f"Invalid scale spec {spec!r}; expected 'N' or 'N:M'")
            n, m = int(parts[0].strip()), int(parts[1].strip())
        else:
            if not s.isdigit():
                raise ValueError(f"Invalid scale spec {spec!r}; expected 'N' or 'N:M'")
            n, m = int(s), def_m
    elif isinstance(spec, (tuple, list)) and len(spec) == 2:
        n_raw, m_raw = spec[0], spec[1]
        if (
            isinstance(n_raw, (bool, np.bool_)) or not isinstance(n_raw, numbers.Integral)
            or isinstance(m_raw, (bool, np.bool_)) or not isinstance(m_raw, numbers.Integral)
        ):
            raise ValueError(f"Scale spec tuple must contain two integers, got {spec!r}")
        n, m = int(n_raw), int(m_raw)
    else:
        raise ValueError(f"Unsupported scale spec {spec!r}; expected int, 'N:M', or (N, M)")

    if m < 1 or n < 2 * m:
        raise ValueError(f"Illegal scale spec (N={n}, M={m}): requires M >= 1 and N >= 2*M")
    return (n, m)


def normalize_scale_specs(
    scales: Sequence[int | str | Tuple[int, int]],
    *,
    default_num_squads: int = DEFAULT_NUM_SQUADS,
) -> Tuple[Tuple[int, int], ...]:
    """Normalize a non-empty sequence of scale specs into unique validated `((N, M), ...)` tuples."""
    if isinstance(scales, (str, bytes, dict)) or not isinstance(scales, Sequence) or len(scales) == 0:
        raise ValueError(f"scales must be a non-empty sequence of N or (N, M) specs, got {scales!r}")
    out = []
    seen = set()
    for item in scales:
        pair = parse_scale_spec(item, default_num_squads=default_num_squads)
        if pair in seen:
            raise ValueError(f"Duplicate scale spec {pair} in scales={scales!r}")
        seen.add(pair)
        out.append(pair)
    return tuple(out)


def scale_key(num_followers: int, num_squads: int) -> str:
    """Canonical collision-free dictionary key for a `(N, M)` scale pair."""
    return f"{int(num_followers)}x{int(num_squads)}"


@dataclass(frozen=True)
class ScenarioSpec:
    """Single battle scenario specification `(N, M, arena_half, max_steps)` for multi-map curriculum & eval."""

    num_followers: int
    num_squads: int
    arena_half: float = 20.0
    max_steps: int = 450

    def __post_init__(self):
        if isinstance(self.num_squads, (bool, np.bool_)) or not isinstance(self.num_squads, numbers.Integral) or int(self.num_squads) < 1:
            raise ValueError(f"ScenarioSpec.num_squads must be an int >= 1, got {self.num_squads!r}")
        if isinstance(self.num_followers, (bool, np.bool_)) or not isinstance(self.num_followers, numbers.Integral) or int(self.num_followers) < 2 * int(self.num_squads):
            raise ValueError(
                f"ScenarioSpec.num_followers ({self.num_followers!r}) must be an int >= 2*num_squads ({2 * int(self.num_squads)})"
            )
        if isinstance(self.arena_half, (bool, np.bool_)) or not isinstance(self.arena_half, numbers.Real) or not math.isfinite(float(self.arena_half)) or float(self.arena_half) <= 2.0:
            raise ValueError(f"ScenarioSpec.arena_half must be a finite real > 2.0, got {self.arena_half!r}")
        if isinstance(self.max_steps, (bool, np.bool_)) or not isinstance(self.max_steps, numbers.Integral) or int(self.max_steps) < 1:
            raise ValueError(f"ScenarioSpec.max_steps must be an int >= 1, got {self.max_steps!r}")
        object.__setattr__(self, "num_followers", int(self.num_followers))
        object.__setattr__(self, "num_squads", int(self.num_squads))
        object.__setattr__(self, "arena_half", float(self.arena_half))
        object.__setattr__(self, "max_steps", int(self.max_steps))

    @property
    def nm(self) -> Tuple[int, int]:
        return (self.num_followers, self.num_squads)

    def config_for(self, base_cfg: "BattleConfig") -> "BattleConfig":
        """Return a validated BattleConfig overriding only `arena_half` and `max_steps` for this scenario."""
        if float(base_cfg.arena_half) == self.arena_half and int(base_cfg.max_steps) == self.max_steps:
            return base_cfg
        return replace(base_cfg, arena_half=self.arena_half, max_steps=self.max_steps)

    def key(self, *, base_arena_half: float = 20.0, base_max_steps: int = 450) -> str:
        """Return legacy `NxM` key when matching base map exactly, or lossless `NxM@<ah>m<steps>` otherwise."""
        base_k = scale_key(self.num_followers, self.num_squads)
        if self.arena_half == float(base_arena_half) and self.max_steps == int(base_max_steps):
            return base_k
        ah_str = str(int(self.arena_half)) if self.arena_half.is_integer() else repr(self.arena_half)
        return f"{base_k}@{ah_str}m{self.max_steps}"


def parse_scenario_spec(
    spec: int | str | Tuple[int, int] | Tuple[int, int, float, int] | ScenarioSpec | Sequence[object],
    *,
    base_cfg: Optional["BattleConfig"] = None,
    default_num_squads: int = DEFAULT_NUM_SQUADS,
) -> ScenarioSpec:
    """Parse a single scale/scenario spec into a validated `ScenarioSpec`.

    Accepted forms:
    - `ScenarioSpec`
    - Legacy scale specs: `N`, `'N'`, `'N:M'`, `'NxM'`, `(N, M)` (inherits `base_cfg.arena_half` & `max_steps`)
    - Multi-map specs: `'N:M@<arena_half>'` (scales `max_steps` proportionally) or `'N:M@<arena_half>:<max_steps>'`
    - 4-tuple `(N, M, arena_half, max_steps)`
    """
    cfg_ref = base_cfg if base_cfg is not None else BattleConfig()
    if isinstance(spec, ScenarioSpec):
        spec.config_for(cfg_ref)  # Validate map geometry against cfg_ref (vantage/collision feasibility)
        return spec

    if isinstance(spec, str):
        s = spec.strip()
        if not s:
            raise ValueError("Empty scenario spec string")
        if "@" in s:
            parts = s.split("@")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(f"Invalid multi-map scenario spec {spec!r}; expected 'N:M@ah' or 'N:M@ah:max_steps'")
            n, m = parse_scale_spec(parts[0].strip(), default_num_squads=default_num_squads)
            map_part = parts[1].strip()
            if ":" in map_part:
                m_parts = map_part.split(":")
                if len(m_parts) != 2 or not m_parts[0].strip() or not m_parts[1].strip():
                    raise ValueError(f"Invalid map suffix in scenario spec {spec!r}")
                try:
                    ah = float(m_parts[0].strip())
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"Invalid arena_half in scenario spec {spec!r}") from exc
                if not m_parts[1].strip().isdigit():
                    raise ValueError(f"Invalid max_steps in scenario spec {spec!r}")
                ms = int(m_parts[1].strip())
            else:
                try:
                    ah = float(map_part)
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"Invalid arena_half in scenario spec {spec!r}") from exc
                if not math.isfinite(ah) or ah <= 2.0:
                    raise ValueError(f"Invalid arena_half in scenario spec {spec!r}")
                raw_ms = float(cfg_ref.max_steps) * (ah / float(cfg_ref.arena_half))
                if not math.isfinite(raw_ms) or raw_ms > 1_000_000_000.0:
                    raise ValueError(f"Scaled max_steps overflows valid range for scenario spec {spec!r}")
                ms = max(1, int(round(raw_ms)))
            sc = ScenarioSpec(num_followers=n, num_squads=m, arena_half=ah, max_steps=ms)
            sc.config_for(cfg_ref)
            return sc
        n, m = parse_scale_spec(s, default_num_squads=default_num_squads)
        return ScenarioSpec(num_followers=n, num_squads=m, arena_half=float(cfg_ref.arena_half), max_steps=int(cfg_ref.max_steps))

    if isinstance(spec, (tuple, list)) and len(spec) == 4:
        n_raw, m_raw, ah_raw, ms_raw = spec
        n, m = parse_scale_spec((n_raw, m_raw), default_num_squads=default_num_squads)
        sc = ScenarioSpec(num_followers=n, num_squads=m, arena_half=ah_raw, max_steps=ms_raw)
        sc.config_for(cfg_ref)
        return sc

    n, m = parse_scale_spec(spec, default_num_squads=default_num_squads)
    return ScenarioSpec(num_followers=n, num_squads=m, arena_half=float(cfg_ref.arena_half), max_steps=int(cfg_ref.max_steps))


def normalize_scenario_specs(
    specs: Sequence[int | str | Tuple[int, int] | Tuple[int, int, float, int] | ScenarioSpec],
    *,
    base_cfg: Optional["BattleConfig"] = None,
    default_num_squads: int = DEFAULT_NUM_SQUADS,
) -> Tuple[ScenarioSpec, ...]:
    """Normalize a non-empty sequence of scale/scenario specs into unique validated `ScenarioSpec` tuples."""
    if isinstance(specs, (str, bytes, dict)) or not isinstance(specs, Sequence) or len(specs) == 0:
        raise ValueError(f"scales/scenarios must be a non-empty sequence, got {specs!r}")
    cfg_ref = base_cfg if base_cfg is not None else BattleConfig()
    out = []
    seen = set()
    seen_keys = set()
    for item in specs:
        sc = parse_scenario_spec(item, base_cfg=cfg_ref, default_num_squads=default_num_squads)
        key_tup = (sc.num_followers, sc.num_squads, sc.arena_half, sc.max_steps)
        sc_k = sc.key(base_arena_half=cfg_ref.arena_half, base_max_steps=cfg_ref.max_steps)
        if key_tup in seen or sc_k in seen_keys:
            raise ValueError(f"Duplicate scenario spec {sc} (key={sc_k!r}) in specs={specs!r}")
        seen.add(key_tup)
        seen_keys.add(sc_k)
        out.append(sc)
    return tuple(out)


def scenario_key(
    sc: ScenarioSpec,
    *,
    base_arena_half: float = 20.0,
    base_max_steps: int = 450,
) -> str:
    return sc.key(base_arena_half=base_arena_half, base_max_steps=base_max_steps)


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
    attack_splash_radius: float = 2.5
    attack_splash_ratio: float = 0.50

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
    vantage_leader_vision_radius: float = 26.0
    vantage_leader_comm_arena_scale: float = 0.55
    vantage_leader_vision_arena_scale: float = 0.90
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
    cmd_disconnect_penalty: float = 0.0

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
                object.__setattr__(self, f.name, float(val) + 0.0)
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
        if self.vantage_leader_comm_arena_scale < 0.0:
            raise ValueError(
                f"vantage_leader_comm_arena_scale must be >= 0, got {self.vantage_leader_comm_arena_scale!r}"
            )
        if self.vantage_leader_vision_arena_scale < 0.0:
            raise ValueError(
                f"vantage_leader_vision_arena_scale must be >= 0, got {self.vantage_leader_vision_arena_scale!r}"
            )
        f32_max = float(np.finfo(np.float32).max)
        eff_vp_vis = self.effective_vantage_leader_vision_radius
        eff_vp_comm = self.effective_vantage_leader_comm_radius
        if not math.isfinite(eff_vp_vis) or eff_vp_vis > f32_max:
            raise ValueError(
                f"effective_vantage_leader_vision_radius ({eff_vp_vis!r}) must be finite and <= float32 max"
            )
        if not math.isfinite(eff_vp_comm) or eff_vp_comm > f32_max:
            raise ValueError(
                f"effective_vantage_leader_comm_radius ({eff_vp_comm!r}) must be finite and <= float32 max"
            )
        if self.attack_splash_radius < 0.0 or self.attack_splash_radius > (f32_max - 1.0):
            raise ValueError(
                f"attack_splash_radius ({self.attack_splash_radius!r}) must be in [0, float32 max - 1]"
            )
        if not (0.0 <= self.attack_splash_ratio <= 1.0):
            raise ValueError(
                f"attack_splash_ratio ({self.attack_splash_ratio!r}) must be in [0, 1]"
            )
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
        if self.cmd_disconnect_penalty < 0.0:
            raise ValueError(f"cmd_disconnect_penalty must be >= 0, got {self.cmd_disconnect_penalty!r}")

    @property
    def effective_vantage_leader_vision_radius(self) -> float:
        """Arena-scaled Leader direct vision radius when standing on a vantage point.

        Equals `max(vantage_leader_vision_radius, vantage_leader_vision_arena_scale * arena_half)`
        (e.g. 26.0 m on 40m arena, 36.0 m on 80m arena under defaults).
        """
        return max(
            float(self.vantage_leader_vision_radius),
            float(self.vantage_leader_vision_arena_scale) * float(self.arena_half),
        )

    @property
    def effective_vantage_leader_comm_radius(self) -> float:
        """Arena-scaled Leader outbound command radius when standing on a vantage point.

        Equals `max(vantage_leader_comm_radius, vantage_leader_comm_arena_scale * arena_half)`
        (e.g. 16.0 m on 40m arena, 22.0 m on 80m arena under defaults). Follower relay and
        Follower -> Leader uplink receive radius remain strictly fixed at `comm_radius` (8.0 m).
        """
        return max(
            float(self.vantage_leader_comm_radius),
            float(self.vantage_leader_comm_arena_scale) * float(self.arena_half),
        )

    def to_signature_dict(self) -> dict:
        out = {}
        for f in fields(self):
            val = getattr(self, f.name)
            default_val = f.default
            if f.name == "cmd_disconnect_penalty" and float(val) == 0.0:
                continue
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
                out[f.name] = repr(float(val) + 0.0)
            elif isinstance(val, (bool, np.bool_)):
                out[f.name] = bool(val)
            elif isinstance(val, numbers.Integral):
                out[f.name] = int(val)
            elif isinstance(val, numbers.Real):
                if not math.isfinite(float(val)):
                    raise ValueError(f"BattleConfig.{f.name} must be finite for signature, got {val!r}")
                out[f.name] = repr(float(val) + 0.0)
            else:
                out[f.name] = val
        out["obs_version"] = OBS_VERSION
        out["obs_layout"] = OBS_LAYOUT
        out["k_ctx_allies"] = K_CTX_ALLIES
        out["k_ctx_enemies"] = K_CTX_ENEMIES
        out["k_skill_cands"] = K_SKILL_CANDS
        out["entity_feat_dim"] = ENTITY_FEAT_DIM
        out["leader_self_dim"] = LEADER_SELF_DIM
        out["leader_entity_feat_dim"] = LEADER_ENTITY_FEAT_DIM
        out["leader_squad_feat_dim"] = LEADER_SQUAD_FEAT_DIM
        out["critic_squad_dim"] = CRITIC_SQUAD_DIM
        out["max_vantage_points"] = MAX_VANTAGE_POINTS
        out["vantage_feat_dim"] = VANTAGE_FEAT_DIM
        return out
