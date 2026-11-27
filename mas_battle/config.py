"""Configuration, role/squad assignment, and canonical checkpoint paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Role IDs
ROLE_LEADER = 0
ROLE_ATTACKER = 1
ROLE_HEALER = 2

# Observation & network layout schema version
OBS_VERSION = 1
OBS_LAYOUT = "v1_2d_hier_et_gossip_ptr"

# Fixed feature dimensions (completely decoupled from follower count N)
NUM_SQUADS = 2
K_CTX_ALLIES = 6
K_CTX_ENEMIES = 6
K_SKILL_CANDS = 6

FOLLOWER_SELF_DIM = 21
ENTITY_FEAT_DIM = 10
LEADER_SELF_DIM = 14
CRITIC_ENTITY_DIM = 15
CRITIC_GLOBAL_DIM = 14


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


@dataclass(frozen=True)
class BattleConfig:
    # Arena & timing
    arena_half: float = 10.0
    dt: float = 0.1
    max_steps: int = 250
    leader_cmd_interval: int = 10

    # Unit stats
    leader_max_hp: float = 220.0
    leader_max_speed: float = 1.8
    leader_dv_scale: float = 1.2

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

    skill_cooldown: int = 3

    # Vision & event-triggered multi-hop gossip
    vision_radius: float = 12.0
    leader_vision_radius: float = 16.0
    comm_radius: float = 6.5
    ideal_broadcast: bool = False
    theta_min: float = 0.05
    theta_max: float = 0.50
    comm_cooldown: int = 1
    cmd_relay_weight: float = 0.35
    new_neighbor_boost: float = 0.25
    max_silent_steps: int = 15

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

    def to_signature_dict(self) -> dict:
        raw = asdict(self)
        out = {}
        for k, v in raw.items():
            if isinstance(v, float):
                out[k] = repr(float(v))
            elif isinstance(v, bool):
                out[k] = bool(v)
            else:
                out[k] = v
        out["obs_version"] = OBS_VERSION
        out["obs_layout"] = OBS_LAYOUT
        out["k_ctx_allies"] = K_CTX_ALLIES
        out["k_ctx_enemies"] = K_CTX_ENEMIES
        out["k_skill_cands"] = K_SKILL_CANDS
        return out
