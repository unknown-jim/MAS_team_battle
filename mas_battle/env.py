"""Vectorized 2D dual-team hierarchical command-and-control battle environment (v3).

Key v3 invariants (aligned with DEA Red Team & audit):
- Exact C_2 (180-degree swap-team + negate-coords) equivariance across spawns, vantage points,
  rigid-body collision resolution, observations, combat, and communication.
- Random-count & random-position Vantage Points (globally known landmarks): when a team's alive
  Leader stands inside a vantage circle, its direct outgoing comm radius boosts (6.5 -> 12.0),
  its local vision radius boosts (8.5 -> 13.5), and the team's comm penalty scales by 0.35x.
- Strict local FOV for BOTH Leader and Follower (zero global alive counts, zero out-of-FOV
  entity features/masks, sentinel -1 on invalid skill candidate IDs, dead observers zeroed).
- Synchronous Jacobi rigid-body collision projection with exact C_2 tie-breaking, wall-radius
  clamping, early exit on convergence, and per-env fallback to pre-step feasible pos_t if
  residual penetration exceeds collision_tol (guarantees zero overlap violation).
- Post-projection true displacement velocity v_next = (p_next - p_t) / dt on step-end survivors
  (zeroed for newly killed units), never artificially clamped after projection.
- Single command clock + double-buffered dynamic-radius multi-hop event-triggered gossip
  (dead Leader stops ideal & gossip broadcasts without wiping existing follower caches).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

from .config import (
    BattleConfig,
    CRITIC_ENTITY_DIM,
    CRITIC_GLOBAL_DIM,
    CRITIC_SQUAD_DIM,
    DEFAULT_DEVICE,
    DEFAULT_NUM_SQUADS,
    ENTITY_FEAT_DIM,
    FOLLOWER_SELF_DIM,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    LEADER_ENTITY_FEAT_DIM,
    LEADER_SELF_DIM,
    LEADER_SQUAD_FEAT_DIM,
    MAX_VANTAGE_POINTS,
    ROLE_ATTACKER,
    ROLE_HEALER,
    ROLE_LEADER,
    VANTAGE_FEAT_DIM,
    assign_squads_and_roles,
    deterministic_vantage_fallback_points,
)


def _default_canonical_waypoints(num_squads: int, arena_half: float, device: torch.device) -> torch.Tensor:
    """Build C_2-equivariant default canonical waypoints of shape (M, 2) before seq=1 is issued."""
    m = int(num_squads)
    ah = float(arena_half)
    wp_scale = max(1.0, 0.20 * ah) / 2.0
    if m == 1:
        return torch.zeros((1, 2), dtype=torch.float32, device=device)
    y_amp = min(max(0.5, ah - 1.5), 3.0 * wp_scale * (1.0 + 0.25 * max(0, m - 2)))
    ys = torch.linspace(y_amp, -y_amp, m, dtype=torch.float32, device=device)
    xs = torch.zeros_like(ys)
    return torch.stack([xs, ys], dim=-1)


def _clip_norm_2d(vec: torch.Tensor, max_norm: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
    scale = torch.clamp(max_norm.unsqueeze(-1) / (norm + 1e-8), max=1.0)
    return vec * scale


def _build_c2_tie_directions(num_agents: int, device: torch.device) -> torch.Tensor:
    """Build exact C_2-equivariant unit tie-break directions U of shape (2*A, 2*A, 2).

    Guarantees for ALL i != j (where S swaps team 0 <-> 1 keeping agent id a):
      1) Antisymmetry:      U[j, i] == -U[i, j]
      2) C_2 equivariance:  U[S(i), S(j)] == -U[i, j]
      (for cross-team pairs, C[a, b] = U[(0,a), (1,b)] satisfies C[a, b] == C[b, a])
    """
    A = int(num_agents)
    total = 2 * A
    U = torch.zeros((total, total, 2), dtype=torch.float32, device=device)

    for a in range(A):
        for b in range(a + 1, A):
            # Within-team pair (a < b)
            ang = ((a * 31 + b * 17 + 11) % 360) * (math.pi / 180.0)
            ux, uy = math.cos(ang), math.sin(ang)
            # Blue (team 0)
            U[a, b, 0], U[a, b, 1] = ux, uy
            U[b, a, 0], U[b, a, 1] = -ux, -uy
            # Red (team 1): exact negation of Blue so U[S(i), S(j)] == -U[i, j]
            U[A + a, A + b, 0], U[A + a, A + b, 1] = -ux, -uy
            U[A + b, A + a, 0], U[A + b, A + a, 1] = ux, uy

    for a in range(A):
        for b in range(A):
            # Cross-team pair Blue a vs Red b: symmetric key (min(a,b), max(a,b)) guarantees C[a,b] == C[b,a]!
            lo, hi = (a, b) if a <= b else (b, a)
            ang = ((lo * 43 + hi * 19 + 7) % 360) * (math.pi / 180.0)
            ux, uy = math.cos(ang), math.sin(ang)
            U[a, A + b, 0], U[a, A + b, 1] = ux, uy
            U[A + b, a, 0], U[A + b, a, 1] = -ux, -uy

    return U


class BatchedTeamBattleEnv:
    """Vectorized 2D two-team battle environment for arbitrary follower count N >= 2*M and squad count M >= 1."""

    def __init__(
        self,
        num_followers: int = 6,
        num_envs: int = 32,
        config: BattleConfig | None = None,
        device: torch.device | str = DEFAULT_DEVICE,
        auto_reset: bool = True,
        num_squads: int = DEFAULT_NUM_SQUADS,
    ):
        self.cfg = config if config is not None else BattleConfig()
        roles_tup, squads_tup = assign_squads_and_roles(num_followers, num_squads)
        self.num_followers = int(num_followers)
        self.num_squads = int(num_squads)
        self.num_agents = 1 + self.num_followers  # 0=Leader, 1..N=Followers
        self.num_envs = int(num_envs)
        if self.num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.device = torch.device(device)
        self.auto_reset = bool(auto_reset)

        self.roles = torch.tensor(roles_tup, dtype=torch.long, device=self.device)  # (A,)
        self.squads = torch.tensor(squads_tup, dtype=torch.long, device=self.device)  # (A,)
        self.follower_roles = self.roles[1:]  # (N,)
        self.follower_squads = self.squads[1:]  # (N,)

        # Role one-hots & static per-squad membership/roster fractions (zero alive leak!)
        self._follower_role_oh = torch.zeros(self.num_followers, 3, device=self.device)
        self._follower_role_oh.scatter_(1, self.follower_roles.unsqueeze(1), 1.0)
        self._agent_role_oh = torch.zeros(self.num_agents, 3, device=self.device)
        self._agent_role_oh.scatter_(1, self.roles.unsqueeze(1), 1.0)

        M = self.num_squads
        sq_ids_m = torch.arange(M, dtype=torch.long, device=self.device)
        self._follower_squad_mem = (self.follower_squads.unsqueeze(1) == sq_ids_m.unsqueeze(0))  # (N, M) bool
        self._squad_roster_counts = self._follower_squad_mem.to(torch.float32).sum(dim=0).clamp(min=1.0)  # (M,)
        self._squad_size_frac = self._squad_roster_counts / float(max(1, self.num_followers))  # (M,)
        # Pairwise same-squad lookup (N, A): True iff follower i and agent j >= 1 belong to the same squad
        self._ally_same_squad_mat = (
            (self.follower_squads.unsqueeze(1) == self.squads.unsqueeze(0))
            & (self.squads.unsqueeze(0) >= 0)
        )  # (N, A) bool

        # Per-unit static stat vectors (A,)
        max_hp = torch.empty(self.num_agents, dtype=torch.float32, device=self.device)
        max_spd = torch.empty(self.num_agents, dtype=torch.float32, device=self.device)
        dv_scale = torch.empty(self.num_agents, dtype=torch.float32, device=self.device)
        radii = torch.empty(self.num_agents, dtype=torch.float32, device=self.device)
        for idx, r in enumerate(roles_tup):
            if r == ROLE_LEADER:
                max_hp[idx] = self.cfg.leader_max_hp
                max_spd[idx] = self.cfg.leader_max_speed
                dv_scale[idx] = self.cfg.leader_dv_scale
                radii[idx] = self.cfg.leader_radius
            elif r == ROLE_ATTACKER:
                max_hp[idx] = self.cfg.attacker_max_hp
                max_spd[idx] = self.cfg.attacker_max_speed
                dv_scale[idx] = self.cfg.attacker_dv_scale
                radii[idx] = self.cfg.follower_radius
            else:
                max_hp[idx] = self.cfg.healer_max_hp
                max_spd[idx] = self.cfg.healer_max_speed
                dv_scale[idx] = self.cfg.healer_dv_scale
                radii[idx] = self.cfg.follower_radius
        self.max_hp = max_hp
        self.max_speed = max_spd
        self.dv_scale = dv_scale
        self.radii = radii

        # Precomputed collision solver buffers for (2*A) flattened entities
        self._flat_radii = torch.cat([radii, radii], dim=0)  # (2A,)
        self._flat_min_dist = self._flat_radii.unsqueeze(0) + self._flat_radii.unsqueeze(1)  # (2A, 2A)
        self._flat_wall_lim = (self.cfg.arena_half - self._flat_radii).view(1, 2 * self.num_agents, 1)
        self._flat_eye = torch.eye(2 * self.num_agents, dtype=torch.bool, device=self.device).unsqueeze(0)
        self._tie_dirs = _build_c2_tie_directions(self.num_agents, self.device)  # (2A, 2A, 2)

        self._team_signs = torch.tensor([1.0, -1.0], dtype=torch.float32, device=self.device)
        self._default_wp_world = torch.zeros(2, M, 2, dtype=torch.float32, device=self.device)
        base_wp = _default_canonical_waypoints(M, self.cfg.arena_half, self.device)
        self._default_wp_world[0] = base_wp
        self._default_wp_world[1] = -base_wp

        # State tensors: shape (E, 2, A, ...)
        E, A = self.num_envs, self.num_agents
        self.pos = torch.zeros(E, 2, A, 2, dtype=torch.float32, device=self.device)
        self.vel = torch.zeros(E, 2, A, 2, dtype=torch.float32, device=self.device)
        self.hp = torch.zeros(E, 2, A, dtype=torch.float32, device=self.device)
        self.alive = torch.ones(E, 2, A, dtype=torch.bool, device=self.device)
        self.skill_cd = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.step_count = torch.zeros(E, dtype=torch.long, device=self.device)

        # Random vantage points per episode: (E, MAX_VANTAGE_POINTS, 2) + valid mask
        self.vantage_pos = torch.zeros(E, MAX_VANTAGE_POINTS, 2, dtype=torch.float32, device=self.device)
        self.vantage_mask = torch.zeros(E, MAX_VANTAGE_POINTS, dtype=torch.bool, device=self.device)

        # Command & multi-hop event-triggered gossip state
        self.leader_waypoints = torch.zeros(E, 2, M, 2, dtype=torch.float32, device=self.device)
        self.leader_cmd_seq = torch.zeros(E, 2, dtype=torch.long, device=self.device)
        self.leader_cmd_issued_tick = torch.zeros(E, 2, dtype=torch.long, device=self.device)

        self.known_waypoints = torch.zeros(E, 2, A, M, 2, dtype=torch.float32, device=self.device)
        self.known_cmd_seq = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.known_cmd_issued_tick = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)

        self.bcast_pos = torch.zeros(E, 2, A, 2, dtype=torch.float32, device=self.device)
        self.bcast_vel = torch.zeros(E, 2, A, 2, dtype=torch.float32, device=self.device)
        self.bcast_cmd_seq = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.comm_cd = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.silent_steps = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.prev_comm_adj = torch.zeros(E, 2, A, A, dtype=torch.bool, device=self.device)
        self.last_delivered_from = torch.full((E, 2, A), -1, dtype=torch.long, device=self.device)
        # v6.3: Per-tick primary attack hit epicenters (indexed by defending team) for splash visualization
        self.last_hit_mask = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        self.last_hit_pos = torch.zeros(E, 2, A, 2, dtype=torch.float32, device=self.device)

        # v5: Per-agent local belief tables in world-frame coordinates (strictly local FOV + max-tick Gossip relay)
        N = self.num_followers
        self.bel_ally_pos = torch.zeros(E, 2, A, N, 2, dtype=torch.float32, device=self.device)
        self.bel_ally_vel = torch.zeros(E, 2, A, N, 2, dtype=torch.float32, device=self.device)
        self.bel_ally_hp = torch.zeros(E, 2, A, N, dtype=torch.float32, device=self.device)
        self.bel_ally_alive = torch.zeros(E, 2, A, N, dtype=torch.bool, device=self.device)
        self.bel_ally_tick = torch.full((E, 2, A, N), -1, dtype=torch.long, device=self.device)
        self.bel_ally_from_uplink = torch.zeros(E, 2, A, N, dtype=torch.bool, device=self.device)
        self.direct_ally_seen = torch.zeros(E, 2, A, N, dtype=torch.bool, device=self.device)

        self.bel_enemy_pos = torch.zeros(E, 2, A, A, 2, dtype=torch.float32, device=self.device)
        self.bel_enemy_vel = torch.zeros(E, 2, A, A, 2, dtype=torch.float32, device=self.device)
        self.bel_enemy_hp = torch.zeros(E, 2, A, A, dtype=torch.float32, device=self.device)
        self.bel_enemy_alive = torch.zeros(E, 2, A, A, dtype=torch.bool, device=self.device)
        self.bel_enemy_tick = torch.full((E, 2, A, A), -1, dtype=torch.long, device=self.device)
        self.bel_enemy_from_uplink = torch.zeros(E, 2, A, A, dtype=torch.bool, device=self.device)
        self.direct_enemy_seen = torch.zeros(E, 2, A, A, dtype=torch.bool, device=self.device)

        # Per-follower last-actually-broadcast uplink belief state (never faked at reset)
        self.bcast_ally_tick = torch.full((E, 2, N, N), -1, dtype=torch.long, device=self.device)
        self.bcast_ally_alive = torch.zeros(E, 2, N, N, dtype=torch.bool, device=self.device)
        self.bcast_enemy_tick = torch.full((E, 2, N, A), -1, dtype=torch.long, device=self.device)
        self.bcast_enemy_alive = torch.zeros(E, 2, N, A, dtype=torch.bool, device=self.device)

        # Frozen candidate mappings for the current step's observations (for exact action execution)
        self._cur_skill_cand_ids = torch.full((E, 2, self.num_followers, K_SKILL_CANDS), -1, dtype=torch.long, device=self.device)
        self._cur_skill_mask = torch.zeros(E, 2, self.num_followers, 1 + K_SKILL_CANDS, dtype=torch.bool, device=self.device)

        self.reset(seed=42)

    def _leader_on_vantage(
        self,
        pos: torch.Tensor,
        alive: torch.Tensor,
        *,
        vantage_pos: Optional[torch.Tensor] = None,
        vantage_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single shared predicate: (B, 2) bool — True iff team's alive Leader stands inside any valid vantage circle."""
        # pos: (B, 2, A, 2), vp_pos: (B, MAX_VP, 2), vp_mask: (B, MAX_VP)
        vp_pos = self.vantage_pos if vantage_pos is None else vantage_pos
        vp_mask = self.vantage_mask if vantage_mask is None else vantage_mask
        l_pos = pos[:, :, 0, :]  # (B, 2, 2)
        diff = l_pos.unsqueeze(2) - vp_pos.unsqueeze(1)  # (B, 2, MAX_VP, 2)
        dist = torch.linalg.norm(diff, dim=-1)  # (B, 2, MAX_VP)
        inside_any = ((dist <= self.cfg.vantage_radius) & vp_mask.unsqueeze(1)).any(dim=-1)
        return alive[:, :, 0] & inside_any

    def _compute_comm_adj(
        self,
        pos: torch.Tensor,
        alive: torch.Tensor,
        leader_on_vantage: torch.Tensor,
    ) -> torch.Tensor:
        """Compute (E, 2, A, A) directed adjacency adj[e, t, rx, tx] = rx can receive from tx.

        When team t's Leader is on a vantage point, ONLY Leader's direct outgoing radius (tx == 0)
        expands from comm_radius to effective_vantage_leader_comm_radius; follower relay (tx >= 1) stays comm_radius.
        """
        E = pos.shape[0]
        A = self.num_agents
        dist = torch.cdist(pos, pos)  # (E, 2, A, A)
        tx_radius = torch.full((E, 2, 1, A), self.cfg.comm_radius, dtype=pos.dtype, device=pos.device)
        eff_l_comm = torch.where(
            leader_on_vantage,
            torch.full_like(tx_radius[:, :, 0, 0], self.cfg.effective_vantage_leader_comm_radius),
            torch.full_like(tx_radius[:, :, 0, 0], self.cfg.comm_radius),
        )
        tx_radius[:, :, 0, 0] = eff_l_comm
        within = dist <= tx_radius
        eye = torch.eye(A, dtype=torch.bool, device=pos.device).view(1, 1, A, A)
        both_alive = alive.unsqueeze(-1) & alive.unsqueeze(-2)
        return within & (~eye) & both_alive

    def _compute_penetration(self, pos: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        """Compute per-env max rigid-body pair penetration / wall excess WITHOUT modifying `pos`.

        Returns `+inf` for any env containing non-finite coordinates on alive units.
        """
        K, _, A, _ = pos.shape
        total = 2 * A
        P = pos.reshape(K, total, 2)
        M = alive.reshape(K, total)
        lim = self._flat_wall_lim
        min_d = self._flat_min_dist.unsqueeze(0)
        eye = self._flat_eye
        both_alive = M.unsqueeze(2) & M.unsqueeze(1) & (~eye)

        row_nonfinite = (~torch.isfinite(P) & M.unsqueeze(-1)).any(dim=(1, 2))
        P_safe = torch.where(torch.isfinite(P), P, torch.zeros_like(P))
        diff = P_safe.unsqueeze(2) - P_safe.unsqueeze(1)
        dist = torch.linalg.norm(diff, dim=-1)
        overlap = torch.where(both_alive, (min_d - dist).clamp(min=0.0), torch.zeros_like(dist))
        pair_pen = overlap.amax(dim=(1, 2))
        wall_excess = torch.where(M.unsqueeze(-1), (P_safe.abs() - lim).clamp(min=0.0), torch.zeros_like(P_safe)).amax(dim=(1, 2))
        max_pen = torch.maximum(pair_pen, wall_excess)
        return torch.where(row_nonfinite, torch.full_like(max_pen, float("inf")), max_pen)

    def _resolve_collisions(
        self,
        pos: torch.Tensor,              # (K, 2, A, 2)
        alive: torch.Tensor,            # (K, 2, A) bool
        *,
        fallback_pos: Optional[torch.Tensor] = None,  # (K, 2, A, 2) feasible pre-step positions
        max_iters: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Synchronous C_2-equivariant Jacobi rigid-body collision projection with per-env convergence masking.

        Dead units (alive == False) never collide, never push, and never move.
        Each environment stops updating as soon as its own residual <= `collision_early_exit_tol`,
        preventing crowded environments from perturbing already-converged environments in the same batch.
        If any env is non-finite or still exceeds `collision_tol` after `max_iters` and `fallback_pos`
        is provided, that env cleanly reverts to `fallback_pos`.
        """
        K, _, A, _ = pos.shape
        total = 2 * A
        P = pos.reshape(K, total, 2).clone()
        M = alive.reshape(K, total)
        lim = self._flat_wall_lim
        min_d = self._flat_min_dist.unsqueeze(0)  # (1, 2A, 2A)
        eye = self._flat_eye                      # (1, 2A, 2A)
        tie_dirs = self._tie_dirs.unsqueeze(0)    # (1, 2A, 2A, 2)

        both_alive = M.unsqueeze(2) & M.unsqueeze(1) & (~eye)  # (K, 2A, 2A)
        fell_back = torch.zeros(K, dtype=torch.bool, device=pos.device)

        # Immediately isolate non-finite alive inputs so NaN/Inf never corrupts batch reductions
        init_nonfinite = (~torch.isfinite(P) & M.unsqueeze(-1)).any(dim=(1, 2))
        if init_nonfinite.any() and fallback_pos is not None:
            fell_back = fell_back | init_nonfinite
            fb_flat = fallback_pos.reshape(K, total, 2)
            P = torch.where(init_nonfinite.view(K, 1, 1), fb_flat, P)

        # Clamp alive finite positions inside wall clearance
        alive_finite = M.unsqueeze(-1) & torch.isfinite(P)
        P = torch.where(alive_finite, torch.clamp(P, -lim, lim), P)

        n_iters = self.cfg.collision_max_iters if max_iters is None else int(max_iters)
        early_tol = float(self.cfg.collision_early_exit_tol)

        for it in range(max(1, n_iters)):
            row_nf = (~torch.isfinite(P) & M.unsqueeze(-1)).any(dim=(1, 2))
            P_safe = torch.where(torch.isfinite(P), P, torch.zeros_like(P))
            diff = P_safe.unsqueeze(2) - P_safe.unsqueeze(1)  # (K, 2A, 2A, 2)
            dist = torch.linalg.norm(diff, dim=-1)  # (K, 2A, 2A)
            overlap = torch.where(both_alive, (min_d - dist).clamp(min=0.0), torch.zeros_like(dist))
            pair_pen = overlap.amax(dim=(1, 2))
            wall_excess = torch.where(M.unsqueeze(-1), (P_safe.abs() - lim).clamp(min=0.0), torch.zeros_like(P_safe)).amax(dim=(1, 2))
            env_active = (~row_nf) & (torch.maximum(pair_pen, wall_excess) > early_tol)
            # Check host early-exit on iter 0 and every 4th iter (converged envs are already frozen by upd_mask)
            if (it == 0 or (it & 3) == 3) and not bool(env_active.any().item()):
                break

            has_sep = dist > 1e-6
            safe_dir = torch.where(
                has_sep.unsqueeze(-1),
                diff / dist.clamp(min=1e-6).unsqueeze(-1),
                tie_dirs.expand(K, total, total, 2),
            )
            disp_raw = (0.5 * overlap.unsqueeze(-1) * safe_dir).sum(dim=2)  # (K, 2A, 2)
            deg = (overlap > 0.0).to(P.dtype).sum(dim=2, keepdim=True).clamp(min=1.0)
            P_cand = torch.clamp(P_safe + disp_raw / torch.sqrt(deg), -lim, lim)
            upd_mask = (M & env_active.unsqueeze(1)).unsqueeze(-1)
            P = torch.where(upd_mask, P_cand, P)

        max_pen = self._compute_penetration(P.reshape(K, 2, A, 2), alive)

        if fallback_pos is not None:
            bad = (~torch.isfinite(max_pen)) | (max_pen > float(self.cfg.collision_tol))
            if bad.any():
                fell_back = fell_back | bad
                fb_flat = fallback_pos.reshape(K, total, 2)
                P = torch.where(bad.view(K, 1, 1), fb_flat, P)
                max_pen = self._compute_penetration(P.reshape(K, 2, A, 2), alive)

        return P.reshape(K, 2, A, 2), max_pen, fell_back

    def _sample_vantage_points(
        self,
        k: int,
        gen: Optional[torch.Generator],
        *,
        symmetric: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample random-count, random-position non-overlapping vantage points inside arena bounds.

        When `symmetric=True`, guarantees exact C_2 invariance ({-v : v in V} == V):
        odd counts include (0, 0) plus (K-1)//2 mirror pairs; even counts are K//2 mirror pairs.
        If random rejection fails its retry budget for an env, replaces the ENTIRE map for that env
        with a provably feasible deterministic symmetric layout.
        """
        ah = float(self.cfg.arena_half)
        lim = ah - float(self.cfg.vantage_radius)
        min_sep = 2.0 * float(self.cfg.vantage_radius) + 1.0
        # Strategic midfield band scaled proportionally across the entire arena (supports 40m+ & compact arenas)
        x_lo = min(lim * 0.45, max(0.08 * ah, 0.55 * min_sep))
        x_hi = min(lim, 0.72 * ah)
        if x_lo > x_hi:
            x_lo = 0.0
        y_hi = min(lim, 0.78 * ah)

        vp_pos = torch.zeros((k, MAX_VANTAGE_POINTS, 2), dtype=torch.float32)
        vp_mask = torch.zeros((k, MAX_VANTAGE_POINTS), dtype=torch.bool)

        k_counts = torch.randint(
            self.cfg.vantage_min_count,
            self.cfg.vantage_max_count + 1,
            (k,),
            generator=gen,
            device=self.device,
        ).cpu().tolist()

        # Draw CPU random uniforms from a deterministic generator synced with `gen`
        cpu_gen = torch.Generator(device="cpu")
        if gen is not None:
            seed_draw = int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device=self.device).item())
            cpu_gen.manual_seed(seed_draw)
        else:
            cpu_gen.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))

        for e in range(k):
            count = int(k_counts[e])
            accepted = None
            if symmetric:
                num_pairs = count // 2
                has_center = (count % 2 == 1)
                for _attempt in range(32):
                    pts = [(0.0, 0.0)] if has_center else []
                    ok_map = True
                    for _p in range(num_pairs):
                        placed = False
                        for _t in range(24):
                            rx = float(x_lo + (x_hi - x_lo) * torch.rand((), generator=cpu_gen).item())
                            ry = float(-y_hi + 2.0 * y_hi * torch.rand((), generator=cpu_gen).item())
                            # Check mirror pair (+p, -p) distance to each other AND to all existing pts
                            if (2.0 * math.hypot(rx, ry)) < min_sep:
                                continue
                            if abs(rx) > lim or abs(ry) > lim:
                                continue
                            if all(
                                math.hypot(rx - ex, ry - ey) >= min_sep and math.hypot(-rx - ex, -ry - ey) >= min_sep
                                for ex, ey in pts
                            ):
                                pts.append((rx, ry))
                                pts.append((-rx, -ry))
                                placed = True
                                break
                        if not placed:
                            ok_map = False
                            break
                    if ok_map and len(pts) == count:
                        accepted = pts
                        break
                if accepted is None:
                    # Whole-map deterministic symmetric fallback (never partially mixes random prefix)
                    accepted = list(deterministic_vantage_fallback_points(count, self.cfg.arena_half, self.cfg.vantage_radius))
            else:
                for _attempt in range(32):
                    pts = []
                    ok_map = True
                    for _i in range(count):
                        placed = False
                        for _t in range(24):
                            rx = float(-x_hi + 2.0 * x_hi * torch.rand((), generator=cpu_gen).item())
                            ry = float(-y_hi + 2.0 * y_hi * torch.rand((), generator=cpu_gen).item())
                            if abs(rx) > lim or abs(ry) > lim:
                                continue
                            if all(math.hypot(rx - ex, ry - ey) >= min_sep for ex, ey in pts):
                                pts.append((rx, ry))
                                placed = True
                                break
                        if not placed:
                            ok_map = False
                            break
                    if ok_map and len(pts) == count:
                        accepted = pts
                        break
                if accepted is None:
                    accepted = list(deterministic_vantage_fallback_points(count, self.cfg.arena_half, self.cfg.vantage_radius))

            for idx, (vx, vy) in enumerate(accepted):
                vp_pos[e, idx, 0] = vx
                vp_pos[e, idx, 1] = vy
                vp_mask[e, idx] = True

        return vp_pos.to(self.device), vp_mask.to(self.device)

    def _team_hp_potential(self, hp: torch.Tensor) -> torch.Tensor:
        """Compute Phi_team(s) for both teams: shape (E, 2)."""
        hp_frac = hp / self.max_hp.view(1, 1, self.num_agents)
        leader_part = self.cfg.leader_hp_weight * hp_frac[:, :, 0]
        follower_part = hp_frac[:, :, 1:].mean(dim=-1)
        return leader_part + follower_part

    def reset(
        self,
        env_ids: Optional[torch.Tensor] = None,
        *,
        seed: Optional[int] = None,
        symmetric: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Reset specified environments (or all) to t=0 with non-overlapping spawns and random vantage points."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).flatten()
            if ids.numel() == 0:
                return self.get_observations()

        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        k = int(ids.numel())
        A = self.num_agents

        def _rand(shape):
            return torch.rand(shape, generator=gen, device=self.device)

        # Sample random vantage points strictly for `ids` (committed atomically after spawn feasibility passes)
        vp_p, vp_m = self._sample_vantage_points(k, gen, symmetric=symmetric)

        # Scale-adaptive structured jittered grid spawn so both compact arenas and 40m x 40m 21v21 start non-overlapping!
        blue_pos = torch.zeros(k, A, 2, dtype=torch.float32, device=self.device)
        ah = float(self.cfg.arena_half)
        lim_l = ah - float(self.cfg.leader_radius)
        lim_f = ah - float(self.cfg.follower_radius)
        spacing = max(1.15, 2.5 * float(self.cfg.follower_radius) + 0.15)

        l_x_mag = min(max(0.2, lim_l - 0.5), 0.82 * ah)
        l_x_jit = min(0.6, 0.06 * ah)
        l_y_jit = min(2.4, 0.16 * ah)
        blue_pos[:, 0, 0] = -l_x_mag + (_rand((k,)) - 0.5) * l_x_jit
        blue_pos[:, 0, 1] = (_rand((k,)) - 0.5) * l_y_jit

        # Place followers on M squad grids symmetrically along y with guaranteed inter-squad separation
        # and cohesive staging distance from Leader (stays connected at t=0 even on 80m x 80m arenas!).
        M = self.num_squads
        sq_members = [[i for i in range(1, A) if int(self.squads[i].item()) == m] for m in range(M)]
        avail_y = 2.0 * max(0.5, lim_f - 0.45)
        band_h = avail_y / float(max(1, M))
        max_rows = max(1, min(4, int(math.floor(band_h / spacing))))
        sq_shapes = []
        for members in sq_members:
            sz = max(1, len(members))
            cols = max(1, int(math.ceil(sz / float(max_rows))))
            rows = max(1, int(math.ceil(sz / float(cols))))
            sq_shapes.append((rows, cols))
        max_used_rows = max(r for r, _ in sq_shapes)
        max_used_cols = max(c for _, c in sq_shapes)

        # Keep staging offset behind front line bounded by radio range so t=0 opening orders propagate cleanly
        staging_gap = min(0.28 * ah, 0.72 * float(self.cfg.comm_radius))
        x_front_base = max(0.3, min(lim_f - 0.6, l_x_mag - staging_gap))
        # Ensure back columns stay inside [-lim_f + 0.4, ...]
        x_front_mag = max(0.3, min(x_front_base, lim_f - 0.4 - (max_used_cols - 1) * spacing))
        # Odd M has a center squad on y=0: ensure its back column stays strictly clear of own Leader!
        if M % 2 == 1:
            mid_cols = sq_shapes[M // 2][1]
            leader_clear = float(self.cfg.leader_radius) + float(self.cfg.follower_radius) + 0.5
            max_x_front_for_mid = l_x_mag - (mid_cols - 1) * spacing - leader_clear
            if max_x_front_for_mid >= 0.3:
                x_front_mag = min(x_front_mag, max_x_front_for_mid)
            else:
                x_front_mag = max(0.3, min(x_front_mag, max_x_front_for_mid))
                l_x_mag = min(lim_l - 0.15, x_front_mag + (mid_cols - 1) * spacing + leader_clear)
                blue_pos[:, 0, 0] = -l_x_mag + (_rand((k,)) - 0.5) * min(l_x_jit, 0.25)

        if M == 1:
            y_centers = [0.0]
        else:
            y_cap = max(0.0, lim_f - 0.4 - 0.5 * (max_used_rows - 1) * spacing)
            y_needed = 0.5 * float(M - 1) * float(max_used_rows) * spacing
            y_target_raw = min(lim_f - 0.5, 0.28 * ah * min(2.1, 1.0 + 0.35 * max(0, M - 2)))
            comm_y_cap = (
                0.70 * float(self.cfg.comm_radius)
                if M == 2
                else 0.5 * float(M - 1) * 0.80 * float(self.cfg.comm_radius)
            )
            y_preferred = min(y_target_raw, comm_y_cap)
            y_outer = min(y_cap, max(y_needed, y_preferred))
            y_centers = [y_outer * (1.0 - 2.0 * m / float(M - 1)) for m in range(M)]

        f_jit = min(0.20, max(0.05, 0.15 * spacing))

        def _place_squad(member_ids, y_center: float, rows: int, out_buf: torch.Tensor):
            for m_i, a_idx in enumerate(member_ids):
                c_i = m_i // rows
                r_i = m_i % rows
                # Attackers slightly ahead, healers slightly back via column ordering
                x_base = -x_front_mag - c_i * spacing
                y_offset = (r_i - 0.5 * (rows - 1)) * spacing
                y_base = y_center + y_offset
                out_buf[:, a_idx, 0] = x_base + (_rand((k,)) - 0.5) * f_jit
                out_buf[:, a_idx, 1] = y_base + (_rand((k,)) - 0.5) * f_jit

        for m in range(M):
            _place_squad(sq_members[m], y_centers[m], sq_shapes[m][0], blue_pos)
        blue_pos[:, 0] = torch.clamp(blue_pos[:, 0], -lim_l, lim_l)
        blue_pos[:, 1:] = torch.clamp(blue_pos[:, 1:], -lim_f, lim_f)

        if symmetric:
            red_pos = -blue_pos
        else:
            red_pos = torch.zeros(k, A, 2, dtype=torch.float32, device=self.device)
            red_pos[:, 0, 0] = l_x_mag + (_rand((k,)) - 0.5) * l_x_jit
            red_pos[:, 0, 1] = (_rand((k,)) - 0.5) * l_y_jit
            for m in range(M):
                _place_squad(sq_members[m], y_centers[m], sq_shapes[m][0], red_pos)
            red_pos[:, 1:, 0] = -red_pos[:, 1:, 0]
            red_pos[:, 1:, 1] = -red_pos[:, 1:, 1]
            red_pos[:, 0] = torch.clamp(red_pos[:, 0], -lim_l, lim_l)
            red_pos[:, 1:] = torch.clamp(red_pos[:, 1:], -lim_f, lim_f)

        spawn_pos = torch.stack([blue_pos, red_pos], dim=1)  # (k, 2, A, 2)
        spawn_alive = torch.ones((k, 2, A), dtype=torch.bool, device=self.device)
        spawn_pos, spawn_pen, _ = self._resolve_collisions(spawn_pos, spawn_alive, fallback_pos=None, max_iters=64)
        if (
            not math.isfinite(float(self.cfg.collision_tol))
            or not bool(torch.isfinite(spawn_pen).all().item())
            or not bool((spawn_pen <= float(self.cfg.collision_tol)).all().item())
        ):
            raise ValueError(
                f"Infeasible non-overlapping spawn layout for N={self.num_followers}, M={self.num_squads}, "
                f"arena_half={self.cfg.arena_half}, leader_radius={self.cfg.leader_radius}, "
                f"follower_radius={self.cfg.follower_radius}: "
                f"max_penetration={float(spawn_pen.max().item()):.4f} > collision_tol={self.cfg.collision_tol}"
            )

        # Commit vantage points & feasible spawn state atomically only after feasibility check passes
        self.vantage_pos[ids] = vp_p
        self.vantage_mask[ids] = vp_m
        self.pos[ids] = spawn_pos
        self.vel[ids] = 0.0
        self.hp[ids] = self.max_hp.view(1, 1, A).expand(k, 2, A)
        self.alive[ids] = True
        self.skill_cd[ids] = 0
        self.step_count[ids] = 0

        # Command state: reset starts at seq=0 (no command yet); step(t=0) issues seq=1
        self.leader_waypoints[ids] = self._default_wp_world.unsqueeze(0).expand(k, 2, M, 2)
        self.leader_cmd_seq[ids] = 0
        self.leader_cmd_issued_tick[ids] = 0

        self.known_waypoints[ids] = self._default_wp_world.view(1, 2, 1, M, 2).expand(k, 2, A, M, 2)
        self.known_cmd_seq[ids] = 0
        self.known_cmd_issued_tick[ids] = 0

        # Initialize broadcast cache & prev_comm_adj STRICTLY AFTER final collision-free positions are committed!
        self.bcast_pos[ids] = self.pos[ids]
        self.bcast_vel[ids] = 0.0
        self.bcast_cmd_seq[ids] = 0
        self.comm_cd[ids] = 0
        self.silent_steps[ids] = 0
        on_vp_all = self._leader_on_vantage(self.pos, self.alive)
        self.prev_comm_adj[ids] = self._compute_comm_adj(self.pos[ids], self.alive[ids], on_vp_all[ids])
        self.last_delivered_from[ids] = -1
        self.last_hit_mask[ids] = False
        self.last_hit_pos[ids] = 0.0

        # Reset uplink belief tables and actual-broadcast trackers strictly on `ids`, then run direct t=0 sensing
        self.bel_ally_pos[ids] = 0.0
        self.bel_ally_vel[ids] = 0.0
        self.bel_ally_hp[ids] = 0.0
        self.bel_ally_alive[ids] = False
        self.bel_ally_tick[ids] = -1
        self.bel_ally_from_uplink[ids] = False
        self.direct_ally_seen[ids] = False

        self.bel_enemy_pos[ids] = 0.0
        self.bel_enemy_vel[ids] = 0.0
        self.bel_enemy_hp[ids] = 0.0
        self.bel_enemy_alive[ids] = False
        self.bel_enemy_tick[ids] = -1
        self.bel_enemy_from_uplink[ids] = False
        self.direct_enemy_seen[ids] = False

        self.bcast_ally_tick[ids] = -1
        self.bcast_ally_alive[ids] = False
        self.bcast_enemy_tick[ids] = -1
        self.bcast_enemy_alive[ids] = False

        self._refresh_direct_beliefs(env_ids=ids)

        return self.get_observations()

    @torch.no_grad()
    def _refresh_direct_beliefs(self, env_ids: Optional[torch.Tensor] = None):
        """Stamp current-tick direct local FOV observations (including confirmed corpses) into belief tables.

        Strictly local: each alive observer `u` writes world-frame ground truth ONLY for entities
        currently within its own local vision radius (`vision_radius` for followers,
        `leader_vision_radius` / `effective_vantage_leader_vision_radius` for Leader). Dead observers sense nothing
        and keep prior belief records while their current-tick `direct_*_seen` bits are cleared to False.
        """
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = env_ids.to(self.device, dtype=torch.long)
            if ids.numel() == 0:
                return

        k = ids.numel()
        A = self.num_agents
        N = self.num_followers
        pos_s = self.pos[ids]          # (k, 2, A, 2)
        vel_s = self.vel[ids]          # (k, 2, A, 2)
        alive_s = self.alive[ids]      # (k, 2, A)
        hp_frac_s = self.hp[ids] / self.max_hp.view(1, 1, A)  # (k, 2, A)
        tick_s = self.step_count[ids]  # (k,)

        on_vp = self._leader_on_vantage(
            pos_s, alive_s,
            vantage_pos=self.vantage_pos[ids],
            vantage_mask=self.vantage_mask[ids],
        )  # (k, 2)
        eff_vis = torch.full((k, 2, A), self.cfg.vision_radius, dtype=torch.float32, device=self.device)
        eff_vis[:, :, 0] = torch.where(
            on_vp,
            torch.full((k, 2), self.cfg.effective_vantage_leader_vision_radius, dtype=torch.float32, device=self.device),
            torch.full((k, 2), self.cfg.leader_vision_radius, dtype=torch.float32, device=self.device),
        )

        # 1) Direct ally sightings (targets = same-team followers 1..N; dead allies inside FOV are confirmed dead!)
        ally_tgt_pos = pos_s[:, :, 1:]          # (k, 2, N, 2)
        ally_tgt_vel = vel_s[:, :, 1:]          # (k, 2, N, 2)
        ally_tgt_hp = hp_frac_s[:, :, 1:]       # (k, 2, N)
        ally_tgt_alive = alive_s[:, :, 1:]      # (k, 2, N)
        dist_a = torch.cdist(pos_s, ally_tgt_pos)  # (k, 2, A, N)
        seen_a = alive_s.unsqueeze(-1) & (dist_a <= eff_vis.unsqueeze(-1))  # (k, 2, A, N)

        self.direct_ally_seen[ids] = seen_a
        self.bel_ally_pos[ids] = torch.where(
            seen_a.unsqueeze(-1), ally_tgt_pos.unsqueeze(2).expand(k, 2, A, N, 2), self.bel_ally_pos[ids]
        )
        self.bel_ally_vel[ids] = torch.where(
            seen_a.unsqueeze(-1), ally_tgt_vel.unsqueeze(2).expand(k, 2, A, N, 2), self.bel_ally_vel[ids]
        )
        self.bel_ally_hp[ids] = torch.where(
            seen_a, ally_tgt_hp.unsqueeze(2).expand(k, 2, A, N), self.bel_ally_hp[ids]
        )
        self.bel_ally_alive[ids] = torch.where(
            seen_a, ally_tgt_alive.unsqueeze(2).expand(k, 2, A, N), self.bel_ally_alive[ids]
        )
        self.bel_ally_tick[ids] = torch.where(
            seen_a, tick_s.view(k, 1, 1, 1).expand(k, 2, A, N), self.bel_ally_tick[ids]
        )
        self.bel_ally_from_uplink[ids] = torch.where(
            seen_a, torch.zeros_like(seen_a), self.bel_ally_from_uplink[ids]
        )

        # 2) Direct enemy sightings (targets = opposite team 0..A-1; dead enemies inside FOV are confirmed dead!)
        opp_tgt_pos = pos_s.flip(dims=[1])          # (k, 2, A, 2)
        opp_tgt_vel = vel_s.flip(dims=[1])          # (k, 2, A, 2)
        opp_tgt_hp = hp_frac_s.flip(dims=[1])       # (k, 2, A)
        opp_tgt_alive = alive_s.flip(dims=[1])      # (k, 2, A)
        dist_e = torch.cdist(pos_s, opp_tgt_pos)    # (k, 2, A, A)
        seen_e = alive_s.unsqueeze(-1) & (dist_e <= eff_vis.unsqueeze(-1))  # (k, 2, A, A)

        self.direct_enemy_seen[ids] = seen_e
        self.bel_enemy_pos[ids] = torch.where(
            seen_e.unsqueeze(-1), opp_tgt_pos.unsqueeze(2).expand(k, 2, A, A, 2), self.bel_enemy_pos[ids]
        )
        self.bel_enemy_vel[ids] = torch.where(
            seen_e.unsqueeze(-1), opp_tgt_vel.unsqueeze(2).expand(k, 2, A, A, 2), self.bel_enemy_vel[ids]
        )
        self.bel_enemy_hp[ids] = torch.where(
            seen_e, opp_tgt_hp.unsqueeze(2).expand(k, 2, A, A), self.bel_enemy_hp[ids]
        )
        self.bel_enemy_alive[ids] = torch.where(
            seen_e, opp_tgt_alive.unsqueeze(2).expand(k, 2, A, A), self.bel_enemy_alive[ids]
        )
        self.bel_enemy_tick[ids] = torch.where(
            seen_e, tick_s.view(k, 1, 1, 1).expand(k, 2, A, A), self.bel_enemy_tick[ids]
        )
        self.bel_enemy_from_uplink[ids] = torch.where(
            seen_e, torch.zeros_like(seen_e), self.bel_enemy_from_uplink[ids]
        )

    @staticmethod
    def _merge_gossip_belief_table(
        snap_pos: torch.Tensor,      # (E, 2, A, M, 2)
        snap_vel: torch.Tensor,      # (E, 2, A, M, 2)
        snap_hp: torch.Tensor,       # (E, 2, A, M)
        snap_alive: torch.Tensor,    # (E, 2, A, M) bool
        snap_tick: torch.Tensor,     # (E, 2, A, M) int64
        rx_tx_mask: torch.Tensor,    # (E, 2, A, N) bool: rx in 0..A-1 hears follower f in 0..N-1
        alive_rx: torch.Tensor,      # (E, 2, A) bool
        t_next: torch.Tensor,        # (E,) int64 receive tick (records expiring on arrival are excluded!)
        max_cache_age: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Memory-lean 1-hop/tick max-timestamp CRDT belief merge (never materializes 6-channel payload cubes)."""
        E, _, A, M, _ = snap_pos.shape
        N = rx_tx_mask.shape[-1]
        s_tick = snap_tick[:, :, 1:, :]  # (E, 2, N, M)
        # Filter strictly by RECEIVE-tick age (t_next - s_tick <= max_cache_age) so expired-on-arrival records are never written/counted
        s_valid = (s_tick >= 0) & ((t_next.view(E, 1, 1, 1) - s_tick) <= int(max_cache_age))
        neg_one = torch.full_like(s_tick, -1)
        s_tick_clean = torch.where(s_valid, s_tick, neg_one)

        # Reduce ONLY int64 tick over sender axis (dim=3); gather payload strictly for winning sender
        cand_tick = torch.where(
            rx_tx_mask.unsqueeze(-1),
            s_tick_clean.unsqueeze(2).expand(E, 2, A, N, M),
            torch.full((1, 1, 1, 1, 1), -1, dtype=torch.long, device=snap_tick.device),
        )
        best_tick, best_f = cand_tick.max(dim=3)  # (E, 2, A, M)
        improved = alive_rx.unsqueeze(-1) & (best_tick > snap_tick)

        idx_t = best_f.permute(0, 1, 3, 2)  # (E, 2, M, A)
        idx_t2 = idx_t.unsqueeze(-1).expand(E, 2, M, A, 2)
        win_pos = torch.gather(snap_pos[:, :, 1:].permute(0, 1, 3, 2, 4), 3, idx_t2).permute(0, 1, 3, 2, 4)
        win_vel = torch.gather(snap_vel[:, :, 1:].permute(0, 1, 3, 2, 4), 3, idx_t2).permute(0, 1, 3, 2, 4)
        win_hp = torch.gather(snap_hp[:, :, 1:].permute(0, 1, 3, 2), 3, idx_t).permute(0, 1, 3, 2)
        win_alive = torch.gather(snap_alive[:, :, 1:].permute(0, 1, 3, 2), 3, idx_t).permute(0, 1, 3, 2)

        new_pos = torch.where(improved.unsqueeze(-1), win_pos, snap_pos)
        new_vel = torch.where(improved.unsqueeze(-1), win_vel, snap_vel)
        new_hp = torch.where(improved, win_hp, snap_hp)
        new_alive = torch.where(improved, win_alive, snap_alive)
        new_tick = torch.where(improved, best_tick, snap_tick)
        return new_pos, new_vel, new_hp, new_alive, new_tick, improved

    @staticmethod
    def _merge_ideal_leader_uplink(
        snap_pos: torch.Tensor,          # (E, 2, A, M, 2)
        snap_vel: torch.Tensor,          # (E, 2, A, M, 2)
        snap_hp: torch.Tensor,           # (E, 2, A, M)
        snap_alive: torch.Tensor,        # (E, 2, A, M) bool
        snap_tick: torch.Tensor,         # (E, 2, A, M) int64
        prev_direct_seen: torch.Tensor,  # (E, 2, A, M) bool
        alive_next: torch.Tensor,        # (E, 2, A) bool
        t_next: torch.Tensor,            # (E,) int64 receive tick
        max_cache_age: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Ideal-broadcast uplink ablation: alive Leader merges strictly previous-tick direct follower sightings."""
        E, _, _, M, _ = snap_pos.shape
        f_tick = snap_tick[:, :, 1:, :]  # (E, 2, N, M)
        f_ok = (
            alive_next[:, :, 1:].unsqueeze(-1)
            & prev_direct_seen[:, :, 1:, :]
            & (f_tick >= 0)
            & ((t_next.view(E, 1, 1, 1) - f_tick) <= int(max_cache_age))
        )
        cand_tick = torch.where(f_ok, f_tick, torch.full_like(f_tick, -1))
        best_tick, best_f = cand_tick.max(dim=2)  # (E, 2, M)
        improved_l = alive_next[:, :, 0:1] & (best_tick > snap_tick[:, :, 0, :])  # (E, 2, M)

        idx = best_f.unsqueeze(2)  # (E, 2, 1, M)
        idx2 = idx.unsqueeze(-1).expand(E, 2, 1, M, 2)
        win_pos = torch.gather(snap_pos[:, :, 1:], 2, idx2).squeeze(2)
        win_vel = torch.gather(snap_vel[:, :, 1:], 2, idx2).squeeze(2)
        win_hp = torch.gather(snap_hp[:, :, 1:], 2, idx).squeeze(2)
        win_alive = torch.gather(snap_alive[:, :, 1:], 2, idx).squeeze(2)

        l_pos = torch.where(improved_l.unsqueeze(-1), win_pos, snap_pos[:, :, 0])
        l_vel = torch.where(improved_l.unsqueeze(-1), win_vel, snap_vel[:, :, 0])
        l_hp = torch.where(improved_l, win_hp, snap_hp[:, :, 0])
        l_alive = torch.where(improved_l, win_alive, snap_alive[:, :, 0])
        l_tick = torch.where(improved_l, best_tick, snap_tick[:, :, 0])
        return l_pos, l_vel, l_hp, l_alive, l_tick, improved_l

    def _select_top_k_entities(
        self,
        src_pos_c: torch.Tensor,       # (E, N, 2) canonical
        src_vel_c: torch.Tensor,       # (E, N, 2) canonical
        tgt_pos_c: torch.Tensor,       # (E, A, 2) canonical
        tgt_vel_c: torch.Tensor,       # (E, A, 2) canonical
        tgt_hp_frac: torch.Tensor,     # (E, A)
        tgt_roles: torch.Tensor,       # (A,)
        valid_mask: torch.Tensor,      # (E, N, A) bool
        range_limit: float,
        k_slots: int,
        prioritize_low_hp: bool = False,
        same_squad_mask: Optional[torch.Tensor] = None,  # (N, A) or (E, N, A) bool; None -> hard 0.0 (enemies)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-K entities deterministically by canonical observable keys.

        Invalid slots receive sentinel ID `-1` so zero out-of-FOV entity IDs ever leak.
        Channel 9 is `same_squad` (strictly 0.0 for enemies/Leader), channel 10 (-1) is `valid_f`.
        """
        E, N, _ = src_pos_c.shape
        A = tgt_pos_c.shape[1]

        rel_pos = tgt_pos_c.unsqueeze(1) - src_pos_c.unsqueeze(2)  # (E, N, A, 2)
        rel_vel = tgt_vel_c.unsqueeze(1) - src_vel_c.unsqueeze(2)  # (E, N, A, 2)
        dist = torch.linalg.norm(rel_pos, dim=-1)  # (E, N, A)
        hp_f = tgt_hp_frac.unsqueeze(1).expand(E, N, A)
        roles_f = tgt_roles.to(torch.float32).view(1, 1, A).expand(E, N, A)

        idx = torch.arange(A, device=self.device).view(1, 1, A).expand(E, N, A)

        def _stable_pass(cur_idx: torch.Tensor, key_tensor: torch.Tensor) -> torch.Tensor:
            gathered = torch.gather(key_tensor, -1, cur_idx)
            order = torch.argsort(gathered, dim=-1, stable=True)
            return torch.gather(cur_idx, -1, order)

        idx = _stable_pass(idx, roles_f)
        idx = _stable_pass(idx, rel_pos[..., 1])
        idx = _stable_pass(idx, rel_pos[..., 0])
        if prioritize_low_hp:
            idx = _stable_pass(idx, dist)
            idx = _stable_pass(idx, hp_f)
        else:
            idx = _stable_pass(idx, hp_f)
            idx = _stable_pass(idx, dist)
        idx = _stable_pass(idx, (~valid_mask).to(torch.int8))

        k_eff = min(k_slots, A)
        top_idx = idx[..., :k_eff]  # (E, N, k_eff)
        top_valid = torch.gather(valid_mask, -1, top_idx)  # (E, N, k_eff)
        safe_top_ids = torch.where(top_valid, top_idx, torch.full_like(top_idx, -1))

        idx_2 = top_idx.unsqueeze(-1).expand(E, N, k_eff, 2)
        sel_rel_pos = torch.gather(rel_pos, 2, idx_2) / self.cfg.arena_half
        sel_rel_vel = torch.gather(rel_vel, 2, idx_2) / self.cfg.attacker_max_speed
        sel_dist = torch.gather(dist, 2, top_idx)
        sel_hp = torch.gather(hp_f, 2, top_idx)
        sel_role = torch.gather(tgt_roles.view(1, 1, A).expand(E, N, A), 2, top_idx)

        is_leader = (sel_role == ROLE_LEADER).to(torch.float32)
        is_healer = (sel_role == ROLE_HEALER).to(torch.float32)
        in_range = (sel_dist <= range_limit).to(torch.float32)
        valid_f = top_valid.to(torch.float32)
        if same_squad_mask is not None:
            ss_exp = (
                same_squad_mask.unsqueeze(0).expand(E, N, A)
                if same_squad_mask.ndim == 2
                else same_squad_mask
            )
            same_sq_f = torch.gather(ss_exp, 2, top_idx).to(torch.float32)
        else:
            same_sq_f = torch.zeros_like(valid_f)

        feats_eff = torch.stack(
            [
                sel_rel_pos[..., 0],
                sel_rel_pos[..., 1],
                sel_rel_vel[..., 0],
                sel_rel_vel[..., 1],
                sel_dist / self.cfg.vision_radius,
                sel_hp,
                is_leader,
                is_healer,
                in_range,
                same_sq_f,
                valid_f,
            ],
            dim=-1,
        )
        feats_eff = feats_eff * valid_f.unsqueeze(-1)

        if k_eff < k_slots:
            pad_n = k_slots - k_eff
            feats = torch.cat(
                [feats_eff, torch.zeros(E, N, pad_n, ENTITY_FEAT_DIM, device=self.device)],
                dim=2,
            )
            slot_ids = torch.cat(
                [safe_top_ids, torch.full((E, N, pad_n), -1, dtype=torch.long, device=self.device)],
                dim=2,
            )
            slot_valid = torch.cat(
                [top_valid, torch.zeros(E, N, pad_n, dtype=torch.bool, device=self.device)],
                dim=2,
            )
        else:
            feats, slot_ids, slot_valid = feats_eff, safe_top_ids, top_valid

        return feats, slot_ids, slot_valid

    def _sort_canonical_vantage(
        self,
        obs_pos_c: torch.Tensor,     # (..., 2) canonical observer position
        vp_pos_c: torch.Tensor,      # (E, MAX_VP, 2) canonical vantage positions
        vp_mask: torch.Tensor,       # (E, MAX_VP) bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sort vantage points per observer in team-canonical coords by (valid DESC, dist_sq ASC, rel_x ASC, rel_y ASC).

        Returns:
            rel_sorted:  (..., MAX_VP, 2)
            dist_sorted: (..., MAX_VP)
            mask_sorted: (..., MAX_VP) bool
            order:       (..., MAX_VP) int64
        """
        lead_shape = obs_pos_c.shape[:-1]  # (E,) or (E, N)
        E = lead_shape[0]
        V = MAX_VANTAGE_POINTS
        if len(lead_shape) == 1:
            vp_exp = vp_pos_c  # (E, V, 2)
            m_exp = vp_mask    # (E, V)
            rel = vp_exp - obs_pos_c.unsqueeze(1)  # (E, V, 2)
        else:
            N = lead_shape[1]
            vp_exp = vp_pos_c.unsqueeze(1).expand(E, N, V, 2)
            m_exp = vp_mask.unsqueeze(1).expand(E, N, V)
            rel = vp_exp - obs_pos_c.unsqueeze(2)  # (E, N, V, 2)

        dist_sq = (rel ** 2).sum(dim=-1)
        # Round tiny FP noise only? No: exact stable lexicographic pass over (rel_y, rel_x, dist_sq, ~valid)
        idx = torch.arange(V, device=self.device).view(*([1] * len(lead_shape)), V).expand(*lead_shape, V)

        def _pass(cur_idx: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
            g = torch.gather(key, -1, cur_idx)
            ord_i = torch.argsort(g, dim=-1, stable=True)
            return torch.gather(cur_idx, -1, ord_i)

        idx = _pass(idx, rel[..., 1])
        idx = _pass(idx, rel[..., 0])
        idx = _pass(idx, dist_sq)
        idx = _pass(idx, (~m_exp).to(torch.int8))

        mask_s = torch.gather(m_exp, -1, idx)
        rel_s = torch.gather(rel, -2, idx.unsqueeze(-1).expand(*lead_shape, V, 2))
        dist_s = torch.linalg.norm(rel_s, dim=-1)
        rel_s = rel_s * mask_s.to(rel_s.dtype).unsqueeze(-1)
        dist_s = dist_s * mask_s.to(dist_s.dtype)
        return rel_s, dist_s, mask_s, idx

    def compute_legal_skill_matrices(
        self,
        team: int,
        pos: torch.Tensor,
        hp: torch.Tensor,
        alive: torch.Tensor,
        skill_cd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single shared legality predicate for Attack & Heal (intersected with local follower FOV)."""
        opp = 1 - team
        E, N, A = self.num_envs, self.num_followers, self.num_agents
        f_pos = pos[:, team, 1:]  # (E, N, 2)
        f_alive = alive[:, team, 1:]  # (E, N)
        f_ready = f_alive & (skill_cd[:, team, 1:] == 0)  # (E, N)
        is_atk = (self.follower_roles == ROLE_ATTACKER).view(1, N)
        is_heal = (self.follower_roles == ROLE_HEALER).view(1, N)

        atk_lim = min(self.cfg.attack_range, self.cfg.vision_radius)
        dist_e = torch.cdist(f_pos, pos[:, opp])  # (E, N, A)
        legal_attack = (
            (f_ready & is_atk).unsqueeze(-1)
            & alive[:, opp].unsqueeze(1)
            & (dist_e <= atk_lim)
        )

        heal_lim = min(self.cfg.heal_range, self.cfg.vision_radius)
        dist_a = torch.cdist(f_pos, pos[:, team])  # (E, N, A)
        self_idx = torch.arange(1, A, device=self.device).view(1, N, 1)
        all_idx = torch.arange(A, device=self.device).view(1, 1, A)
        not_self = self_idx != all_idx
        injured = hp[:, team] < self.max_hp.view(1, A)
        legal_heal = (
            (f_ready & is_heal).unsqueeze(-1)
            & alive[:, team].unsqueeze(1)
            & injured.unsqueeze(1)
            & not_self
            & (dist_a <= heal_lim)
        )
        return legal_attack, legal_heal

    def get_observations(self) -> Dict[str, torch.Tensor]:
        """Build strictly local team-canonical observations for actors + full centralized critic state."""
        E, N, A, M = self.num_envs, self.num_followers, self.num_agents, self.num_squads
        out: Dict[str, torch.Tensor] = {}

        follower_self_all = torch.zeros(E, 2, N, FOLLOWER_SELF_DIM, device=self.device)
        ally_ctx_all = torch.zeros(E, 2, N, K_CTX_ALLIES, ENTITY_FEAT_DIM, device=self.device)
        enemy_ctx_all = torch.zeros(E, 2, N, K_CTX_ENEMIES, ENTITY_FEAT_DIM, device=self.device)
        skill_cand_feats_all = torch.zeros(E, 2, N, K_SKILL_CANDS, ENTITY_FEAT_DIM, device=self.device)
        skill_cand_ids_all = torch.full((E, 2, N, K_SKILL_CANDS), -1, dtype=torch.long, device=self.device)
        skill_mask_all = torch.zeros(E, 2, N, 1 + K_SKILL_CANDS, dtype=torch.bool, device=self.device)
        skill_mask_all[..., 0] = True  # No-op always legal

        leader_self_all = torch.zeros(E, 2, LEADER_SELF_DIM, device=self.device)
        leader_ally_feats_all = torch.zeros(E, 2, N, LEADER_ENTITY_FEAT_DIM, device=self.device)
        leader_ally_mask_all = torch.zeros(E, 2, N, dtype=torch.bool, device=self.device)
        leader_ally_squad_idx_all = torch.full((E, 2, N), -1, dtype=torch.long, device=self.device)
        leader_enemy_feats_all = torch.zeros(E, 2, A, LEADER_ENTITY_FEAT_DIM, device=self.device)
        leader_enemy_mask_all = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        leader_vantage_feats_all = torch.zeros(E, 2, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM, device=self.device)
        leader_vantage_mask_all = torch.zeros(E, 2, MAX_VANTAGE_POINTS, dtype=torch.bool, device=self.device)
        leader_squad_feats_all = torch.zeros(E, 2, M, LEADER_SQUAD_FEAT_DIM, device=self.device)
        leader_squad_mask_all = torch.zeros(E, 2, M, dtype=torch.bool, device=self.device)

        critic_self_entities = torch.zeros(E, 2, A, CRITIC_ENTITY_DIM, device=self.device)
        critic_opp_entities = torch.zeros(E, 2, A, CRITIC_ENTITY_DIM, device=self.device)
        critic_self_mask = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        critic_opp_mask = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        critic_self_squads = torch.zeros(E, 2, M, CRITIC_SQUAD_DIM, device=self.device)
        critic_opp_squads = torch.zeros(E, 2, M, CRITIC_SQUAD_DIM, device=self.device)
        critic_self_squad_mask = torch.ones(E, 2, M, dtype=torch.bool, device=self.device)
        critic_opp_squad_mask = torch.ones(E, 2, M, dtype=torch.bool, device=self.device)
        critic_global = torch.zeros(E, 2, CRITIC_GLOBAL_DIM, device=self.device)
        critic_vantage_feats = torch.zeros(E, 2, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM, device=self.device)
        critic_vantage_mask = torch.zeros(E, 2, MAX_VANTAGE_POINTS, dtype=torch.bool, device=self.device)

        rem_time = (self.cfg.max_steps - self.step_count.to(torch.float32)) / float(self.cfg.max_steps)  # (E,)
        steps_to_cmd = (
            (self.cfg.leader_cmd_interval - (self.step_count % self.cfg.leader_cmd_interval))
            % self.cfg.leader_cmd_interval
        ).to(torch.float32) / float(self.cfg.leader_cmd_interval)
        cmd_active_now = ((self.step_count % self.cfg.leader_cmd_interval) == 0).to(torch.float32)  # (E,)

        hp_frac_all = self.hp / self.max_hp.view(1, 1, A)  # (E, 2, A)
        age_norm_denom = math.log1p(float(self.cfg.max_steps))
        cnt_log_denom = math.log1p(32.0)
        on_vantage_all = self._leader_on_vantage(self.pos, self.alive)  # (E, 2) bool

        sq_idx = self.follower_squads  # (N,)
        inv_m_val = 1.0 / float(M)
        f_arange = torch.arange(N, device=self.device)
        m_arange = torch.arange(M, device=self.device)
        other_sq_mask = m_arange.view(1, 1, M) != sq_idx.view(1, N, 1)  # (1, N, M) bool
        zero_origin = torch.zeros((E, 2), dtype=torch.float32, device=self.device)
        has_sq_agent = (self.squads >= 0).view(1, A, 1).to(torch.float32)
        sq_mem_f = self._follower_squad_mem.to(torch.float32)  # (N, M)

        for team in (0, 1):
            opp = 1 - team
            sign = float(self._team_signs[team].item())

            ally_pos_c = self.pos[:, team] * sign  # (E, A, 2)
            ally_vel_c = self.vel[:, team] * sign
            opp_pos_c = self.pos[:, opp] * sign
            opp_vel_c = self.vel[:, opp] * sign
            vp_pos_c = self.vantage_pos * sign     # (E, MAX_VP, 2)

            f_pos_c = ally_pos_c[:, 1:]  # (E, N, 2)
            f_vel_c = ally_vel_c[:, 1:]
            f_alive = self.alive[:, team, 1:]  # (E, N)
            f_alive_f = f_alive.to(torch.float32)
            f_hp_frac = hp_frac_all[:, team, 1:]  # (E, N)
            f_cd_frac = self.skill_cd[:, team, 1:].to(torch.float32) / float(max(1, self.cfg.skill_cooldown))

            known_wp_c = self.known_waypoints[:, team, 1:] * sign  # (E, N, M, 2)
            own_wp_c = known_wp_c[:, f_arange, sq_idx]  # (E, N, 2)

            has_cmd = (self.known_cmd_seq[:, team, 1:] > 0).to(torch.float32)  # (E, N)
            raw_age = torch.where(
                self.known_cmd_seq[:, team, 1:] > 0,
                (self.step_count.unsqueeze(1) - self.known_cmd_issued_tick[:, team, 1:]).clamp(min=0, max=self.cfg.max_steps),
                torch.full((E, N), self.cfg.max_steps, dtype=torch.long, device=self.device),
            )
            age_norm = torch.log1p(raw_age.to(torch.float32)) / age_norm_denom  # (E, N)

            bcast_pos_c = self.bcast_pos[:, team, 1:] * sign
            bcast_vel_c = self.bcast_vel[:, team, 1:] * sign
            delta_pv = (
                torch.linalg.norm(f_pos_c - bcast_pos_c, dim=-1)
                + 0.5 * self.cfg.dt * torch.linalg.norm(f_vel_c - bcast_vel_c, dim=-1)
            )
            bcast_delta_norm = torch.clamp(delta_pv, max=2.0) / 2.0
            has_unrelayed = (self.known_cmd_seq[:, team, 1:] > self.bcast_cmd_seq[:, team, 1:]).to(torch.float32)
            comm_cd_frac = self.comm_cd[:, team, 1:].to(torch.float32) / float(max(1, self.cfg.comm_cooldown))

            rel_own_wp = (own_wp_c - f_pos_c) / self.cfg.arena_half * has_cmd.unsqueeze(-1)
            if M > 1:
                rel_all_wp = known_wp_c - f_pos_c.unsqueeze(2)  # (E, N, M, 2)
                wp_dist_sq = (rel_all_wp ** 2).sum(dim=-1)      # (E, N, M)
                other_m = other_sq_mask.expand(E, N, M)
                o_idx = m_arange.view(1, 1, M).expand(E, N, M)

                def _wp_pass(cur_idx: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
                    g = torch.gather(key, -1, cur_idx)
                    ord_i = torch.argsort(g, dim=-1, stable=True)
                    return torch.gather(cur_idx, -1, ord_i)

                # Strictly squad-ID-permutation-invariant canonical tie-break: (other DESC, dist_sq ASC, rel_x ASC, rel_y ASC)
                o_idx = _wp_pass(o_idx, rel_all_wp[..., 1])
                o_idx = _wp_pass(o_idx, rel_all_wp[..., 0])
                o_idx = _wp_pass(o_idx, wp_dist_sq)
                o_idx = _wp_pass(o_idx, (~other_m).to(torch.int8))
                best_other_idx = o_idx[..., 0:1].unsqueeze(-1).expand(E, N, 1, 2)
                nearest_other_rel = torch.gather(rel_all_wp, 2, best_other_idx).squeeze(2)
                rel_other_wp = (nearest_other_rel / self.cfg.arena_half) * has_cmd.unsqueeze(-1)
                has_other_sq = has_cmd
            else:
                rel_other_wp = torch.zeros((E, N, 2), dtype=torch.float32, device=self.device)
                has_other_sq = torch.zeros((E, N), dtype=torch.float32, device=self.device)

            # Canonical nearest vantage point relative to each follower (static terrain landmark)
            f_vp_rel, f_vp_dist, f_vp_mask, _ = self._sort_canonical_vantage(f_pos_c, vp_pos_c, self.vantage_mask)
            near_vp_valid = f_vp_mask[:, :, 0:1].to(torch.float32)
            near_vp_rel = (f_vp_rel[:, :, 0, :] / self.cfg.arena_half) * near_vp_valid
            near_vp_dist = (f_vp_dist[:, :, 0:1] / (2.0 * self.cfg.arena_half)) * near_vp_valid

            follower_self_all[:, team] = torch.cat(
                [
                    f_pos_c / self.cfg.arena_half,                                  # 0:2
                    f_vel_c / self.cfg.attacker_max_speed,                          # 2:4
                    f_hp_frac.unsqueeze(-1),                                        # 4
                    f_cd_frac.unsqueeze(-1),                                        # 5
                    self._follower_role_oh.unsqueeze(0).expand(E, N, 3),            # 6:9
                    has_other_sq.unsqueeze(-1),                                     # 9
                    torch.full((E, N, 1), inv_m_val, device=self.device),           # 10
                    rel_own_wp,                                                     # 11:13
                    rel_other_wp,                                                   # 13:15
                    age_norm.unsqueeze(-1),                                         # 15
                    has_cmd.unsqueeze(-1),                                          # 16
                    rem_time.view(E, 1, 1).expand(E, N, 1),                         # 17
                    bcast_delta_norm.unsqueeze(-1),                                 # 18
                    has_unrelayed.unsqueeze(-1),                                    # 19
                    comm_cd_frac.unsqueeze(-1),                                     # 20
                    near_vp_rel,                                                    # 21:23
                    near_vp_dist,                                                   # 23
                ],
                dim=-1,
            ) * f_alive_f.unsqueeze(-1)

            # Context entities strictly within follower local vision_radius (dead observers see nothing)
            dist_a = torch.cdist(f_pos_c, ally_pos_c)  # (E, N, A)
            self_idx = torch.arange(1, A, device=self.device).view(1, N, 1)
            all_idx = torch.arange(A, device=self.device).view(1, 1, A)
            ally_vis = (
                f_alive.unsqueeze(-1)
                & self.alive[:, team].unsqueeze(1)
                & (self_idx != all_idx)
                & (dist_a <= self.cfg.vision_radius)
            )
            ally_ctx, _, _ = self._select_top_k_entities(
                f_pos_c, f_vel_c, ally_pos_c, ally_vel_c,
                hp_frac_all[:, team], self.roles, ally_vis,
                range_limit=self.cfg.heal_range, k_slots=K_CTX_ALLIES, prioritize_low_hp=False,
                same_squad_mask=self._ally_same_squad_mat,
            )
            ally_ctx_all[:, team] = ally_ctx

            dist_e = torch.cdist(f_pos_c, opp_pos_c)  # (E, N, A)
            enemy_vis = (
                f_alive.unsqueeze(-1)
                & self.alive[:, opp].unsqueeze(1)
                & (dist_e <= self.cfg.vision_radius)
            )
            enemy_ctx, _, _ = self._select_top_k_entities(
                f_pos_c, f_vel_c, opp_pos_c, opp_vel_c,
                hp_frac_all[:, opp], self.roles, enemy_vis,
                range_limit=self.cfg.attack_range, k_slots=K_CTX_ENEMIES, prioritize_low_hp=False,
                same_squad_mask=None,  # Strictly 0.0 for enemy entities!
            )
            enemy_ctx_all[:, team] = enemy_ctx

            # Pre-filtered legal skill candidates (shared single legality predicate, sentinel -1 on invalid slots)
            legal_atk, legal_heal = self.compute_legal_skill_matrices(
                team, self.pos, self.hp, self.alive, self.skill_cd
            )
            atk_feats, atk_ids, atk_valid = self._select_top_k_entities(
                f_pos_c, f_vel_c, opp_pos_c, opp_vel_c,
                hp_frac_all[:, opp], self.roles, legal_atk,
                range_limit=self.cfg.attack_range, k_slots=K_SKILL_CANDS, prioritize_low_hp=False,
                same_squad_mask=None,  # Strictly 0.0 for enemy targets!
            )
            heal_feats, heal_ids, heal_valid = self._select_top_k_entities(
                f_pos_c, f_vel_c, ally_pos_c, ally_vel_c,
                hp_frac_all[:, team], self.roles, legal_heal,
                range_limit=self.cfg.heal_range, k_slots=K_SKILL_CANDS, prioritize_low_hp=True,
                same_squad_mask=self._ally_same_squad_mat,
            )

            is_healer_mask = (self.follower_roles == ROLE_HEALER).view(1, N, 1)
            skill_cand_feats_all[:, team] = torch.where(is_healer_mask.unsqueeze(-1), heal_feats, atk_feats)
            skill_cand_ids_all[:, team] = torch.where(is_healer_mask, heal_ids, atk_ids)
            skill_mask_all[:, team, :, 1:] = torch.where(is_healer_mask, heal_valid, atk_valid)

            # Leader strictly local observation (ZERO global alive counts & variable-M squad tokens!)
            l_alive = self.alive[:, team, 0]  # (E,)
            l_alive_f = l_alive.to(torch.float32)
            l_pos_c = ally_pos_c[:, 0]  # (E, 2)
            l_vel_c = ally_vel_c[:, 0]  # (E, 2)
            l_wp_c = self.leader_waypoints[:, team] * sign  # (E, M, 2)
            l_on_vp = on_vantage_all[:, team]  # (E,) bool
            l_on_vp_f = l_on_vp.to(torch.float32)

            eff_vp_vis = self.cfg.effective_vantage_leader_vision_radius
            eff_vp_comm = self.cfg.effective_vantage_leader_comm_radius
            eff_l_vis = torch.where(
                l_on_vp,
                torch.full((E,), eff_vp_vis, device=self.device),
                torch.full((E,), self.cfg.leader_vision_radius, device=self.device),
            )  # (E,)
            eff_l_comm = torch.where(
                l_on_vp,
                torch.full((E,), eff_vp_comm, device=self.device),
                torch.full((E,), self.cfg.comm_radius, device=self.device),
            )  # (E,)
            # Normalize eff_l_vis / eff_l_comm by arena-scaled vantage maxima (1.0 on vantage, base/max off vantage)
            vis_ratio = eff_l_vis / max(1e-6, eff_vp_vis)
            comm_ratio = eff_l_comm / max(1e-6, eff_vp_comm)

            leader_self_all[:, team] = torch.cat(
                [
                    l_pos_c / self.cfg.arena_half,                            # 0:2
                    l_vel_c / self.cfg.leader_max_speed,                      # 2:4
                    hp_frac_all[:, team, 0:1],                                # 4
                    steps_to_cmd.unsqueeze(-1),                               # 5
                    rem_time.unsqueeze(-1),                                   # 6
                    (cmd_active_now * l_alive_f).unsqueeze(-1),               # 7
                    l_on_vp_f.unsqueeze(-1),                                  # 8
                    vis_ratio.unsqueeze(-1),                                  # 9
                    comm_ratio.unsqueeze(-1),                                 # 10
                    torch.full((E, 1), inv_m_val, device=self.device),        # 11
                ],
                dim=-1,
            ) * l_alive_f.unsqueeze(-1)

            # Leader variable-M squad tokens (strictly local memory + static roster frac; zeroed if Leader dead!)
            l_sq_mask = l_alive.unsqueeze(1).expand(E, M)
            l_sq_valid_f = l_sq_mask.to(torch.float32)
            l_sq_rel = (l_wp_c - l_pos_c.unsqueeze(1)) / self.cfg.arena_half  # (E, M, 2)
            l_sq_dist = torch.linalg.norm(l_wp_c - l_pos_c.unsqueeze(1), dim=-1) / (2.0 * self.cfg.arena_half)
            l_has_issued = (self.leader_cmd_seq[:, team] > 0).to(torch.float32).unsqueeze(1).expand(E, M)
            leader_squad_mask_all[:, team] = l_sq_mask
            leader_squad_feats_all[:, team] = torch.stack(
                [
                    l_wp_c[..., 0] / self.cfg.arena_half,
                    l_wp_c[..., 1] / self.cfg.arena_half,
                    l_sq_rel[..., 0],
                    l_sq_rel[..., 1],
                    l_sq_dist,
                    l_has_issued,
                    self._squad_size_frac.unsqueeze(0).expand(E, M),
                    l_sq_valid_f,
                ],
                dim=-1,
            ) * l_sq_valid_f.unsqueeze(-1)

            # Leader ally set (v6): read-only view of Leader's local belief table (direct FOV + multi-hop uplink)
            # Zero global leak: NEVER ANDed with global self.alive; squad_idx masked to -1 on invalid slots!
            la_bel_pos_c = self.bel_ally_pos[:, team, 0] * sign  # (E, N, 2)
            la_bel_vel_c = self.bel_ally_vel[:, team, 0] * sign  # (E, N, 2)
            la_bel_hp = self.bel_ally_hp[:, team, 0]             # (E, N)
            la_bel_alive = self.bel_ally_alive[:, team, 0]       # (E, N)
            la_bel_tick = self.bel_ally_tick[:, team, 0]         # (E, N)
            la_direct = l_alive.unsqueeze(1) & self.direct_ally_seen[:, team, 0]  # (E, N)
            la_age = (self.step_count.unsqueeze(1) - la_bel_tick).clamp(min=0)
            la_valid = (
                l_alive.unsqueeze(1)
                & (la_bel_tick >= 0)
                & la_bel_alive
                & (la_age <= int(self.cfg.max_cache_age))
            )
            la_age_norm = (la_age.to(torch.float32) / float(self.cfg.max_cache_age)).clamp(0.0, 1.0)
            la_rel_pos = (la_bel_pos_c - l_pos_c.unsqueeze(1)) / self.cfg.arena_half
            la_rel_vel = (la_bel_vel_c - l_vel_c.unsqueeze(1)) / self.cfg.attacker_max_speed
            la_dist = torch.linalg.norm(la_bel_pos_c - l_pos_c.unsqueeze(1), dim=-1)
            leader_ally_mask_all[:, team] = la_valid
            leader_ally_squad_idx_all[:, team] = torch.where(
                la_valid,
                self.follower_squads.unsqueeze(0).expand(E, N),
                torch.full((E, N), -1, dtype=torch.long, device=self.device),
            )
            leader_ally_feats_all[:, team] = torch.stack(
                [
                    la_rel_pos[..., 0],
                    la_rel_pos[..., 1],
                    la_rel_vel[..., 0],
                    la_rel_vel[..., 1],
                    la_dist / (2.0 * self.cfg.arena_half),
                    la_bel_hp,
                    (self.follower_roles == ROLE_ATTACKER).to(torch.float32).unsqueeze(0).expand(E, N),
                    (self.follower_roles == ROLE_HEALER).to(torch.float32).unsqueeze(0).expand(E, N),
                    (la_dist <= eff_l_comm.unsqueeze(1)).to(torch.float32),
                    la_valid.to(torch.float32),
                    la_age_norm,
                    (la_direct & la_valid).to(torch.float32),
                ],
                dim=-1,
            ) * la_valid.to(torch.float32).unsqueeze(-1)

            # Leader enemy set (v6): read-only view of Leader's local belief table (direct FOV + multi-hop uplink)
            le_bel_pos_c = self.bel_enemy_pos[:, team, 0] * sign  # (E, A, 2)
            le_bel_vel_c = self.bel_enemy_vel[:, team, 0] * sign  # (E, A, 2)
            le_bel_hp = self.bel_enemy_hp[:, team, 0]             # (E, A)
            le_bel_alive = self.bel_enemy_alive[:, team, 0]       # (E, A)
            le_bel_tick = self.bel_enemy_tick[:, team, 0]         # (E, A)
            le_direct = l_alive.unsqueeze(1) & self.direct_enemy_seen[:, team, 0]  # (E, A)
            le_age = (self.step_count.unsqueeze(1) - le_bel_tick).clamp(min=0)
            le_valid = (
                l_alive.unsqueeze(1)
                & (le_bel_tick >= 0)
                & le_bel_alive
                & (le_age <= int(self.cfg.max_cache_age))
            )
            le_age_norm = (le_age.to(torch.float32) / float(self.cfg.max_cache_age)).clamp(0.0, 1.0)
            le_rel_pos = (le_bel_pos_c - l_pos_c.unsqueeze(1)) / self.cfg.arena_half
            le_rel_vel = (le_bel_vel_c - l_vel_c.unsqueeze(1)) / self.cfg.attacker_max_speed
            le_dist = torch.linalg.norm(le_bel_pos_c - l_pos_c.unsqueeze(1), dim=-1)
            leader_enemy_mask_all[:, team] = le_valid
            leader_enemy_feats_all[:, team] = torch.stack(
                [
                    le_rel_pos[..., 0],
                    le_rel_pos[..., 1],
                    le_rel_vel[..., 0],
                    le_rel_vel[..., 1],
                    le_dist / (2.0 * self.cfg.arena_half),
                    le_bel_hp,
                    (self.roles == ROLE_LEADER).to(torch.float32).unsqueeze(0).expand(E, A),
                    (self.roles == ROLE_HEALER).to(torch.float32).unsqueeze(0).expand(E, A),
                    (le_dist <= self.cfg.attack_range).to(torch.float32),
                    le_valid.to(torch.float32),
                    le_age_norm,
                    (le_direct & le_valid).to(torch.float32),
                ],
                dim=-1,
            ) * le_valid.to(torch.float32).unsqueeze(-1)

            # Leader vantage set (sorted canonically relative to Leader; zeroed if Leader dead)
            lv_rel, lv_dist, lv_mask, _ = self._sort_canonical_vantage(l_pos_c, vp_pos_c, self.vantage_mask)
            lv_mask = lv_mask & l_alive.unsqueeze(1)
            lv_valid_f = lv_mask.to(torch.float32)
            lv_inside = ((lv_dist <= self.cfg.vantage_radius) & lv_mask).to(torch.float32)
            leader_vantage_mask_all[:, team] = lv_mask
            leader_vantage_feats_all[:, team] = torch.stack(
                [
                    lv_rel[..., 0] / self.cfg.arena_half,
                    lv_rel[..., 1] / self.cfg.arena_half,
                    lv_dist / (2.0 * self.cfg.arena_half),
                    lv_inside,
                    lv_valid_f,
                ],
                dim=-1,
            ) * lv_valid_f.unsqueeze(-1)

            # Centralized CTDE Critic features (full state + variable-M squad sets + global vantage occupancy)
            for t_id, ent_buf, mask_buf, sq_buf in (
                (team, critic_self_entities, critic_self_mask, critic_self_squads),
                (opp, critic_opp_entities, critic_opp_mask, critic_opp_squads),
            ):
                p_c = self.pos[:, t_id] * sign
                v_c = self.vel[:, t_id] * sign
                al = self.alive[:, t_id]
                hpf = hp_frac_all[:, t_id]
                cdf = self.skill_cd[:, t_id].to(torch.float32) / float(max(1, self.cfg.skill_cooldown))
                k_seq = self.known_cmd_seq[:, t_id]
                k_has = (k_seq > 0).to(torch.float32)
                k_age = torch.where(
                    k_seq > 0,
                    (self.step_count.unsqueeze(1) - self.known_cmd_issued_tick[:, t_id]).clamp(min=0, max=self.cfg.max_steps),
                    torch.full((E, A), self.cfg.max_steps, dtype=torch.long, device=self.device),
                )
                k_age_n = torch.log1p(k_age.to(torch.float32)) / age_norm_denom
                k_unrel = (k_seq > self.bcast_cmd_seq[:, t_id]).to(torch.float32)
                kwp_c = self.known_waypoints[:, t_id] * sign  # (E, A, M, 2)
                sq_safe = self.squads.clamp(min=0)
                rep_wp = kwp_c[:, torch.arange(A, device=self.device), sq_safe] / self.cfg.arena_half
                # Leader has squads[0] == -1: strictly zero Leader's rep_wp for exact Squad-ID permutation invariance!
                rep_wp = rep_wp * k_has.unsqueeze(-1) * has_sq_agent
                mask_buf[:, team] = al
                ent_buf[:, team] = torch.cat(
                    [
                        p_c / self.cfg.arena_half,
                        v_c / self.cfg.attacker_max_speed,
                        hpf.unsqueeze(-1),
                        cdf.unsqueeze(-1),
                        self._agent_role_oh.unsqueeze(0).expand(E, A, 3),
                        torch.full((E, A, 1), inv_m_val, device=self.device),
                        rep_wp,
                        k_age_n.unsqueeze(-1),
                        k_has.unsqueeze(-1),
                        k_unrel.unsqueeze(-1),
                    ],
                    dim=-1,
                ) * al.to(torch.float32).unsqueeze(-1)

                # Per-squad centralized critic features: (E, M, 6)
                t_wp_c = self.leader_waypoints[:, t_id] * sign  # (E, M, 2)
                f_al_t = al[:, 1:].to(torch.float32)  # (E, N)
                f_hp_t = hpf[:, 1:] * f_al_t          # (E, N)
                f_p_t = p_c[:, 1:]                    # (E, N, 2)
                sq_al_cnt = torch.matmul(f_al_t, sq_mem_f)  # (E, M)
                sq_al_frac = sq_al_cnt / self._squad_roster_counts.unsqueeze(0)
                sq_mean_hp = torch.matmul(f_hp_t, sq_mem_f) / self._squad_roster_counts.unsqueeze(0)
                # Alive centroid per squad: (E, M, 2)
                sq_pos_sum = torch.einsum("eni,nm->emi", f_p_t * f_al_t.unsqueeze(-1), sq_mem_f)
                sq_centroid = torch.where(
                    (sq_al_cnt > 0.5).unsqueeze(-1),
                    sq_pos_sum / sq_al_cnt.clamp(min=1.0).unsqueeze(-1),
                    torch.zeros_like(sq_pos_sum),
                ) / self.cfg.arena_half
                sq_buf[:, team] = torch.cat(
                    [
                        t_wp_c / self.cfg.arena_half,   # 0:2
                        sq_al_frac.unsqueeze(-1),       # 2
                        sq_mean_hp.unsqueeze(-1),       # 3
                        sq_centroid,                    # 4:6
                    ],
                    dim=-1,
                )

            # Critic vantage set (canonical coords relative to origin + explicit self/opp leader occupancy)
            cv_pos, _, cv_mask, _ = self._sort_canonical_vantage(zero_origin, vp_pos_c, self.vantage_mask)
            cv_valid_f = cv_mask.to(torch.float32)
            d_self_l = torch.linalg.norm(cv_pos - l_pos_c.unsqueeze(1), dim=-1)
            d_opp_l = torch.linalg.norm(cv_pos - opp_pos_c[:, 0].unsqueeze(1), dim=-1)
            self_l_in = (l_alive.unsqueeze(1) & cv_mask & (d_self_l <= self.cfg.vantage_radius)).to(torch.float32)
            opp_l_in = (self.alive[:, opp, 0].unsqueeze(1) & cv_mask & (d_opp_l <= self.cfg.vantage_radius)).to(torch.float32)
            critic_vantage_mask[:, team] = cv_mask
            critic_vantage_feats[:, team] = torch.stack(
                [
                    cv_pos[..., 0] / self.cfg.arena_half,
                    cv_pos[..., 1] / self.cfg.arena_half,
                    self_l_in,
                    opp_l_in,
                    cv_valid_f,
                ],
                dim=-1,
            ) * cv_valid_f.unsqueeze(-1)

            self_alive_log = torch.log1p(self.alive[:, team, 1:].to(torch.float32).sum(dim=-1, keepdim=True)) / cnt_log_denom
            opp_alive_log = torch.log1p(self.alive[:, opp, 1:].to(torch.float32).sum(dim=-1, keepdim=True)) / cnt_log_denom
            critic_global[:, team] = torch.cat(
                [
                    rem_time.unsqueeze(-1),
                    hp_frac_all[:, team, 0:1],
                    hp_frac_all[:, opp, 0:1],
                    hp_frac_all[:, team, 1:].mean(dim=-1, keepdim=True),
                    hp_frac_all[:, opp, 1:].mean(dim=-1, keepdim=True),
                    self_alive_log,
                    opp_alive_log,
                    steps_to_cmd.unsqueeze(-1),
                    on_vantage_all[:, team].to(torch.float32).unsqueeze(-1),
                    on_vantage_all[:, opp].to(torch.float32).unsqueeze(-1),
                    torch.full((E, 1), inv_m_val, device=self.device),
                ],
                dim=-1,
            )

        self._cur_skill_cand_ids.copy_(skill_cand_ids_all)
        self._cur_skill_mask.copy_(skill_mask_all)

        out["follower_self"] = follower_self_all
        out["ally_ctx"] = ally_ctx_all
        out["enemy_ctx"] = enemy_ctx_all
        out["skill_cand_feats"] = skill_cand_feats_all
        out["skill_cand_ids"] = skill_cand_ids_all
        out["skill_mask"] = skill_mask_all
        out["follower_alive"] = self.alive[:, :, 1:].clone()
        out["leader_alive"] = self.alive[:, :, 0].clone()
        out["cmd_active"] = (
            ((self.step_count % self.cfg.leader_cmd_interval) == 0).unsqueeze(1) & self.alive[:, :, 0]
        )
        out["leader_self"] = leader_self_all
        out["leader_ally_feats"] = leader_ally_feats_all
        out["leader_ally_mask"] = leader_ally_mask_all
        out["leader_ally_squad_idx"] = leader_ally_squad_idx_all
        out["leader_enemy_feats"] = leader_enemy_feats_all
        out["leader_enemy_mask"] = leader_enemy_mask_all
        out["leader_vantage_feats"] = leader_vantage_feats_all
        out["leader_vantage_mask"] = leader_vantage_mask_all
        out["leader_squad_feats"] = leader_squad_feats_all
        out["leader_squad_mask"] = leader_squad_mask_all
        out["critic_self_entities"] = critic_self_entities
        out["critic_opp_entities"] = critic_opp_entities
        out["critic_self_mask"] = critic_self_mask
        out["critic_opp_mask"] = critic_opp_mask
        out["critic_self_squads"] = critic_self_squads
        out["critic_opp_squads"] = critic_opp_squads
        out["critic_self_squad_mask"] = critic_self_squad_mask
        out["critic_opp_squad_mask"] = critic_opp_squad_mask
        out["critic_global"] = critic_global
        out["critic_vantage_feats"] = critic_vantage_feats
        out["critic_vantage_mask"] = critic_vantage_mask
        return out

    def step(
        self,
        follower_move: torch.Tensor,          # (E, 2, N, 2) in [-1, 1], canonical
        follower_theta_norm: torch.Tensor,    # (E, 2, N) in [0, 1]
        follower_skill_slot: torch.Tensor,    # (E, 2, N) int64 in [0, K_SKILL_CANDS]
        leader_move: torch.Tensor,            # (E, 2, 2) in [-1, 1], canonical
        leader_waypoints_c: torch.Tensor,     # (E, 2, M, 2) in [-1, 1], canonical
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance both teams synchronously by one tick."""
        E, N, A, M = self.num_envs, self.num_followers, self.num_agents, self.num_squads
        if tuple(leader_waypoints_c.shape) != (E, 2, M, 2):
            raise ValueError(
                f"leader_waypoints_c must have shape {(E, 2, M, 2)}, got {tuple(leader_waypoints_c.shape)}"
            )
        signs = self._team_signs.view(1, 2, 1, 1)  # (1, 2, 1, 1)

        # (a) Snapshot start-of-tick state
        pos_t = self.pos.clone()
        vel_t = self.vel.clone()
        hp_t = self.hp.clone()
        alive_t = self.alive.clone()
        cd_t = self.skill_cd.clone()
        pot_t = self._team_hp_potential(hp_t)  # (E, 2)
        cmd_active_t = ((self.step_count % self.cfg.leader_cmd_interval) == 0).unsqueeze(1) & alive_t[:, :, 0]

        # (b) Synchronous movement + C_2-equivariant rigid collision projection (on alive_t ONLY)
        all_move_c = torch.cat([leader_move.unsqueeze(2), follower_move], dim=2)  # (E, 2, A, 2)
        all_move_c = torch.clamp(all_move_c, -1.0, 1.0)
        dv_world = all_move_c * signs * self.dv_scale.view(1, 1, A, 1)
        v_cmd = _clip_norm_2d(vel_t + dv_world, self.max_speed.view(1, 1, A))
        p_raw = pos_t + v_cmd * self.cfg.dt
        p_raw = torch.where(alive_t.unsqueeze(-1), p_raw, pos_t)

        p_next, max_pen, col_fallback = self._resolve_collisions(p_raw, alive_t, fallback_pos=pos_t)
        # True post-projection displacement velocity (unclamped; zeroed below for newly killed units)
        v_next = torch.where(alive_t.unsqueeze(-1), (p_next - pos_t) / self.cfg.dt, torch.zeros_like(vel_t))

        # (c) Synchronous net combat resolution using shared legality predicate at step-start s_t
        pending_dmg = torch.zeros(E, 2, A, dtype=torch.float32, device=self.device)
        pending_splash_dmg = torch.zeros(E, 2, A, dtype=torch.float32, device=self.device)
        pending_heal = torch.zeros(E, 2, A, dtype=torch.float32, device=self.device)
        used_skill = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        invalid_skill_attempts = torch.zeros(E, 2, dtype=torch.long, device=self.device)
        self.last_hit_mask.zero_()
        self.last_hit_pos.zero_()

        eye_A = torch.eye(A, dtype=torch.bool, device=self.device).unsqueeze(0)
        use_splash = (self.cfg.attack_splash_radius > 0.0) and (self.cfg.attack_splash_ratio > 0.0)
        skill_slot = follower_skill_slot.to(torch.long)
        for team in (0, 1):
            opp = 1 - team
            legal_atk, legal_heal = self.compute_legal_skill_matrices(team, pos_t, hp_t, alive_t, cd_t)
            slots = skill_slot[:, team]  # (E, N)
            slot_in_bounds = (slots >= 1) & (slots <= K_SKILL_CANDS)
            wants_skill = (slots != 0) & alive_t[:, team, 1:]
            safe_idx = (slots - 1).clamp(min=0, max=K_SKILL_CANDS - 1)  # (E, N)
            slot_was_valid = torch.gather(self._cur_skill_mask[:, team, :, 1:], -1, safe_idx.unsqueeze(-1)).squeeze(-1)
            raw_target_id = torch.gather(self._cur_skill_cand_ids[:, team], -1, safe_idx.unsqueeze(-1)).squeeze(-1)
            has_valid_id = raw_target_id >= 0
            target_id = raw_target_id.clamp(min=0, max=A - 1)

            is_atk = (self.follower_roles == ROLE_ATTACKER).view(1, N)
            is_heal = (self.follower_roles == ROLE_HEALER).view(1, N)

            atk_ok = wants_skill & slot_in_bounds & slot_was_valid & has_valid_id & is_atk & torch.gather(legal_atk, -1, target_id.unsqueeze(-1)).squeeze(-1)
            heal_ok = wants_skill & slot_in_bounds & slot_was_valid & has_valid_id & is_heal & torch.gather(legal_heal, -1, target_id.unsqueeze(-1)).squeeze(-1)
            invalid_skill_attempts[:, team] = (wants_skill & (~(atk_ok | heal_ok))).sum(dim=-1)

            used_skill[:, team, 1:] = atk_ok | heal_ok
            atk_vals = atk_ok.to(torch.float32) * self.cfg.attack_damage
            heal_vals = heal_ok.to(torch.float32) * self.cfg.heal_amount
            primary_dmg_opp = torch.zeros(E, A, dtype=torch.float32, device=self.device)
            primary_dmg_opp.scatter_add_(1, target_id, atk_vals)
            hit_opp = primary_dmg_opp > 0.0
            self.last_hit_mask[:, opp] = hit_opp
            self.last_hit_pos[:, opp] = torch.where(hit_opp.unsqueeze(-1), pos_t[:, opp], torch.zeros_like(pos_t[:, opp]))

            if use_splash and bool(hit_opp.any().item()):
                # Synchronous enemy-only AoE splash centered at each primary target's pos_t (never double-hits primary target)
                dist_opp = torch.cdist(pos_t[:, opp], pos_t[:, opp])  # (E, A_rx, A_tx)
                splash_adj = (
                    (dist_opp <= float(self.cfg.attack_splash_radius))
                    & (~eye_A)
                    & alive_t[:, opp].unsqueeze(2)
                )
                splash_dmg_opp = (
                    torch.bmm(splash_adj.to(torch.float32), primary_dmg_opp.unsqueeze(-1)).squeeze(-1)
                    * float(self.cfg.attack_splash_ratio)
                )
                pending_splash_dmg[:, opp] = splash_dmg_opp
                pending_dmg[:, opp] = primary_dmg_opp + splash_dmg_opp
            else:
                pending_dmg[:, opp] = primary_dmg_opp
            pending_heal[:, team].scatter_add_(1, target_id, heal_vals)

        hp_next = torch.clamp(hp_t - pending_dmg + pending_heal, min=0.0)
        hp_next = torch.minimum(hp_next, self.max_hp.view(1, 1, A))
        hp_next = torch.where(alive_t, hp_next, torch.zeros_like(hp_next))
        alive_next = alive_t & (hp_next > 0.0)
        # Newly killed units have zero velocity at step end and stop blocking on subsequent ticks
        v_next = torch.where(alive_next.unsqueeze(-1), v_next, torch.zeros_like(v_next))

        cd_next = torch.where(
            alive_next,
            torch.where(used_skill, torch.full_like(cd_t, self.cfg.skill_cooldown), (cd_t - 1).clamp(min=0)),
            torch.zeros_like(cd_t),
        )

        # Commit physical state (clone t_prev BEFORE in-place step_count increment!)
        t_prev = self.step_count.clone()
        self.pos.copy_(p_next)
        self.vel.copy_(v_next)
        self.hp.copy_(hp_next)
        self.alive.copy_(alive_next)
        self.skill_cd.copy_(cd_next)
        self.step_count.add_(1)
        t_next = self.step_count  # (E,)

        # (d) Vantage-boosted directed communication graph & double-buffered gossip (max 1 hop/tick)
        # Outbound Leader -> Follower boosts to effective_vantage_leader_comm_radius on vantage; inbound stays comm_radius (8.0m).
        leader_on_vantage = self._leader_on_vantage(p_next, alive_next)  # (E, 2) bool
        issue_mask = cmd_active_t & alive_next[:, :, 0]  # (E, 2)
        wp_world = torch.clamp(leader_waypoints_c, -1.0, 1.0) * (self.cfg.arena_half - 1.0) * self._team_signs.view(1, 2, 1, 1)
        self.leader_waypoints = torch.where(issue_mask.view(E, 2, 1, 1), wp_world, self.leader_waypoints)
        self.leader_cmd_seq = torch.where(issue_mask, self.leader_cmd_seq + 1, self.leader_cmd_seq)
        self.leader_cmd_issued_tick = torch.where(
            issue_mask, t_next.unsqueeze(1).expand(E, 2), self.leader_cmd_issued_tick
        )
        self.known_waypoints[:, :, 0] = self.leader_waypoints
        self.known_cmd_seq[:, :, 0] = self.leader_cmd_seq
        self.known_cmd_issued_tick[:, :, 0] = self.leader_cmd_issued_tick

        comm_adj = self._compute_comm_adj(p_next, alive_next, leader_on_vantage)  # (E, 2, rx, tx)
        alive_f_count = alive_next[:, :, 1:].to(torch.float32).sum(dim=-1).clamp(min=1.0)  # (E, 2)
        alive_all_count = alive_next.to(torch.float32).sum(dim=-1).clamp(min=1.0)  # (E, 2)

        # Snapshot pre-step belief tables BEFORE gossip merge (strict 1-hop/tick, zero lookahead)
        snap_ba_pos = self.bel_ally_pos.clone()
        snap_ba_vel = self.bel_ally_vel.clone()
        snap_ba_hp = self.bel_ally_hp.clone()
        snap_ba_alive = self.bel_ally_alive.clone()
        snap_ba_tick = self.bel_ally_tick.clone()
        snap_direct_a = self.direct_ally_seen.clone()

        snap_be_pos = self.bel_enemy_pos.clone()
        snap_be_vel = self.bel_enemy_vel.clone()
        snap_be_hp = self.bel_enemy_hp.clone()
        snap_be_alive = self.bel_enemy_alive.clone()
        snap_be_tick = self.bel_enemy_tick.clone()
        snap_direct_e = self.direct_enemy_seen.clone()

        self.last_delivered_from.fill_(-1)
        if self.cfg.ideal_broadcast:
            # Downlink: alive Leader directly delivers latest command to all alive followers; dead Leader stops sending
            can_deliver = alive_next[:, :, 0:1] & (self.leader_cmd_seq > 0).unsqueeze(-1) & alive_next[:, :, 1:]
            ideal_improved = can_deliver & (self.leader_cmd_seq.unsqueeze(-1) > self.known_cmd_seq[:, :, 1:])
            self.known_waypoints[:, :, 1:] = torch.where(
                can_deliver.view(E, 2, N, 1, 1),
                self.leader_waypoints.unsqueeze(2).expand(E, 2, N, M, 2),
                self.known_waypoints[:, :, 1:],
            )
            self.known_cmd_seq[:, :, 1:] = torch.where(
                can_deliver, self.leader_cmd_seq.unsqueeze(-1).expand(E, 2, N), self.known_cmd_seq[:, :, 1:]
            )
            self.known_cmd_issued_tick[:, :, 1:] = torch.where(
                can_deliver, self.leader_cmd_issued_tick.unsqueeze(-1).expand(E, 2, N), self.known_cmd_issued_tick[:, :, 1:]
            )
            self.last_delivered_from[:, :, 1:] = torch.where(
                ideal_improved, torch.zeros_like(self.last_delivered_from[:, :, 1:]), self.last_delivered_from[:, :, 1:]
            )

            # Uplink (ideal ablation): alive Leader directly merges alive followers' previous-tick direct FOV sightings
            la_p, la_v, la_h, la_al, la_tk, imp_la = self._merge_ideal_leader_uplink(
                snap_ba_pos, snap_ba_vel, snap_ba_hp, snap_ba_alive, snap_ba_tick,
                snap_direct_a, alive_next, t_next, self.cfg.max_cache_age,
            )
            le_p, le_v, le_h, le_al, le_tk, imp_le = self._merge_ideal_leader_uplink(
                snap_be_pos, snap_be_vel, snap_be_hp, snap_be_alive, snap_be_tick,
                snap_direct_e, alive_next, t_next, self.cfg.max_cache_age,
            )
            self.bel_ally_pos[:, :, 0] = la_p
            self.bel_ally_vel[:, :, 0] = la_v
            self.bel_ally_hp[:, :, 0] = la_h
            self.bel_ally_alive[:, :, 0] = la_al
            self.bel_ally_tick[:, :, 0] = la_tk
            self.bel_ally_from_uplink[:, :, 0] = torch.where(imp_la, torch.ones_like(imp_la), self.bel_ally_from_uplink[:, :, 0])
            self.bel_enemy_pos[:, :, 0] = le_p
            self.bel_enemy_vel[:, :, 0] = le_v
            self.bel_enemy_hp[:, :, 0] = le_h
            self.bel_enemy_alive[:, :, 0] = le_al
            self.bel_enemy_tick[:, :, 0] = le_tk
            self.bel_enemy_from_uplink[:, :, 0] = torch.where(imp_le, torch.ones_like(imp_le), self.bel_enemy_from_uplink[:, :, 0])

            comm_attempt_rate = torch.zeros(E, 2, device=self.device)
            comm_delivery_rate = torch.zeros(E, 2, device=self.device)
            leader_uplink_delivery_rate = (imp_la.any(dim=-1) | imp_le.any(dim=-1)).to(torch.float32)
            team_uplink_delivery_rate = leader_uplink_delivery_rate / alive_all_count
            uplink_delivery_rate = leader_uplink_delivery_rate
        else:
            snap_seq = self.known_cmd_seq.clone()
            snap_tick = self.known_cmd_issued_tick.clone()
            snap_wp = self.known_waypoints.clone()

            # Separate downlink vs uplink new-intel & new-outgoing-neighbor triggers (strictly local to sender)
            f_a_tick = snap_ba_tick[:, :, 1:, :]    # (E, 2, N, N)
            f_a_alive = snap_ba_alive[:, :, 1:, :]
            a_valid = (f_a_tick >= 0) & ((t_prev.view(E, 1, 1, 1) - f_a_tick) < int(self.cfg.max_cache_age))
            a_is_new = a_valid & (
                (self.bcast_ally_tick < 0)
                | (f_a_alive != self.bcast_ally_alive)
                | ((f_a_tick - self.bcast_ally_tick) >= int(self.cfg.uplink_refresh_ticks))
            )
            has_new_ally_intel = a_is_new.any(dim=-1)  # (E, 2, N)

            f_e_tick = snap_be_tick[:, :, 1:, :]    # (E, 2, N, A)
            f_e_alive = snap_be_alive[:, :, 1:, :]
            e_valid = (f_e_tick >= 0) & ((t_prev.view(E, 1, 1, 1) - f_e_tick) < int(self.cfg.max_cache_age))
            e_is_new = e_valid & (
                (self.bcast_enemy_tick < 0)
                | (f_e_alive != self.bcast_enemy_alive)
                | ((f_e_tick - self.bcast_enemy_tick) >= int(self.cfg.uplink_refresh_ticks))
            )
            has_new_enemy_intel = e_is_new.any(dim=-1)  # (E, 2, N)
            has_fresh_belief = a_valid.any(dim=-1) | e_valid.any(dim=-1)  # (E, 2, N)

            new_links = comm_adj & (~self.prev_comm_adj)  # (E, 2, rx, tx)
            has_new_down_nb = new_links[:, :, 1:, 1:].any(dim=2) & (snap_seq[:, :, 1:] > 0)
            has_new_up_nb = new_links[:, :, :, 1:].any(dim=2) & has_fresh_belief
            new_nb_boost = (has_new_down_nb | has_new_up_nb).to(torch.float32)

            theta_norm = torch.clamp(follower_theta_norm, 0.0, 1.0)
            theta = self.cfg.theta_max - theta_norm * (self.cfg.theta_max - self.cfg.theta_min)

            delta_pv = (
                torch.linalg.norm(p_next[:, :, 1:] - self.bcast_pos[:, :, 1:], dim=-1)
                + 0.5 * self.cfg.dt * torch.linalg.norm(v_next[:, :, 1:] - self.bcast_vel[:, :, 1:], dim=-1)
            )
            unrelayed = (snap_seq[:, :, 1:] > self.bcast_cmd_seq[:, :, 1:]).to(torch.float32)
            delta = (
                delta_pv
                + self.cfg.cmd_relay_weight * unrelayed
                + self.cfg.new_neighbor_boost * new_nb_boost
                + self.cfg.uplink_enemy_weight * has_new_enemy_intel.to(torch.float32)
                + self.cfg.uplink_ally_weight * has_new_ally_intel.to(torch.float32)
            )

            can_bcast = alive_next[:, :, 1:] & (self.comm_cd[:, :, 1:] == 0)
            silent_retransmit = (snap_seq[:, :, 1:] > 0) & (self.silent_steps[:, :, 1:] >= self.cfg.max_silent_steps)
            triggered_f = can_bcast & ((delta > theta) | silent_retransmit)  # (E, 2, N)

            self.bcast_pos[:, :, 1:] = torch.where(triggered_f.unsqueeze(-1), p_next[:, :, 1:], self.bcast_pos[:, :, 1:])
            self.bcast_vel[:, :, 1:] = torch.where(triggered_f.unsqueeze(-1), v_next[:, :, 1:], self.bcast_vel[:, :, 1:])
            self.bcast_cmd_seq[:, :, 1:] = torch.where(triggered_f, snap_seq[:, :, 1:], self.bcast_cmd_seq[:, :, 1:])
            self.bcast_ally_tick = torch.where(triggered_f.unsqueeze(-1), f_a_tick, self.bcast_ally_tick)
            self.bcast_ally_alive = torch.where(triggered_f.unsqueeze(-1), f_a_alive, self.bcast_ally_alive)
            self.bcast_enemy_tick = torch.where(triggered_f.unsqueeze(-1), f_e_tick, self.bcast_enemy_tick)
            self.bcast_enemy_alive = torch.where(triggered_f.unsqueeze(-1), f_e_alive, self.bcast_enemy_alive)

            self.comm_cd[:, :, 1:] = torch.where(
                alive_next[:, :, 1:],
                torch.where(triggered_f, torch.full_like(self.comm_cd[:, :, 1:], self.cfg.comm_cooldown), (self.comm_cd[:, :, 1:] - 1).clamp(min=0)),
                torch.zeros_like(self.comm_cd[:, :, 1:]),
            )
            self.silent_steps[:, :, 1:] = torch.where(
                alive_next[:, :, 1:],
                torch.where(triggered_f, torch.zeros_like(self.silent_steps[:, :, 1:]), self.silent_steps[:, :, 1:] + 1),
                torch.zeros_like(self.silent_steps[:, :, 1:]),
            )

            # Downlink command merge (Leader -> Follower effective_vantage_leader_comm_radius on vantage, Follower -> Follower 8m)
            leader_sends = alive_next[:, :, 0:1] & (snap_seq[:, :, 0:1] > 0)  # (E, 2, 1)
            follower_sends = triggered_f & (snap_seq[:, :, 1:] > 0)  # (E, 2, N)
            sender_active = torch.cat([leader_sends, follower_sends], dim=-1)  # (E, 2, A)

            rx_can_hear = comm_adj[:, :, 1:, :] & sender_active.unsqueeze(2)
            cand_seq = torch.where(rx_can_hear, snap_seq.unsqueeze(2).expand(E, 2, N, A), torch.zeros(E, 2, N, A, dtype=torch.long, device=self.device))
            best_seq, best_tx = cand_seq.max(dim=-1)  # (E, 2, N)

            improved = alive_next[:, :, 1:] & (best_seq > snap_seq[:, :, 1:])
            best_tick = torch.gather(snap_tick, -1, best_tx)
            best_wp = torch.gather(
                snap_wp, 2, best_tx.view(E, 2, N, 1, 1).expand(E, 2, N, M, 2)
            )
            self.known_cmd_seq[:, :, 1:] = torch.where(improved, best_seq, self.known_cmd_seq[:, :, 1:])
            self.known_cmd_issued_tick[:, :, 1:] = torch.where(improved, best_tick, self.known_cmd_issued_tick[:, :, 1:])
            self.known_waypoints[:, :, 1:] = torch.where(improved.view(E, 2, N, 1, 1), best_wp, self.known_waypoints[:, :, 1:])
            self.last_delivered_from[:, :, 1:] = torch.where(
                improved, best_tx, self.last_delivered_from[:, :, 1:]
            )

            # Uplink bidirectional ally+enemy vision merge (Follower -> Follower & Follower -> Leader strictly 8m!)
            up_rx_tx = comm_adj[:, :, :, 1:] & triggered_f.unsqueeze(2)  # (E, 2, A, N)
            na_p, na_v, na_h, na_al, na_tk, imp_a = self._merge_gossip_belief_table(
                snap_ba_pos, snap_ba_vel, snap_ba_hp, snap_ba_alive, snap_ba_tick,
                up_rx_tx, alive_next, t_next, self.cfg.max_cache_age,
            )
            ne_p, ne_v, ne_h, ne_al, ne_tk, imp_e = self._merge_gossip_belief_table(
                snap_be_pos, snap_be_vel, snap_be_hp, snap_be_alive, snap_be_tick,
                up_rx_tx, alive_next, t_next, self.cfg.max_cache_age,
            )
            self.bel_ally_pos.copy_(na_p)
            self.bel_ally_vel.copy_(na_v)
            self.bel_ally_hp.copy_(na_h)
            self.bel_ally_alive.copy_(na_al)
            self.bel_ally_tick.copy_(na_tk)
            self.bel_ally_from_uplink.copy_(torch.where(imp_a, torch.ones_like(imp_a), self.bel_ally_from_uplink))
            self.bel_enemy_pos.copy_(ne_p)
            self.bel_enemy_vel.copy_(ne_v)
            self.bel_enemy_hp.copy_(ne_h)
            self.bel_enemy_alive.copy_(ne_al)
            self.bel_enemy_tick.copy_(ne_tk)
            self.bel_enemy_from_uplink.copy_(torch.where(imp_e, torch.ones_like(imp_e), self.bel_enemy_from_uplink))

            comm_attempt_rate = triggered_f.to(torch.float32).sum(dim=-1) / alive_f_count
            comm_delivery_rate = improved.to(torch.float32).sum(dim=-1) / alive_f_count
            rx_any_up = imp_a.any(dim=-1) | imp_e.any(dim=-1)  # (E, 2, A)
            leader_uplink_delivery_rate = rx_any_up[:, :, 0].to(torch.float32)
            team_uplink_delivery_rate = rx_any_up.to(torch.float32).sum(dim=-1) / alive_all_count
            uplink_delivery_rate = leader_uplink_delivery_rate

        self.prev_comm_adj.copy_(comm_adj)

        # (d2) Direct local FOV sensing at t_next (runs STRICTLY AFTER Gossip merge so 1-hop/tick holds!)
        self._refresh_direct_beliefs()

        # Leader uplink visibility diagnostics at t_next (strictly before any auto_reset!)
        # Separates direct sightings, genuine network-relayed slots (from_uplink), and local non-direct cache
        l_al_now = alive_next[:, :, 0].unsqueeze(-1)  # (E, 2, 1)
        la_age_now = (t_next.view(E, 1, 1) - self.bel_ally_tick[:, :, 0]).clamp(min=0)
        la_val_now = l_al_now & (self.bel_ally_tick[:, :, 0] >= 0) & self.bel_ally_alive[:, :, 0] & (la_age_now <= int(self.cfg.max_cache_age))
        la_dir_now = la_val_now & self.direct_ally_seen[:, :, 0]
        la_rel_now = la_val_now & (~la_dir_now) & self.bel_ally_from_uplink[:, :, 0]
        la_cached_now = la_val_now & (~la_dir_now)

        le_age_now = (t_next.view(E, 1, 1) - self.bel_enemy_tick[:, :, 0]).clamp(min=0)
        le_val_now = l_al_now & (self.bel_enemy_tick[:, :, 0] >= 0) & self.bel_enemy_alive[:, :, 0] & (le_age_now <= int(self.cfg.max_cache_age))
        le_dir_now = le_val_now & self.direct_enemy_seen[:, :, 0]
        le_rel_now = le_val_now & (~le_dir_now) & self.bel_enemy_from_uplink[:, :, 0]
        le_cached_now = le_val_now & (~le_dir_now)

        leader_direct_enemy_count = le_dir_now.to(torch.float32).sum(dim=-1)        # (E, 2)
        leader_relayed_enemy_count = le_rel_now.to(torch.float32).sum(dim=-1)       # (E, 2) strictly network-uplinked!
        leader_cached_local_enemy_count = (le_cached_now & (~le_rel_now)).to(torch.float32).sum(dim=-1)
        leader_direct_ally_count = la_dir_now.to(torch.float32).sum(dim=-1)         # (E, 2)
        leader_relayed_ally_count = la_rel_now.to(torch.float32).sum(dim=-1)        # (E, 2) strictly network-uplinked!
        leader_relayed_slot_count = leader_relayed_enemy_count + leader_relayed_ally_count
        leader_relayed_age_sum = (
            (le_age_now.to(torch.float32) * le_rel_now.to(torch.float32)).sum(dim=-1)
            + (la_age_now.to(torch.float32) * la_rel_now.to(torch.float32)).sum(dim=-1)
        )

        # (e) Unified finite-horizon terminal semantics & exact discounted potential shaping
        blue_ko = (~alive_next[:, 0, 0]) | (~alive_next[:, 0, 1:].any(dim=-1))
        red_ko = (~alive_next[:, 1, 0]) | (~alive_next[:, 1, 1:].any(dim=-1))
        ko_done = blue_ko | red_ko
        time_done = (~ko_done) & (t_next >= self.cfg.max_steps)
        terminated = ko_done | time_done  # (E,)

        pot_next = self._team_hp_potential(hp_next)  # (E, 2)
        d_prev = pot_t[:, 0] - pot_t[:, 1]
        d_next = pot_next[:, 0] - pot_next[:, 1]

        not_term = (~terminated).to(torch.float32)
        r_hp_blue = self.cfg.hp_potential_scale * (self.cfg.gamma * not_term * d_next - d_prev)
        r_hp = torch.stack([r_hp_blue, -r_hp_blue], dim=-1)  # (E, 2)

        winner = torch.full((E,), -1, dtype=torch.long, device=self.device)
        r_term = torch.zeros(E, 2, dtype=torch.float32, device=self.device)

        blue_ko_win = red_ko & (~blue_ko)
        red_ko_win = blue_ko & (~red_ko)
        winner = torch.where(blue_ko_win, torch.zeros_like(winner), winner)
        winner = torch.where(red_ko_win, torch.ones_like(winner), winner)
        r_term[:, 0] = torch.where(blue_ko_win, torch.full_like(r_term[:, 0], self.cfg.ko_win_reward), r_term[:, 0])
        r_term[:, 1] = torch.where(blue_ko_win, torch.full_like(r_term[:, 1], -self.cfg.ko_win_reward), r_term[:, 1])
        r_term[:, 0] = torch.where(red_ko_win, torch.full_like(r_term[:, 0], -self.cfg.ko_win_reward), r_term[:, 0])
        r_term[:, 1] = torch.where(red_ko_win, torch.full_like(r_term[:, 1], self.cfg.ko_win_reward), r_term[:, 1])

        blue_to_win = time_done & (d_next > 1e-6)
        red_to_win = time_done & (d_next < -1e-6)
        winner = torch.where(blue_to_win, torch.zeros_like(winner), winner)
        winner = torch.where(red_to_win, torch.ones_like(winner), winner)
        r_term[:, 0] = torch.where(blue_to_win, torch.full_like(r_term[:, 0], self.cfg.timeout_win_reward), r_term[:, 0])
        r_term[:, 1] = torch.where(blue_to_win, torch.full_like(r_term[:, 1], -self.cfg.timeout_win_reward), r_term[:, 1])
        r_term[:, 0] = torch.where(red_to_win, torch.full_like(r_term[:, 0], -self.cfg.timeout_win_reward), r_term[:, 0])
        r_term[:, 1] = torch.where(red_to_win, torch.full_like(r_term[:, 1], self.cfg.timeout_win_reward), r_term[:, 1])

        has_latest = (self.known_cmd_seq[:, :, 1:] == self.leader_cmd_seq.unsqueeze(-1)) & (self.leader_cmd_seq.unsqueeze(-1) > 0) & alive_next[:, :, 1:]
        cmd_coverage = has_latest.to(torch.float32).sum(dim=-1) / alive_f_count

        if self.cfg.ideal_broadcast:
            r_comm = torch.zeros_like(comm_attempt_rate)
            r_disc = torch.zeros_like(comm_attempt_rate)
        else:
            comm_cost_scale = torch.where(
                leader_on_vantage,
                torch.full_like(comm_attempt_rate, self.cfg.vantage_comm_cost_scale),
                torch.ones_like(comm_attempt_rate),
            )
            r_comm = -self.cfg.comm_penalty * comm_cost_scale * comm_attempt_rate
            if self.cfg.cmd_disconnect_penalty > 0.0:
                has_active_cmd = alive_next[:, :, 0] & (self.leader_cmd_seq > 0) & alive_next[:, :, 1:].any(dim=-1)
                r_disc = -self.cfg.cmd_disconnect_penalty * (1.0 - cmd_coverage) * has_active_cmd.to(torch.float32)
            else:
                r_disc = torch.zeros_like(comm_attempt_rate)

        rewards = r_hp + r_term + r_comm + r_disc  # (E, 2)

        has_any_cmd = (self.known_cmd_seq[:, :, 1:] > 0) & alive_next[:, :, 1:]
        raw_age_now = (t_next.view(E, 1, 1) - self.known_cmd_issued_tick[:, :, 1:]).clamp(min=0).to(torch.float32)
        mean_cmd_age = (raw_age_now * has_any_cmd.to(torch.float32)).sum(dim=-1) / has_any_cmd.to(torch.float32).sum(dim=-1).clamp(min=1.0)

        f_arange = torch.arange(N, device=self.device)
        own_wp_world = self.known_waypoints[:, :, 1:][:, :, f_arange, self.follower_squads]
        wp_dist = torch.linalg.norm(p_next[:, :, 1:] - own_wp_world, dim=-1)
        mean_wp_dist = (wp_dist * has_any_cmd.to(torch.float32)).sum(dim=-1) / has_any_cmd.to(torch.float32).sum(dim=-1).clamp(min=1.0)

        # v6.3: Follower dispersion / anti-clump telemetry (nearest-alive-follower distance & clump rate)
        f_pos_next = p_next[:, :, 1:]  # (E, 2, N, 2)
        f_al_next = alive_next[:, :, 1:]  # (E, 2, N)
        f_cnt_next = f_al_next.to(torch.long).sum(dim=-1, keepdim=True)  # (E, 2, 1)
        has_pair_mask = f_al_next & (f_cnt_next >= 2)
        if N >= 2:
            f_pair_dist = torch.cdist(f_pos_next, f_pos_next)  # (E, 2, N, N)
            eye_N = torch.eye(N, dtype=torch.bool, device=self.device).view(1, 1, N, N)
            f_pair_dist = torch.where(eye_N | (~f_al_next.unsqueeze(-2)), torch.full_like(f_pair_dist, float("inf")), f_pair_dist)
            f_nn_d = f_pair_dist.min(dim=-1).values  # (E, 2, N)
            clump_r = float(self.cfg.attack_splash_radius) if self.cfg.attack_splash_radius > 0.0 else 2.5
            safe_nn_d = torch.where(has_pair_mask, f_nn_d, torch.zeros_like(f_nn_d))
            pair_cnt_f = has_pair_mask.to(torch.float32).sum(dim=-1)  # (E, 2)
            follower_nn_dist = safe_nn_d.sum(dim=-1) / pair_cnt_f.clamp(min=1.0)
            follower_clump_rate = (has_pair_mask & (f_nn_d <= clump_r)).to(torch.float32).sum(dim=-1) / pair_cnt_f.clamp(min=1.0)
            has_follower_pair = (pair_cnt_f > 0.5).to(torch.float32)
        else:
            follower_nn_dist = torch.zeros(E, 2, dtype=torch.float32, device=self.device)
            follower_clump_rate = torch.zeros(E, 2, dtype=torch.float32, device=self.device)
            has_follower_pair = torch.zeros(E, 2, dtype=torch.float32, device=self.device)

        info = {
            "winner": winner,
            "ko_done": ko_done,
            "time_done": time_done,
            "terminated": terminated,
            "team_hp_margin": d_next,
            "comm_attempt_rate": comm_attempt_rate,
            "comm_delivery_rate": comm_delivery_rate,
            "uplink_delivery_rate": uplink_delivery_rate,
            "leader_uplink_delivery_rate": leader_uplink_delivery_rate,
            "team_uplink_delivery_rate": team_uplink_delivery_rate,
            "leader_direct_enemy_count": leader_direct_enemy_count,
            "leader_relayed_enemy_count": leader_relayed_enemy_count,
            "leader_cached_local_enemy_count": leader_cached_local_enemy_count,
            "leader_direct_ally_count": leader_direct_ally_count,
            "leader_relayed_ally_count": leader_relayed_ally_count,
            "leader_relayed_slot_count": leader_relayed_slot_count,
            "leader_relayed_age_sum": leader_relayed_age_sum,
            "cmd_coverage": cmd_coverage,
            "mean_cmd_age": mean_cmd_age,
            "mean_wp_dist": mean_wp_dist,
            "follower_nn_dist": follower_nn_dist,
            "follower_clump_rate": follower_clump_rate,
            "has_follower_pair": has_follower_pair,
            "leader_on_vantage": leader_on_vantage.to(torch.float32),
            "collision_fallback": col_fallback,
            "max_penetration": max_pen,
            "damage_dealt": pending_dmg.sum(dim=-1).flip(dims=[1]),
            "splash_damage_dealt": pending_splash_dmg.sum(dim=-1).flip(dims=[1]),
            "healing_done": pending_heal.sum(dim=-1),
            "invalid_skill_attempts": invalid_skill_attempts,
            "r_hp": r_hp,
            "r_term": r_term,
            "r_comm": r_comm,
            "r_disc": r_disc,
        }

        if self.auto_reset and terminated.any():
            done_ids = torch.nonzero(terminated, as_tuple=False).flatten()
            self.reset(env_ids=done_ids)

        next_obs = self.get_observations()
        return next_obs, rewards, terminated, info

    @torch.no_grad()
    def snapshot_frame(self, env_idx: int = 0) -> dict:
        """Capture a lightweight CPU numpy snapshot of one environment for 2D battle rendering."""
        e = int(env_idx)
        on_vp = self._leader_on_vantage(
            self.pos[e : e + 1],
            self.alive[e : e + 1],
            vantage_pos=self.vantage_pos[e : e + 1],
            vantage_mask=self.vantage_mask[e : e + 1],
        )[0]  # (2,)
        eff_comm = [
            float(self.cfg.effective_vantage_leader_comm_radius if on_vp[t].item() else self.cfg.comm_radius)
            for t in (0, 1)
        ]
        eff_vis = [
            float(self.cfg.effective_vantage_leader_vision_radius if on_vp[t].item() else self.cfg.leader_vision_radius)
            for t in (0, 1)
        ]
        step_e = int(self.step_count[e].item())
        le_age = (step_e - self.bel_enemy_tick[e, :, 0]).clamp(min=0)
        le_val = (
            self.alive[e, :, 0].unsqueeze(-1)
            & (self.bel_enemy_tick[e, :, 0] >= 0)
            & self.bel_enemy_alive[e, :, 0]
            & (le_age <= int(self.cfg.max_cache_age))
        )
        le_dir = le_val & self.direct_enemy_seen[e, :, 0]
        le_rel = le_val & (~le_dir) & self.bel_enemy_from_uplink[e, :, 0]
        return {
            "step": step_e,
            "num_squads": int(self.num_squads),
            "arena_half": float(self.cfg.arena_half),
            "ideal_broadcast": bool(self.cfg.ideal_broadcast),
            "leader_radius": float(self.cfg.leader_radius),
            "follower_radius": float(self.cfg.follower_radius),
            "vantage_radius": float(self.cfg.vantage_radius),
            "vantage_pos": self.vantage_pos[e].detach().cpu().numpy().copy(),
            "vantage_mask": self.vantage_mask[e].detach().cpu().numpy().copy(),
            "leader_on_vantage": on_vp.detach().cpu().numpy().copy(),
            "leader_eff_comm_radius": eff_comm,
            "leader_eff_vision_radius": eff_vis,
            "pos": self.pos[e].detach().cpu().numpy().copy(),
            "hp": self.hp[e].detach().cpu().numpy().copy(),
            "max_hp": self.max_hp.detach().cpu().numpy().copy(),
            "alive": self.alive[e].detach().cpu().numpy().copy(),
            "roles": self.roles.detach().cpu().numpy().copy(),
            "squads": self.squads.detach().cpu().numpy().copy(),
            "waypoints": self.leader_waypoints[e].detach().cpu().numpy().copy(),
            "leader_seq": self.leader_cmd_seq[e].detach().cpu().numpy().copy(),
            "known_seq": self.known_cmd_seq[e].detach().cpu().numpy().copy(),
            "comm_adj": self.prev_comm_adj[e].detach().cpu().numpy().copy(),
            "delivered_from": self.last_delivered_from[e].detach().cpu().numpy().copy(),
            "leader_bel_enemy_pos": self.bel_enemy_pos[e, :, 0].detach().cpu().numpy().copy(),
            "leader_relayed_enemy_mask": le_rel.detach().cpu().numpy().copy(),
            "leader_direct_enemy_mask": le_dir.detach().cpu().numpy().copy(),
            "leader_bel_enemy_age": le_age.detach().cpu().numpy().copy(),
            "attack_splash_radius": float(self.cfg.attack_splash_radius),
            "attack_splash_ratio": float(self.cfg.attack_splash_ratio),
            "last_hit_mask": self.last_hit_mask[e].detach().cpu().numpy().copy(),
            "last_hit_pos": self.last_hit_pos[e].detach().cpu().numpy().copy(),
        }
