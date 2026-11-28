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
    DEFAULT_DEVICE,
    ENTITY_FEAT_DIM,
    FOLLOWER_SELF_DIM,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    LEADER_SELF_DIM,
    MAX_VANTAGE_POINTS,
    NUM_SQUADS,
    ROLE_ATTACKER,
    ROLE_HEALER,
    ROLE_LEADER,
    VANTAGE_FEAT_DIM,
    assign_squads_and_roles,
    deterministic_vantage_fallback_points,
)

# Canonical default initial waypoints before seq=1 is issued
DEFAULT_CANONICAL_WAYPOINTS = ((0.0, 3.0), (0.0, -3.0))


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
    """Vectorized 2D two-team battle environment for arbitrary follower count N >= 4."""

    def __init__(
        self,
        num_followers: int = 6,
        num_envs: int = 32,
        config: BattleConfig | None = None,
        device: torch.device | str = DEFAULT_DEVICE,
        auto_reset: bool = True,
    ):
        self.cfg = config if config is not None else BattleConfig()
        self.num_followers = int(num_followers)
        self.num_agents = 1 + self.num_followers  # 0=Leader, 1..N=Followers
        self.num_envs = int(num_envs)
        if self.num_envs < 1:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        self.device = torch.device(device)
        self.auto_reset = bool(auto_reset)

        roles_tup, squads_tup = assign_squads_and_roles(self.num_followers)
        self.roles = torch.tensor(roles_tup, dtype=torch.long, device=self.device)  # (A,)
        self.squads = torch.tensor(squads_tup, dtype=torch.long, device=self.device)  # (A,)
        self.follower_roles = self.roles[1:]  # (N,)
        self.follower_squads = self.squads[1:]  # (N,)

        # Role & squad one-hots for followers
        self._follower_role_oh = torch.zeros(self.num_followers, 3, device=self.device)
        self._follower_role_oh.scatter_(1, self.follower_roles.unsqueeze(1), 1.0)
        self._follower_squad_oh = torch.zeros(self.num_followers, NUM_SQUADS, device=self.device)
        self._follower_squad_oh.scatter_(1, self.follower_squads.unsqueeze(1), 1.0)
        self._agent_role_oh = torch.zeros(self.num_agents, 3, device=self.device)
        self._agent_role_oh.scatter_(1, self.roles.unsqueeze(1), 1.0)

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
        self._default_wp_world = torch.zeros(2, NUM_SQUADS, 2, dtype=torch.float32, device=self.device)
        wp_scale = max(1.0, 0.20 * self.cfg.arena_half) / 2.0
        base_wp = torch.tensor(DEFAULT_CANONICAL_WAYPOINTS, dtype=torch.float32, device=self.device) * wp_scale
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
        self.leader_waypoints = torch.zeros(E, 2, NUM_SQUADS, 2, dtype=torch.float32, device=self.device)
        self.leader_cmd_seq = torch.zeros(E, 2, dtype=torch.long, device=self.device)
        self.leader_cmd_issued_tick = torch.zeros(E, 2, dtype=torch.long, device=self.device)

        self.known_waypoints = torch.zeros(E, 2, A, NUM_SQUADS, 2, dtype=torch.float32, device=self.device)
        self.known_cmd_seq = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.known_cmd_issued_tick = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)

        self.bcast_pos = torch.zeros(E, 2, A, 2, dtype=torch.float32, device=self.device)
        self.bcast_vel = torch.zeros(E, 2, A, 2, dtype=torch.float32, device=self.device)
        self.bcast_cmd_seq = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.comm_cd = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.silent_steps = torch.zeros(E, 2, A, dtype=torch.long, device=self.device)
        self.prev_comm_adj = torch.zeros(E, 2, A, A, dtype=torch.bool, device=self.device)
        self.last_delivered_from = torch.full((E, 2, A), -1, dtype=torch.long, device=self.device)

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
        expands from comm_radius to vantage_leader_comm_radius; follower relay (tx >= 1) stays comm_radius.
        """
        E = pos.shape[0]
        A = self.num_agents
        dist = torch.cdist(pos, pos)  # (E, 2, A, A)
        tx_radius = torch.full((E, 2, 1, A), self.cfg.comm_radius, dtype=pos.dtype, device=pos.device)
        eff_l_comm = torch.where(
            leader_on_vantage,
            torch.full_like(tx_radius[:, :, 0, 0], self.cfg.vantage_leader_comm_radius),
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

        # Place followers on 2 squad grids (Alpha y>0, Bravo y<0) with positive squad center amplitude even on tiny arenas
        sq0_idx = [i for i in range(1, A) if int(self.squads[i].item()) == 0]
        sq1_idx = [i for i in range(1, A) if int(self.squads[i].item()) == 1]
        x_front_mag = min(max(0.3, lim_f - 0.6), 0.54 * ah)
        y_squad_mag = max(0.5 * spacing, min(max(0.5 * spacing, lim_f - 0.5), 0.28 * ah))
        f_jit = min(0.20, max(0.05, 0.15 * spacing))

        def _place_squad(member_ids, y_sign: float, out_buf: torch.Tensor):
            cols = max(1, int(math.ceil(len(member_ids) / 4.0)))
            rows = max(1, int(math.ceil(len(member_ids) / float(cols))))
            for m_i, a_idx in enumerate(member_ids):
                c_i = m_i // rows
                r_i = m_i % rows
                # Attackers slightly ahead, healers slightly back via column ordering
                x_base = -x_front_mag - c_i * spacing
                y_offset = (r_i - 0.5 * (rows - 1)) * spacing
                y_base = y_sign * y_squad_mag + y_offset
                out_buf[:, a_idx, 0] = x_base + (_rand((k,)) - 0.5) * f_jit
                out_buf[:, a_idx, 1] = y_base + (_rand((k,)) - 0.5) * f_jit

        _place_squad(sq0_idx, 1.0, blue_pos)
        _place_squad(sq1_idx, -1.0, blue_pos)
        blue_pos[:, 0] = torch.clamp(blue_pos[:, 0], -lim_l, lim_l)
        blue_pos[:, 1:] = torch.clamp(blue_pos[:, 1:], -lim_f, lim_f)

        if symmetric:
            red_pos = -blue_pos
        else:
            red_pos = torch.zeros(k, A, 2, dtype=torch.float32, device=self.device)
            red_pos[:, 0, 0] = l_x_mag + (_rand((k,)) - 0.5) * l_x_jit
            red_pos[:, 0, 1] = (_rand((k,)) - 0.5) * l_y_jit
            _place_squad(sq0_idx, 1.0, red_pos)
            _place_squad(sq1_idx, -1.0, red_pos)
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
                f"Infeasible non-overlapping spawn layout for N={self.num_followers}, "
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
        self.leader_waypoints[ids] = self._default_wp_world.unsqueeze(0).expand(k, 2, NUM_SQUADS, 2)
        self.leader_cmd_seq[ids] = 0
        self.leader_cmd_issued_tick[ids] = 0

        self.known_waypoints[ids] = self._default_wp_world.view(1, 2, 1, NUM_SQUADS, 2).expand(k, 2, A, NUM_SQUADS, 2)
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

        return self.get_observations()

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-K entities deterministically by canonical observable keys.

        Invalid slots receive sentinel ID `-1` so zero out-of-FOV entity IDs ever leak.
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
        E, N, A = self.num_envs, self.num_followers, self.num_agents
        out: Dict[str, torch.Tensor] = {}

        follower_self_all = torch.zeros(E, 2, N, FOLLOWER_SELF_DIM, device=self.device)
        ally_ctx_all = torch.zeros(E, 2, N, K_CTX_ALLIES, ENTITY_FEAT_DIM, device=self.device)
        enemy_ctx_all = torch.zeros(E, 2, N, K_CTX_ENEMIES, ENTITY_FEAT_DIM, device=self.device)
        skill_cand_feats_all = torch.zeros(E, 2, N, K_SKILL_CANDS, ENTITY_FEAT_DIM, device=self.device)
        skill_cand_ids_all = torch.full((E, 2, N, K_SKILL_CANDS), -1, dtype=torch.long, device=self.device)
        skill_mask_all = torch.zeros(E, 2, N, 1 + K_SKILL_CANDS, dtype=torch.bool, device=self.device)
        skill_mask_all[..., 0] = True  # No-op always legal

        leader_self_all = torch.zeros(E, 2, LEADER_SELF_DIM, device=self.device)
        leader_ally_feats_all = torch.zeros(E, 2, N, ENTITY_FEAT_DIM, device=self.device)
        leader_ally_mask_all = torch.zeros(E, 2, N, dtype=torch.bool, device=self.device)
        leader_enemy_feats_all = torch.zeros(E, 2, A, ENTITY_FEAT_DIM, device=self.device)
        leader_enemy_mask_all = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        leader_vantage_feats_all = torch.zeros(E, 2, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM, device=self.device)
        leader_vantage_mask_all = torch.zeros(E, 2, MAX_VANTAGE_POINTS, dtype=torch.bool, device=self.device)

        critic_self_entities = torch.zeros(E, 2, A, CRITIC_ENTITY_DIM, device=self.device)
        critic_opp_entities = torch.zeros(E, 2, A, CRITIC_ENTITY_DIM, device=self.device)
        critic_self_mask = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        critic_opp_mask = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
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
        on_vantage_all = self._leader_on_vantage(self.pos, self.alive)  # (E, 2) bool

        sq_idx = self.follower_squads  # (N,)
        other_sq_idx = 1 - sq_idx  # (N,)
        f_arange = torch.arange(N, device=self.device)
        zero_origin = torch.zeros((E, 2), dtype=torch.float32, device=self.device)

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

            known_wp_c = self.known_waypoints[:, team, 1:] * sign  # (E, N, 2, 2)
            own_wp_c = known_wp_c[:, f_arange, sq_idx]  # (E, N, 2)
            other_wp_c = known_wp_c[:, f_arange, other_sq_idx]  # (E, N, 2)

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
            rel_other_wp = (other_wp_c - f_pos_c) / self.cfg.arena_half * has_cmd.unsqueeze(-1)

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
                    self._follower_squad_oh.unsqueeze(0).expand(E, N, NUM_SQUADS),  # 9:11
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
            )
            heal_feats, heal_ids, heal_valid = self._select_top_k_entities(
                f_pos_c, f_vel_c, ally_pos_c, ally_vel_c,
                hp_frac_all[:, team], self.roles, legal_heal,
                range_limit=self.cfg.heal_range, k_slots=K_SKILL_CANDS, prioritize_low_hp=True,
            )

            is_healer_mask = (self.follower_roles == ROLE_HEALER).view(1, N, 1)
            skill_cand_feats_all[:, team] = torch.where(is_healer_mask.unsqueeze(-1), heal_feats, atk_feats)
            skill_cand_ids_all[:, team] = torch.where(is_healer_mask, heal_ids, atk_ids)
            skill_mask_all[:, team, :, 1:] = torch.where(is_healer_mask, heal_valid, atk_valid)

            # Leader strictly local observation (ZERO global alive counts!)
            l_alive = self.alive[:, team, 0]  # (E,)
            l_alive_f = l_alive.to(torch.float32)
            l_pos_c = ally_pos_c[:, 0]  # (E, 2)
            l_vel_c = ally_vel_c[:, 0]  # (E, 2)
            l_wp_c = self.leader_waypoints[:, team] * sign  # (E, 2, 2)
            l_on_vp = on_vantage_all[:, team]  # (E,) bool
            l_on_vp_f = l_on_vp.to(torch.float32)

            eff_l_vis = torch.where(
                l_on_vp,
                torch.full((E,), self.cfg.vantage_leader_vision_radius, device=self.device),
                torch.full((E,), self.cfg.leader_vision_radius, device=self.device),
            )  # (E,)
            eff_l_comm = torch.where(
                l_on_vp,
                torch.full((E,), self.cfg.vantage_leader_comm_radius, device=self.device),
                torch.full((E,), self.cfg.comm_radius, device=self.device),
            )  # (E,)

            leader_self_all[:, team] = torch.cat(
                [
                    l_pos_c / self.cfg.arena_half,                    # 0:2
                    l_vel_c / self.cfg.leader_max_speed,              # 2:4
                    hp_frac_all[:, team, 0:1],                        # 4
                    l_wp_c[:, 0] / self.cfg.arena_half,               # 5:7
                    l_wp_c[:, 1] / self.cfg.arena_half,               # 7:9
                    steps_to_cmd.unsqueeze(-1),                       # 9
                    rem_time.unsqueeze(-1),                           # 10
                    (cmd_active_now * l_alive_f).unsqueeze(-1),       # 11
                    l_on_vp_f.unsqueeze(-1),                          # 12
                    (eff_l_vis / self.cfg.arena_half).unsqueeze(-1),  # 13
                    (eff_l_comm / self.cfg.arena_half).unsqueeze(-1), # 14
                ],
                dim=-1,
            ) * l_alive_f.unsqueeze(-1)

            # Leader ally set: STRICTLY masked by alive_leader & alive_ally & (dist <= eff_l_vis)!
            la_rel_pos = (ally_pos_c[:, 1:] - l_pos_c.unsqueeze(1)) / self.cfg.arena_half
            la_rel_vel = (ally_vel_c[:, 1:] - l_vel_c.unsqueeze(1)) / self.cfg.attacker_max_speed
            la_dist = torch.linalg.norm(ally_pos_c[:, 1:] - l_pos_c.unsqueeze(1), dim=-1)
            la_vis = l_alive.unsqueeze(1) & self.alive[:, team, 1:] & (la_dist <= eff_l_vis.unsqueeze(1))
            leader_ally_mask_all[:, team] = la_vis
            leader_ally_feats_all[:, team] = torch.stack(
                [
                    la_rel_pos[..., 0],
                    la_rel_pos[..., 1],
                    la_rel_vel[..., 0],
                    la_rel_vel[..., 1],
                    la_dist / self.cfg.vantage_leader_vision_radius,
                    hp_frac_all[:, team, 1:],
                    (self.follower_squads == 0).to(torch.float32).unsqueeze(0).expand(E, N),
                    (self.follower_roles == ROLE_HEALER).to(torch.float32).unsqueeze(0).expand(E, N),
                    (la_dist <= eff_l_comm.unsqueeze(1)).to(torch.float32),
                    la_vis.to(torch.float32),
                ],
                dim=-1,
            ) * la_vis.to(torch.float32).unsqueeze(-1)

            # Leader enemy set: STRICTLY masked by alive_leader & alive_enemy & (dist <= eff_l_vis)!
            le_rel_pos = (opp_pos_c - l_pos_c.unsqueeze(1)) / self.cfg.arena_half
            le_rel_vel = (opp_vel_c - l_vel_c.unsqueeze(1)) / self.cfg.attacker_max_speed
            le_dist = torch.linalg.norm(opp_pos_c - l_pos_c.unsqueeze(1), dim=-1)
            le_vis = l_alive.unsqueeze(1) & self.alive[:, opp] & (le_dist <= eff_l_vis.unsqueeze(1))
            leader_enemy_mask_all[:, team] = le_vis
            leader_enemy_feats_all[:, team] = torch.stack(
                [
                    le_rel_pos[..., 0],
                    le_rel_pos[..., 1],
                    le_rel_vel[..., 0],
                    le_rel_vel[..., 1],
                    le_dist / self.cfg.vantage_leader_vision_radius,
                    hp_frac_all[:, opp],
                    (self.roles == ROLE_LEADER).to(torch.float32).unsqueeze(0).expand(E, A),
                    (self.roles == ROLE_HEALER).to(torch.float32).unsqueeze(0).expand(E, A),
                    (le_dist <= self.cfg.attack_range).to(torch.float32),
                    le_vis.to(torch.float32),
                ],
                dim=-1,
            ) * le_vis.to(torch.float32).unsqueeze(-1)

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

            # Centralized CTDE Critic features (full state + global vantage occupancy)
            for t_id, ent_buf, mask_buf in (
                (team, critic_self_entities, critic_self_mask),
                (opp, critic_opp_entities, critic_opp_mask),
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
                kwp_c = self.known_waypoints[:, t_id] * sign  # (E, A, 2, 2)
                sq_safe = self.squads.clamp(min=0)
                rep_wp = kwp_c[:, torch.arange(A, device=self.device), sq_safe] / self.cfg.arena_half
                rep_wp = rep_wp * k_has.unsqueeze(-1)
                mask_buf[:, team] = al
                ent_buf[:, team] = torch.cat(
                    [
                        p_c / self.cfg.arena_half,
                        v_c / self.cfg.attacker_max_speed,
                        hpf.unsqueeze(-1),
                        cdf.unsqueeze(-1),
                        self._agent_role_oh.unsqueeze(0).expand(E, A, 3),
                        (self.squads == 1).to(torch.float32).view(1, A, 1).expand(E, A, 1),
                        rep_wp,
                        k_age_n.unsqueeze(-1),
                        k_has.unsqueeze(-1),
                        k_unrel.unsqueeze(-1),
                    ],
                    dim=-1,
                ) * al.to(torch.float32).unsqueeze(-1)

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

            opp_wp_c = self.leader_waypoints[:, opp] * sign
            critic_global[:, team] = torch.cat(
                [
                    rem_time.unsqueeze(-1),
                    hp_frac_all[:, team, 0:1],
                    hp_frac_all[:, opp, 0:1],
                    hp_frac_all[:, team, 1:].mean(dim=-1, keepdim=True),
                    hp_frac_all[:, opp, 1:].mean(dim=-1, keepdim=True),
                    self.alive[:, team, 1:].to(torch.float32).sum(dim=-1, keepdim=True) / 20.0,
                    self.alive[:, opp, 1:].to(torch.float32).sum(dim=-1, keepdim=True) / 20.0,
                    steps_to_cmd.unsqueeze(-1),
                    l_wp_c[:, 0] / self.cfg.arena_half,
                    l_wp_c[:, 1] / self.cfg.arena_half,
                    opp_wp_c[:, 0] / self.cfg.arena_half,
                    opp_wp_c[:, 1] / self.cfg.arena_half,
                    on_vantage_all[:, team].to(torch.float32).unsqueeze(-1),
                    on_vantage_all[:, opp].to(torch.float32).unsqueeze(-1),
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
        out["leader_enemy_feats"] = leader_enemy_feats_all
        out["leader_enemy_mask"] = leader_enemy_mask_all
        out["leader_vantage_feats"] = leader_vantage_feats_all
        out["leader_vantage_mask"] = leader_vantage_mask_all
        out["critic_self_entities"] = critic_self_entities
        out["critic_opp_entities"] = critic_opp_entities
        out["critic_self_mask"] = critic_self_mask
        out["critic_opp_mask"] = critic_opp_mask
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
        leader_waypoints_c: torch.Tensor,     # (E, 2, 2, 2) in [-1, 1], canonical
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance both teams synchronously by one tick."""
        E, N, A = self.num_envs, self.num_followers, self.num_agents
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
        pending_heal = torch.zeros(E, 2, A, dtype=torch.float32, device=self.device)
        used_skill = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        invalid_skill_attempts = torch.zeros(E, 2, dtype=torch.long, device=self.device)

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
            pending_dmg[:, opp].scatter_add_(1, target_id, atk_vals)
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

        # Commit physical state
        self.pos.copy_(p_next)
        self.vel.copy_(v_next)
        self.hp.copy_(hp_next)
        self.alive.copy_(alive_next)
        self.skill_cd.copy_(cd_next)
        self.step_count.add_(1)
        t_next = self.step_count  # (E,)

        # (d) Vantage-boosted directed communication graph & double-buffered gossip (max 1 hop/tick)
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

        self.last_delivered_from.fill_(-1)
        if self.cfg.ideal_broadcast:
            # Alive Leader directly delivers latest command to all alive followers; dead Leader stops sending
            # (followers retain previously cached known_cmd_*)
            can_deliver = alive_next[:, :, 0:1] & (self.leader_cmd_seq > 0).unsqueeze(-1) & alive_next[:, :, 1:]
            ideal_improved = can_deliver & (self.leader_cmd_seq.unsqueeze(-1) > self.known_cmd_seq[:, :, 1:])
            self.known_waypoints[:, :, 1:] = torch.where(
                can_deliver.view(E, 2, N, 1, 1),
                self.leader_waypoints.unsqueeze(2).expand(E, 2, N, NUM_SQUADS, 2),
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
            comm_attempt_rate = torch.zeros(E, 2, device=self.device)
            comm_delivery_rate = torch.zeros(E, 2, device=self.device)
        else:
            snap_seq = self.known_cmd_seq.clone()
            snap_tick = self.known_cmd_issued_tick.clone()
            snap_wp = self.known_waypoints.clone()

            new_links = comm_adj & (~self.prev_comm_adj)  # (E, 2, rx, tx)
            has_new_neighbor = new_links[:, :, 1:, 1:].any(dim=2)  # (E, 2, N)

            theta_norm = torch.clamp(follower_theta_norm, 0.0, 1.0)
            theta = self.cfg.theta_max - theta_norm * (self.cfg.theta_max - self.cfg.theta_min)

            delta_pv = (
                torch.linalg.norm(p_next[:, :, 1:] - self.bcast_pos[:, :, 1:], dim=-1)
                + 0.5 * self.cfg.dt * torch.linalg.norm(v_next[:, :, 1:] - self.bcast_vel[:, :, 1:], dim=-1)
            )
            unrelayed = (snap_seq[:, :, 1:] > self.bcast_cmd_seq[:, :, 1:]).to(torch.float32)
            new_nb_boost = (has_new_neighbor & (snap_seq[:, :, 1:] > 0)).to(torch.float32)
            delta = (
                delta_pv
                + self.cfg.cmd_relay_weight * unrelayed
                + self.cfg.new_neighbor_boost * new_nb_boost
            )

            can_bcast = alive_next[:, :, 1:] & (self.comm_cd[:, :, 1:] == 0)
            silent_retransmit = (snap_seq[:, :, 1:] > 0) & (self.silent_steps[:, :, 1:] >= self.cfg.max_silent_steps)
            triggered_f = can_bcast & ((delta > theta) | silent_retransmit)  # (E, 2, N)

            self.bcast_pos[:, :, 1:] = torch.where(triggered_f.unsqueeze(-1), p_next[:, :, 1:], self.bcast_pos[:, :, 1:])
            self.bcast_vel[:, :, 1:] = torch.where(triggered_f.unsqueeze(-1), v_next[:, :, 1:], self.bcast_vel[:, :, 1:])
            self.bcast_cmd_seq[:, :, 1:] = torch.where(triggered_f, snap_seq[:, :, 1:], self.bcast_cmd_seq[:, :, 1:])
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

            leader_sends = alive_next[:, :, 0:1] & (snap_seq[:, :, 0:1] > 0)  # (E, 2, 1)
            follower_sends = triggered_f & (snap_seq[:, :, 1:] > 0)  # (E, 2, N)
            sender_active = torch.cat([leader_sends, follower_sends], dim=-1)  # (E, 2, A)

            rx_can_hear = comm_adj[:, :, 1:, :] & sender_active.unsqueeze(2)
            cand_seq = torch.where(rx_can_hear, snap_seq.unsqueeze(2).expand(E, 2, N, A), torch.zeros(E, 2, N, A, dtype=torch.long, device=self.device))
            best_seq, best_tx = cand_seq.max(dim=-1)  # (E, 2, N)

            improved = alive_next[:, :, 1:] & (best_seq > snap_seq[:, :, 1:])
            best_tick = torch.gather(snap_tick, -1, best_tx)
            best_wp = torch.gather(
                snap_wp, 2, best_tx.view(E, 2, N, 1, 1).expand(E, 2, N, NUM_SQUADS, 2)
            )
            self.known_cmd_seq[:, :, 1:] = torch.where(improved, best_seq, self.known_cmd_seq[:, :, 1:])
            self.known_cmd_issued_tick[:, :, 1:] = torch.where(improved, best_tick, self.known_cmd_issued_tick[:, :, 1:])
            self.known_waypoints[:, :, 1:] = torch.where(improved.view(E, 2, N, 1, 1), best_wp, self.known_waypoints[:, :, 1:])
            self.last_delivered_from[:, :, 1:] = torch.where(
                improved, best_tx, self.last_delivered_from[:, :, 1:]
            )

            comm_attempt_rate = triggered_f.to(torch.float32).sum(dim=-1) / alive_f_count
            comm_delivery_rate = improved.to(torch.float32).sum(dim=-1) / alive_f_count

        self.prev_comm_adj.copy_(comm_adj)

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

        if self.cfg.ideal_broadcast:
            r_comm = torch.zeros_like(comm_attempt_rate)
        else:
            comm_cost_scale = torch.where(
                leader_on_vantage,
                torch.full_like(comm_attempt_rate, self.cfg.vantage_comm_cost_scale),
                torch.ones_like(comm_attempt_rate),
            )
            r_comm = -self.cfg.comm_penalty * comm_cost_scale * comm_attempt_rate

        rewards = r_hp + r_term + r_comm  # (E, 2)

        has_latest = (self.known_cmd_seq[:, :, 1:] == self.leader_cmd_seq.unsqueeze(-1)) & (self.leader_cmd_seq.unsqueeze(-1) > 0) & alive_next[:, :, 1:]
        cmd_coverage = has_latest.to(torch.float32).sum(dim=-1) / alive_f_count
        has_any_cmd = (self.known_cmd_seq[:, :, 1:] > 0) & alive_next[:, :, 1:]
        raw_age_now = (t_next.view(E, 1, 1) - self.known_cmd_issued_tick[:, :, 1:]).clamp(min=0).to(torch.float32)
        mean_cmd_age = (raw_age_now * has_any_cmd.to(torch.float32)).sum(dim=-1) / has_any_cmd.to(torch.float32).sum(dim=-1).clamp(min=1.0)

        f_arange = torch.arange(N, device=self.device)
        own_wp_world = self.known_waypoints[:, :, 1:][:, :, f_arange, self.follower_squads]
        wp_dist = torch.linalg.norm(p_next[:, :, 1:] - own_wp_world, dim=-1)
        mean_wp_dist = (wp_dist * has_any_cmd.to(torch.float32)).sum(dim=-1) / has_any_cmd.to(torch.float32).sum(dim=-1).clamp(min=1.0)

        info = {
            "winner": winner,
            "ko_done": ko_done,
            "time_done": time_done,
            "terminated": terminated,
            "team_hp_margin": d_next,
            "comm_attempt_rate": comm_attempt_rate,
            "comm_delivery_rate": comm_delivery_rate,
            "cmd_coverage": cmd_coverage,
            "mean_cmd_age": mean_cmd_age,
            "mean_wp_dist": mean_wp_dist,
            "leader_on_vantage": leader_on_vantage.to(torch.float32),
            "collision_fallback": col_fallback,
            "max_penetration": max_pen,
            "damage_dealt": pending_dmg.sum(dim=-1).flip(dims=[1]),
            "healing_done": pending_heal.sum(dim=-1),
            "invalid_skill_attempts": invalid_skill_attempts,
            "r_hp": r_hp,
            "r_term": r_term,
            "r_comm": r_comm,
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
            float(self.cfg.vantage_leader_comm_radius if on_vp[t].item() else self.cfg.comm_radius)
            for t in (0, 1)
        ]
        eff_vis = [
            float(self.cfg.vantage_leader_vision_radius if on_vp[t].item() else self.cfg.leader_vision_radius)
            for t in (0, 1)
        ]
        return {
            "step": int(self.step_count[e].item()),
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
        }
