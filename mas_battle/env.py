"""Vectorized 2D dual-team hierarchical command-and-control battle environment.

Key invariants (aligned with DEA Step 1.5 Red Team v2):
- Exact 180-degree SO(2) team-canonical symmetry (Blue sign=+1, Red sign=-1).
- Post-clamp true displacement velocity v_next = (p_next - p_t) / dt.
- Synchronized net combat resolution using a single shared legality predicate.
- Single command clock: reset() starts at seq=0 (no packet yet); cmd_active_t =
  (t % leader_cmd_interval == 0) & leader_alive_t; when cmd_active_t & leader_alive_next,
  leader issues (seq += 1, issued_tick = t_next, waypoints).
- Double-buffered dynamic-radius multi-hop event-triggered gossip (max 1 hop/tick,
  strict delta > theta, dead nodes immediately sever links, age = t_next - issued_tick).
- Separate context slots (nearest K_CTX) and pre-filtered legal skill candidate slots
  (K_SKILL) so full-HP allies never crowd out injured in-range allies.
- Unified finite-horizon terminal semantics at max_steps (KO +-5.0, timeout +-2.5,
  both terminated=True) + exact discounted potential shaping gamma*(1-term)*D(s') - D(s).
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
    NUM_SQUADS,
    ROLE_ATTACKER,
    ROLE_HEALER,
    ROLE_LEADER,
    assign_squads_and_roles,
)

# Canonical default initial waypoints before seq=1 is issued
DEFAULT_CANONICAL_WAYPOINTS = ((0.0, 3.0), (0.0, -3.0))


def _clip_norm_2d(vec: torch.Tensor, max_norm: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
    scale = torch.clamp(max_norm.unsqueeze(-1) / (norm + 1e-8), max=1.0)
    return vec * scale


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
        for idx, r in enumerate(roles_tup):
            if r == ROLE_LEADER:
                max_hp[idx] = self.cfg.leader_max_hp
                max_spd[idx] = self.cfg.leader_max_speed
                dv_scale[idx] = self.cfg.leader_dv_scale
            elif r == ROLE_ATTACKER:
                max_hp[idx] = self.cfg.attacker_max_hp
                max_spd[idx] = self.cfg.attacker_max_speed
                dv_scale[idx] = self.cfg.attacker_dv_scale
            else:
                max_hp[idx] = self.cfg.healer_max_hp
                max_spd[idx] = self.cfg.healer_max_speed
                dv_scale[idx] = self.cfg.healer_dv_scale
        self.max_hp = max_hp
        self.max_speed = max_spd
        self.dv_scale = dv_scale

        self._team_signs = torch.tensor([1.0, -1.0], dtype=torch.float32, device=self.device)
        self._default_wp_world = torch.zeros(2, NUM_SQUADS, 2, dtype=torch.float32, device=self.device)
        base_wp = torch.tensor(DEFAULT_CANONICAL_WAYPOINTS, dtype=torch.float32, device=self.device)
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

        # Frozen candidate mappings for the current step's observations (for exact action execution)
        self._cur_skill_cand_ids = torch.zeros(E, 2, self.num_followers, K_SKILL_CANDS, dtype=torch.long, device=self.device)
        self._cur_skill_mask = torch.zeros(E, 2, self.num_followers, 1 + K_SKILL_CANDS, dtype=torch.bool, device=self.device)

        self.reset(seed=42)

    def _compute_comm_adj(self, pos: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        """Compute (E, 2, A, A) directed adjacency adj[e, t, rx, tx] = rx can receive from tx."""
        # pos: (E, 2, A, 2), alive: (E, 2, A)
        dist = torch.cdist(pos, pos)  # (E, 2, A, A)
        within = dist <= self.cfg.comm_radius
        eye = torch.eye(self.num_agents, dtype=torch.bool, device=self.device).view(1, 1, self.num_agents, self.num_agents)
        both_alive = alive.unsqueeze(-1) & alive.unsqueeze(-2)
        return within & (~eye) & both_alive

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
        """Reset specified environments (or all) to t=0 with seq=0 (single command clock)."""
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

        k = ids.numel()
        A = self.num_agents

        def _rand(shape):
            return torch.rand(shape, generator=gen, device=self.device)

        # Spawn Blue on left side x in [-8.2, -4.8], y spread by squad (Alpha upper, Bravo lower)
        blue_pos = torch.zeros(k, A, 2, dtype=torch.float32, device=self.device)
        # Leader at backline
        blue_pos[:, 0, 0] = -8.0 + (_rand((k,)) - 0.5) * 1.0
        blue_pos[:, 0, 1] = (_rand((k,)) - 0.5) * 2.0

        for idx in range(1, A):
            sq = int(self.squads[idx].item())
            role = int(self.roles[idx].item())
            y_center = 2.6 if sq == 0 else -2.6
            x_center = -5.6 if role == ROLE_ATTACKER else -6.8
            blue_pos[:, idx, 0] = x_center + (_rand((k,)) - 0.5) * 1.4
            blue_pos[:, idx, 1] = y_center + (_rand((k,)) - 0.5) * 2.2

        blue_pos = torch.clamp(blue_pos, -self.cfg.arena_half + 0.5, self.cfg.arena_half - 0.5)
        if symmetric:
            red_pos = -blue_pos
        else:
            red_pos = torch.zeros(k, A, 2, dtype=torch.float32, device=self.device)
            red_pos[:, 0, 0] = 8.0 + (_rand((k,)) - 0.5) * 1.0
            red_pos[:, 0, 1] = (_rand((k,)) - 0.5) * 2.0
            for idx in range(1, A):
                sq = int(self.squads[idx].item())
                role = int(self.roles[idx].item())
                y_center = -2.6 if sq == 0 else 2.6
                x_center = 5.6 if role == ROLE_ATTACKER else 6.8
                red_pos[:, idx, 0] = x_center + (_rand((k,)) - 0.5) * 1.4
                red_pos[:, idx, 1] = y_center + (_rand((k,)) - 0.5) * 2.2
            red_pos = torch.clamp(red_pos, -self.cfg.arena_half + 0.5, self.cfg.arena_half - 0.5)

        self.pos[ids, 0] = blue_pos
        self.pos[ids, 1] = red_pos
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

        self.bcast_pos[ids] = self.pos[ids]
        self.bcast_vel[ids] = 0.0
        self.bcast_cmd_seq[ids] = 0
        self.comm_cd[ids] = 0
        self.silent_steps[ids] = 0
        self.prev_comm_adj[ids] = self._compute_comm_adj(self.pos[ids], self.alive[ids])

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

        Returns:
            feats: (E, N, K, ENTITY_FEAT_DIM)
            slot_ids: (E, N, K) int64 indices in [0, A-1]
            slot_valid: (E, N, K) bool
        """
        E, N, _ = src_pos_c.shape
        A = tgt_pos_c.shape[1]

        rel_pos = tgt_pos_c.unsqueeze(1) - src_pos_c.unsqueeze(2)  # (E, N, A, 2)
        rel_vel = tgt_vel_c.unsqueeze(1) - src_vel_c.unsqueeze(2)  # (E, N, A, 2)
        dist = torch.linalg.norm(rel_pos, dim=-1)  # (E, N, A)
        hp_f = tgt_hp_frac.unsqueeze(1).expand(E, N, A)
        roles_f = tgt_roles.to(torch.float32).view(1, 1, A).expand(E, N, A)

        # Deterministic tie-breaking using canonical observable features first:
        # primary: hp_frac (if prioritize_low_hp) or dist; secondary: dist, rel_x, rel_y, hp_frac, role
        # Pack into a single high-precision float64 sort key for exact deterministic ordering on CPU/GPU
        dist_64 = dist.to(torch.float64)
        rx_64 = (rel_pos[..., 0].to(torch.float64) + 25.0) / 50.0
        ry_64 = (rel_pos[..., 1].to(torch.float64) + 25.0) / 50.0
        hp_64 = hp_f.to(torch.float64)
        role_64 = roles_f.to(torch.float64) / 4.0

        if prioritize_low_hp:
            key = (
                hp_64 * 1e4
                + dist_64 * 1e2
                + rx_64 * 1e-1
                + ry_64 * 1e-4
                + role_64 * 1e-7
            )
        else:
            key = (
                dist_64 * 1e4
                + hp_64 * 1e1
                + rx_64 * 1e-2
                + ry_64 * 1e-5
                + role_64 * 1e-8
            )

        big = torch.full_like(key, 1e12)
        sort_key = torch.where(valid_mask, key, big)

        k_eff = min(k_slots, A)
        _, top_idx = torch.topk(sort_key, k=k_eff, dim=-1, largest=False, sorted=True)  # (E, N, k_eff)
        top_valid = torch.gather(valid_mask, -1, top_idx)  # (E, N, k_eff)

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
                [top_idx, torch.zeros(E, N, pad_n, dtype=torch.long, device=self.device)],
                dim=2,
            )
            slot_valid = torch.cat(
                [top_valid, torch.zeros(E, N, pad_n, dtype=torch.bool, device=self.device)],
                dim=2,
            )
        else:
            feats, slot_ids, slot_valid = feats_eff, top_idx, top_valid

        return feats, slot_ids, slot_valid

    def compute_legal_skill_matrices(
        self,
        team: int,
        pos: torch.Tensor,
        hp: torch.Tensor,
        alive: torch.Tensor,
        skill_cd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single shared legality predicate for Attack & Heal (used by BOTH obs and step).

        Returns:
            legal_attack: (E, N, A) bool for followers of `team` targeting enemy agents `0..A-1`
            legal_heal:   (E, N, A) bool for followers of `team` targeting ally agents `0..A-1`
        """
        opp = 1 - team
        E, N, A = self.num_envs, self.num_followers, self.num_agents
        f_pos = pos[:, team, 1:]  # (E, N, 2)
        f_alive = alive[:, team, 1:]  # (E, N)
        f_ready = f_alive & (skill_cd[:, team, 1:] == 0)  # (E, N)
        is_atk = (self.follower_roles == ROLE_ATTACKER).view(1, N)
        is_heal = (self.follower_roles == ROLE_HEALER).view(1, N)

        # Attack enemy
        dist_e = torch.cdist(f_pos, pos[:, opp])  # (E, N, A)
        legal_attack = (
            (f_ready & is_atk).unsqueeze(-1)
            & alive[:, opp].unsqueeze(1)
            & (dist_e <= self.cfg.attack_range)
        )

        # Heal ally (cannot self-heal; target must be injured: hp < max_hp)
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
            & (dist_a <= self.cfg.heal_range)
        )
        return legal_attack, legal_heal

    def get_observations(self) -> Dict[str, torch.Tensor]:
        """Build team-canonical observations for both teams + centralized critic state."""
        E, N, A = self.num_envs, self.num_followers, self.num_agents
        out: Dict[str, torch.Tensor] = {}

        follower_self_all = torch.zeros(E, 2, N, FOLLOWER_SELF_DIM, device=self.device)
        ally_ctx_all = torch.zeros(E, 2, N, K_CTX_ALLIES, ENTITY_FEAT_DIM, device=self.device)
        enemy_ctx_all = torch.zeros(E, 2, N, K_CTX_ENEMIES, ENTITY_FEAT_DIM, device=self.device)
        skill_cand_feats_all = torch.zeros(E, 2, N, K_SKILL_CANDS, ENTITY_FEAT_DIM, device=self.device)
        skill_cand_ids_all = torch.zeros(E, 2, N, K_SKILL_CANDS, dtype=torch.long, device=self.device)
        skill_mask_all = torch.zeros(E, 2, N, 1 + K_SKILL_CANDS, dtype=torch.bool, device=self.device)
        skill_mask_all[..., 0] = True  # No-op always legal

        leader_self_all = torch.zeros(E, 2, LEADER_SELF_DIM, device=self.device)
        leader_ally_feats_all = torch.zeros(E, 2, N, ENTITY_FEAT_DIM, device=self.device)
        leader_ally_mask_all = torch.zeros(E, 2, N, dtype=torch.bool, device=self.device)
        leader_enemy_feats_all = torch.zeros(E, 2, A, ENTITY_FEAT_DIM, device=self.device)
        leader_enemy_mask_all = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)

        critic_self_entities = torch.zeros(E, 2, A, CRITIC_ENTITY_DIM, device=self.device)
        critic_opp_entities = torch.zeros(E, 2, A, CRITIC_ENTITY_DIM, device=self.device)
        critic_self_mask = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        critic_opp_mask = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        critic_global = torch.zeros(E, 2, CRITIC_GLOBAL_DIM, device=self.device)

        rem_time = (self.cfg.max_steps - self.step_count.to(torch.float32)) / float(self.cfg.max_steps)  # (E,)
        steps_to_cmd = (
            (self.cfg.leader_cmd_interval - (self.step_count % self.cfg.leader_cmd_interval))
            % self.cfg.leader_cmd_interval
        ).to(torch.float32) / float(self.cfg.leader_cmd_interval)
        cmd_active_now = ((self.step_count % self.cfg.leader_cmd_interval) == 0).to(torch.float32)  # (E,)

        hp_frac_all = self.hp / self.max_hp.view(1, 1, A)  # (E, 2, A)
        age_norm_denom = math.log1p(float(self.cfg.max_steps))

        sq_idx = self.follower_squads  # (N,)
        other_sq_idx = 1 - sq_idx  # (N,)
        f_arange = torch.arange(N, device=self.device)

        for team in (0, 1):
            opp = 1 - team
            sign = float(self._team_signs[team].item())

            ally_pos_c = self.pos[:, team] * sign  # (E, A, 2)
            ally_vel_c = self.vel[:, team] * sign
            opp_pos_c = self.pos[:, opp] * sign
            opp_vel_c = self.vel[:, opp] * sign

            f_pos_c = ally_pos_c[:, 1:]  # (E, N, 2)
            f_vel_c = ally_vel_c[:, 1:]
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

            # Local state driving event-triggered broadcast (observable by threshold head)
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

            follower_self_all[:, team] = torch.cat(
                [
                    f_pos_c / self.cfg.arena_half,                                  # 2
                    f_vel_c / self.cfg.attacker_max_speed,                          # 2
                    f_hp_frac.unsqueeze(-1),                                        # 1
                    f_cd_frac.unsqueeze(-1),                                        # 1
                    self._follower_role_oh.unsqueeze(0).expand(E, N, 3),            # 3
                    self._follower_squad_oh.unsqueeze(0).expand(E, N, NUM_SQUADS),  # 2
                    rel_own_wp,                                                     # 2
                    rel_other_wp,                                                   # 2
                    age_norm.unsqueeze(-1),                                         # 1
                    has_cmd.unsqueeze(-1),                                          # 1
                    rem_time.view(E, 1, 1).expand(E, N, 1),                         # 1
                    bcast_delta_norm.unsqueeze(-1),                                 # 1
                    has_unrelayed.unsqueeze(-1),                                    # 1
                    comm_cd_frac.unsqueeze(-1),                                     # 1
                ],
                dim=-1,
            )

            # Context entities (within vision_radius, excluding self for allies)
            dist_a = torch.cdist(f_pos_c, ally_pos_c)  # (E, N, A)
            self_idx = torch.arange(1, A, device=self.device).view(1, N, 1)
            all_idx = torch.arange(A, device=self.device).view(1, 1, A)
            ally_vis = (
                self.alive[:, team, 1:].unsqueeze(-1)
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
                self.alive[:, team, 1:].unsqueeze(-1)
                & self.alive[:, opp].unsqueeze(1)
                & (dist_e <= self.cfg.vision_radius)
            )
            enemy_ctx, _, _ = self._select_top_k_entities(
                f_pos_c, f_vel_c, opp_pos_c, opp_vel_c,
                hp_frac_all[:, opp], self.roles, enemy_vis,
                range_limit=self.cfg.attack_range, k_slots=K_CTX_ENEMIES, prioritize_low_hp=False,
            )
            enemy_ctx_all[:, team] = enemy_ctx

            # Pre-filtered legal skill candidates (shared single legality predicate!)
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

            # Leader observation (scale-invariant)
            l_pos_c = ally_pos_c[:, 0]  # (E, 2)
            l_vel_c = ally_vel_c[:, 0]  # (E, 2)
            l_wp_c = self.leader_waypoints[:, team] * sign  # (E, 2, 2)
            ally_alive_frac = self.alive[:, team, 1:].to(torch.float32).mean(dim=-1)
            opp_alive_frac = self.alive[:, opp, 1:].to(torch.float32).mean(dim=-1)
            leader_self_all[:, team] = torch.cat(
                [
                    l_pos_c / self.cfg.arena_half,
                    l_vel_c / self.cfg.leader_max_speed,
                    hp_frac_all[:, team, 0:1],
                    l_wp_c[:, 0] / self.cfg.arena_half,
                    l_wp_c[:, 1] / self.cfg.arena_half,
                    steps_to_cmd.unsqueeze(-1),
                    rem_time.unsqueeze(-1),
                    ally_alive_frac.unsqueeze(-1),
                    opp_alive_frac.unsqueeze(-1),
                    (cmd_active_now * self.alive[:, team, 0].to(torch.float32)).unsqueeze(-1),
                ],
                dim=-1,
            )

            # Leader ally set features (all N followers, masked by alive)
            la_rel_pos = (ally_pos_c[:, 1:] - l_pos_c.unsqueeze(1)) / self.cfg.arena_half
            la_rel_vel = (ally_vel_c[:, 1:] - l_vel_c.unsqueeze(1)) / self.cfg.attacker_max_speed
            la_dist = torch.linalg.norm(ally_pos_c[:, 1:] - l_pos_c.unsqueeze(1), dim=-1)
            la_alive = self.alive[:, team, 1:]
            leader_ally_mask_all[:, team] = la_alive
            leader_ally_feats_all[:, team] = torch.stack(
                [
                    la_rel_pos[..., 0],
                    la_rel_pos[..., 1],
                    la_rel_vel[..., 0],
                    la_rel_vel[..., 1],
                    la_dist / self.cfg.leader_vision_radius,
                    hp_frac_all[:, team, 1:],
                    (self.follower_squads == 0).to(torch.float32).unsqueeze(0).expand(E, N),
                    (self.follower_roles == ROLE_HEALER).to(torch.float32).unsqueeze(0).expand(E, N),
                    (la_dist <= self.cfg.comm_radius).to(torch.float32),
                    la_alive.to(torch.float32),
                ],
                dim=-1,
            ) * la_alive.to(torch.float32).unsqueeze(-1)

            # Leader enemy set features (all A enemies within leader_vision_radius)
            le_rel_pos = (opp_pos_c - l_pos_c.unsqueeze(1)) / self.cfg.arena_half
            le_rel_vel = (opp_vel_c - l_vel_c.unsqueeze(1)) / self.cfg.attacker_max_speed
            le_dist = torch.linalg.norm(opp_pos_c - l_pos_c.unsqueeze(1), dim=-1)
            le_vis = self.alive[:, opp] & (le_dist <= self.cfg.leader_vision_radius)
            leader_enemy_mask_all[:, team] = le_vis
            leader_enemy_feats_all[:, team] = torch.stack(
                [
                    le_rel_pos[..., 0],
                    le_rel_pos[..., 1],
                    le_rel_vel[..., 0],
                    le_rel_vel[..., 1],
                    le_dist / self.cfg.leader_vision_radius,
                    hp_frac_all[:, opp],
                    (self.roles == ROLE_LEADER).to(torch.float32).unsqueeze(0).expand(E, A),
                    (self.roles == ROLE_HEALER).to(torch.float32).unsqueeze(0).expand(E, A),
                    (le_dist <= self.cfg.attack_range).to(torch.float32),
                    le_vis.to(torch.float32),
                ],
                dim=-1,
            ) * le_vis.to(torch.float32).unsqueeze(-1)

            # Centralized Critic features (includes relay cache waypoints, ages & counts!)
            for side_idx, (t_id, ent_buf, mask_buf) in enumerate(
                ((team, critic_self_entities, critic_self_mask), (opp, critic_opp_entities, critic_opp_mask))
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
                # Representative known waypoint per entity (leader uses wp0, followers use own squad wp)
                kwp_c = self.known_waypoints[:, t_id] * sign  # (E, A, 2, 2)
                sq_safe = self.squads.clamp(min=0)
                rep_wp = kwp_c[:, torch.arange(A, device=self.device), sq_safe] / self.cfg.arena_half  # (E, A, 2)
                rep_wp = rep_wp * k_has.unsqueeze(-1)
                mask_buf[:, team] = al
                ent_buf[:, team] = torch.cat(
                    [
                        p_c / self.cfg.arena_half,                          # 2
                        v_c / self.cfg.attacker_max_speed,                  # 2
                        hpf.unsqueeze(-1),                                  # 1
                        cdf.unsqueeze(-1),                                  # 1
                        self._agent_role_oh.unsqueeze(0).expand(E, A, 3),   # 3
                        (self.squads == 1).to(torch.float32).view(1, A, 1).expand(E, A, 1),  # 1
                        rep_wp,                                             # 2
                        k_age_n.unsqueeze(-1),                              # 1
                        k_has.unsqueeze(-1),                                # 1
                        k_unrel.unsqueeze(-1),                              # 1
                    ],
                    dim=-1,
                ) * al.to(torch.float32).unsqueeze(-1)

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
        out["critic_self_entities"] = critic_self_entities
        out["critic_opp_entities"] = critic_opp_entities
        out["critic_self_mask"] = critic_self_mask
        out["critic_opp_mask"] = critic_opp_mask
        out["critic_global"] = critic_global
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

        # (b) Synchronous movement & post-clamp true displacement velocity (P2-2)
        all_move_c = torch.cat([leader_move.unsqueeze(2), follower_move], dim=2)  # (E, 2, A, 2)
        all_move_c = torch.clamp(all_move_c, -1.0, 1.0)
        dv_world = all_move_c * signs * self.dv_scale.view(1, 1, A, 1)
        v_cmd = _clip_norm_2d(vel_t + dv_world, self.max_speed.view(1, 1, A))
        p_next = torch.clamp(pos_t + v_cmd * self.cfg.dt, -self.cfg.arena_half, self.cfg.arena_half)
        p_next = torch.where(alive_t.unsqueeze(-1), p_next, pos_t)
        v_next = torch.where(alive_t.unsqueeze(-1), (p_next - pos_t) / self.cfg.dt, torch.zeros_like(vel_t))

        # (c) Synchronous net combat resolution using shared legality predicate
        pending_dmg = torch.zeros(E, 2, A, dtype=torch.float32, device=self.device)
        pending_heal = torch.zeros(E, 2, A, dtype=torch.float32, device=self.device)
        used_skill = torch.zeros(E, 2, A, dtype=torch.bool, device=self.device)
        invalid_skill_attempts = torch.zeros(E, 2, dtype=torch.long, device=self.device)

        skill_slot = follower_skill_slot.to(torch.long)
        for team in (0, 1):
            opp = 1 - team
            legal_atk, legal_heal = self.compute_legal_skill_matrices(team, pos_t, hp_t, alive_t, cd_t)
            slots = skill_slot[:, team]  # (E, N)
            wants_skill = (slots > 0) & alive_t[:, team, 1:]
            safe_idx = (slots - 1).clamp(min=0, max=K_SKILL_CANDS - 1)  # (E, N)
            slot_was_valid = torch.gather(self._cur_skill_mask[:, team, :, 1:], -1, safe_idx.unsqueeze(-1)).squeeze(-1)
            target_id = torch.gather(self._cur_skill_cand_ids[:, team], -1, safe_idx.unsqueeze(-1)).squeeze(-1)  # (E, N)

            # Double-verify with environment's shared legality matrix
            is_atk = (self.follower_roles == ROLE_ATTACKER).view(1, N)
            is_heal = (self.follower_roles == ROLE_HEALER).view(1, N)

            atk_ok = wants_skill & slot_was_valid & is_atk & torch.gather(legal_atk, -1, target_id.unsqueeze(-1)).squeeze(-1)
            heal_ok = wants_skill & slot_was_valid & is_heal & torch.gather(legal_heal, -1, target_id.unsqueeze(-1)).squeeze(-1)
            invalid_skill_attempts[:, team] = (wants_skill & (~(atk_ok | heal_ok))).sum(dim=-1)

            used_skill[:, team, 1:] = atk_ok | heal_ok
            # Scatter-add damage to enemy and heal to ally
            atk_vals = atk_ok.to(torch.float32) * self.cfg.attack_damage
            heal_vals = heal_ok.to(torch.float32) * self.cfg.heal_amount
            pending_dmg[:, opp].scatter_add_(1, target_id, atk_vals)
            pending_heal[:, team].scatter_add_(1, target_id, heal_vals)

        hp_next = torch.clamp(hp_t - pending_dmg + pending_heal, min=0.0)
        hp_next = torch.minimum(hp_next, self.max_hp.view(1, 1, A))
        hp_next = torch.where(alive_t, hp_next, torch.zeros_like(hp_next))
        alive_next = alive_t & (hp_next > 0.0)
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

        # (d) Dynamic communication graph & double-buffered gossip (max 1 hop/tick)
        # Single command clock: issue iff cmd_active_t & leader_alive_next
        issue_mask = cmd_active_t & alive_next[:, :, 0]  # (E, 2)
        wp_world = torch.clamp(leader_waypoints_c, -1.0, 1.0) * (self.cfg.arena_half - 1.0) * self._team_signs.view(1, 2, 1, 1)
        self.leader_waypoints = torch.where(issue_mask.view(E, 2, 1, 1), wp_world, self.leader_waypoints)
        self.leader_cmd_seq = torch.where(issue_mask, self.leader_cmd_seq + 1, self.leader_cmd_seq)
        self.leader_cmd_issued_tick = torch.where(
            issue_mask, t_next.unsqueeze(1).expand(E, 2), self.leader_cmd_issued_tick
        )
        # Leader always knows its own command
        self.known_waypoints[:, :, 0] = self.leader_waypoints
        self.known_cmd_seq[:, :, 0] = self.leader_cmd_seq
        self.known_cmd_issued_tick[:, :, 0] = self.leader_cmd_issued_tick

        comm_adj = self._compute_comm_adj(p_next, alive_next)  # (E, 2, rx, tx)
        alive_f_count = alive_next[:, :, 1:].to(torch.float32).sum(dim=-1).clamp(min=1.0)  # (E, 2)

        if self.cfg.ideal_broadcast:
            # All alive followers directly receive leader's latest command with true source age
            has_l_cmd = (self.leader_cmd_seq > 0).unsqueeze(-1) & alive_next[:, :, 1:]
            self.known_waypoints[:, :, 1:] = torch.where(
                has_l_cmd.view(E, 2, N, 1, 1),
                self.leader_waypoints.unsqueeze(2).expand(E, 2, N, NUM_SQUADS, 2),
                self.known_waypoints[:, :, 1:],
            )
            self.known_cmd_seq[:, :, 1:] = torch.where(
                has_l_cmd, self.leader_cmd_seq.unsqueeze(-1).expand(E, 2, N), self.known_cmd_seq[:, :, 1:]
            )
            self.known_cmd_issued_tick[:, :, 1:] = torch.where(
                has_l_cmd, self.leader_cmd_issued_tick.unsqueeze(-1).expand(E, 2, N), self.known_cmd_issued_tick[:, :, 1:]
            )
            comm_attempt_rate = torch.zeros(E, 2, device=self.device)
            comm_delivery_rate = torch.zeros(E, 2, device=self.device)
        else:
            # Snapshot start-of-comm cache for strict double-buffering (1 hop/tick, order-independent)
            snap_seq = self.known_cmd_seq.clone()
            snap_tick = self.known_cmd_issued_tick.clone()
            snap_wp = self.known_waypoints.clone()

            # Check new neighbors entering comm_radius for each sender tx
            new_links = comm_adj & (~self.prev_comm_adj)  # (E, 2, rx, tx)
            has_new_neighbor = new_links[:, :, 1:, 1:].any(dim=2)  # (E, 2, N) for follower senders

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
            # Strict '>' for threshold comparison (equal does NOT trigger)
            triggered_f = can_bcast & ((delta > theta) | silent_retransmit)  # (E, 2, N)

            # Update broadcast cache, cooldown, and silent_steps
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

            # Build full sender mask: alive leader with seq > 0 + triggered followers with seq > 0
            leader_sends = alive_next[:, :, 0:1] & (snap_seq[:, :, 0:1] > 0)  # (E, 2, 1)
            follower_sends = triggered_f & (snap_seq[:, :, 1:] > 0)  # (E, 2, N)
            sender_active = torch.cat([leader_sends, follower_sends], dim=-1)  # (E, 2, A)

            # Receive mask: (E, 2, rx=N, tx=A)
            rx_can_hear = comm_adj[:, :, 1:, :] & sender_active.unsqueeze(2)
            cand_seq = torch.where(rx_can_hear, snap_seq.unsqueeze(2).expand(E, 2, N, A), torch.zeros(E, 2, N, A, dtype=torch.long, device=self.device))
            best_seq, best_tx = cand_seq.max(dim=-1)  # (E, 2, N)

            improved = alive_next[:, :, 1:] & (best_seq > snap_seq[:, :, 1:])
            # Gather winning packet from snapshot
            best_tick = torch.gather(snap_tick, -1, best_tx)  # (E, 2, N)
            best_wp = torch.gather(
                snap_wp, 2, best_tx.view(E, 2, N, 1, 1).expand(E, 2, N, NUM_SQUADS, 2)
            )
            self.known_cmd_seq[:, :, 1:] = torch.where(improved, best_seq, self.known_cmd_seq[:, :, 1:])
            self.known_cmd_issued_tick[:, :, 1:] = torch.where(improved, best_tick, self.known_cmd_issued_tick[:, :, 1:])
            self.known_waypoints[:, :, 1:] = torch.where(improved.view(E, 2, N, 1, 1), best_wp, self.known_waypoints[:, :, 1:])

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
        d_prev = pot_t[:, 0] - pot_t[:, 1]   # Blue perspective
        d_next = pot_next[:, 0] - pot_next[:, 1]

        # Absorbing state potential D(s_term) == 0 (Ng et al. 1999)
        not_term = (~terminated).to(torch.float32)
        r_hp_blue = self.cfg.hp_potential_scale * (self.cfg.gamma * not_term * d_next - d_prev)
        r_hp = torch.stack([r_hp_blue, -r_hp_blue], dim=-1)  # (E, 2)

        # Terminal match winner & reward (consistent across training, PFSP, and evaluation)
        winner = torch.full((E,), -1, dtype=torch.long, device=self.device)  # -1=draw, 0=blue, 1=red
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

        r_comm = -self.cfg.comm_penalty * comm_attempt_rate if not self.cfg.ideal_broadcast else torch.zeros_like(comm_attempt_rate)
        rewards = r_hp + r_term + r_comm  # (E, 2)

        # Monitoring metrics (NOT added to reward -> prevents P0-6 reward hacking)
        has_latest = (self.known_cmd_seq[:, :, 1:] == self.leader_cmd_seq.unsqueeze(-1)) & (self.leader_cmd_seq.unsqueeze(-1) > 0) & alive_next[:, :, 1:]
        cmd_coverage = has_latest.to(torch.float32).sum(dim=-1) / alive_f_count
        has_any_cmd = (self.known_cmd_seq[:, :, 1:] > 0) & alive_next[:, :, 1:]
        raw_age_now = (t_next.view(E, 1, 1) - self.known_cmd_issued_tick[:, :, 1:]).clamp(min=0).to(torch.float32)
        mean_cmd_age = (raw_age_now * has_any_cmd.to(torch.float32)).sum(dim=-1) / has_any_cmd.to(torch.float32).sum(dim=-1).clamp(min=1.0)

        # Follower-to-waypoint monitoring distance
        f_arange = torch.arange(N, device=self.device)
        own_wp_world = self.known_waypoints[:, :, 1:][:, :, f_arange, self.follower_squads]  # (E, 2, N, 2)
        wp_dist = torch.linalg.norm(p_next[:, :, 1:] - own_wp_world, dim=-1)
        mean_wp_dist = (wp_dist * has_any_cmd.to(torch.float32)).sum(dim=-1) / has_any_cmd.to(torch.float32).sum(dim=-1).clamp(min=1.0)

        info: Dict[str, torch.Tensor] = {
            "winner": winner,
            "ko_done": ko_done,
            "time_done": time_done,
            "comm_attempt_rate": comm_attempt_rate,
            "comm_delivery_rate": comm_delivery_rate,
            "cmd_coverage": cmd_coverage,
            "mean_cmd_age": mean_cmd_age,
            "mean_wp_dist": mean_wp_dist,
            "damage_dealt": torch.stack([pending_dmg[:, 1].sum(dim=-1), pending_dmg[:, 0].sum(dim=-1)], dim=-1),
            "healing_done": pending_heal.sum(dim=-1),
            "invalid_skill_attempts": invalid_skill_attempts,
            "r_hp": r_hp,
            "r_term": r_term,
            "r_comm": r_comm,
            "alive_followers_after": alive_next[:, :, 1:].sum(dim=-1),
            "leader_hp_after": hp_next[:, :, 0].clone(),
            "team_hp_margin": d_next,
        }

        if self.auto_reset and terminated.any():
            done_ids = torch.nonzero(terminated, as_tuple=False).flatten()
            self.reset(env_ids=done_ids)

        next_obs = self.get_observations()
        return next_obs, rewards, terminated, info

    def snapshot_frame(self, env_idx: int = 0) -> dict:
        """Export lightweight CPU numpy snapshot for 2D battle rendering."""
        e = int(env_idx)
        return {
            "step": int(self.step_count[e].item()),
            "pos": self.pos[e].detach().cpu().numpy().copy(),             # (2, A, 2)
            "vel": self.vel[e].detach().cpu().numpy().copy(),             # (2, A, 2)
            "hp": self.hp[e].detach().cpu().numpy().copy(),               # (2, A)
            "max_hp": self.max_hp.detach().cpu().numpy().copy(),          # (A,)
            "alive": self.alive[e].detach().cpu().numpy().copy(),         # (2, A)
            "roles": self.roles.detach().cpu().numpy().copy(),            # (A,)
            "squads": self.squads.detach().cpu().numpy().copy(),          # (A,)
            "waypoints": self.leader_waypoints[e].detach().cpu().numpy().copy(),  # (2, 2, 2)
            "known_seq": self.known_cmd_seq[e].detach().cpu().numpy().copy(),     # (2, A)
            "leader_seq": self.leader_cmd_seq[e].detach().cpu().numpy().copy(),   # (2,)
            "comm_adj": self.prev_comm_adj[e].detach().cpu().numpy().copy(),      # (2, A, A)
        }
