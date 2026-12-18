"""Rule-based Leader and Follower baselines (v3: strict local FOV + vantage-point awareness).

All policies consume ONLY team-canonical local observations and recover true distances directly
from relative displacements (zero hardcoded vision-radius multipliers, zero global state access).
"""

from __future__ import annotations

import math
import numbers
from typing import Tuple

import numpy as np
import torch

from .config import BattleConfig


class ScriptedLeaderPolicy:
    """Heuristic battlefield commander: leverages safe vantage points, stays behind frontline, issues M waypoints.

    Strictly Squad-ID permutation-equivariant and C_2-equivariant for arbitrary M >= 1:
    assigns tactical roles by canonical geometric rank `(y DESC, x DESC)` derived purely from
    observed squad anchors (visible members or own current waypoint), never hardcoded squad IDs.

    Styles:
    - "balanced": Anchors on nearest safe vantage point; lead squad pushes enemy leader, rear flank escorts on danger, middle squads pincer.
    - "aggressive": Pushes closer to midfield vantage points; all M squads fan/pincer around visible enemy leader.
    - "defensive": Prefers safer backline vantage points, holds defensive line while rear squad escorts Leader (M >= 2).
    """

    def __init__(
        self,
        style: str = "balanced",
        arena_half: float = BattleConfig.arena_half,
        *,
        max_cache_age: int = BattleConfig.max_cache_age,
        scripted_leader_ttl: float = BattleConfig.scripted_leader_ttl,
    ):
        if style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Unknown leader style: {style}")
        if isinstance(max_cache_age, bool) or not isinstance(max_cache_age, int) or max_cache_age < 1 or max_cache_age > 1_000_000:
            raise ValueError(f"max_cache_age must be an int in [1, 1_000_000], got {max_cache_age!r}")
        if (
            isinstance(scripted_leader_ttl, bool)
            or not isinstance(scripted_leader_ttl, (int, float))
            or not math.isfinite(float(scripted_leader_ttl))
            or not (0.0 < float(scripted_leader_ttl) <= float(max_cache_age))
        ):
            raise ValueError(
                f"scripted_leader_ttl ({scripted_leader_ttl!r}) must be finite in (0, max_cache_age={max_cache_age}]"
            )
        self.style = style
        self.arena_half = float(arena_half)
        self.max_cache_age = int(max_cache_age)
        self.scripted_leader_ttl = float(scripted_leader_ttl)

    @torch.no_grad()
    def act(self, obs: dict, team: int) -> Tuple[torch.Tensor, torch.Tensor]:
        l_self = obs["leader_self"][:, team]              # (E, 12)
        l_ally = obs["leader_ally_feats"][:, team]        # (E, N, 12)
        l_ally_m_raw = obs["leader_ally_mask"][:, team]   # (E, N)
        l_ally_sq = obs["leader_ally_squad_idx"][:, team] # (E, N) int64
        l_enemy = obs["leader_enemy_feats"][:, team]      # (E, A, 12)
        l_enemy_m_raw = obs["leader_enemy_mask"][:, team] # (E, A)
        l_vp = obs["leader_vantage_feats"][:, team]       # (E, MAX_VP, 5)
        l_vp_m = obs["leader_vantage_mask"][:, team]      # (E, MAX_VP)
        l_sq_feats = obs["leader_squad_feats"][:, team]   # (E, M, 8)
        l_sq_m = obs["leader_squad_mask"][:, team]        # (E, M) bool
        E = l_self.shape[0]
        M = l_sq_feats.shape[1]
        device = l_self.device
        ah = self.arena_half

        # Exact integer-tick freshness filter (never mutates obs masks; exact for max_cache_age <= 1_000_000)
        ttl_tick_cutoff = int(math.floor(self.scripted_leader_ttl))
        ally_age_ticks = torch.round(l_ally[..., 10].to(torch.float64) * float(self.max_cache_age)).to(torch.long)
        enemy_age_ticks = torch.round(l_enemy[..., 10].to(torch.float64) * float(self.max_cache_age)).to(torch.long)
        l_ally_m = l_ally_m_raw & ((l_ally[..., 11] > 0.5) | (ally_age_ticks <= ttl_tick_cutoff))
        l_enemy_m = l_enemy_m_raw & ((l_enemy[..., 11] > 0.5) | (enemy_age_ticks <= ttl_tick_cutoff))

        l_pos = l_self[:, 0:2] * ah  # canonical coords in [-ah, ah]

        # Visible ally centroid (fallback to leader pos if no allies currently inside local FOV)
        ally_rel = l_ally[..., 0:2] * ah
        ally_cnt = l_ally_m.to(torch.float32).sum(dim=1, keepdim=True)
        has_ally = ally_cnt > 0.5
        ally_center = torch.where(
            has_ally,
            l_pos + (ally_rel * l_ally_m.unsqueeze(-1)).sum(dim=1) / ally_cnt.clamp(min=1.0),
            l_pos,
        )

        # Visible enemy centroid & enemy leader pos (strictly from local FOV!)
        enemy_rel = l_enemy[..., 0:2] * ah
        enemy_cnt = l_enemy_m.to(torch.float32).sum(dim=1, keepdim=True)
        has_enemy = enemy_cnt > 0.5
        enemy_center = torch.where(
            has_enemy,
            l_pos + (enemy_rel * l_enemy_m.unsqueeze(-1)).sum(dim=1) / enemy_cnt.clamp(min=1.0),
            torch.tensor([[2.0, 0.0]], device=device).expand(E, 2),
        )

        is_e_leader = (l_enemy[..., 6] > 0.5) & l_enemy_m
        has_e_leader = is_e_leader.any(dim=1, keepdim=True)
        e_leader_pos = torch.where(
            has_e_leader,
            l_pos + (enemy_rel * is_e_leader.unsqueeze(-1)).sum(dim=1),
            enemy_center,
        )

        # True distance to visible enemies computed directly from relative displacement (no hardcoded scaling!)
        e_dist_true = torch.linalg.norm(enemy_rel, dim=-1)  # (E, A)
        e_dist = torch.where(l_enemy_m, e_dist_true, torch.full_like(e_dist_true, 999.0))
        min_e_dist, min_e_idx = e_dist.min(dim=1)
        nearest_e_rel = torch.gather(enemy_rel, 1, min_e_idx.view(E, 1, 1).expand(E, 1, 2)).squeeze(1)

        # Evaluate vantage points strictly using VISIBLE threats!
        vp_rel = l_vp[..., 0:2] * ah  # (E, V, 2)
        vp_world = l_pos.unsqueeze(1) + vp_rel  # (E, V, 2)
        vp_dist_self = torch.linalg.norm(vp_rel, dim=-1)  # (E, V)
        if l_enemy_m.any():
            e_world = l_pos.unsqueeze(1) + enemy_rel  # (E, A, 2)
            vp_to_e = torch.cdist(vp_world, e_world)  # (E, V, A)
            vp_to_e = torch.where(l_enemy_m.unsqueeze(1), vp_to_e, torch.full_like(vp_to_e, 999.0))
            vp_min_e = vp_to_e.min(dim=-1).values  # (E, V)
        else:
            vp_min_e = torch.full_like(vp_dist_self, 999.0)

        x_bias = 0.0
        if self.style == "defensive":
            x_bias = 0.35
        elif self.style == "aggressive":
            x_bias = -0.25
        vp_safe = l_vp_m & (vp_min_e >= 5.2)
        vp_cost = vp_dist_self + x_bias * vp_world[..., 0]
        vp_cost = torch.where(vp_safe, vp_cost, torch.full_like(vp_cost, 1e6))
        best_vp_cost, best_vp_idx = vp_cost.min(dim=1)
        has_safe_vp = best_vp_cost < 1e5
        best_vp_pos = torch.gather(vp_world, 1, best_vp_idx.view(E, 1, 1).expand(E, 1, 2)).squeeze(1)

        # Fallback backline anchor when no safe vantage point is available (scaled with arena_half)
        back_scale = min(1.8, max(0.6, ah / 10.0))
        back_x = (-2.8 if self.style == "balanced" else (-1.8 if self.style == "aggressive" else -3.6)) * back_scale
        back_offset = torch.tensor([[back_x, 0.0]], device=device).expand(E, 2)
        fallback_pos = torch.clamp(ally_center + back_offset, -ah + 1.5, ah - 3.5)

        desired_l_pos = torch.where(has_safe_vp.unsqueeze(-1), best_vp_pos, fallback_pos)
        move_vec = desired_l_pos - l_pos

        danger = (min_e_dist < 5.0).unsqueeze(-1)
        flee_vec = -nearest_e_rel / (torch.linalg.norm(nearest_e_rel, dim=-1, keepdim=True) + 1e-6) * 3.0
        move_vec = torch.where(danger, flee_vec + 0.3 * move_vec, move_vec)
        move_norm = torch.linalg.norm(move_vec, dim=-1, keepdim=True).clamp(min=1e-6)
        leader_move = torch.where(move_norm > 0.3, move_vec / move_norm, move_vec / 0.3).clamp(-1.0, 1.0)

        if M == 0:
            return leader_move, torch.zeros((E, 0, 2), dtype=l_self.dtype, device=device)

        # Compute Squad-ID permutation-equivariant geometric rank (y DESC, x DESC) strictly from observed anchors!
        m_ids = torch.arange(M, dtype=torch.long, device=device).view(1, M, 1)
        sq_mem_m = l_sq_m.unsqueeze(-1) & l_ally_m.unsqueeze(1) & (l_ally_sq.unsqueeze(1) == m_ids)  # (E, M, N)
        sq_mem_cnt = sq_mem_m.to(torch.float32).sum(dim=-1, keepdim=True)  # (E, M, 1)
        ally_world = l_pos.unsqueeze(1) + ally_rel  # (E, N, 2)
        sq_mem_pos = (ally_world.unsqueeze(1) * sq_mem_m.unsqueeze(-1).to(torch.float32)).sum(dim=2) / sq_mem_cnt.clamp(min=1.0)
        sq_wp_anchor = l_sq_feats[..., 0:2] * ah  # (E, M, 2)
        sq_anchor = torch.where(sq_mem_cnt > 0.5, sq_mem_pos, sq_wp_anchor)  # (E, M, 2)

        order = torch.arange(M, dtype=torch.long, device=device).unsqueeze(0).expand(E, M)

        def _sq_sort_pass(cur_ord: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
            g = torch.gather(key, -1, cur_ord)
            sub = torch.argsort(g, dim=-1, stable=True)
            return torch.gather(cur_ord, -1, sub)

        # Sort by (valid DESC, y DESC, x DESC)
        order = _sq_sort_pass(order, -sq_anchor[..., 0])
        order = _sq_sort_pass(order, -sq_anchor[..., 1])
        order = _sq_sort_pass(order, (~l_sq_m).to(torch.int8))
        rank = torch.zeros((E, M), dtype=torch.long, device=device)
        rank.scatter_(1, order, torch.arange(M, dtype=torch.long, device=device).unsqueeze(0).expand(E, M))

        # Per-env active squad count m_eff (handles padded multi-M batches cleanly; >= 1)
        m_eff = l_sq_m.to(torch.long).sum(dim=-1, keepdim=True).clamp(min=1)  # (E, 1)
        rank_f = rank.to(torch.float32)
        m_eff_f = m_eff.to(torch.float32)
        # Canonical fan coordinate u in [+1.0 (topmost), ..., -1.0 (bottommost)]; 0.0 when m_eff == 1
        u = torch.where(
            m_eff > 1,
            1.0 - 2.0 * rank_f / (m_eff_f - 1.0).clamp(min=1.0),
            torch.zeros_like(rank_f),
        )  # (E, M)

        # Variable-M scout waypoints (actively push across midfield into enemy half; exact M=2 parity!)
        scout_x_max = max(0.5, ah - 1.5)
        scout_x_min = min(0.5, scout_x_max)
        extra_m = (m_eff_f - 2.0).clamp(min=0.0, max=4.0)
        scout_y_mag = torch.clamp(
            torch.maximum(torch.full_like(extra_m, 2.4), (0.26 + 0.05 * extra_m) * ah),
            max=max(0.5, ah - 1.5),
        )  # (E, 1)
        style_dx = (1.0 if self.style == "aggressive" else (-1.2 if self.style == "defensive" else 0.0)) * min(1.5, max(1.0, ah / 10.0))
        base_scout_hi = max(3.2, 0.32 * ah)
        base_scout_lo = max(2.4, 0.24 * ah)
        vp_push_hi = max(3.0, 0.22 * ah)
        vp_push_lo = max(2.2, 0.18 * ah)
        # Rank 0 (lead flank) pushes slightly deeper; higher ranks stagger gently (exact M=2 match!)
        stagger = torch.where(m_eff > 1, rank_f / (m_eff_f - 1.0).clamp(min=1.0), torch.zeros_like(rank_f))
        base_scout_m = base_scout_hi * (1.0 - stagger) + base_scout_lo * stagger
        vp_push_m = vp_push_hi * (1.0 - stagger) + vp_push_lo * stagger
        scout_x = torch.clamp(
            torch.maximum(best_vp_pos[:, 0:1] + vp_push_m, base_scout_m) + style_dx,
            scout_x_min,
            scout_x_max,
        )  # (E, M)
        scout_y = u * scout_y_mag  # (E, M)
        scout_wps = torch.stack([scout_x, scout_y], dim=-1)  # (E, M, 2)

        # Combat waypoints per style (M=1 always attacks/pushes; M>=3 widens pincer fan gently)
        fan_scale = 1.0 + 0.35 * (m_eff_f - 2.0).clamp(min=0.0)  # (E, 1); exact 1.0 for M <= 2
        is_lead = rank == 0
        is_rear = (m_eff > 1) & (rank == (m_eff - 1))

        if self.style == "aggressive":
            y_off = u * (1.6 * fan_scale)
            vis_wps = e_leader_pos.unsqueeze(1) + torch.stack([torch.zeros_like(y_off), y_off], dim=-1)
        elif self.style == "defensive":
            mid = 0.5 * ally_center + 0.5 * enemy_center  # (E, 2)
            line_y = torch.where(m_eff == 1, torch.zeros_like(u), u * (1.4 * fan_scale))
            line_wps = mid.unsqueeze(1) + torch.stack([torch.zeros_like(line_y), line_y], dim=-1)
            escort_wp = (desired_l_pos + torch.tensor([[2.2, -1.2]], device=device)).unsqueeze(1).expand(E, M, 2)
            vis_wps = torch.where(is_rear.unsqueeze(-1), escort_wp, line_wps)
        else:  # balanced
            lead_y = torch.where(m_eff == 1, torch.zeros_like(u), torch.full_like(u, 1.2))
            lead_wps = e_leader_pos.unsqueeze(1) + torch.stack([torch.full_like(lead_y, -0.6), lead_y], dim=-1)
            mid_y = u * (2.0 * fan_scale)
            flank_wps = enemy_center.unsqueeze(1) + torch.stack([torch.full_like(mid_y, -0.6), mid_y], dim=-1)
            guard_wp = (l_pos + torch.tensor([[1.8, -0.5]], device=device)).unsqueeze(1).expand(E, M, 2)
            rear_wps = torch.where(danger.unsqueeze(1), guard_wp, flank_wps)
            vis_wps = torch.where(is_lead.unsqueeze(-1), lead_wps, torch.where(is_rear.unsqueeze(-1), rear_wps, flank_wps))

        wps = torch.where(has_enemy.unsqueeze(-1), vis_wps, scout_wps)
        wps_norm = torch.clamp(wps / max(1.0, ah - 1.0), -1.0, 1.0) * l_sq_m.unsqueeze(-1).to(wps.dtype)
        return leader_move, wps_norm


class ScriptedFollowerPolicy:
    """Competent rule-based Follower policy (strictly local FOV; zero hardcoded vision scalings).

    When splash damage is enabled (`attack_splash_radius > 0` and `attack_splash_ratio > 0`),
    attackers prioritize clustered targets in local FOV and all followers apply a normalized
    local anti-clump separation force in both transit and combat to spread outside splash radius.
    """

    def __init__(
        self,
        style: str = "balanced",
        arena_half: float = BattleConfig.arena_half,
        *,
        attack_splash_radius: float = BattleConfig.attack_splash_radius,
        attack_splash_ratio: float = BattleConfig.attack_splash_ratio,
    ):
        if style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Unknown follower style: {style}")
        f32_max = float(np.finfo(np.float32).max)
        if (
            isinstance(attack_splash_radius, (bool, np.bool_))
            or not isinstance(attack_splash_radius, numbers.Real)
            or not math.isfinite(float(attack_splash_radius))
            or float(attack_splash_radius) < 0.0
            or float(attack_splash_radius) > (f32_max - 1.0)
        ):
            raise ValueError(
                f"attack_splash_radius must be finite in [0, float32 max - 1], got {attack_splash_radius!r}"
            )
        if (
            isinstance(attack_splash_ratio, (bool, np.bool_))
            or not isinstance(attack_splash_ratio, numbers.Real)
            or not math.isfinite(float(attack_splash_ratio))
            or not (0.0 <= float(attack_splash_ratio) <= 1.0)
        ):
            raise ValueError(f"attack_splash_ratio must be finite in [0, 1], got {attack_splash_ratio!r}")
        self.style = style
        self.arena_half = float(arena_half) + 0.0
        self.attack_splash_radius = float(attack_splash_radius) + 0.0
        self.attack_splash_ratio = float(attack_splash_ratio) + 0.0

    @torch.no_grad()
    def act(self, obs: dict, team: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_self = obs["follower_self"][:, team]            # (E, N, 24)
        ally_ctx = obs["ally_ctx"][:, team]               # (E, N, 6, 10)
        enemy_ctx = obs["enemy_ctx"][:, team]             # (E, N, 6, 10)
        skill_feats = obs["skill_cand_feats"][:, team]    # (E, N, K_s, 10)
        skill_mask = obs["skill_mask"][:, team]           # (E, N, 1 + K_s)
        E, N, _ = f_self.shape
        device = f_self.device
        ah = self.arena_half
        use_splash = (self.attack_splash_radius > 0.0) and (self.attack_splash_ratio > 0.0)

        is_heal = f_self[..., 8] > 0.5   # role_onehot idx 2
        rel_own_wp = f_self[..., 11:13] * ah
        has_cmd = f_self[..., 16] > 0.5

        cand_valid = skill_mask[..., 1:]  # (E, N, K_s)
        cand_hp = skill_feats[..., 5]
        cand_is_leader = skill_feats[..., 6]
        cand_is_healer = skill_feats[..., 7]

        e_valid = enemy_ctx[..., -1] > 0.5
        e_has = e_valid.any(dim=-1)
        e_rel_all = enemy_ctx[..., 0:2] * ah  # (E, N, 6, 2)

        atk_score = (1.5 - cand_hp) + 0.6 * cand_is_leader + 0.25 * cand_is_healer
        if use_splash:
            # Count other visible enemies within splash radius of each candidate target (strictly local FOV, C_2 invariant)
            cand_rel = skill_feats[..., 0:2] * ah  # (E, N, K_s, 2)
            diff_ce = cand_rel.unsqueeze(3) - e_rel_all.unsqueeze(2)  # (E, N, K_s, 6, 2)
            dist_ce = torch.linalg.norm(diff_ce, dim=-1)  # (E, N, K_s, 6)
            other_in_splash = e_valid.unsqueeze(2) & (dist_ce > 0.05) & (dist_ce <= self.attack_splash_radius)
            cluster_cnt = other_in_splash.to(torch.float32).sum(dim=-1)  # (E, N, K_s)
            atk_score = atk_score + (0.90 * self.attack_splash_ratio) * cluster_cnt
        heal_score = (1.5 - cand_hp) + 0.8 * cand_is_leader
        score = torch.where(is_heal.unsqueeze(-1), heal_score, atk_score)
        score = torch.where(cand_valid, score, torch.full_like(score, -1e9))

        _, best_idx = score.max(dim=-1)
        has_legal = cand_valid.any(dim=-1)
        skill_slot = torch.where(has_legal, best_idx + 1, torch.zeros_like(best_idx))

        # Recover true nearest enemy distance directly from relative displacement (never hardcoded x12!)
        nearest_e_rel = e_rel_all[..., 0, :]
        nearest_e_dist = torch.linalg.norm(nearest_e_rel, dim=-1)

        a_valid = ally_ctx[..., -1] > 0.5
        a_rel_all = ally_ctx[..., 0:2] * ah  # (E, N, 6, 2)
        a_hp = ally_ctx[..., 5]
        a_lead = ally_ctx[..., 6]
        a_heal_prio = torch.where(
            a_valid,
            (1.0 - a_hp) + 0.3 * a_lead * (a_hp < 0.99).to(torch.float32),
            torch.full_like(a_hp, -1.0),
        )
        best_a_val, best_a_idx = a_heal_prio.max(dim=-1)
        best_a_rel = torch.gather(a_rel_all, 2, best_a_idx.view(E, N, 1, 1).expand(E, N, 1, 2)).squeeze(2)
        needs_ally_move = best_a_val > 0.02

        default_push = torch.tensor([1.0, 0.0], device=device).view(1, 1, 2).expand(E, N, 2)
        wp_dir = torch.where(has_cmd.unsqueeze(-1), rel_own_wp, default_push)

        atk_engage_dist = 2.6 if self.style != "aggressive" else 2.0
        too_close = (nearest_e_dist < 1.6).unsqueeze(-1)
        atk_combat_vec = torch.where(too_close, -0.5 * nearest_e_rel, nearest_e_rel)
        atk_vec = torch.where(
            e_has.unsqueeze(-1),
            0.75 * atk_combat_vec + 0.25 * wp_dir,
            wp_dir,
        )
        in_sweet_spot = e_has & (nearest_e_dist >= 1.6) & (nearest_e_dist <= atk_engage_dist)
        atk_vec = torch.where(in_sweet_spot.unsqueeze(-1), 0.3 * wp_dir, atk_vec)

        heal_vec = torch.where(needs_ally_move.unsqueeze(-1), 0.8 * best_a_rel + 0.2 * wp_dir, wp_dir)
        enemy_close = e_has & (nearest_e_dist < 3.6)
        heal_vec = torch.where(enemy_close.unsqueeze(-1), heal_vec - 0.7 * nearest_e_rel, heal_vec)

        move_vec = torch.where(is_heal.unsqueeze(-1), heal_vec, atk_vec)
        norm = torch.linalg.norm(move_vec, dim=-1, keepdim=True).clamp(min=1e-6)
        follower_move = torch.where(norm > 0.25, move_vec / norm, move_vec / 0.25).clamp(-1.0, 1.0)
        if use_splash:
            # Local anti-clump separation applied AFTER base steering normalization so followers
            # maintain >= splash_radius + 0.4 m spacing both in transit and during combat (C_2 equivariant).
            a_dist = torch.linalg.norm(a_rel_all, dim=-1)  # (E, N, 6)
            sep_thresh = min(float(np.finfo(np.float32).max), self.attack_splash_radius + 0.4)
            close_ally = a_valid & (a_dist > 1e-4) & (a_dist < sep_thresh)
            rep_mag = torch.where(close_ally, (sep_thresh - a_dist) / max(1e-4, sep_thresh), torch.zeros_like(a_dist))
            rep_dir = -a_rel_all / a_dist.clamp(min=1e-4).unsqueeze(-1)
            sep_vec = (rep_dir * rep_mag.unsqueeze(-1)).sum(dim=2)  # (E, N, 2)
            ratio_scale = min(1.0, max(0.35, self.attack_splash_ratio))
            sep_w = torch.where(
                e_has,
                torch.full_like(a_dist[..., 0], 1.8 * ratio_scale),
                torch.full_like(a_dist[..., 0], 0.85 * ratio_scale),
            ).unsqueeze(-1)
            comb = follower_move + sep_w * sep_vec
            c_norm = torch.linalg.norm(comb, dim=-1, keepdim=True).clamp(min=1e-6)
            follower_move = torch.where(c_norm > 1.0, comb / c_norm, comb).clamp(-1.0, 1.0)

        has_unrelayed = f_self[..., 19] > 0.5
        theta_norm = torch.where(has_unrelayed, torch.full((E, N), 0.75, device=device), torch.full((E, N), 0.20, device=device))
        return follower_move, theta_norm, skill_slot
