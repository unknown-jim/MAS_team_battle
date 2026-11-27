"""Rule-based Leader and Follower baselines (multiple tactical styles for Stage 1 & Elo anchoring).

All policies consume team-canonical observations and output team-canonical actions,
so the exact same scripted policy works identically for Blue (team=0) and Red (team=1).
"""

from __future__ import annotations

from typing import Tuple

import torch

from .config import K_SKILL_CANDS, ROLE_ATTACKER, ROLE_HEALER


class ScriptedLeaderPolicy:
    """Heuristic battlefield commander: stays safe behind frontline and issues 2 squad waypoints.

    Styles:
    - "balanced": Alpha squad pushes enemy center / leader; Bravo squad escorts/flanks & guards leader.
    - "aggressive": Both squads pincer toward visible enemy leader or enemy centroid.
    - "defensive": Holds tighter formation near midfield/leader, punishes overextended enemies.
    """

    def __init__(self, style: str = "balanced"):
        if style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Unknown leader style: {style}")
        self.style = style

    @torch.no_grad()
    def act(self, obs: dict, team: int) -> Tuple[torch.Tensor, torch.Tensor]:
        l_self = obs["leader_self"][:, team]              # (E, 14)
        l_ally = obs["leader_ally_feats"][:, team]        # (E, N, 10)
        l_ally_m = obs["leader_ally_mask"][:, team]       # (E, N)
        l_enemy = obs["leader_enemy_feats"][:, team]      # (E, A, 10)
        l_enemy_m = obs["leader_enemy_mask"][:, team]     # (E, A)
        E = l_self.shape[0]
        device = l_self.device

        l_pos = l_self[:, 0:2] * 10.0  # canonical coords in [-10, 10]

        # Compute ally centroid & enemy centroid / enemy leader pos (if visible)
        ally_rel = l_ally[..., 0:2] * 10.0
        ally_cnt = l_ally_m.to(torch.float32).sum(dim=1, keepdim=True).clamp(min=1.0)
        ally_center = l_pos + (ally_rel * l_ally_m.unsqueeze(-1)).sum(dim=1) / ally_cnt

        enemy_rel = l_enemy[..., 0:2] * 10.0
        enemy_cnt = l_enemy_m.to(torch.float32).sum(dim=1, keepdim=True)
        has_enemy = enemy_cnt > 0.5
        enemy_center = torch.where(
            has_enemy,
            l_pos + (enemy_rel * l_enemy_m.unsqueeze(-1)).sum(dim=1) / enemy_cnt.clamp(min=1.0),
            torch.tensor([[3.5, 0.0]], device=device).expand(E, 2),
        )

        # Check if enemy leader is visible (feature index 6 is is_leader)
        is_e_leader = (l_enemy[..., 6] > 0.5) & l_enemy_m
        has_e_leader = is_e_leader.any(dim=1, keepdim=True)
        e_leader_pos = torch.where(
            has_e_leader,
            l_pos + (enemy_rel * is_e_leader.unsqueeze(-1)).sum(dim=1),
            enemy_center,
        )

        # Nearest enemy distance for leader kiting/safety
        e_dist = torch.where(l_enemy_m, l_enemy[..., 4] * 16.0, torch.full_like(l_enemy[..., 4], 99.0))
        min_e_dist, min_e_idx = e_dist.min(dim=1)
        nearest_e_rel = torch.gather(enemy_rel, 1, min_e_idx.view(E, 1, 1).expand(E, 1, 2)).squeeze(1)

        # Leader movement: stay slightly behind allies, kite away if enemy gets close (< 5.0)
        back_offset = torch.tensor([[-2.8, 0.0]], device=device).expand(E, 2)
        if self.style == "aggressive":
            back_offset = torch.tensor([[-1.8, 0.0]], device=device).expand(E, 2)
        elif self.style == "defensive":
            back_offset = torch.tensor([[-3.6, 0.0]], device=device).expand(E, 2)
        desired_l_pos = torch.clamp(ally_center + back_offset, -8.5, 6.0)
        move_vec = desired_l_pos - l_pos
        # Flee directly away from threatening close enemy
        danger = (min_e_dist < 5.0).unsqueeze(-1)
        flee_vec = -nearest_e_rel / (torch.linalg.norm(nearest_e_rel, dim=-1, keepdim=True) + 1e-6) * 3.0
        move_vec = torch.where(danger, flee_vec + 0.3 * move_vec, move_vec)
        move_norm = torch.linalg.norm(move_vec, dim=-1, keepdim=True).clamp(min=1e-6)
        leader_move = torch.where(move_norm > 0.3, move_vec / move_norm, move_vec / 0.3).clamp(-1.0, 1.0)

        # Squad waypoints in canonical coords ([-9, 9] mapped to [-1, 1])
        if self.style == "aggressive":
            wp0 = e_leader_pos + torch.tensor([[0.0, 1.6]], device=device)
            wp1 = e_leader_pos + torch.tensor([[0.0, -1.6]], device=device)
        elif self.style == "defensive":
            wp0 = 0.5 * ally_center + 0.5 * enemy_center + torch.tensor([[0.0, 1.4]], device=device)
            wp1 = l_pos + torch.tensor([[2.2, -1.2]], device=device)
        else:  # balanced
            wp0 = e_leader_pos + torch.tensor([[-0.8, 1.2]], device=device)
            # Bravo guards leader if danger, otherwise flanks bottom
            guard_wp = l_pos + torch.tensor([[1.8, -0.5]], device=device)
            flank_wp = enemy_center + torch.tensor([[-0.8, -2.0]], device=device)
            wp1 = torch.where(danger, guard_wp, flank_wp)

        wps = torch.stack([wp0, wp1], dim=1)  # (E, 2, 2)
        wps_norm = torch.clamp(wps / 9.0, -1.0, 1.0)
        return leader_move, wps_norm


class ScriptedFollowerPolicy:
    """Competent rule-based Follower policy (Attackers focus-fire; Healers prioritize low-HP & Leader)."""

    def __init__(self, style: str = "balanced"):
        if style not in ("balanced", "aggressive", "defensive"):
            raise ValueError(f"Unknown follower style: {style}")
        self.style = style

    @torch.no_grad()
    def act(self, obs: dict, team: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_self = obs["follower_self"][:, team]            # (E, N, 21)
        ally_ctx = obs["ally_ctx"][:, team]               # (E, N, 6, 10)
        enemy_ctx = obs["enemy_ctx"][:, team]             # (E, N, 6, 10)
        skill_feats = obs["skill_cand_feats"][:, team]    # (E, N, K_s, 10)
        skill_mask = obs["skill_mask"][:, team]           # (E, N, 1 + K_s)
        E, N, _ = f_self.shape
        device = f_self.device

        is_atk = f_self[..., 7] > 0.5    # role_onehot idx 1
        is_heal = f_self[..., 8] > 0.5   # role_onehot idx 2
        rel_own_wp = f_self[..., 11:13] * 10.0
        has_cmd = f_self[..., 16] > 0.5

        # Skill choice: pick best legal candidate
        cand_valid = skill_mask[..., 1:]  # (E, N, K_s)
        cand_hp = skill_feats[..., 5]
        cand_is_leader = skill_feats[..., 6]
        cand_is_healer = skill_feats[..., 7]

        # Attack priority: enemy leader > low-hp enemy > healer
        atk_score = (1.5 - cand_hp) + 0.6 * cand_is_leader + 0.25 * cand_is_healer
        # Heal priority: injured leader > lowest-hp ally
        heal_score = (1.5 - cand_hp) + 0.8 * cand_is_leader
        score = torch.where(is_heal.unsqueeze(-1), heal_score, atk_score)
        score = torch.where(cand_valid, score, torch.full_like(score, -1e9))

        best_val, best_idx = score.max(dim=-1)  # (E, N)
        has_legal = cand_valid.any(dim=-1)
        skill_slot = torch.where(has_legal, best_idx + 1, torch.zeros_like(best_idx))

        # Movement:
        # Attackers move toward nearest visible enemy (to engage at optimal range 2.5) blended with own waypoint
        e_valid = enemy_ctx[..., 9] > 0.5
        e_has = e_valid.any(dim=-1)
        nearest_e_rel = enemy_ctx[..., 0, 0:2] * 10.0
        nearest_e_dist = enemy_ctx[..., 0, 4] * 12.0

        # Healers move toward lowest-HP visible ally (or leader if injured), else follow waypoint
        a_valid = ally_ctx[..., 9] > 0.5
        a_hp = ally_ctx[..., 5]
        a_lead = ally_ctx[..., 6]
        a_heal_prio = torch.where(a_valid, (1.0 - a_hp) + 0.3 * a_lead * (a_hp < 0.99).to(torch.float32), torch.full_like(a_hp, -1.0))
        best_a_val, best_a_idx = a_heal_prio.max(dim=-1)
        best_a_rel = torch.gather(ally_ctx[..., 0:2], 2, best_a_idx.view(E, N, 1, 1).expand(E, N, 1, 2)).squeeze(2) * 10.0
        needs_ally_move = best_a_val > 0.02

        default_push = torch.tensor([1.0, 0.0], device=device).view(1, 1, 2).expand(E, N, 2)
        wp_dir = torch.where(has_cmd.unsqueeze(-1), rel_own_wp, default_push)

        # Attacker desired vector
        atk_engage_dist = 2.6 if self.style != "aggressive" else 2.0
        too_close = (nearest_e_dist < 1.6).unsqueeze(-1)
        atk_combat_vec = torch.where(too_close, -0.5 * nearest_e_rel, nearest_e_rel)
        atk_vec = torch.where(
            e_has.unsqueeze(-1),
            0.75 * atk_combat_vec + 0.25 * wp_dir,
            wp_dir,
        )
        # If already at ideal firing distance, strafe slightly toward waypoint
        in_sweet_spot = e_has & (nearest_e_dist >= 1.6) & (nearest_e_dist <= atk_engage_dist)
        atk_vec = torch.where(in_sweet_spot.unsqueeze(-1), 0.3 * wp_dir, atk_vec)

        # Healer desired vector: follow injured ally, keep slight distance from nearest enemy
        heal_vec = torch.where(needs_ally_move.unsqueeze(-1), 0.8 * best_a_rel + 0.2 * wp_dir, wp_dir)
        enemy_close = e_has & (nearest_e_dist < 3.6)
        heal_vec = torch.where(enemy_close.unsqueeze(-1), heal_vec - 0.7 * nearest_e_rel, heal_vec)

        move_vec = torch.where(is_heal.unsqueeze(-1), heal_vec, atk_vec)
        norm = torch.linalg.norm(move_vec, dim=-1, keepdim=True).clamp(min=1e-6)
        follower_move = torch.where(norm > 0.25, move_vec / norm, move_vec / 0.25).clamp(-1.0, 1.0)

        # Event-triggered threshold: tighter when carrying unrelayed command (feature 19)
        has_unrelayed = f_self[..., 19] > 0.5
        theta_norm = torch.where(has_unrelayed, torch.full((E, N), 0.75, device=device), torch.full((E, N), 0.20, device=device))
        return follower_move, theta_norm, skill_slot
