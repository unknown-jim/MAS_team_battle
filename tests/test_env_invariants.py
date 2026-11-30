"""Environment, symmetry, combat, gossip, legality, and potential-shaping invariant tests."""

from __future__ import annotations

import unittest

import torch

from mas_battle.config import BattleConfig, K_SKILL_CANDS, ROLE_ATTACKER, ROLE_HEALER, ROLE_LEADER, assign_squads_and_roles
from mas_battle.env import BatchedTeamBattleEnv


class EnvInvariantTests(unittest.TestCase):
    def test_squad_and_role_assignment_mixed(self):
        for n in (4, 6, 10, 20):
            roles, squads = assign_squads_and_roles(n)
            self.assertEqual(len(roles), 1 + n)
            self.assertEqual(roles[0], ROLE_LEADER)
            self.assertEqual(squads[0], -1)
            for sq in (0, 1):
                sq_roles = [r for r, s in zip(roles[1:], squads[1:]) if s == sq]
                self.assertIn(ROLE_ATTACKER, sq_roles)
                self.assertIn(ROLE_HEALER, sq_roles)

    def test_exact_180_degree_mirror_equivariance(self):
        cfg = BattleConfig(max_steps=30)
        env = BatchedTeamBattleEnv(num_followers=6, num_envs=4, config=cfg, device="cpu", auto_reset=False)
        obs = env.reset(seed=123, symmetric=True)
        # Initial observations in team-canonical coords must match between Blue and Red
        for key in (
            "follower_self", "ally_ctx", "enemy_ctx", "skill_cand_feats",
            "leader_self", "leader_vantage_feats", "critic_global", "critic_vantage_feats",
        ):
            self.assertTrue(torch.allclose(obs[key][:, 0], obs[key][:, 1], atol=1e-6), f"Initial asymmetry in {key}")

        # Inject identical canonical actions for Blue and Red over 15 ticks
        torch.manual_seed(99)
        for _ in range(15):
            fm = torch.rand(4, 6, 2) * 2.0 - 1.0
            ft = torch.rand(4, 6)
            fs = torch.zeros(4, 6, dtype=torch.long)
            # Pick first legal non-zero slot if any
            legal = obs["skill_mask"][:, 0, :, 1:]
            has_l = legal.any(dim=-1)
            first_l = legal.to(torch.float32).argmax(dim=-1) + 1
            fs = torch.where(has_l, first_l, fs)
            lm = torch.rand(4, 2) * 2.0 - 1.0
            lw = torch.rand(4, 2, 2) * 2.0 - 1.0

            obs, rew, term, info = env.step(
                torch.stack([fm, fm], dim=1),
                torch.stack([ft, ft], dim=1),
                torch.stack([fs, fs], dim=1),
                torch.stack([lm, lm], dim=1),
                torch.stack([lw, lw], dim=1),
            )
            self.assertTrue(torch.allclose(env.pos[:, 0], -env.pos[:, 1], atol=1e-5))
            self.assertTrue(torch.allclose(env.vel[:, 0], -env.vel[:, 1], atol=1e-5))
            self.assertTrue(torch.allclose(env.hp[:, 0], env.hp[:, 1], atol=1e-5))
            self.assertTrue(torch.allclose(rew[:, 0], rew[:, 1], atol=1e-5))
            self.assertEqual(int(info["invalid_skill_attempts"].sum().item()), 0)

    def test_wall_clamp_true_displacement_velocity(self):
        cfg = BattleConfig()
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=7)
        lim_f = cfg.arena_half - cfg.follower_radius
        # Put Blue follower 1 flush against valid right wall x=lim_f and push outward (+1, 0)
        env.pos[0, 0, 1] = torch.tensor([lim_f, 0.0])
        env.vel[0, 0, 1] = torch.tensor([1.0, 0.0])
        # Put Red follower 1 flush against valid left wall x=-lim_f and push outward in canonical (+1, 0 -> world -1, 0)
        env.pos[0, 1, 1] = torch.tensor([-lim_f, 0.0])
        env.vel[0, 1, 1] = torch.tensor([-1.0, 0.0])
        # Keep other units well away from follower 1
        env.pos[0, 0, 0] = torch.tensor([-8.0, 8.0])
        env.pos[0, 0, 2] = torch.tensor([-6.0, 8.0])
        env.pos[0, 0, 3] = torch.tensor([-4.0, 8.0])
        env.pos[0, 0, 4] = torch.tensor([-2.0, 8.0])
        env.pos[0, 1, 0] = torch.tensor([8.0, -8.0])
        env.pos[0, 1, 2] = torch.tensor([6.0, -8.0])
        env.pos[0, 1, 3] = torch.tensor([4.0, -8.0])
        env.pos[0, 1, 4] = torch.tensor([2.0, -8.0])

        fm = torch.zeros(1, 2, 4, 2)
        fm[:, :, 0, 0] = 1.0  # follower index 1 pushes outward into wall
        env.step(fm, torch.zeros(1, 2, 4), torch.zeros(1, 2, 4, dtype=torch.long), torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2))
        self.assertAlmostEqual(float(env.pos[0, 0, 1, 0].item()), lim_f, places=5)
        self.assertAlmostEqual(float(env.vel[0, 0, 1, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(env.pos[0, 1, 1, 0].item()), -lim_f, places=5)
        self.assertAlmostEqual(float(env.vel[0, 1, 1, 0].item()), 0.0, places=5)

    def test_single_command_clock_multihop_gossip_age_and_dead_link_break(self):
        # Isolate downlink command-clock relay from uplink vision triggers
        cfg = BattleConfig(
            comm_radius=4.0, leader_cmd_interval=10, max_silent_steps=15,
            uplink_enemy_weight=0.0, uplink_ally_weight=0.0,
        )
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=1)
        # Keep vantage points away from Leader at (0,0) so base comm_radius=4.0 applies cleanly
        env.vantage_mask.zero_()
        env.vantage_pos[0, 0] = torch.tensor([7.0, 7.0])
        env.vantage_mask[0, 0] = True

        # Build chain L(0,0) -- A(3,0) -- B(6,0); others far away & non-overlapping
        env.pos[0, 0, 0] = torch.tensor([0.0, 0.0])   # Leader
        env.pos[0, 0, 1] = torch.tensor([3.0, 0.0])   # Relay A (in range of L and B)
        env.pos[0, 0, 2] = torch.tensor([6.0, 0.0])   # Downstream B (only in range of A)
        env.pos[0, 0, 3] = torch.tensor([-8.5, 8.5])
        env.pos[0, 0, 4] = torch.tensor([-8.5, -8.5])
        for k_e in range(5):
            env.pos[0, 1, k_e] = torch.tensor([8.5 - 1.2 * k_e, 8.5])  # Enemies far & non-overlapping
        env.bcast_pos.copy_(env.pos)
        env.prev_comm_adj.copy_(env._compute_comm_adj(env.pos, env.alive, env._leader_on_vantage(env.pos, env.alive)))

        obs0 = env.get_observations()
        # Reset starts at seq=0 (no command yet)
        self.assertEqual(int(env.leader_cmd_seq[0, 0].item()), 0)
        self.assertEqual(int(env.known_cmd_seq[0, 0, 1].item()), 0)
        self.assertTrue(bool(obs0["cmd_active"][0, 0].item()))

        zeros_fm = torch.zeros(1, 2, 4, 2)
        zeros_sk = torch.zeros(1, 2, 4, dtype=torch.long)
        zeros_lm = torch.zeros(1, 2, 2)
        wp_t0 = torch.tensor([[[[0.5, 0.5], [-0.5, -0.5]], [[0.0, 0.0], [0.0, 0.0]]]])

        # Tick 0 -> 1: Leader issues seq=1 at issued_tick=1; A receives seq=1 in obs_1, B must NOT yet (1 hop/tick!)
        env.step(zeros_fm, torch.full((1, 2, 4), 0.9), zeros_sk, zeros_lm, wp_t0)
        self.assertEqual(int(env.leader_cmd_seq[0, 0].item()), 1)
        self.assertEqual(int(env.known_cmd_seq[0, 0, 1].item()), 1)
        self.assertEqual(int(env.known_cmd_issued_tick[0, 0, 1].item()), 1)
        self.assertEqual(int(env.known_cmd_seq[0, 0, 2].item()), 0)

        # Tick 1 -> 2: A has comm_cd=0 (did not send at tick 0) and unrelayed seq=1 -> delta=0.35 > theta(0.9)=0.095 -> relays!
        # Wait: at tick 0 A had delta=0 < theta=0.095 so A did NOT trigger at tick 0, comm_cd=0 at tick 1.
        env.step(zeros_fm, torch.full((1, 2, 4), 0.9), zeros_sk, zeros_lm, wp_t0)
        self.assertEqual(int(env.known_cmd_seq[0, 0, 2].item()), 1)
        # Immutable source issued_tick=1 -> at t=2, B's true age is 2 - 1 = 1 (NOT 0!)
        self.assertEqual(int(env.step_count[0].item() - env.known_cmd_issued_tick[0, 0, 2].item()), 1)

        # Steps 2..9: leader_cmd_seq must remain 1 (single clock!)
        for _ in range(8):
            env.step(zeros_fm, torch.full((1, 2, 4), 0.0), zeros_sk, zeros_lm, torch.zeros(1, 2, 2, 2))
        self.assertEqual(int(env.step_count[0].item()), 10)
        self.assertEqual(int(env.leader_cmd_seq[0, 0].item()), 1)

        # Kill relay A before tick 10 -> tick 10 issues seq=2, A is dead so link breaks and B never gets seq=2!
        env.alive[0, 0, 1] = False
        env.hp[0, 0, 1] = 0.0
        wp_t10 = torch.tensor([[[[-0.8, 0.2], [0.8, -0.2]], [[0.0, 0.0], [0.0, 0.0]]]])
        env.step(zeros_fm, torch.full((1, 2, 4), 0.9), zeros_sk, zeros_lm, wp_t10)
        self.assertEqual(int(env.leader_cmd_seq[0, 0].item()), 2)
        self.assertEqual(int(env.leader_cmd_issued_tick[0, 0].item()), 11)
        # Advance 3 more ticks — B stays cut off at seq=1!
        for _ in range(3):
            env.step(zeros_fm, torch.full((1, 2, 4), 0.9), zeros_sk, zeros_lm, wp_t10)
        self.assertEqual(int(env.known_cmd_seq[0, 0, 2].item()), 1)

    def test_strict_threshold_equality_does_not_trigger(self):
        # Isolate exact delta == theta == 0.35 check from uplink intel boosts
        cfg = BattleConfig(
            comm_radius=5.0, cmd_relay_weight=0.35, theta_min=0.05, theta_max=0.50,
            max_silent_steps=50, uplink_enemy_weight=0.0, uplink_ally_weight=0.0,
        )
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=2)
        # Keep non-overlapping reset positions so collision solver causes zero displacement (delta_pv == 0)
        env.bcast_pos.copy_(env.pos)
        env.vel.zero_()
        env.bcast_vel.zero_()
        env.prev_comm_adj.copy_(env._compute_comm_adj(env.pos, env.alive, env._leader_on_vantage(env.pos, env.alive)))
        # Set follower 1 known_seq=1, bcast_seq=0 -> delta = 0.35 exactly
        env.known_cmd_seq[0, 0, 1] = 1
        env.bcast_cmd_seq[0, 0, 1] = 0
        # Choose theta_norm so theta == 0.35 exactly: 0.50 - theta_norm * 0.45 = 0.35 => theta_norm = 1/3
        th_eq = torch.full((1, 2, 4), 1.0 / 3.0)
        _, _, _, info = env.step(
            torch.zeros(1, 2, 4, 2), th_eq, torch.zeros(1, 2, 4, dtype=torch.long),
            torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2),
        )
        # Equal must NOT trigger
        self.assertEqual(int(env.bcast_cmd_seq[0, 0, 1].item()), 0)

    def test_seventh_injured_ally_not_crowded_out_by_six_full_hp_allies(self):
        cfg = BattleConfig(heal_range=4.0)
        env = BatchedTeamBattleEnv(num_followers=10, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=5)
        healer_a = [i for i in range(1, 11) if int(env.roles[i].item()) == ROLE_HEALER][0]
        others = [i for i in range(11) if i != healer_a]

        env.pos[0, 0, healer_a] = torch.tensor([0.0, 0.0])
        # Place 6 full-HP allies in a non-overlapping ring at radius 1.4..1.8
        import math as _m
        for k, aid in enumerate(others[:6]):
            ang = k * (_m.pi / 3.0)
            rad = 1.4 + 0.05 * k
            env.pos[0, 0, aid] = torch.tensor([rad * _m.cos(ang), rad * _m.sin(ang)])
            env.hp[0, 0, aid] = env.max_hp[aid]
        # Put 7th ally further (dist 3.0 <= heal_range 4.0) and INJURED
        injured_id = others[6]
        env.pos[0, 0, injured_id] = torch.tensor([3.0, 0.0])
        env.hp[0, 0, injured_id] = 40.0
        for k_far, aid in enumerate(others[7:]):
            env.pos[0, 0, aid] = torch.tensor([-8.5 + 1.2 * k_far, -8.5])
        for k_e in range(11):
            env.pos[0, 1, k_e] = torch.tensor([8.5 - 1.1 * (k_e % 5), 8.5 - 1.1 * (k_e // 5)])

        obs = env.get_observations()
        f_idx = healer_a - 1
        self.assertTrue(bool(obs["skill_mask"][0, 0, f_idx, 1].item()))
        self.assertEqual(int(obs["skill_cand_ids"][0, 0, f_idx, 0].item()), injured_id)

        sk = torch.zeros(1, 2, 10, dtype=torch.long)
        sk[0, 0, f_idx] = 1
        _, _, _, info = env.step(
            torch.zeros(1, 2, 10, 2), torch.zeros(1, 2, 10), sk,
            torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2),
        )
        self.assertEqual(int(info["invalid_skill_attempts"][0, 0].item()), 0)
        self.assertAlmostEqual(float(env.hp[0, 0, injured_id].item()), 55.0, places=5)

        # R1 regression: 7 injured allies — lowest hp_frac (94%) at dist 3.95 MUST beat six 97% allies at dist 1.4!
        env.reset(seed=6)
        env.pos[0, 0, healer_a] = torch.tensor([0.0, 0.0])
        for k, aid in enumerate(others[:6]):
            ang = k * (_m.pi / 3.0)
            env.pos[0, 0, aid] = torch.tensor([1.4 * _m.cos(ang), 1.4 * _m.sin(ang)])
            env.hp[0, 0, aid] = 0.97 * env.max_hp[aid]
        env.pos[0, 0, injured_id] = torch.tensor([3.95, 0.0])
        env.hp[0, 0, injured_id] = 0.94 * env.max_hp[injured_id]
        for k_far, aid in enumerate(others[7:]):
            env.pos[0, 0, aid] = torch.tensor([-8.5 + 1.2 * k_far, -8.5])
        obs_lex = env.get_observations()
        self.assertEqual(int(obs_lex["skill_cand_ids"][0, 0, f_idx, 0].item()), injured_id)

    def test_net_combat_simultaneous_damage_and_heal_and_potential_shaping_invariance(self):
        cfg = BattleConfig(attack_range=4.0, heal_range=4.0, attack_damage=18.0, heal_amount=15.0, ideal_broadcast=True, gamma=0.99)
        env1 = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env2 = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env1.reset(seed=10)
        env2.reset(seed=10)

        atk_idx = [i for i in range(1, 5) if int(env1.roles[i].item()) == ROLE_ATTACKER][0]
        heal_idx = [i for i in range(1, 5) if int(env1.roles[i].item()) == ROLE_HEALER][0]

        def _place_non_overlapping(e):
            for idx_u in range(5):
                e.pos[0, 0, idx_u] = torch.tensor([-8.5 + 1.3 * idx_u, 8.5])
                e.pos[0, 1, idx_u] = torch.tensor([8.5 - 1.3 * idx_u, -8.5])
            e.pos[0, 0, atk_idx] = torch.tensor([0.0, 0.0])
            e.pos[0, 0, heal_idx] = torch.tensor([-1.5, 0.0])
            e.pos[0, 1, atk_idx] = torch.tensor([1.5, 0.0])

        for e in (env1, env2):
            _place_non_overlapping(e)

        env1.hp[0, 0, atk_idx] = 10.0
        env1.get_observations()
        sk = torch.zeros(1, 2, 4, dtype=torch.long)
        sk[0, 0, heal_idx - 1] = 1
        sk[0, 1, atk_idx - 1] = 1
        env1.step(torch.zeros(1, 2, 4, 2), torch.zeros(1, 2, 4), sk, torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2))
        self.assertTrue(bool(env1.alive[0, 0, atk_idx].item()))
        self.assertAlmostEqual(float(env1.hp[0, 0, atk_idx].item()), 7.0, places=5)

        cfg_eq = BattleConfig(attack_damage=15.0, heal_amount=15.0, ideal_broadcast=True, gamma=0.99)
        ea = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_eq, device="cpu", auto_reset=False)
        eb = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_eq, device="cpu", auto_reset=False)
        ea.reset(seed=11)
        eb.reset(seed=11)
        for e in (ea, eb):
            _place_non_overlapping(e)
            e.hp[0, 0, atk_idx] = 90.0

        z_fm = torch.zeros(1, 2, 4, 2)
        z_ft = torch.zeros(1, 2, 4)
        z_sk = torch.zeros(1, 2, 4, dtype=torch.long)
        z_lm = torch.zeros(1, 2, 2)
        z_lw = torch.zeros(1, 2, 2, 2)

        # Path A: no damage, no heal for 2 ticks
        _, r_a0, _, _ = ea.step(z_fm, z_ft, z_sk, z_lm, z_lw)
        _, r_a1, _, _ = ea.step(z_fm, z_ft, z_sk, z_lm, z_lw)
        disc_a = float(r_a0[0, 0].item() + cfg_eq.gamma * r_a1[0, 0].item())

        # Path B: tick 0 Red hits Blue (-15 -> 75), tick 1 Blue healer heals Blue (+15 -> 90)
        eb.get_observations()
        sk_b0 = z_sk.clone()
        sk_b0[0, 1, atk_idx - 1] = 1
        _, r_b0, _, _ = eb.step(z_fm, z_ft, sk_b0, z_lm, z_lw)
        self.assertAlmostEqual(float(eb.hp[0, 0, atk_idx].item()), 75.0, places=5)
        sk_b1 = z_sk.clone()
        sk_b1[0, 0, heal_idx - 1] = 1
        _, r_b1, _, _ = eb.step(z_fm, z_ft, sk_b1, z_lm, z_lw)
        self.assertAlmostEqual(float(eb.hp[0, 0, atk_idx].item()), 90.0, places=5)
        disc_b = float(r_b0[0, 0].item() + cfg_eq.gamma * r_b1[0, 0].item())

        # Discounted shaping reward difference between equal-length paths with identical endpoints MUST be 0!
        self.assertAlmostEqual(disc_a, disc_b, places=5)

    def test_finite_horizon_timeout_is_true_terminal(self):
        cfg = BattleConfig(max_steps=5, ideal_broadcast=True)
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=4)
        # Give Blue slight HP advantage in env 0, Red in env 1
        env.hp[0, 1, 0] = 150.0
        env.hp[1, 0, 0] = 150.0
        for step in range(5):
            _, rew, term, info = env.step(
                torch.zeros(2, 2, 4, 2), torch.zeros(2, 2, 4), torch.zeros(2, 2, 4, dtype=torch.long),
                torch.zeros(2, 2, 2), torch.zeros(2, 2, 2, 2),
            )
            if step < 4:
                self.assertFalse(bool(term.any().item()))
            else:
                self.assertTrue(bool(term.all().item()))
                self.assertTrue(bool(info["time_done"].all().item()))
                self.assertEqual(int(info["winner"][0].item()), 0)
                self.assertEqual(int(info["winner"][1].item()), 1)
                self.assertAlmostEqual(float(info["r_term"][0, 0].item()), cfg.timeout_win_reward, places=5)
                self.assertAlmostEqual(float(info["r_term"][1, 0].item()), -cfg.timeout_win_reward, places=5)


if __name__ == "__main__":
    unittest.main()
