"""Comprehensive v3 invariant tests: random vantage points, strict local FOV, rigid collision, and v3 checkpoint gates."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from mas_battle.config import (
    BattleConfig,
    LEADER_SELF_DIM,
    MAX_VANTAGE_POINTS,
    OBS_VERSION,
    REPO_ROOT,
    VANTAGE_FEAT_DIM,
)
from mas_battle.env import BatchedTeamBattleEnv, _build_c2_tie_directions
from mas_battle.mappo import (
    CheckpointSchemaMismatchError,
    TeamMAPPOTrainer,
    _read_team_checkpoint,
    load_team_checkpoint_for_training,
    save_canonical_team_checkpoint,
    save_stage_checkpoint,
)
from mas_battle.networks import FollowerHybridActor, LeaderActor, TeamSetValue
from mas_battle.scripted import ScriptedFollowerPolicy, ScriptedLeaderPolicy
from mas_battle.self_play import JointTeamPolicy, PFSPOpponentPool, evaluate_matchup
from train import collect_follower_bc_dataset, collect_leader_bc_dataset, run_training


class V3VantageFOVCollisionTests(unittest.TestCase):
    def test_c2_tie_break_matrix_exact_antisymmetry_and_mirror_equivariance(self):
        for A in (5, 11, 21):
            U = _build_c2_tie_directions(A, torch.device("cpu"))
            # 1) Antisymmetry: U[j, i] == -U[i, j]
            self.assertTrue(torch.allclose(U.transpose(0, 1), -U, atol=1e-6))
            # 2) C_2 team-swap equivariance: U[S(i), S(j)] == -U[i, j]
            swap_idx = torch.cat([torch.arange(A, 2 * A), torch.arange(0, A)])
            U_swapped = U[swap_idx][:, swap_idx]
            self.assertTrue(torch.allclose(U_swapped, -U, atol=1e-6))
            # 3) Unit norm for all i != j
            norms = torch.linalg.norm(U, dim=-1)
            off_diag = ~torch.eye(2 * A, dtype=torch.bool)
            self.assertTrue(torch.allclose(norms[off_diag], torch.ones_like(norms[off_diag]), atol=1e-6))

    def test_collision_four_unit_collinear_counterexamples_and_21v21_stress(self):
        cfg = BattleConfig()
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=7)

        # Put all unused units far apart & dead so only 4 followers participate in exact astra counterexamples
        env.alive.fill_(False)
        # Env 0: 4 followers collinear head-on: x=(-1.365, -0.455, +0.455, +1.365), dx=(+0.25, +0.25, -0.25, -0.25)
        env.alive[0, 0, 1] = True
        env.alive[0, 0, 2] = True
        env.alive[0, 1, 1] = True
        env.alive[0, 1, 2] = True
        env.pos[0, 0, 1] = torch.tensor([-1.365, 0.0])
        env.pos[0, 0, 2] = torch.tensor([-0.455, 0.0])
        env.pos[0, 1, 1] = torch.tensor([0.455, 0.0])
        env.pos[0, 1, 2] = torch.tensor([1.365, 0.0])
        env.vel[0, 0, 1] = torch.tensor([2.5, 0.0])
        env.vel[0, 0, 2] = torch.tensor([2.5, 0.0])
        env.vel[0, 1, 1] = torch.tensor([-2.5, 0.0])
        env.vel[0, 1, 2] = torch.tensor([-2.5, 0.0])

        # Env 1: 4 followers collinear wall-crush: x=(6.82, 7.73, 8.64, 9.55), dx=(+0.25, +0.25, +0.25, 0)
        for i, x0 in enumerate((6.82, 7.73, 8.64, 9.55), start=1):
            env.alive[1, 0, i] = True
            env.pos[1, 0, i] = torch.tensor([x0, 0.0])
            env.vel[1, 0, i] = torch.tensor([2.5 if i < 4 else 0.0, 0.0])

        pos_before = env.pos.clone()
        fm = torch.zeros(2, 2, 4, 2)
        fm[0, :, 0:2, 0] = 1.0  # Blue +x, Red -x (canonical +1)
        fm[1, 0, 0:3, 0] = 1.0
        _, _, _, info = env.step(
            fm, torch.zeros(2, 2, 4), torch.zeros(2, 2, 4, dtype=torch.long),
            torch.zeros(2, 2, 2), torch.zeros(2, 2, 2, 2),
        )
        # Both counterexamples MUST converge strictly within collision_tol WITHOUT fallback!
        self.assertFalse(bool(info["collision_fallback"].any().item()))
        self.assertLessEqual(float(info["max_penetration"].max().item()), cfg.collision_tol)
        # True displacement velocity invariant on all surviving units
        expected_vel = torch.where(env.alive.unsqueeze(-1), (env.pos - pos_before) / cfg.dt, torch.zeros_like(env.vel))
        self.assertTrue(torch.allclose(env.vel, expected_vel, atol=1e-5))

        # Exact coincidence (d==0) C_2 equivariance check (same-team, cross-team same-id, diff-id, origin)
        env_c = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env_c.reset(seed=9, symmetric=True)
        env_c.alive.fill_(False)
        # Cross-team origin coincidence (Blue 1 & Red 1 at (0,0)) + mirror same-team pairs at (±3, 0)
        env_c.alive[0, 0, 1] = True
        env_c.alive[0, 1, 1] = True
        env_c.pos[0, 0, 1] = torch.tensor([0.0, 0.0])
        env_c.pos[0, 1, 1] = torch.tensor([0.0, 0.0])
        env_c.alive[0, 0, 2] = True
        env_c.alive[0, 0, 3] = True
        env_c.pos[0, 0, 2] = torch.tensor([-3.0, 0.0])
        env_c.pos[0, 0, 3] = torch.tensor([-3.0, 0.0])
        env_c.alive[0, 1, 2] = True
        env_c.alive[0, 1, 3] = True
        env_c.pos[0, 1, 2] = torch.tensor([3.0, 0.0])
        env_c.pos[0, 1, 3] = torch.tensor([3.0, 0.0])
        resolved, max_p, _ = env_c._resolve_collisions(env_c.pos, env_c.alive, max_iters=32)
        self.assertLessEqual(float(max_p.max().item()), cfg.collision_tol)
        # Exact C_2 mirror symmetry preserved even from exact d==0 coincidence!
        self.assertTrue(torch.allclose(resolved[0, 0, 1:4], -resolved[0, 1, 1:4], atol=1e-5))

        # 21v21 (42 units) dense converging stress test + dead-unit pass-through
        env21 = BatchedTeamBattleEnv(num_followers=20, num_envs=4, config=cfg, device="cpu", auto_reset=False)
        env21.reset(seed=17, symmetric=True)
        # Verify spawn non-penetration DIRECTLY on committed env21.pos (WITHOUT calling _resolve_collisions!)
        init_pen = env21._compute_penetration(env21.pos, env21.alive)
        self.assertLessEqual(float(init_pen.max().item()), cfg.collision_tol)
        for _ in range(25):
            # All 42 units rush toward center (0, 0)
            to_center = -env21.pos[:, :, 1:] * env21._team_signs.view(1, 2, 1, 1)
            fm21 = to_center / (torch.linalg.norm(to_center, dim=-1, keepdim=True) + 1e-6)
            lm21 = -env21.pos[:, :, 0] * env21._team_signs.view(1, 2, 1)
            lm21 = lm21 / (torch.linalg.norm(lm21, dim=-1, keepdim=True) + 1e-6)
            pos_prev = env21.pos.clone()
            _, _, _, inf21 = env21.step(
                fm21, torch.zeros(4, 2, 20), torch.zeros(4, 2, 20, dtype=torch.long),
                lm21, torch.zeros(4, 2, 2, 2),
            )
            self.assertLessEqual(float(inf21["max_penetration"].max().item()), cfg.collision_tol)
            exp_v = torch.where(env21.alive.unsqueeze(-1), (env21.pos - pos_prev) / cfg.dt, torch.zeros_like(env21.vel))
            self.assertTrue(torch.allclose(env21.vel, exp_v, atol=1e-4))

        # Dead unit does NOT block alive unit walking right through its corpse
        env_d = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env_d.reset(seed=5)
        env_d.alive.fill_(False)
        env_d.alive[0, 0, 1] = True
        env_d.pos[0, 0, 1] = torch.tensor([0.0, 0.0])
        env_d.vel[0, 0, 1] = torch.tensor([2.0, 0.0])
        env_d.pos[0, 0, 2] = torch.tensor([0.2, 0.0])  # Dead corpse right in front!
        fm_d = torch.zeros(1, 2, 4, 2)
        fm_d[0, 0, 0, 0] = 1.0
        env_d.step(fm_d, torch.zeros(1, 2, 4), torch.zeros(1, 2, 4, dtype=torch.long), torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2))
        self.assertGreater(float(env_d.pos[0, 0, 1, 0].item()), 0.19)
        self.assertTrue(torch.allclose(env_d.pos[0, 0, 2], torch.tensor([0.2, 0.0])))

    def test_vantage_points_random_counts_symmetry_and_all_three_boosts(self):
        cfg = BattleConfig()
        env = BatchedTeamBattleEnv(num_followers=6, num_envs=32, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=2026, symmetric=True)
        counts = env.vantage_mask.sum(dim=-1).tolist()
        self.assertGreaterEqual(min(counts), cfg.vantage_min_count)
        self.assertLessEqual(max(counts), cfg.vantage_max_count)
        self.assertGreater(len(set(counts)), 1, "Expected randomized vantage point counts across batch")

        # Verify boundary & pairwise separation & exact C_2 set symmetry for every env
        lim = cfg.arena_half - cfg.vantage_radius
        min_sep = 2.0 * cfg.vantage_radius + 1.0 - 1e-4
        for e in range(32):
            pts = env.vantage_pos[e, env.vantage_mask[e]]
            self.assertLessEqual(float(pts.abs().max().item()), lim + 1e-5)
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    self.assertGreaterEqual(float(torch.linalg.norm(pts[i] - pts[j]).item()), min_sep)
                # Every p must have -p in the same set
                dists_neg = torch.linalg.norm(pts + pts[i].unsqueeze(0), dim=-1)
                self.assertLess(float(dists_neg.min().item()), 1e-5)

        # Equidistant canonical tie-break test: observer at (0,0), mirror pair ±(3, 4) in scrambled slot order!
        env_tie = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env_tie.reset(seed=1, symmetric=True)
        env_tie.vantage_mask.zero_()
        env_tie.vantage_pos[0, 0] = torch.tensor([3.0, 4.0])
        env_tie.vantage_pos[0, 1] = torch.tensor([-3.0, -4.0])
        env_tie.vantage_mask[0, 0:2] = True
        env_tie.pos[0, 0, 0] = torch.tensor([0.0, 0.0])
        env_tie.pos[0, 1, 0] = torch.tensor([0.0, 0.0])
        obs_tie = env_tie.get_observations()
        self.assertTrue(torch.allclose(obs_tie["leader_vantage_feats"][0, 0], obs_tie["leader_vantage_feats"][0, 1], atol=1e-6))

        # Test ALL 3 vantage boosts: (1) direct comm radius 6.5->12.0 (while follower relay stays 6.5),
        # (2) comm cost scale 0.35x on non-zero identical attempt rate, (3) Leader vision radius 8.5->13.5!
        env_b = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env_b.reset(seed=3, symmetric=True)
        env_b.vantage_mask.zero_()
        env_b.vantage_pos[:, 0] = torch.tensor([0.0, 0.0])
        env_b.vantage_mask[:, 0] = True

        # Env 0: Blue Leader ON vantage (0, 0); Env 1: Blue Leader OFF vantage (-4.0, 0.0)
        # Blue follower 1 at distance 10.0 from Leader (reachable ONLY when boosted to 12.0!)
        # Blue follower 2 at distance 11.0 from Leader (visible to Leader ONLY when vision boosted 8.5->13.5!)
        # Red follower 1 at distance 11.0 from Blue Leader (visible ONLY when vision boosted 8.5->13.5!)
        for e_id, lx in ((0, 0.0), (1, -4.0)):
            env_b.pos[e_id, 0, 0] = torch.tensor([lx, 0.0])
            env_b.pos[e_id, 0, 1] = torch.tensor([lx + 10.0, 0.0])   # dist 10.0 from L
            env_b.pos[e_id, 0, 2] = torch.tensor([lx + 11.0, 2.0])   # dist ~11.18 from L
            env_b.pos[e_id, 0, 3] = torch.tensor([lx - 2.0, 2.0])    # close to L
            env_b.pos[e_id, 0, 4] = torch.tensor([lx - 2.0, -2.0])   # close to L
            env_b.pos[e_id, 1, 0] = torch.tensor([9.0, -9.0])
            env_b.pos[e_id, 1, 1] = torch.tensor([lx + 11.0, -1.0])  # Red at dist ~11.05 from Blue L
            env_b.pos[e_id, 1, 2] = torch.tensor([9.0, -6.0])
            env_b.pos[e_id, 1, 3] = torch.tensor([9.0, -4.0])
            env_b.pos[e_id, 1, 4] = torch.tensor([9.0, -2.0])
        env_b.vel.zero_()
        env_b.bcast_pos.copy_(env_b.pos)
        env_b.bcast_vel.zero_()
        # Force identical non-zero follower comm attempts on BOTH envs via unrelayed seq=1 & theta_norm=1.0
        env_b.known_cmd_seq[:, 0, 1:] = 1
        env_b.bcast_cmd_seq[:, 0, 1:] = 0
        env_b.prev_comm_adj.copy_(env_b._compute_comm_adj(env_b.pos, env_b.alive, env_b._leader_on_vantage(env_b.pos, env_b.alive)))
        # Sync direct FOV beliefs cleanly for the manually-constructed fixture (get_observations stays pure/read-only)
        env_b.bel_ally_tick.fill_(-1)
        env_b.bel_enemy_tick.fill_(-1)
        env_b._refresh_direct_beliefs()

        obs_b = env_b.get_observations()
        # Vision boost check: env 0 sees ally 2 & enemy 1 at dist ~11.1; env 1 does NOT!
        self.assertTrue(bool(obs_b["leader_ally_mask"][0, 0, 1].item()))
        self.assertFalse(bool(obs_b["leader_ally_mask"][1, 0, 1].item()))
        self.assertTrue(bool(obs_b["leader_enemy_mask"][0, 0, 1].item()))
        self.assertFalse(bool(obs_b["leader_enemy_mask"][1, 0, 1].item()))

        # Step at t=0 (Leader issues seq=2 since known_cmd_seq was 1; wait leader_cmd_seq was 0 -> becomes 1; set leader_cmd_seq=1 -> becomes 2!)
        env_b.leader_cmd_seq[:, 0] = 1
        env_b.known_cmd_seq[:, 0, 0] = 1
        _, _, _, info_b = env_b.step(
            torch.zeros(2, 2, 4, 2),
            torch.ones(2, 2, 4),  # theta_norm=1.0 -> theta=0.05 < delta=0.35 -> ALL followers trigger!
            torch.zeros(2, 2, 4, dtype=torch.long),
            torch.zeros(2, 2, 2),
            torch.zeros(2, 2, 2, 2),
        )
        # 1) Direct Leader comm boost: env 0 follower 1 (at dist 10.0) gets seq=2 in 1 hop; env 1 stays at seq=1!
        self.assertEqual(int(env_b.known_cmd_seq[0, 0, 1].item()), 2)
        self.assertEqual(int(env_b.known_cmd_seq[1, 0, 1].item()), 1)
        # Follower-to-follower relay stays 6.5 (dist between follower 3 at (lx-2, 2) and follower 1 at (lx+10, 0) > 6.5)
        self.assertFalse(bool(env_b.prev_comm_adj[0, 0, 1, 3].item()))
        # 2) Comm cost discount: both envs had identical comm_attempt_rate==1.0, r_comm[0] == 0.35 * r_comm[1]!
        self.assertAlmostEqual(float(info_b["comm_attempt_rate"][0, 0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(info_b["comm_attempt_rate"][1, 0].item()), 1.0, places=5)
        self.assertAlmostEqual(
            float(info_b["r_comm"][0, 0].item()),
            cfg.vantage_comm_cost_scale * float(info_b["r_comm"][1, 0].item()),
            places=6,
        )

    def test_strict_local_fov_zero_global_leak_and_ideal_dead_leader_gate(self):
        cfg = BattleConfig()
        env = BatchedTeamBattleEnv(num_followers=6, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=14)
        # Put vantage away from Blue Leader so eff_leader_vision == 8.5, follower vision == 7.0
        env.vantage_mask.zero_()
        env.vantage_pos[0, 0] = torch.tensor([8.0, 8.0])
        env.vantage_mask[0, 0] = True

        # Place Blue Leader & Follower 1 at (-8, 0) and (-6.5, 0); place distant ally (Blue 6) and distant enemy (Red 1)
        # well outside BOTH FOVs (at x = +7.0 -> dist > 13.5 from both!)
        env.pos[0, 0, 0] = torch.tensor([-8.0, 0.0])
        env.pos[0, 0, 1] = torch.tensor([-6.5, 0.0])
        env.pos[0, 0, 2] = torch.tensor([-7.0, 2.0])
        env.pos[0, 0, 3] = torch.tensor([-7.0, -2.0])
        env.pos[0, 0, 4] = torch.tensor([-5.5, 2.0])
        env.pos[0, 0, 5] = torch.tensor([-5.5, -2.0])
        env.pos[0, 0, 6] = torch.tensor([6.5, 5.0])   # Distant ally (out of FOV!)
        for k_e in range(7):
            env.pos[0, 1, k_e] = torch.tensor([7.0, -6.0 + 1.8 * k_e])  # All enemies out of FOV!
        env.bel_ally_tick.fill_(-1)
        env.bel_enemy_tick.fill_(-1)
        env._refresh_direct_beliefs()

        obs_a = env.get_observations()
        # All invalid skill_cand_ids must be sentinel -1
        inv_slots = ~obs_a["skill_mask"][0, 0, 0, 1:]
        self.assertTrue((obs_a["skill_cand_ids"][0, 0, 0][inv_slots] == -1).all().item())

        # Mutate distant ally 6 AND distant enemy 1 (pos, vel, hp, alive) -> Blue Leader & Follower 1 inputs MUST be bitwise identical!
        env.pos[0, 0, 6] = torch.tensor([4.5, -5.0])
        env.vel[0, 0, 6] = torch.tensor([2.0, -1.5])
        env.hp[0, 0, 6] = 12.0
        env.alive[0, 0, 6] = False
        env.pos[0, 1, 1] = torch.tensor([5.0, 4.0])
        env.vel[0, 1, 1] = torch.tensor([-2.0, 1.0])
        env.hp[0, 1, 1] = 5.0
        env.alive[0, 1, 1] = False
        env._refresh_direct_beliefs()
        obs_b = env.get_observations()

        for k in ("leader_self", "leader_ally_feats", "leader_ally_mask", "leader_enemy_feats", "leader_enemy_mask", "leader_vantage_feats", "leader_vantage_mask"):
            self.assertTrue(torch.equal(obs_a[k][0, 0], obs_b[k][0, 0]), f"Global leak detected in {k}!")
        for k in ("follower_self", "ally_ctx", "enemy_ctx", "skill_cand_feats", "skill_mask", "skill_cand_ids"):
            self.assertTrue(torch.equal(obs_a[k][0, 0, 0], obs_b[k][0, 0, 0]), f"Global leak detected in follower {k}!")

        # Also assert deterministic scripted policy AND neural actor outputs are bitwise invariant to distant unit mutations
        s_pol = JointTeamPolicy.scripted("balanced")
        act_sa = s_pol.act(obs_a, team=0, deterministic=True)
        act_sb = s_pol.act(obs_b, team=0, deterministic=True)
        self.assertTrue(torch.equal(act_sa["leader_move"], act_sb["leader_move"]))
        self.assertTrue(torch.equal(act_sa["leader_wp"], act_sb["leader_wp"]))
        self.assertTrue(torch.equal(act_sa["follower_move"][0, 0], act_sb["follower_move"][0, 0]))
        self.assertEqual(int(act_sa["follower_skill"][0, 0].item()), int(act_sb["follower_skill"][0, 0].item()))

        nn_l = LeaderActor(hidden_dim=32).eval()
        nn_f = FollowerHybridActor(hidden_dim=32, num_heads=4).eval()
        nn_pol = JointTeamPolicy("nn_test", "learned", "learned", leader_actor=nn_l, follower_actor=nn_f)
        act_na = nn_pol.act(obs_a, team=0, deterministic=True)
        act_nb = nn_pol.act(obs_b, team=0, deterministic=True)
        self.assertTrue(torch.equal(act_na["leader_move"], act_nb["leader_move"]))
        self.assertTrue(torch.equal(act_na["leader_wp"], act_nb["leader_wp"]))
        self.assertTrue(torch.equal(act_na["follower_move"][0, 0], act_nb["follower_move"][0, 0]))

        # Positive control: move Red enemy 2 INSIDE both FOVs and refresh direct sensing -> must immediately appear in masks!
        env.pos[0, 1, 2] = torch.tensor([-3.0, 0.0])  # dist 5.0 from Leader, 3.5 from Follower 1
        env._refresh_direct_beliefs()
        obs_c = env.get_observations()
        self.assertTrue(bool(obs_c["leader_enemy_mask"][0, 0, 2].item()))
        self.assertGreater(float(obs_c["enemy_ctx"][0, 0, 0, 0, -1].item()), 0.5)

        # Ideal broadcast dead-Leader gate: dead Leader stops delivering new commands while followers keep old cache!
        cfg_id = BattleConfig(ideal_broadcast=True)
        env_id = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_id, device="cpu", auto_reset=False)
        env_id.reset(seed=21)
        env_id.leader_cmd_seq[0, 0] = 5
        env_id.known_cmd_seq[0, 0, 1:] = 2
        env_id.alive[0, 0, 0] = False
        env_id.hp[0, 0, 0] = 0.0
        env_id.step(
            torch.zeros(1, 2, 4, 2), torch.zeros(1, 2, 4), torch.zeros(1, 2, 4, dtype=torch.long),
            torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2),
        )
        # Followers must NOT get seq=5 from dead Leader, and must KEEP their cached seq=2!
        self.assertTrue((env_id.known_cmd_seq[0, 0, 1:] == 2).all().item())

    def test_v3_checkpoint_gates_reject_v2_and_bad_vantage_capacity(self):
        cfg = BattleConfig(hidden_dim=32, num_heads=4)
        f = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l = LeaderActor(hidden_dim=32)
        trainer = TeamMAPPOTrainer(cfg, device="cpu")

        # Existing repo v2 checkpoint (if present) MUST be rejected cleanly by all loaders
        repo_v2 = REPO_ROOT / "models" / "best_team_mappo.pt"
        if repo_v2.is_file():
            raw = torch.load(repo_v2, map_location="cpu", weights_only=True)
            if raw.get("obs_version") != OBS_VERSION:
                with self.assertRaises(ValueError):
                    _read_team_checkpoint(str(repo_v2))
                with self.assertRaises(ValueError):
                    JointTeamPolicy.from_checkpoint(str(repo_v2), device="cpu")

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "v3_ok.pt"
            save_stage_checkpoint(str(p), f, leader_actor=l, leader_kind="learned", score=0.9, eval_signature="sig_v3")
            pol = JointTeamPolicy.from_checkpoint(str(p), device="cpu")
            self.assertEqual(pol.leader_kind, "learned")

            # Tamper _max_vp buffer value inside leader state_dict -> must be rejected by ALL loaders!
            p_bad_buf = Path(tmp) / "v3_bad_buf.pt"
            raw_v3 = torch.load(p, map_location="cpu", weights_only=True)
            raw_v3["leader"]["_max_vp"] = torch.tensor(MAX_VANTAGE_POINTS + 1, dtype=torch.int64)
            torch.save(raw_v3, p_bad_buf)
            with self.assertRaises(ValueError):
                _read_team_checkpoint(str(p_bad_buf))
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(p_bad_buf), cfg, trainer.follower_actor, trainer.leader_actor)
            with self.assertRaises(ValueError):
                JointTeamPolicy.from_checkpoint(str(p_bad_buf), device="cpu")

            # Verify evaluate_matchup reports mean_leader_vantage_rate and collision_fallback_rate
            opp = JointTeamPolicy.scripted("balanced")
            res = evaluate_matchup(pol, opp, num_followers=6, num_games=2, cfg=BattleConfig(max_steps=30, hidden_dim=32), device="cpu", seed=12)
            self.assertIn("mean_leader_vantage_rate", res)
            self.assertIn("collision_fallback_rate", res)
            self.assertLessEqual(res["max_penetration"], cfg.collision_tol)

            # Scripted v3 checkpoint round-trip + failed load leaves existing actors completely untouched
            p_scr = Path(tmp) / "v3_scripted.pt"
            save_stage_checkpoint(str(p_scr), f, leader_actor=None, leader_kind="scripted", score=0.5, eval_signature="sig_v3")
            pol_scr = JointTeamPolicy.from_checkpoint(str(p_scr), device="cpu")
            self.assertEqual(pol_scr.leader_kind, "scripted")

            f_before = {k: v.clone() for k, v in trainer.follower_actor.state_dict().items()}
            l_before = {k: v.clone() for k, v in trainer.leader_actor.state_dict().items()}
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(p_bad_buf), cfg, trainer.follower_actor, trainer.leader_actor)
            for k, v in trainer.follower_actor.state_dict().items():
                self.assertTrue(torch.equal(v, f_before[k]))
            for k, v in trainer.leader_actor.state_dict().items():
                self.assertTrue(torch.equal(v, l_before[k]))

    def test_redteam_edge_cases_fallback_vantage_lifecycle_actor_parity_and_bc_shapes(self):
        cfg = BattleConfig(hidden_dim=32, num_heads=4)

        # 1) Adversarial long collinear chain exceeding wall length -> triggers collision_fallback cleanly!
        # 22 followers along y=0 spanning > 19.1m squeezed against both walls (pure radial Jacobi cannot bend laterally)
        env_fb = BatchedTeamBattleEnv(num_followers=20, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env_fb.reset(seed=51)
        env_fb.alive.fill_(False)
        # Place 22 followers tightly packed along y=0 with feasible spacing 0.905 (total length 19.005 <= 19.10)
        xs = torch.linspace(-9.50, 9.50, steps=22)
        for k in range(20):
            env_fb.alive[0, 0, k + 1] = True
            env_fb.pos[0, 0, k + 1] = torch.tensor([float(xs[k].item()), 0.0])
            env_fb.vel[0, 0, k + 1] = torch.tensor([2.5, 0.0])  # push all right toward x=+9.55 wall!
        for k in range(2):
            env_fb.alive[0, 1, k + 1] = True
            env_fb.pos[0, 1, k + 1] = torch.tensor([float(xs[20 + k].item()), 0.0])
            env_fb.vel[0, 1, k + 1] = torch.tensor([-2.5, 0.0])  # push left against the chain!
        pos_before = env_fb.pos.clone()
        fm_fb = torch.zeros(1, 2, 20, 2)
        fm_fb[0, 0, :, 0] = 1.0
        fm_fb[0, 1, 0:2, 0] = 1.0
        _, _, _, inf_fb = env_fb.step(
            fm_fb, torch.zeros(1, 2, 20), torch.zeros(1, 2, 20, dtype=torch.long),
            torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2),
        )
        self.assertTrue(bool(inf_fb["collision_fallback"][0].item()))
        self.assertTrue(torch.allclose(env_fb.pos, pos_before, atol=1e-6))
        self.assertTrue(torch.allclose(env_fb.vel, torch.zeros_like(env_fb.vel), atol=1e-6))
        self.assertLessEqual(float(inf_fb["max_penetration"][0].item()), cfg.collision_tol)

        # 2) Cross-team diff-id coincidence & 1e-6 threshold both sides (5e-7 vs 2e-6)
        env_thr = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env_thr.reset(seed=13, symmetric=True)
        env_thr.alive.fill_(False)
        # Cross-team diff-id: Blue 1 & Red 2 at (-2, 0), mirror Red 1 & Blue 2 at (+2, 0)
        for t, a, px in ((0, 1, -2.0), (1, 2, -2.0), (1, 1, 2.0), (0, 2, 2.0)):
            env_thr.alive[0, t, a] = True
            env_thr.pos[0, t, a] = torch.tensor([px, 0.0])
        res_diff, pen_diff, _ = env_thr._resolve_collisions(env_thr.pos, env_thr.alive, max_iters=32)
        self.assertLessEqual(float(pen_diff.max().item()), cfg.collision_tol)
        self.assertTrue(torch.allclose(res_diff[0, 0, 1:3], -res_diff[0, 1, 1:3], atol=1e-5))
        # Threshold both sides: 5e-7 uses tie-break, 2e-6 uses diff/dist
        for eps in (5e-7, 2e-6):
            env_thr.alive.fill_(False)
            env_thr.alive[0, 0, 1] = True
            env_thr.alive[0, 1, 1] = True
            env_thr.pos[0, 0, 1] = torch.tensor([0.0, 0.0])
            env_thr.pos[0, 1, 1] = torch.tensor([eps, 0.0])
            r_eps, p_eps, _ = env_thr._resolve_collisions(env_thr.pos, env_thr.alive, max_iters=32)
            self.assertLessEqual(float(p_eps.max().item()), cfg.collision_tol)
            if eps > 1e-6:
                # Separated strictly along x-axis
                self.assertAlmostEqual(float(r_eps[0, 0, 1, 1].item()), 0.0, places=5)
                self.assertAlmostEqual(float(r_eps[0, 1, 1, 1].item()), 0.0, places=5)

        # 3) Vantage lifecycle: enter, simultaneous both-team occupation, killed on vantage, partial reset, snapshot_frame(e=1)
        env_v = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env_v.reset(seed=31, symmetric=False)
        # Verify symmetric=False still obeys bounds & min_sep
        lim_v = cfg.arena_half - cfg.vantage_radius
        min_sep_v = 2.0 * cfg.vantage_radius + 1.0 - 1e-4
        for e in range(2):
            pts = env_v.vantage_pos[e, env_v.vantage_mask[e]]
            self.assertLessEqual(float(pts.abs().max().item()), lim_v + 1e-5)
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    self.assertGreaterEqual(float(torch.linalg.norm(pts[i] - pts[j]).item()), min_sep_v)

        # Partial reset(env_ids=[0]) must NOT disturb env 1's vantage_pos/pos
        vp1_before = env_v.vantage_pos[1].clone()
        pos1_before = env_v.pos[1].clone()
        env_v.reset(env_ids=torch.tensor([0]), seed=99)
        self.assertTrue(torch.equal(env_v.vantage_pos[1], vp1_before))
        self.assertTrue(torch.equal(env_v.pos[1], pos1_before))

        # snapshot_frame(1) MUST read env 1's own vantage_pos (not env 0's!)
        env_v.vantage_mask.zero_()
        env_v.vantage_pos[0, 0] = torch.tensor([-7.0, 0.0])
        env_v.vantage_mask[0, 0] = True
        env_v.vantage_pos[1, 0] = torch.tensor([0.0, 0.0])
        env_v.vantage_mask[1, 0] = True
        env_v.pos[1, 0, 0] = torch.tensor([-0.6, 0.0])  # Blue Leader inside env 1 VP (0,0), outside env 0 VP (-7,0)
        env_v.pos[1, 1, 0] = torch.tensor([0.6, 0.0])   # Red Leader ALSO inside env 1 VP (0,0) simultaneously!
        snap1 = env_v.snapshot_frame(1)
        self.assertTrue(bool(snap1["leader_on_vantage"][0]))
        self.assertTrue(bool(snap1["leader_on_vantage"][1]))

        # Both teams simultaneously on same vantage get boost; killing Blue Leader disables Blue's boost immediately
        env_v.hp[1, 0, 0] = 10.0  # will die from Red attacker hit (damage=18)
        env_v.pos[1, 1, 1] = torch.tensor([-2.0, 0.0])  # Red attacker within attack_range of Blue Leader
        env_v.skill_cd.zero_()
        obs_v = env_v.get_observations()
        # Find Red attacker 1's skill slot pointing to Blue Leader (target_id == 0)
        cand_ids = obs_v["skill_cand_ids"][1, 1, 0]
        slot_l = int((cand_ids == 0).nonzero(as_tuple=False)[0].item()) + 1
        f_skill = torch.zeros(2, 2, 4, dtype=torch.long)
        f_skill[1, 1, 0] = slot_l
        _, _, _, inf_v = env_v.step(
            torch.zeros(2, 2, 4, 2), torch.zeros(2, 2, 4), f_skill,
            torch.zeros(2, 2, 2), torch.zeros(2, 2, 2, 2),
        )
        self.assertFalse(bool(env_v.alive[1, 0, 0].item()))
        self.assertEqual(float(inf_v["leader_on_vantage"][1, 0].item()), 0.0)
        self.assertEqual(float(inf_v["leader_on_vantage"][1, 1].item()), 1.0)

        # 4) LeaderActor.act vs evaluate_actions exact log-prob parity + invalid vantage slot perturbation invariant
        #    + scripted & neural actions bitwise invariant to distant unit mutations + dead observer zeroing
        env_p = BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        obs_p = env_p.reset(seed=44)
        l_actor = LeaderActor(hidden_dim=32, num_heads=4)
        l_actor.eval()
        out_l = l_actor.act(
            obs_p["leader_self"][:, 0], obs_p["leader_ally_feats"][:, 0], obs_p["leader_ally_mask"][:, 0],
            obs_p["leader_ally_squad_idx"][:, 0],
            obs_p["leader_enemy_feats"][:, 0], obs_p["leader_enemy_mask"][:, 0],
            obs_p["leader_vantage_feats"][:, 0], obs_p["leader_vantage_mask"][:, 0],
            obs_p["leader_squad_feats"][:, 0], obs_p["leader_squad_mask"][:, 0],
            obs_p["cmd_active"][:, 0], deterministic=False,
        )
        ev_l = l_actor.evaluate_actions(
            obs_p["leader_self"][:, 0], obs_p["leader_ally_feats"][:, 0], obs_p["leader_ally_mask"][:, 0],
            obs_p["leader_ally_squad_idx"][:, 0],
            obs_p["leader_enemy_feats"][:, 0], obs_p["leader_enemy_mask"][:, 0],
            obs_p["leader_vantage_feats"][:, 0], obs_p["leader_vantage_mask"][:, 0],
            obs_p["leader_squad_feats"][:, 0], obs_p["leader_squad_mask"][:, 0],
            out_l["pre_move"], out_l["pre_wp"], obs_p["cmd_active"][:, 0],
        )
        self.assertLess(float((ev_l["logp"] - out_l["logp"]).abs().max().item()), 1e-5)

        # Perturbing invalid vantage slots (where leader_vantage_mask == False) must NOT change LeaderActor output!
        vp_feats_mut = obs_p["leader_vantage_feats"][:, 0].clone()
        vp_mask_0 = obs_p["leader_vantage_mask"][:, 0]
        if (~vp_mask_0).any():
            vp_feats_mut[~vp_mask_0] = 999.0
            ev_mut = l_actor.evaluate_actions(
                obs_p["leader_self"][:, 0], obs_p["leader_ally_feats"][:, 0], obs_p["leader_ally_mask"][:, 0],
                obs_p["leader_ally_squad_idx"][:, 0],
                obs_p["leader_enemy_feats"][:, 0], obs_p["leader_enemy_mask"][:, 0],
                vp_feats_mut, vp_mask_0,
                obs_p["leader_squad_feats"][:, 0], obs_p["leader_squad_mask"][:, 0],
                out_l["pre_move"], out_l["pre_wp"], obs_p["cmd_active"][:, 0],
            )
            self.assertTrue(torch.allclose(ev_mut["logp"], ev_l["logp"], atol=1e-6))

        # Dead observer zeroing check (dead Leader & dead Follower see zero entities & zero self features)
        env_p.alive[0, 0, 0] = False
        env_p.alive[0, 0, 1] = False
        obs_dead = env_p.get_observations()
        self.assertEqual(float(obs_dead["leader_self"][0, 0].abs().max().item()), 0.0)
        self.assertFalse(bool(obs_dead["leader_ally_mask"][0, 0].any().item()))
        self.assertFalse(bool(obs_dead["leader_enemy_mask"][0, 0].any().item()))
        self.assertFalse(bool(obs_dead["leader_vantage_mask"][0, 0].any().item()))
        self.assertEqual(float(obs_dead["follower_self"][0, 0, 0].abs().max().item()), 0.0)
        self.assertEqual(float(obs_dead["ally_ctx"][0, 0, 0].abs().max().item()), 0.0)
        self.assertEqual(float(obs_dead["enemy_ctx"][0, 0, 0].abs().max().item()), 0.0)

        # 5) Cross-scale BC dataset concatenation (N=6 & N=10) preserves fixed vantage shapes (6, 5) / (6,) + empty batch shapes
        trainer = TeamMAPPOTrainer(cfg, device="cpu")
        pool = PFSPOpponentPool(cfg.hidden_dim, cfg.num_heads)
        bc_envs = {
            6: BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg, device="cpu", auto_reset=True),
            10: BatchedTeamBattleEnv(num_followers=10, num_envs=2, config=cfg, device="cpu", auto_reset=True),
        }
        ds, _ = collect_leader_bc_dataset(
            bc_envs, [6, 10], trainer, pool, ScriptedLeaderPolicy("balanced"),
            rollout_steps=8, rollouts_per_opp_block=1, use_learned_leader=False,
            ideal_broadcast=False, seed=17, blocks_per_scale=1,
        )
        self.assertEqual(ds["leader_self"].shape[1], LEADER_SELF_DIM)
        self.assertEqual(tuple(ds["leader_vantage_feats"].shape[1:]), (MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM))
        self.assertEqual(tuple(ds["leader_vantage_mask"].shape[1:]), (MAX_VANTAGE_POINTS,))

        ds_empty, _ = collect_leader_bc_dataset(
            bc_envs, [6], trainer, pool, ScriptedLeaderPolicy("balanced"),
            rollout_steps=0, rollouts_per_opp_block=1, use_learned_leader=False,
            ideal_broadcast=False, seed=17, blocks_per_scale=1,
        )
        self.assertEqual(tuple(ds_empty["leader_self"].shape), (0, LEADER_SELF_DIM))
        self.assertEqual(tuple(ds_empty["leader_vantage_feats"].shape), (0, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM))
        self.assertEqual(tuple(ds_empty["leader_vantage_mask"].shape), (0, MAX_VANTAGE_POINTS))

        # 6) Infeasible custom vantage config rejected cleanly at BattleConfig construction
        with self.assertRaises(ValueError):
            BattleConfig(arena_half=5.0, vantage_radius=2.0, vantage_min_count=4, vantage_max_count=5)
        with self.assertRaises(ValueError):
            BattleConfig(vantage_min_count=0, vantage_max_count=3)

    def test_r1_audit_regressions_spawn_nan_v2_protect_pool_odd_dims_and_batch_isolation(self):
        # P0: Overpacked infeasible spawn MUST raise ValueError (never commit infeasible positions)
        for ah, fr in ((10.0, 1.50), (5.0, 0.90)):
            bad_cfg = BattleConfig(arena_half=ah, follower_radius=fr, vantage_min_count=1, vantage_max_count=1, vantage_radius=1.0)
            with self.assertRaises(ValueError):
                BatchedTeamBattleEnv(num_followers=20, num_envs=1, config=bad_cfg, device="cpu", auto_reset=False)

        # P1-1: NaN config fields rejected (both Python float and NumPy float32); NaN move triggers collision_fallback on affected env only
        for kw in (
            {"arena_half": float("nan")},
            {"vantage_radius": float("nan")},
            {"follower_radius": float("nan")},
            {"collision_tol": float("nan")},
            {"collision_tol": np.float32("nan")},
        ):
            with self.assertRaises(ValueError):
                BattleConfig(**kw)
        cfg = BattleConfig(hidden_dim=32, num_heads=4)
        env_nan = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env_nan.reset(seed=5)
        pos0_before = env_nan.pos[0].clone()
        fm_nan = torch.zeros(2, 2, 4, 2)
        fm_nan[0, 0, 0, 0] = float("nan")
        _, _, _, inf_nan = env_nan.step(
            fm_nan, torch.zeros(2, 2, 4), torch.zeros(2, 2, 4, dtype=torch.long),
            torch.zeros(2, 2, 2), torch.zeros(2, 2, 2, 2),
        )
        self.assertTrue(bool(inf_nan["collision_fallback"][0].item()))
        self.assertFalse(bool(inf_nan["collision_fallback"][1].item()))
        self.assertTrue(bool(torch.isfinite(env_nan.pos).all().item()))
        self.assertTrue(torch.allclose(env_nan.pos[0], pos0_before, atol=1e-6))

        # P1-2 & P1-3: Default canonical save protects valid v2 baseline; writer/eval/pool protocol consistency
        f32 = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l32 = LeaderActor(hidden_dim=32)
        with TemporaryDirectory() as tmp:
            p_v2 = Path(tmp) / "best_v2.pt"
            # Synthesize readable v2 payload
            torch.save({"algorithm": "TEAM_MAPPO", "obs_version": 2, "obs_layout": "v2_2d_hier_et_gossip_ptr", "follower": {}}, p_v2)
            v2_bytes = p_v2.read_bytes()
            r_prot = save_canonical_team_checkpoint(str(p_v2), f32, leader_actor=l32, leader_kind="learned", score=-999.0, eval_signature="sig_v3")
            self.assertFalse(r_prot["updated"])
            self.assertEqual(r_prot["reason"], "schema_version_mismatch")
            self.assertEqual(p_v2.read_bytes(), v2_bytes)
            # Explicit schema upgrade succeeds
            r_upg = save_canonical_team_checkpoint(
                str(p_v2), f32, leader_actor=l32, leader_kind="learned", score=0.5, eval_signature="sig_v3", allow_schema_upgrade=True
            )
            self.assertTrue(r_upg["updated"])
            self.assertEqual(r_upg["reason"], "schema_upgraded")

            # Writer refuses actor with tampered _obs_version=2
            f_bad = FollowerHybridActor(hidden_dim=32, num_heads=4)
            f_bad._obs_version.fill_(2)
            with self.assertRaises(ValueError):
                save_canonical_team_checkpoint(str(Path(tmp) / "bad.pt"), f_bad, score=0.1, eval_signature="sig_v3")

            # Eval loader rejects missing leader_style AND canonical save recovers instead of letting broken file block
            p_nostyle = Path(tmp) / "nostyle.pt"
            raw = torch.load(p_v2, map_location="cpu", weights_only=True)
            del raw["leader_style"]
            raw["canonical_score"] = 999.0
            torch.save(raw, p_nostyle)
            with self.assertRaises(ValueError):
                JointTeamPolicy.from_checkpoint(str(p_nostyle), device="cpu")
            r_rec_ns = save_canonical_team_checkpoint(
                str(p_nostyle), f32, leader_actor=l32, leader_kind="learned", score=0.1, eval_signature="sig_v3"
            )
            self.assertTrue(r_rec_ns["updated"])
            self.assertEqual(r_rec_ns["reason"], "schema_changed_or_unreadable")

            # PFSP pool rejects v2 schema, tampered buffer, bad max_vantage_points/hidden_dim schema, or bad leader_style on materialize
            pool = PFSPOpponentPool(32, 4, arena_half=20.0)
            with self.assertRaises(ValueError):
                pool.add_snapshot("bad_v2", f_bad, leader_kind="scripted")
            with self.assertRaises(ValueError):
                pool.add_snapshot("bad_schema", f32, leader_kind="scripted", schema={"obs_version": 2, "obs_layout": "v2"})
            from mas_battle.mappo import _checkpoint_schema
            s_bad_vp = _checkpoint_schema(f32, "scripted")
            s_bad_vp["max_vantage_points"] = 999
            with self.assertRaises(ValueError):
                pool.add_snapshot("bad_vp", f32, leader_kind="scripted", schema=s_bad_vp)
            s_bad_hd = _checkpoint_schema(f32, "scripted")
            s_bad_hd["hidden_dim"] = 33
            with self.assertRaises(ValueError):
                pool.add_snapshot("bad_hd", f32, leader_kind="scripted", schema=s_bad_hd)
            pool.add_snapshot("good_l", f32, leader_actor=l32, leader_kind="learned")
            pool.entries[-1].leader_style = "invalid_style"
            with self.assertRaises(ValueError):
                pool.materialize(pool.entries[-1], device="cpu")
            pool.entries[-1].leader_style = "balanced"
            # Schema=None on learned snapshot rejected WITHOUT touching global CPU RNG!
            saved_schema = pool.entries[-1].schema
            pool.entries[-1].schema = None
            torch.manual_seed(1234)
            rng_before = torch.get_rng_state().clone()
            with self.assertRaises(ValueError):
                pool.materialize(pool.entries[-1], device="cpu")
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
            pool.entries[-1].schema = saved_schema
            # Scripted anchor carrying a schema rejected
            pool.entries[0].schema = {"hidden_dim": 33}
            with self.assertRaises(ValueError):
                pool.materialize(pool.entries[0], device="cpu")
            pool.entries[0].schema = None
            # P1-4: Non-default arena_half=20.0 propagates to pool anchors and scripted checkpoint loader
            mat_anchor = pool.materialize(pool.entries[0], device="cpu")
            self.assertEqual(mat_anchor.scripted_leader.arena_half, 20.0)
            self.assertEqual(mat_anchor.scripted_follower.arena_half, 20.0)
            p_scr20 = Path(tmp) / "scr20.pt"
            save_stage_checkpoint(str(p_scr20), f32, leader_kind="scripted", score=0.2, eval_signature="sig")
            pol20 = JointTeamPolicy.from_checkpoint(str(p_scr20), device="cpu", arena_half=20.0)
            self.assertEqual(pol20.scripted_leader.arena_half, 20.0)

        # P1-5: Odd hidden_dim=33 rejected everywhere
        with self.assertRaises(ValueError):
            BattleConfig(hidden_dim=33, num_heads=1)
        with self.assertRaises(ValueError):
            FollowerHybridActor(hidden_dim=33, num_heads=1)
        with self.assertRaises(ValueError):
            LeaderActor(hidden_dim=33)
        with self.assertRaises(ValueError):
            TeamSetValue(hidden_dim=33)

        # P1-6: Odd num_games (including 1 and 5) with swap_sides=True rejected cleanly
        for odd_g in (1, 5):
            with self.assertRaises(ValueError):
                evaluate_matchup(
                    JointTeamPolicy.scripted("balanced"), JointTeamPolicy.scripted("balanced"),
                    num_followers=6, num_games=odd_g, cfg=cfg, device="cpu", swap_sides=True,
                )

        # P2-1: Per-env convergence isolation (crowded env 1 must NOT perturb converged env 0)
        e_solo = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        e_pair = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        e_pair.pos[0].copy_(e_solo.pos[0])
        for env_i in (e_solo, e_pair):
            env_i.alive.fill_(False)
            env_i.alive[0, 0, 1] = True
            env_i.alive[0, 0, 2] = True
            env_i.pos[0, 0, 1] = torch.tensor([0.0, 0.0])
            env_i.pos[0, 0, 2] = torch.tensor([0.8995, 0.0])
        # Make env 1 heavily crowded so it runs multiple Jacobi iterations
        e_pair.alive[1, 0, 1:5] = True
        for k_i, x0 in enumerate((0.0, 0.2, 0.4, 0.6), start=1):
            e_pair.pos[1, 0, k_i] = torch.tensor([x0, 0.0])
        p_solo, _, _ = e_solo._resolve_collisions(e_solo.pos, e_solo.alive)
        p_pair, _, _ = e_pair._resolve_collisions(e_pair.pos, e_pair.alive)
        self.assertTrue(torch.equal(p_solo[0], p_pair[0]))

        # P2-2 & P2-3: delivered_from tracked in snapshot_frame; out-of-bounds skill slot=7 rejected
        e_sk = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        e_sk.reset(seed=9)
        e_sk.pos[0, 0, 1] = torch.tensor([-0.5, 0.0])
        e_sk.pos[0, 1, 1] = torch.tensor([0.5, 0.0])
        e_sk.get_observations()
        hp_enemy_before = float(e_sk.hp[0, 1, 1].item())
        bad_slot = torch.zeros(1, 2, 4, dtype=torch.long)
        bad_slot[0, 0, 0] = 7  # Out-of-bounds (> K_SKILL_CANDS=6)
        _, _, _, inf_sk = e_sk.step(
            torch.zeros(1, 2, 4, 2), torch.zeros(1, 2, 4), bad_slot,
            torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, 2),
        )
        self.assertEqual(float(e_sk.hp[0, 1, 1].item()), hp_enemy_before)
        self.assertEqual(int(inf_sk["invalid_skill_attempts"][0, 0].item()), 1)
        snap_sk = e_sk.snapshot_frame(0)
        self.assertIn("delivered_from", snap_sk)
        # Leader issued seq=1 at t=0 -> nearby followers should have delivered_from == 0
        self.assertTrue((snap_sk["delivered_from"][0, 1:] == 0).any())

    def test_stage1_follower_bc_warmstart_and_scripted_active_engagement(self):
        cfg = BattleConfig(max_steps=80, hidden_dim=32, num_heads=4)
        # 1) Scripted vs Scripted under strict 7.0m local FOV actively engages & uses vantage points (no 0-damage standoff!)
        res_s = evaluate_matchup(
            JointTeamPolicy.scripted("balanced"), JointTeamPolicy.scripted("aggressive"),
            num_followers=6, num_games=2, cfg=cfg, device="cpu", seed=101, deterministic=True,
        )
        self.assertGreater(res_s["mean_damage_dealt"], 100.0)
        self.assertGreater(res_s["mean_leader_vantage_rate"], 0.1)

        # 2) Follower BC dataset & train_follower_bc supervise cleanly without touching follower_opt
        trainer = TeamMAPPOTrainer(cfg, device="cpu")
        pool = PFSPOpponentPool(cfg.hidden_dim, cfg.num_heads, arena_half=cfg.arena_half)
        envs = {6: BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg, device="cpu", auto_reset=False)}
        ds, diag = collect_follower_bc_dataset(
            envs, [6], pool, ScriptedLeaderPolicy("balanced"), ScriptedFollowerPolicy("balanced"),
            rollout_steps=10, rollouts_per_opp_block=1, ideal_broadcast=False, seed=7, blocks_per_scale=1,
        )
        self.assertGreater(diag["alive_rows"], 0)
        bc_stats = trainer.train_follower_bc(ds, num_steps=15, batch_size=64)
        self.assertLess(bc_stats["move_mse"], 0.5)
        self.assertEqual(len(trainer.follower_opt.state), 0)
        # Non-empty dataset with batch_size <= 0 must raise cleanly before mutating weights
        f_before = {k: v.clone() for k, v in trainer.follower_actor.state_dict().items()}
        with self.assertRaises(ValueError):
            trainer.train_follower_bc(ds, num_steps=1, batch_size=0)
        for k, v in trainer.follower_actor.state_dict().items():
            self.assertTrue(torch.equal(v, f_before[k]))

        # Small arena defensive scout waypoints stay strictly across midfield (x > 0) and inside bounds
        small_cfg = BattleConfig(
            arena_half=2.3, leader_radius=0.3, follower_radius=0.2,
            vantage_min_count=1, vantage_max_count=1, vantage_radius=0.5,
            attack_range=1.5, heal_range=1.5, vision_radius=2.0,
            leader_vision_radius=2.0, vantage_leader_vision_radius=2.5,
            comm_radius=2.0, vantage_leader_comm_radius=2.5,
        )
        e_small = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=small_cfg, device="cpu", auto_reset=False)
        obs_s = e_small.reset(seed=42)
        obs_s["leader_enemy_mask"].zero_()
        _, wps_def = ScriptedLeaderPolicy("defensive", arena_half=small_cfg.arena_half).act(obs_s, team=0)
        self.assertTrue(bool((wps_def[..., 0] > 0.0).all().item()))
        self.assertTrue(bool((wps_def.abs() <= 1.0).all().item()))

        # Eval signature updated from R4 pre-scout signature
        from mas_battle.self_play import compute_canonical_eval_signature
        sig_new = compute_canonical_eval_signature(BattleConfig(), scales=(6, 10), games_per_anchor=8, seed=2000)
        self.assertNotEqual(sig_new, "battle_v1:22f3e3bc32ae0876:N=6-10:g=8:s=2000")

        # 3) End-to-end Stage 1 with stage1_bc_steps > 0
        with TemporaryDirectory() as tmp:
            summary = run_training(
                stage="1", scales=(6,), num_envs=2, rollout_steps=8,
                stage1_bc_steps=6, stage1_bc_blocks_per_scale=1, stage1_critic_warmup_iters=1,
                stage1_iters=2, eval_interval=2, eval_games_per_anchor=2,
                seed=5, device="cpu", out_dir=str(Path(tmp) / "run"),
                canonical_path=str(Path(tmp) / "models" / "best_team_mappo.pt"), cfg=cfg,
            )
            self.assertEqual([(h["stage"], h["stage_iter"]) for h in summary["history"]], [(1, 0), (1, 2)])


if __name__ == "__main__":
    unittest.main()
