"""Unit & invariant tests for v6.2 arena-scaled vantage vision & outbound command radii."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from mas_battle.config import BattleConfig, OBS_VERSION, ScenarioSpec
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.self_play import compute_base_protocol_signature
from mas_battle.visualize import render_battle_keyframes


class V62ScaledVantageTests(unittest.TestCase):
    def test_effective_vantage_radii_scaling_and_validation(self):
        cfg40 = BattleConfig()
        self.assertEqual(OBS_VERSION, 6)
        self.assertEqual(cfg40.arena_half, 20.0)
        self.assertEqual(cfg40.effective_vantage_leader_vision_radius, 26.0)
        self.assertEqual(cfg40.effective_vantage_leader_comm_radius, 16.0)

        # 80m arena via ScenarioSpec.config_for scales vision -> 36.0m, outbound comm -> 22.0m; uplink stays 8.0m
        sc80 = ScenarioSpec(num_followers=20, num_squads=4, arena_half=40.0, max_steps=900)
        cfg80 = sc80.config_for(cfg40)
        self.assertAlmostEqual(cfg80.effective_vantage_leader_vision_radius, 36.0, places=6)
        self.assertAlmostEqual(cfg80.effective_vantage_leader_comm_radius, 22.0, places=6)
        self.assertEqual(cfg80.comm_radius, 8.0)

        # 120m arena scales further proportionally
        cfg120 = replace(cfg40, arena_half=60.0)
        self.assertAlmostEqual(cfg120.effective_vantage_leader_vision_radius, 54.0, places=6)
        self.assertAlmostEqual(cfg120.effective_vantage_leader_comm_radius, 33.0, places=6)

        # Small custom arena honors explicit floor without expanding beyond floor
        cfg_sm = BattleConfig(
            arena_half=2.3, leader_radius=0.3, follower_radius=0.2,
            vantage_min_count=1, vantage_max_count=1, vantage_radius=0.5,
            attack_range=1.5, heal_range=1.5, vision_radius=2.0,
            leader_vision_radius=2.0, vantage_leader_vision_radius=2.5,
            comm_radius=2.0, vantage_leader_comm_radius=2.5,
        )
        self.assertEqual(cfg_sm.effective_vantage_leader_vision_radius, 2.5)
        self.assertEqual(cfg_sm.effective_vantage_leader_comm_radius, 2.5)

        # Scale validation rejects negative, NaN, inf, and bool
        for bad in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                BattleConfig(vantage_leader_vision_arena_scale=bad)
            with self.assertRaises(ValueError):
                BattleConfig(vantage_leader_comm_arena_scale=bad)

        # Changing either scale changes protocol signature
        sig_def = compute_base_protocol_signature(cfg40, scales=("6:2", "20:4@40:900"), games_per_anchor=4, seed=2000)
        sig_v = compute_base_protocol_signature(
            BattleConfig(vantage_leader_vision_arena_scale=0.75),
            scales=("6:2", "20:4@40:900"), games_per_anchor=4, seed=2000,
        )
        sig_c = compute_base_protocol_signature(
            BattleConfig(vantage_leader_comm_arena_scale=0.0),
            scales=("6:2", "20:4@40:900"), games_per_anchor=4, seed=2000,
        )
        self.assertNotEqual(sig_def, sig_v)
        self.assertNotEqual(sig_def, sig_c)

    def test_40m_and_80m_vantage_vision_and_asymmetric_comm_boundaries(self):
        # --- 40m arena: vision=26.0m, outbound comm=16.0m, inbound uplink=8.0m ---
        cfg40 = BattleConfig()
        env40 = BatchedTeamBattleEnv(num_followers=4, num_squads=2, num_envs=1, config=cfg40, device="cpu", auto_reset=False)
        env40.reset(seed=11, symmetric=False)
        env40.vantage_mask.zero_()
        env40.vantage_pos[0, 0] = torch.tensor([-14.0, 0.0])
        env40.vantage_mask[0, 0] = True
        env40.pos[0, 0, 0] = torch.tensor([-14.0, 0.0])  # Blue L on vantage
        env40.pos[0, 0, 1] = torch.tensor([1.0, 0.0])    # 15m <= 16m outbound, > 8m inbound
        env40.pos[0, 0, 2] = torch.tensor([3.0, 0.0])    # 17m > 16m outbound
        env40.pos[0, 0, 3] = torch.tensor([-18.0, 16.0])
        env40.pos[0, 0, 4] = torch.tensor([-18.0, -16.0])
        env40.pos[0, 1, 0] = torch.tensor([18.0, 18.0])
        env40.pos[0, 1, 1] = torch.tensor([11.0, 0.0])   # dist 25.0m <= 26.0m -> directly visible!
        env40.pos[0, 1, 2] = torch.tensor([13.0, 0.0])   # dist 27.0m > 26.0m -> outside direct FOV!
        env40.pos[0, 1, 3] = torch.tensor([18.0, -18.0])
        env40.pos[0, 1, 4] = torch.tensor([16.0, -18.0])
        on_vp40 = env40._leader_on_vantage(env40.pos, env40.alive)
        self.assertTrue(bool(on_vp40[0, 0].item()))
        adj40 = env40._compute_comm_adj(env40.pos, env40.alive, on_vp40)
        self.assertTrue(bool(adj40[0, 0, 1, 0].item()))   # L -> F1 (15m <= 16m)
        self.assertFalse(bool(adj40[0, 0, 0, 1].item()))  # F1 -> L blocked (15m > 8m)
        self.assertFalse(bool(adj40[0, 0, 2, 0].item()))  # L -> F2 blocked (17m > 16m)
        env40.bel_ally_tick.fill_(-1)
        env40.bel_enemy_tick.fill_(-1)
        env40._refresh_direct_beliefs()
        obs40 = env40.get_observations()
        self.assertTrue(bool(obs40["leader_enemy_mask"][0, 0, 1].item()))   # 25m <= 26m
        self.assertFalse(bool(obs40["leader_enemy_mask"][0, 0, 2].item()))  # 27m > 26m
        self.assertAlmostEqual(float(obs40["leader_self"][0, 0, 9].item()), 1.0, places=5)
        self.assertAlmostEqual(float(obs40["leader_self"][0, 0, 10].item()), 1.0, places=5)

        # --- 80m arena: vision=36.0m, outbound comm=22.0m, inbound uplink STILL 8.0m! ---
        cfg80 = BattleConfig(arena_half=40.0, max_steps=900)
        env80 = BatchedTeamBattleEnv(num_followers=4, num_squads=2, num_envs=2, config=cfg80, device="cpu", auto_reset=False)
        env80.reset(seed=22, symmetric=True)
        env80.vantage_mask.zero_()
        env80.vantage_pos[:, 0] = torch.tensor([-24.0, 0.0])
        env80.vantage_pos[:, 1] = torch.tensor([24.0, 0.0])
        env80.vantage_mask[:, :2] = True
        # Env 0: Blue L ON vantage (-24, 0); Env 1: Blue L OFF vantage (-32, 0)
        for e_id, lx in ((0, -24.0), (1, -32.0)):
            env80.pos[e_id, 0, 0] = torch.tensor([lx, 0.0])
            env80.pos[e_id, 0, 1] = torch.tensor([lx + 21.0, 0.0])   # 21m <= 22m outbound, > 8m inbound
            env80.pos[e_id, 0, 2] = torch.tensor([lx + 23.0, 0.0])   # 23m > 22m outbound
            env80.pos[e_id, 0, 3] = torch.tensor([lx + 7.0, 0.0])    # 7m <= 8m inbound
            env80.pos[e_id, 0, 4] = torch.tensor([-38.0, -36.0])
            env80.pos[e_id, 1, 0] = torch.tensor([36.0, 36.0])
            env80.pos[e_id, 1, 1] = torch.tensor([lx + 35.0, 0.0])   # 35m <= 36m (visible ONLY on 80m vantage!)
            env80.pos[e_id, 1, 2] = torch.tensor([lx + 37.0, 0.0])   # 37m > 36m (outside even 80m vantage!)
            env80.pos[e_id, 1, 3] = torch.tensor([38.0, -36.0])
            env80.pos[e_id, 1, 4] = torch.tensor([36.0, -36.0])
        on_vp80 = env80._leader_on_vantage(env80.pos, env80.alive)
        self.assertTrue(bool(on_vp80[0, 0].item()))
        self.assertFalse(bool(on_vp80[1, 0].item()))
        adj80 = env80._compute_comm_adj(env80.pos, env80.alive, on_vp80)
        # Env 0 (on 80m vantage): L->F1 (21m) True, L->F2 (23m) False, F1->L (21m) False, F3->L (7m) True!
        self.assertTrue(bool(adj80[0, 0, 1, 0].item()))
        self.assertFalse(bool(adj80[0, 0, 2, 0].item()))
        self.assertFalse(bool(adj80[0, 0, 0, 1].item()))
        self.assertTrue(bool(adj80[0, 0, 0, 3].item()))
        # Follower-to-follower relay stays strictly 8.0m (F3 at lx+7 -> F1 at lx+21 is 14m > 8m)
        self.assertFalse(bool(adj80[0, 0, 1, 3].item()))
        # Env 1 (off vantage): L->F1 (21m) False, L->F3 (7m) True
        self.assertFalse(bool(adj80[1, 0, 1, 0].item()))
        self.assertTrue(bool(adj80[1, 0, 3, 0].item()))

        env80.bel_ally_tick.fill_(-1)
        env80.bel_enemy_tick.fill_(-1)
        env80._refresh_direct_beliefs()
        obs80 = env80.get_observations()
        # Vision check: 35m visible ONLY in env 0; 37m invisible in BOTH envs!
        self.assertTrue(bool(obs80["leader_enemy_mask"][0, 0, 1].item()))
        self.assertFalse(bool(obs80["leader_enemy_mask"][1, 0, 1].item()))
        self.assertFalse(bool(obs80["leader_enemy_mask"][0, 0, 2].item()))
        self.assertFalse(bool(obs80["leader_enemy_mask"][1, 0, 2].item()))
        # Normalized ratios: env 0 = (1.0, 1.0); env 1 = (10.5/36.0, 8.0/22.0)
        self.assertAlmostEqual(float(obs80["leader_self"][0, 0, 9].item()), 1.0, places=5)
        self.assertAlmostEqual(float(obs80["leader_self"][0, 0, 10].item()), 1.0, places=5)
        self.assertAlmostEqual(float(obs80["leader_self"][1, 0, 9].item()), 10.5 / 36.0, places=5)
        self.assertAlmostEqual(float(obs80["leader_self"][1, 0, 10].item()), 8.0 / 22.0, places=5)

        # Snapshot reports exact 36.0m / 22.0m on vantage and renders cleanly with vision ring
        snap0 = env80.snapshot_frame(0)
        self.assertAlmostEqual(snap0["leader_eff_vision_radius"][0], 36.0, places=5)
        self.assertAlmostEqual(snap0["leader_eff_comm_radius"][0], 22.0, places=5)
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "vp_ring_test.png"
            render_battle_keyframes([snap0, snap0], out_png)
            self.assertTrue(out_png.is_file() and out_png.stat().st_size > 1024)


if __name__ == "__main__":
    unittest.main()
