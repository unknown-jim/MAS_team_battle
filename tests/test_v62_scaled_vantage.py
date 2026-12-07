"""Unit & invariant tests for v6.2 arena-scaled vantage vision & outbound command radii."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shutil
import torch

from mas_battle.config import BattleConfig, OBS_VERSION, ScenarioSpec, canonical_best_model_path
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.mappo import save_canonical_team_checkpoint
from mas_battle.self_play import (
    JointTeamPolicy,
    compute_base_protocol_signature,
    compute_canonical_eval_signature,
)
from mas_battle.visualize import _draw_arena_frame, render_battle_keyframes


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

        # Scale validation rejects negative, NaN, inf, bool, AND float64/float32 product overflow (P1-1)
        for bad in (-0.1, float("nan"), float("inf"), True, 1e308, 1e38):
            with self.assertRaises(ValueError):
                BattleConfig(vantage_leader_vision_arena_scale=bad)
            with self.assertRaises(ValueError):
                BattleConfig(vantage_leader_comm_arena_scale=bad)

        # -0.0 and +0.0 canonicalize identically in BattleConfig & protocol signatures (P2-1)
        cfg_pos0 = BattleConfig(vantage_leader_vision_arena_scale=0.0, vantage_leader_comm_arena_scale=0.0)
        cfg_neg0 = BattleConfig(vantage_leader_vision_arena_scale=-0.0, vantage_leader_comm_arena_scale=-0.0)
        self.assertEqual(cfg_pos0.to_signature_dict(), cfg_neg0.to_signature_dict())
        self.assertEqual(
            compute_base_protocol_signature(cfg_pos0, scales=("6:2",), games_per_anchor=2, seed=2000),
            compute_base_protocol_signature(cfg_neg0, scales=("6:2",), games_per_anchor=2, seed=2000),
        )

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

    def test_visualize_vantage_ring_boundaries_and_v61_warmstart_protocol_isolation(self):
        cfg80 = BattleConfig(arena_half=40.0, max_steps=900)
        env = BatchedTeamBattleEnv(num_followers=4, num_squads=2, num_envs=1, config=cfg80, device="cpu", auto_reset=False)
        env.reset(seed=33, symmetric=True)
        env.vantage_mask.zero_()
        env.vantage_pos[0, 0] = torch.tensor([-24.0, 0.0])
        env.vantage_mask[0, 0] = True
        env.pos[0, 0, 0] = torch.tensor([-24.0, 0.0])  # Blue L ON vantage
        env.pos[0, 1, 0] = torch.tensor([30.0, 0.0])   # Red L OFF vantage
        snap = env.snapshot_frame(0)

        def _ring_radii(frame_dict):
            fig, ax = plt.subplots(figsize=(4, 4))
            _draw_arena_frame(ax, frame_dict, show_legend=False)
            radii = sorted(
                round(float(p.get_radius()), 2)
                for p in ax.patches
                if hasattr(p, "get_radius") and float(p.get_radius()) > 1.0
            )
            plt.close(fig)
            return radii

        # Normal gossip on-vantage: VP circle (2.2) + outbound comm ring (22.0) + vision ring (36.0)
        self.assertEqual(_ring_radii(snap), [2.2, 22.0, 36.0])

        # ideal_broadcast=True: vision ring (36.0) STILL drawn, comm ring (22.0) omitted!
        snap_ideal = dict(snap, ideal_broadcast=True)
        self.assertEqual(_ring_radii(snap_ideal), [2.2, 36.0])

        # l_eff_vision_radius=None (legacy snapshot): only VP circle (2.2) + comm ring (22.0)
        snap_no_vis = dict(snap)
        snap_no_vis.pop("leader_eff_vision_radius", None)
        self.assertEqual(_ring_radii(snap_no_vis), [2.2, 22.0])

        # Dead Blue Leader on vantage: neither vision ring nor comm ring drawn!
        alive_dead = snap["alive"].copy()
        alive_dead[0, 0] = False
        snap_dead = dict(snap, alive=alive_dead)
        self.assertEqual(_ring_radii(snap_dead), [2.2])

        # Off-vantage Blue Leader: neither vision ring nor comm ring drawn!
        snap_off = dict(snap, leader_on_vantage=snap["leader_on_vantage"].copy())
        snap_off["leader_on_vantage"][:] = False
        self.assertEqual(_ring_radii(snap_off), [2.2])

        # Committed v6.1 canonical checkpoint loads cleanly for warm-start and is protected from silent overwrite
        canon_src = Path(canonical_best_model_path())
        if canon_src.is_file():
            pol = JointTeamPolicy.from_checkpoint(str(canon_src), device="cpu")
            self.assertEqual(pol.leader_kind, "learned")
            obs = env.get_observations()
            out = pol.act(obs, team=0, deterministic=True)
            self.assertTrue(torch.isfinite(out["leader_move"]).all().item())
            self.assertTrue(torch.isfinite(out["leader_wp"]).all().item())
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / "best_team_mappo.pt"
                shutil.copy2(canon_src, dst)
                orig_bytes = dst.read_bytes()
                v62_sig = compute_canonical_eval_signature(
                    BattleConfig(), scales=("6:2", "12:3", "20:4@40:900"), games_per_anchor=8, seed=2000
                )
                from mas_battle.mappo import _read_team_checkpoint
                raw_ckpt = _read_team_checkpoint(str(canon_src), map_location="cpu")
                if raw_ckpt.get("eval_signature") != v62_sig:
                    res = save_canonical_team_checkpoint(
                        str(dst),
                        pol.follower_actor,
                        leader_actor=pol.leader_actor,
                        leader_kind="learned",
                        leader_style="balanced",
                        score=9.9,
                        eval_signature=v62_sig,
                        base_protocol_signature=compute_base_protocol_signature(
                            BattleConfig(), scales=("6:2", "12:3", "20:4@40:900"), games_per_anchor=8, seed=2000
                        ),
                        metrics={"anchor_win_rate": 1.0},
                        max_cache_age=int(raw_ckpt["max_cache_age"]),
                        min_adaptive_ttl=float(raw_ckpt["min_adaptive_ttl"]),
                        scripted_leader_ttl=float(raw_ckpt["scripted_leader_ttl"]),
                    )
                    self.assertFalse(res["updated"])
                    self.assertEqual(res["reason"], "eval_signature_mismatch")
                    self.assertEqual(dst.read_bytes(), orig_bytes)


if __name__ == "__main__":
    unittest.main()
