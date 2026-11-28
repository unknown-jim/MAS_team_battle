"""Comprehensive v4 tests: 40m x 40m large map, persistent content-addressed league pool,
CAS H2H promotion gate, zero-inversion dual-axis eval, role-aware PFSP, and Stage 4 Main+Exploiter league.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mas_battle.config import (
    BattleConfig,
    OBS_LAYOUT,
    OBS_VERSION,
    REPO_ROOT,
    deterministic_vantage_fallback_points,
)
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.league import (
    curate_league_pool,
    load_league_pool_into_pfsp,
    read_league_pool_entries,
    save_league_pool_entry,
)
from mas_battle import mappo as mappo_mod
from mas_battle.mappo import (
    CheckpointSchemaMismatchError,
    TeamMAPPOTrainer,
    _read_team_checkpoint,
    load_team_checkpoint_for_training,
    promote_canonical_via_h2h,
    save_canonical_team_checkpoint,
    save_stage_checkpoint,
)
from mas_battle.networks import FollowerHybridActor, LeaderActor
from mas_battle.scripted import ScriptedLeaderPolicy
from mas_battle.self_play import (
    JointTeamPolicy,
    PFSPOpponentPool,
    compute_base_protocol_signature,
    compute_canonical_eval_signature,
    evaluate_canonical_team_score,
    evaluate_matchup,
)
from train import collect_on_policy_rollout, run_training


class V4LargeMapLeagueTests(unittest.TestCase):
    def test_40m_large_map_geometry_vantage_spread_small_arena_and_450_horizon(self):
        cfg = BattleConfig()
        self.assertEqual(OBS_VERSION, 4)
        self.assertEqual(cfg.arena_half, 20.0)
        self.assertEqual(cfg.max_steps, 450)
        self.assertEqual(cfg.vantage_min_count, 3)
        self.assertEqual(cfg.vantage_max_count, 6)
        self.assertEqual(cfg.vantage_radius, 2.2)
        self.assertEqual(cfg.vision_radius, 8.5)
        self.assertEqual(cfg.leader_vision_radius, 10.5)
        self.assertEqual(cfg.vantage_leader_vision_radius, 17.0)
        self.assertEqual(cfg.comm_radius, 8.0)
        self.assertEqual(cfg.vantage_leader_comm_radius, 16.0)

        # Spawn feasibility & wide separation across N=6, 10, 20 for BOTH symmetric=True and symmetric=False
        for n in (6, 10, 20):
            for sym in (True, False):
                env = BatchedTeamBattleEnv(num_followers=n, num_envs=4, config=cfg, device="cpu", auto_reset=False)
                env.reset(seed=100 + n, symmetric=sym)
                pen = env._compute_penetration(env.pos, env.alive)
                self.assertLessEqual(float(pen.max().item()), cfg.collision_tol)
                # Blue spawns on left half (x < -8), Red on right half (x > +8) on 40m map
                self.assertLess(float(env.pos[:, 0, 0, 0].max().item()), -12.0)
                self.assertGreater(float(env.pos[:, 1, 0, 0].min().item()), 12.0)
                counts = env.vantage_mask.sum(dim=-1).tolist()
                self.assertGreaterEqual(min(counts), 3)
                self.assertLessEqual(max(counts), 6)

        # Vantage points actually spread beyond old 6.5m cap on 40m map
        env_vp = BatchedTeamBattleEnv(num_followers=6, num_envs=24, config=cfg, device="cpu", auto_reset=False)
        env_vp.reset(seed=77, symmetric=True)
        valid_vp = env_vp.vantage_pos[env_vp.vantage_mask]
        self.assertGreater(float(valid_vp.abs().max().item()), 10.0)

        # P2-1 red-team counterexample: tight arena_half=7.5, r=2.2, K=6 succeeds via 15°-rotated hexagon fallback!
        hex_cfg = BattleConfig(
            arena_half=7.5, vantage_radius=2.2, vantage_min_count=6, vantage_max_count=6,
            attack_range=3.5, heal_range=4.0, vision_radius=7.0,
            leader_vision_radius=7.0, vantage_leader_vision_radius=10.0,
            comm_radius=6.0, vantage_leader_comm_radius=10.0,
        )
        hex_pts = deterministic_vantage_fallback_points(6, hex_cfg.arena_half, hex_cfg.vantage_radius)
        self.assertEqual(len(hex_pts), 6)

        # Small arena (arena_half=2.3, follower_radius=0.2): Alpha squad spawns with positive y centroid, Bravo negative
        small_cfg = BattleConfig(
            arena_half=2.3, leader_radius=0.3, follower_radius=0.2,
            vantage_min_count=1, vantage_max_count=1, vantage_radius=0.5,
            attack_range=1.5, heal_range=1.5, vision_radius=2.0,
            leader_vision_radius=2.0, vantage_leader_vision_radius=2.5,
            comm_radius=2.0, vantage_leader_comm_radius=2.5,
        )
        e_sm = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=small_cfg, device="cpu", auto_reset=False)
        e_sm.reset(seed=42, symmetric=True)
        sq0 = [i for i in range(1, 5) if int(e_sm.squads[i].item()) == 0]
        sq1 = [i for i in range(1, 5) if int(e_sm.squads[i].item()) == 1]
        self.assertGreater(float(e_sm.pos[:, 0, sq0, 1].mean().item()), 0.0)
        self.assertLess(float(e_sm.pos[:, 0, sq1, 1].mean().item()), 0.0)

        # 450-step multi-rollout continuation reaches timeout on 4th 128-step block (3*128=384 < 450 <= 512)
        cfg_to = BattleConfig(max_steps=450, attack_damage=0.0, hidden_dim=32, num_heads=4)
        env_to = BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg_to, device="cpu", auto_reset=False)
        env_to.reset(seed=91)
        tr_to = TeamMAPPOTrainer(cfg_to, device="cpu", ppo_epochs=1)
        opp_to = JointTeamPolicy.scripted("balanced", arena_half=cfg_to.arena_half)
        sl_to = ScriptedLeaderPolicy("balanced", arena_half=cfg_to.arena_half)
        ep_counts = []
        for _ in range(4):
            _, st_b = collect_on_policy_rollout(
                env_to, tr_to, opp_to, rollout_steps=128, leader_kind="scripted", scripted_leader=sl_to, reset_env=False
            )
            ep_counts.append(int(st_b["episodes"]))
        self.assertEqual(ep_counts, [0, 0, 0, 2])

        # Scripted active engagement on 40m x 40m across all 3 styles (deals real combat damage within 180 ticks)
        cfg_f = BattleConfig(max_steps=180, hidden_dim=32, num_heads=4)
        for style in ("balanced", "aggressive", "defensive"):
            res_f = evaluate_matchup(
                JointTeamPolicy.scripted(style, arena_half=cfg_f.arena_half),
                JointTeamPolicy.scripted("balanced", arena_half=cfg_f.arena_half),
                num_followers=6, num_games=2, cfg=cfg_f, device="cpu", seed=202, deterministic=True,
            )
            self.assertGreater(res_f["mean_damage_dealt"], 100.0, f"Style {style} stalled on 40m map")

    def test_persistent_league_pool_immutability_crash_safety_tamper_curation_and_gitignore(self):
        cfg = BattleConfig(hidden_dim=32, num_heads=4)
        f1 = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l1 = LeaderActor(hidden_dim=32)

        # Verify .gitignore does NOT ignore models/league_pool/*.pt or manifest.json!
        for rel in ("models/league_pool/gen0_main_abcdef012345.pt", "models/league_pool/manifest.json"):
            cp = subprocess.run(
                ["git", "check-ignore", "--no-index", rel],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(cp.returncode, 0, f"{rel} is still ignored by .gitignore!")

        with TemporaryDirectory() as tmp:
            pool_dir = Path(tmp) / "league_pool"
            # Path traversal entry_id rejected
            for bad_id in ("../evil", "a/b", ".hidden", "foo..bar"):
                with self.assertRaises(ValueError):
                    save_league_pool_entry(pool_dir, bad_id, f1, leader_actor=l1, leader_kind="learned")

            # Save gen0_main -> content-addressed filename <id>_<sha12>.pt
            rec1 = save_league_pool_entry(
                pool_dir, "gen0_main", f1, leader_actor=l1, leader_kind="learned",
                role="main_snapshot", generation=0, elo=1000.0, anchor_win_rate=0.9, score=0.95,
            )
            self.assertEqual(rec1["filename"], f"gen0_main_{rec1['sha256'][:12]}.pt")
            self.assertTrue((pool_dir / rec1["filename"]).is_file())

            # P0 crash test: re-enter SAME entry_id with new weights, crash right before manifest swap -> old manifest & old file stay intact!
            f2 = FollowerHybridActor(hidden_dim=32, num_heads=4)
            with torch.no_grad():
                f2.noop_head.bias.add_(1.23)
            with patch("mas_battle.league._atomic_write_json", side_effect=RuntimeError("simulated power loss")):
                with self.assertRaises(RuntimeError):
                    save_league_pool_entry(
                        pool_dir, "gen0_main", f2, leader_actor=l1, leader_kind="learned",
                        role="main_snapshot", generation=0, elo=1050.0,
                    )
            # Old manifest still loads cleanly with exact original hash A!
            loaded_after_crash = read_league_pool_entries(pool_dir)
            self.assertEqual(len(loaded_after_crash), 1)
            self.assertEqual(loaded_after_crash[0][0]["sha256"], rec1["sha256"])

            # Load into PFSP pool with zero CPU RNG side-effect and batch-atomic deduplication
            pfsp = PFSPOpponentPool(32, 4, max_snapshots=4, arena_half=cfg.arena_half)
            torch.manual_seed(777)
            rng_before = torch.get_rng_state().clone()
            loaded = load_league_pool_into_pfsp(pool_dir, pfsp, pin_loaded=True)
            self.assertEqual(len(loaded), 1)
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
            # Reloading same pool must NOT duplicate entry!
            load_league_pool_into_pfsp(pool_dir, pfsp, pin_loaded=True)
            self.assertEqual(sum(1 for e in pfsp.entries if not e.is_anchor), 1)

            # Tamper checkpoint byte -> batch-atomic loader raises ValueError WITHOUT mutating pfsp_clean or RNG!
            pfsp_clean = PFSPOpponentPool(32, 4, arena_half=cfg.arena_half)
            orig_bytes = (pool_dir / rec1["filename"]).read_bytes()
            (pool_dir / rec1["filename"]).write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
            with self.assertRaises(ValueError):
                load_league_pool_into_pfsp(pool_dir, pfsp_clean)
            self.assertEqual(len([e for e in pfsp_clean.entries if not e.is_anchor]), 0)
            (pool_dir / rec1["filename"]).write_bytes(orig_bytes)  # restore

            # Foreign file must NEVER be deleted by curate_league_pool; curate keeps 4 diverse Mains + 2 Exploiters
            foreign = pool_dir / "README_KEEP.txt"
            foreign.write_text("do not delete", encoding="utf-8")
            for idx in range(1, 6):
                fm = FollowerHybridActor(hidden_dim=32, num_heads=4)
                save_league_pool_entry(
                    pool_dir, f"gen{idx}_main", fm, leader_actor=l1, leader_kind="learned",
                    role="main_snapshot", generation=idx, elo=1000.0 + 25.0 * idx,
                )
            for idx in range(1, 4):
                fe = FollowerHybridActor(hidden_dim=32, num_heads=4)
                save_league_pool_entry(
                    pool_dir, f"gen{idx}_exploiter", fe, leader_actor=l1, leader_kind="learned",
                    role="exploiter", generation=idx, elo=1010.0 + 30.0 * idx,
                )
            cur = curate_league_pool(pool_dir, max_entries=6, max_exploiters=2)
            self.assertEqual(len(cur["kept"]), 6)
            self.assertIn("gen0_main", cur["kept"])      # earliest preserved
            self.assertIn("gen5_main", cur["kept"])      # latest preserved
            self.assertTrue(foreign.is_file())           # foreign untouched
            # All kept manifest files exist and pass strict verification
            self.assertEqual(len(read_league_pool_entries(pool_dir)), 6)

    def test_v3_rejection_dual_axis_zero_inversion_cas_h2h_and_exploiter_exposure(self):
        cfg = BattleConfig(max_steps=40, hidden_dim=32, num_heads=4)
        f32 = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l32 = LeaderActor(hidden_dim=32)

        # 1) Frozen v3 checkpoint fixture strictly rejected by all v4 loaders and protected by default H2H promotion
        with TemporaryDirectory() as tmp:
            p_v3 = Path(tmp) / "frozen_v3.pt"
            torch.save(
                {
                    "algorithm": "TEAM_MAPPO",
                    "obs_version": 3,
                    "obs_layout": "v3_2d_hier_et_gossip_ptr_vantage_fov_collision",
                    "leader_kind": "learned",
                    "leader_style": "balanced",
                    "follower": {},
                    "leader": {},
                },
                p_v3,
            )
            v3_bytes = p_v3.read_bytes()
            with self.assertRaises(CheckpointSchemaMismatchError):
                _read_team_checkpoint(str(p_v3))
            with self.assertRaises(CheckpointSchemaMismatchError):
                JointTeamPolicy.from_checkpoint(str(p_v3), device="cpu")
            r_h2h_prot = promote_canonical_via_h2h(
                str(p_v3), f32, leader_actor=l32, leader_kind="learned", cfg=cfg,
                scales=(6,), games_per_anchor=2, h2h_games_per_scale=2, device="cpu",
                score=1.5, eval_signature="sig_v4", allow_schema_upgrade=False,
            )
            self.assertFalse(r_h2h_prot["updated"])
            self.assertEqual(r_h2h_prot["reason"], "schema_version_mismatch")
            self.assertEqual(p_v3.read_bytes(), v3_bytes)

            # 2) P0 CAS concurrency test: incumbent changes while H2H runs -> refuses stale overwrite!
            p_cas = Path(tmp) / "cas_canon.pt"
            f_inc = FollowerHybridActor(hidden_dim=32, num_heads=4)
            f_b = FollowerHybridActor(hidden_dim=32, num_heads=4)
            with torch.no_grad():
                f_b.noop_head.bias.add_(2.5)
            save_canonical_team_checkpoint(str(p_cas), f_inc, leader_actor=l32, leader_kind="learned", score=1.0, eval_signature="s1")

            # Simulate concurrent writer B replacing p_cas during evaluate_matchup
            real_eval = mappo_mod.promote_canonical_via_h2h
            switched = {"n": 0}
            from mas_battle import self_play as sp_mod

            def _mock_matchup(*args, **kwargs):
                if switched["n"] == 0:
                    switched["n"] += 1
                    save_stage_checkpoint(str(p_cas), f_b, leader_actor=l32, leader_kind="learned", score=2.0, eval_signature="s2")
                return {
                    "win_rate": 0.9, "score_rate": 0.9, "ko_win_rate": 0.8, "mean_hp_margin": 0.5,
                    "mean_comm_attempt_rate": 0.2, "mean_cmd_coverage": 0.9, "replay_frames": [],
                }

            with patch.object(sp_mod, "evaluate_matchup", side_effect=_mock_matchup):
                res_cas = promote_canonical_via_h2h(
                    str(p_cas), f32, leader_actor=l32, leader_kind="learned", cfg=cfg,
                    scales=(6,), games_per_anchor=2, h2h_games_per_scale=2, device="cpu",
                    score=1.8, eval_signature="s3", max_cas_retries=1,
                )
            self.assertFalse(res_cas["updated"])
            self.assertEqual(res_cas["reason"], "concurrent_incumbent_changed")

            # 3) P1-1 Zero ranking inversion (astra counterexample: 33W 15D disqualified vs 34W 14L qualified league=0)
            def _eval_with_rates(a_wr: float, a_sr: float, l_sr: float):
                calls = {"i": 0}

                def _fake_m(*args, **kwargs):
                    calls["i"] += 1
                    if calls["i"] <= 3:
                        return {
                            "win_rate": a_wr, "score_rate": a_sr, "mean_hp_margin": 0.0,
                            "mean_comm_attempt_rate": 0.1, "mean_cmd_coverage": 0.9, "replay_frames": [],
                        }
                    return {
                        "win_rate": l_sr, "score_rate": l_sr, "mean_hp_margin": 0.0,
                        "mean_comm_attempt_rate": 0.1, "mean_cmd_coverage": 0.9, "replay_frames": [],
                    }

                pol = JointTeamPolicy.scripted("balanced", arena_half=cfg.arena_half)
                with patch.object(sp_mod, "evaluate_matchup", side_effect=_fake_m):
                    return evaluate_canonical_team_score(
                        pol, cfg=cfg, scales=(6,), games_per_anchor=2, device="cpu",
                        league_opponents=[("opp0", "hash0", pol)], league_games_per_opp=2, anchor_floor=0.70,
                    )

            ev_a = _eval_with_rates(33.0 / 48.0, (33.0 + 7.5) / 48.0, 1.0)
            ev_b = _eval_with_rates(34.0 / 48.0, 34.0 / 48.0, 0.0)
            self.assertFalse(ev_a["qualified"])
            self.assertTrue(ev_b["qualified"])
            self.assertGreater(ev_b["score"], ev_a["score"])
            self.assertNotEqual(ev_a["base_protocol_signature"], ev_a["eval_signature"])

        # 4) Role-aware PFSP pool retention + guaranteed min_exploiter_prob exposure
        pool = PFSPOpponentPool(32, 4, max_snapshots=4, anchor_prob=0.20, seed=11, arena_half=cfg.arena_half)
        for i in range(6):
            fi = FollowerHybridActor(hidden_dim=32, num_heads=4)
            pool.add_snapshot(f"m{i}", fi, leader_actor=l32, leader_kind="learned", role="main_snapshot", generation=i, pinned=(i == 0))
        fe = FollowerHybridActor(hidden_dim=32, num_heads=4)
        pool.add_snapshot("exp1", fe, leader_actor=l32, leader_kind="learned", role="exploiter", generation=1, pinned=True)
        ids = {e.policy_id for e in pool.entries}
        self.assertIn("m0", ids)    # pinned earliest main never evicted
        self.assertIn("exp1", ids)  # pinned exploiter never evicted

        rng = np.random.default_rng(99)
        exp_draws = sum(
            1 for _ in range(400)
            if pool.sample_entry_readonly(pool.entries, rng, min_exploiter_prob=0.35).role == "exploiter"
        )
        self.assertGreater(exp_draws / 400.0, 0.30)

    def test_stage4_end_to_end_smoke_and_scripted_init_rejected(self):
        cfg = BattleConfig(max_steps=40, hidden_dim=32, num_heads=4)
        with TemporaryDirectory() as tmp:
            tp = Path(tmp)
            # Stage 4 rejects scripted-leader init_checkpoint cleanly
            p_scr = tp / "scr.pt"
            save_stage_checkpoint(str(p_scr), FollowerHybridActor(32, 4), leader_kind="scripted", score=0.5, eval_signature="s")
            with self.assertRaises(ValueError):
                run_training(
                    stage="4", scales=(6,), num_envs=2, rollout_steps=8,
                    init_checkpoint=str(p_scr), device="cpu", cfg=cfg,
                    out_dir=str(tp / "bad_s4"), canonical_path=str(tp / "bad_c.pt"),
                )

            # Full 4-stage smoke run (Stage 1->2->3->4, 1 league generation + pool_dir + H2H promotion)
            pool_dir = tp / "league_pool"
            canon_path = tp / "models" / "best_team_mappo.pt"
            out_dir = tp / "run"
            summary = run_training(
                stage="all",
                scales=(6,),
                num_envs=2,
                rollout_steps=8,
                stage1_bc_steps=4,
                stage1_bc_blocks_per_scale=1,
                stage1_critic_warmup_iters=1,
                stage1_iters=2,
                stage2_iters=2,
                stage3_iters=2,
                stage3_bc_steps=4,
                stage3_bc_blocks_per_scale=1,
                stage3_critic_warmup_iters=1,
                league_generations=1,
                exploiter_iters=2,
                exploiter_critic_warmup_iters=1,
                league_main_iters=2,
                league_eval_games=2,
                h2h_promotion_games=2,
                eval_interval=2,
                eval_games_per_anchor=2,
                pool_dir=str(pool_dir),
                seed=19,
                device="cpu",
                out_dir=str(out_dir),
                canonical_path=str(canon_path),
                cfg=cfg,
            )
            self.assertIsNotNone(summary["stage4_league"])
            self.assertEqual(len(summary["stage4_league"]["generations"]), 1)
            self.assertTrue((out_dir / "stage4_model.pt").is_file())
            self.assertTrue(canon_path.is_file())
            self.assertGreaterEqual(len(read_league_pool_entries(pool_dir)), 1)


if __name__ == "__main__":
    unittest.main()
