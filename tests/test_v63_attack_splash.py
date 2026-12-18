"""Unit & invariant tests for v6.3 enemy-only attack splash damage, anti-clump scripted spacing,
dispersion telemetry, splash burst visualization, and protocol signature isolation."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mas_battle.config import (
    BattleConfig,
    OBS_VERSION,
    ROLE_ATTACKER,
    canonical_best_model_path,
)
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.mappo import _read_team_checkpoint, save_canonical_team_checkpoint
from mas_battle.scripted import ScriptedFollowerPolicy
from mas_battle.self_play import (
    JointTeamPolicy,
    PFSPOpponentPool,
    _policy_weight_digest_short,
    compute_base_protocol_signature,
    compute_canonical_eval_signature,
    evaluate_matchup,
)
from mas_battle.visualize import _draw_arena_frame, render_battle_keyframes


class V63AttackSplashTests(unittest.TestCase):
    def test_config_defaults_validation_and_signature_isolation(self):
        cfg = BattleConfig()
        self.assertEqual(OBS_VERSION, 6)
        self.assertEqual(cfg.attack_splash_radius, 2.5)
        self.assertEqual(cfg.attack_splash_ratio, 1.00)

        # Validation rejects negative, >1 ratio, bool, NaN, inf, and float32 overflow
        for bad_r in (-0.01, float("nan"), float("inf"), True, 1e308, 1e39):
            with self.assertRaises(ValueError):
                BattleConfig(attack_splash_radius=bad_r)
        for bad_rat in (-0.01, 1.01, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                BattleConfig(attack_splash_ratio=bad_rat)

        # -0.0 canonicalizes cleanly and distinct splash settings yield distinct signatures
        cfg_p0 = BattleConfig(attack_splash_radius=0.0, attack_splash_ratio=0.0)
        cfg_n0 = BattleConfig(attack_splash_radius=-0.0, attack_splash_ratio=-0.0)
        self.assertEqual(cfg_p0.to_signature_dict(), cfg_n0.to_signature_dict())
        sig_splash = compute_base_protocol_signature(cfg, scales=("6:2", "20:4@40:900"), games_per_anchor=4, seed=2000)
        sig_nosplash = compute_base_protocol_signature(cfg_p0, scales=("6:2", "20:4@40:900"), games_per_anchor=4, seed=2000)
        self.assertNotEqual(sig_splash, sig_nosplash)

    def test_exact_enemy_only_splash_radius_boundary_stacking_and_corpse_exclusion(self):
        # Exact 100% default splash verification: 2 attackers * 18.0 = 36.0 on BOTH primary u=1 and neighbor u=2
        cfg = BattleConfig(attack_damage=18.0, attack_splash_radius=2.5, attack_splash_ratio=1.00, ideal_broadcast=True)
        env = BatchedTeamBattleEnv(num_followers=6, num_squads=2, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=7, symmetric=False)
        atks = [i for i in range(1, 7) if int(env.roles[i].item()) == ROLE_ATTACKER]
        self.assertGreaterEqual(len(atks), 2)
        a0, a1 = atks[0], atks[1]

        # Park everyone far away first
        for u in range(7):
            env.pos[0, 0, u] = torch.tensor([-18.0 + 1.2 * u, 16.0])
            env.pos[0, 1, u] = torch.tensor([18.0 - 1.2 * u, -16.0])

        # Place two Blue attackers within 3.5m of Red primary target (u=1 at (0, 0))
        env.pos[0, 0, a0] = torch.tensor([-2.0, 0.0])
        env.pos[0, 0, a1] = torch.tensor([-2.0, 1.2])
        # Friendly unit right next to Red primary target (1.0m away) -> MUST take ZERO friendly-fire splash!
        ally_near = [i for i in range(1, 7) if i not in (a0, a1)][0]
        env.pos[0, 0, ally_near] = torch.tensor([0.0, 1.0])

        # Red targets:
        # u=1 primary at (0.0, 0.0)
        # u=2 alive neighbor at (2.49, 0.0) -> INSIDE 2.5m splash!
        # u=3 alive neighbor at (2.51, 0.0) -> OUTSIDE 2.5m splash!
        # u=4 DEAD corpse at (1.0, 0.0) -> MUST take ZERO splash!
        env.pos[0, 1, 1] = torch.tensor([0.0, 0.0])
        env.pos[0, 1, 2] = torch.tensor([2.49, 0.0])
        env.pos[0, 1, 3] = torch.tensor([2.51, 0.0])
        env.pos[0, 1, 4] = torch.tensor([1.0, 0.0])
        env.alive[0, 1, 4] = False
        env.hp[0, 1, 4] = 0.0

        hp_before_b = env.hp[0, 0].clone()
        hp_before_r = env.hp[0, 1].clone()
        obs = env.get_observations()

        # Find exact skill slot for Red u=1 on both Blue attackers a0 and a1
        sk = torch.zeros(1, 2, 6, dtype=torch.long)
        for atk_u in (a0, a1):
            cands = obs["skill_cand_ids"][0, 0, atk_u - 1].tolist()
            self.assertIn(1, cands)
            sk[0, 0, atk_u - 1] = cands.index(1) + 1

        _, _, _, info = env.step(
            torch.zeros(1, 2, 6, 2),
            torch.zeros(1, 2, 6),
            sk,
            torch.zeros(1, 2, 2),
            torch.zeros(1, 2, 2, 2),
        )
        # Primary target u=1: 2 * 18.0 = 36.0 (NEVER double-splashed by itself!)
        self.assertAlmostEqual(float((hp_before_r[1] - env.hp[0, 1, 1]).item()), 36.0, places=5)
        # Alive neighbor u=2 at 2.49m: 2 * 18.0 = 36.0 full AoE splash damage!
        self.assertAlmostEqual(float((hp_before_r[2] - env.hp[0, 1, 2]).item()), 36.0, places=5)
        # Alive neighbor u=3 at 2.51m: 0.0 damage!
        self.assertAlmostEqual(float((hp_before_r[3] - env.hp[0, 1, 3]).item()), 0.0, places=5)
        # Dead corpse u=4 at 1.0m: stays 0.0!
        self.assertEqual(float(env.hp[0, 1, 4].item()), 0.0)
        # Nearby Blue ally at 1.0m from primary target: ZERO friendly fire!
        self.assertAlmostEqual(float((hp_before_b[ally_near] - env.hp[0, 0, ally_near]).item()), 0.0, places=5)
        # Telemetry exactness: damage_dealt = 36 + 36 = 72, splash_damage_dealt = 36
        self.assertAlmostEqual(float(info["damage_dealt"][0, 0].item()), 72.0, places=5)
        self.assertAlmostEqual(float(info["splash_damage_dealt"][0, 0].item()), 36.0, places=5)
        self.assertAlmostEqual(float(info["damage_dealt"][0, 1].item()), 0.0, places=5)
        self.assertAlmostEqual(float(info["splash_damage_dealt"][0, 1].item()), 0.0, places=5)

        # Snapshot captures exact splash epicenter on Red u=1, and visualize renders the burst ring
        snap = env.snapshot_frame(0)
        self.assertTrue(bool(snap["last_hit_mask"][1, 1]))
        self.assertFalse(bool(snap["last_hit_mask"][1, 2]))
        fig, ax = plt.subplots(figsize=(4, 4))
        _draw_arena_frame(ax, snap, show_legend=False)
        splash_patches = [p for p in ax.patches if hasattr(p, "get_radius") and abs(float(p.get_radius()) - 2.5) < 1e-4]
        plt.close(fig)
        self.assertEqual(len(splash_patches), 1)

        # Disabling splash (ratio=0) produces 0 splash damage and 0 splash patches
        snap_off = dict(snap, attack_splash_ratio=0.0)
        fig2, ax2 = plt.subplots(figsize=(4, 4))
        _draw_arena_frame(ax2, snap_off, show_legend=False)
        splash_patches_off = [p for p in ax2.patches if hasattr(p, "get_radius") and abs(float(p.get_radius()) - 2.5) < 1e-4]
        plt.close(fig2)
        self.assertEqual(len(splash_patches_off), 0)

    def test_c2_mirror_equivariance_with_splash_and_scripted_anticlump_behavior(self):
        cfg = BattleConfig(attack_splash_radius=2.5, attack_splash_ratio=1.00)
        env = BatchedTeamBattleEnv(num_followers=6, num_squads=2, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        obs = env.reset(seed=101, symmetric=True)
        pol = JointTeamPolicy.scripted("aggressive", arena_half=cfg.arena_half)

        # Run 35 steps of symmetric scripted vs scripted under splash: exact C_2 symmetry MUST hold!
        total_splash_b = 0.0
        for _ in range(35):
            a0 = pol.act(obs, team=0, deterministic=True)
            a1 = pol.act(obs, team=1, deterministic=True)
            self.assertTrue(torch.allclose(a0["follower_move"], a1["follower_move"], atol=1e-5))
            self.assertTrue(torch.equal(a0["follower_skill"], a1["follower_skill"]))
            obs, rew, _, info = env.step(
                torch.stack([a0["follower_move"], a1["follower_move"]], dim=1),
                torch.stack([a0["follower_theta"], a1["follower_theta"]], dim=1),
                torch.stack([a0["follower_skill"], a1["follower_skill"]], dim=1),
                torch.stack([a0["leader_move"], a1["leader_move"]], dim=1),
                torch.stack([a0["leader_wp"], a1["leader_wp"]], dim=1),
            )
            self.assertTrue(torch.allclose(rew[:, 0], rew[:, 1], atol=1e-5))
            self.assertTrue(torch.allclose(info["splash_damage_dealt"][:, 0], info["splash_damage_dealt"][:, 1], atol=1e-5))
            self.assertTrue(torch.allclose(info["follower_nn_dist"][:, 0], info["follower_nn_dist"][:, 1], atol=1e-5))
            self.assertTrue(torch.allclose(info["follower_clump_rate"][:, 0], info["follower_clump_rate"][:, 1], atol=1e-5))
            total_splash_b += float(info["splash_damage_dealt"][:, 0].sum().item())

        # Verify ScriptedFollowerPolicy prefers a clustered enemy over an identical isolated enemy
        env_t = BatchedTeamBattleEnv(num_followers=6, num_squads=2, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env_t.reset(seed=55, symmetric=False)
        for u in range(7):
            env_t.pos[0, 0, u] = torch.tensor([-18.0 + 1.2 * u, 16.0])
            env_t.pos[0, 1, u] = torch.tensor([18.0 - 1.2 * u, -16.0])
        atk_u = [i for i in range(1, 7) if int(env_t.roles[i].item()) == ROLE_ATTACKER][0]
        env_t.pos[0, 0, atk_u] = torch.tensor([0.0, 0.0])
        # Isolated Red attacker at (-2.5, 0.0) vs 3-enemy Red cluster around (+2.5, 0.0) (same role/HP/distance!)
        red_atks = [i for i in range(1, 7) if int(env_t.roles[i].item()) == ROLE_ATTACKER]
        iso_e, cl0, cl1, cl2 = red_atks[0], red_atks[1], red_atks[2], red_atks[3]
        env_t.pos[0, 1, iso_e] = torch.tensor([-2.5, 0.0])
        env_t.pos[0, 1, cl0] = torch.tensor([2.5, 0.0])
        env_t.pos[0, 1, cl1] = torch.tensor([3.8, 0.5])   # 1.39m from cl0 -> inside 2.5m splash!
        env_t.pos[0, 1, cl2] = torch.tensor([3.8, -0.5])  # 1.39m from cl0 -> inside 2.5m splash!
        env_t.bel_ally_tick.fill_(-1)
        env_t.bel_enemy_tick.fill_(-1)
        env_t._refresh_direct_beliefs()
        obs_t = env_t.get_observations()
        sf = ScriptedFollowerPolicy("balanced", arena_half=cfg.arena_half)
        _, _, sk_out = sf.act(obs_t, team=0)
        chosen_slot = int(sk_out[0, atk_u - 1].item())
        self.assertGreater(chosen_slot, 0)
        chosen_id = int(obs_t["skill_cand_ids"][0, 0, atk_u - 1, chosen_slot - 1].item())
        self.assertIn(chosen_id, (cl0, cl1, cl2))

    def test_evaluate_matchup_splash_telemetry_and_v62_warmstart_isolation(self):
        cfg = BattleConfig(max_steps=80)
        pol = JointTeamPolicy.scripted("aggressive", arena_half=cfg.arena_half)
        res = evaluate_matchup(pol, pol, num_followers=6, num_squads=2, num_games=4, cfg=cfg, device="cpu", seed=77, record_replay_first=True)
        self.assertIn("mean_splash_damage_dealt", res)
        self.assertIn("splash_damage_share", res)
        self.assertIn("mean_follower_nn_dist", res)
        self.assertIn("mean_follower_clump_rate", res)
        self.assertGreater(res["mean_follower_nn_dist"], 0.0)
        self.assertGreaterEqual(res["mean_follower_clump_rate"], 0.0)
        self.assertLessEqual(res["mean_follower_clump_rate"], 1.0)
        with tempfile.TemporaryDirectory() as td:
            kf = Path(td) / "splash_kf.png"
            render_battle_keyframes(res["replay_frames"], kf)
            self.assertTrue(kf.is_file() and kf.stat().st_size > 1024)

        # Committed v6.2 checkpoint loads cleanly for warm-start and is protected from silent overwrite
        canon_src = Path(canonical_best_model_path())
        if canon_src.is_file():
            learned = JointTeamPolicy.from_checkpoint(str(canon_src), device="cpu")
            self.assertEqual(learned.leader_kind, "learned")
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / "best_team_mappo.pt"
                shutil.copy2(canon_src, dst)
                orig_bytes = dst.read_bytes()
                raw_ckpt = _read_team_checkpoint(str(canon_src), map_location="cpu")
                v63_sig = compute_canonical_eval_signature(
                    BattleConfig(), scales=("6:2", "12:3", "20:4@40:900"), games_per_anchor=8, seed=2000
                )
                if raw_ckpt.get("eval_signature") != v63_sig:
                    r_save = save_canonical_team_checkpoint(
                        str(dst),
                        learned.follower_actor,
                        leader_actor=learned.leader_actor,
                        leader_kind="learned",
                        leader_style="balanced",
                        score=9.9,
                        eval_signature=v63_sig,
                        base_protocol_signature=compute_base_protocol_signature(
                            BattleConfig(), scales=("6:2", "12:3", "20:4@40:900"), games_per_anchor=8, seed=2000
                        ),
                        metrics={"anchor_win_rate": 1.0},
                        max_cache_age=int(raw_ckpt["max_cache_age"]),
                        min_adaptive_ttl=float(raw_ckpt["min_adaptive_ttl"]),
                        scripted_leader_ttl=float(raw_ckpt["scripted_leader_ttl"]),
                    )
                    self.assertFalse(r_save["updated"])
                    self.assertEqual(r_save["reason"], "eval_signature_mismatch")
                    self.assertEqual(dst.read_bytes(), orig_bytes)

    def test_step3_audit_regressions_pfsp_forwarding_f32_overflow_numpy_and_digest(self):
        # P1-1: PFSPOpponentPool forwards custom attack_splash_radius / ratio to scripted anchors
        pool = PFSPOpponentPool(32, 4, attack_splash_radius=1.5, attack_splash_ratio=0.0)
        anchor_entry = [e for e in pool.entries if e.follower_kind == "scripted"][0]
        mat = pool.materialize(anchor_entry, device="cpu", arena_half=40.0)
        self.assertEqual(mat.scripted_follower.arena_half, 40.0)
        self.assertEqual(mat.scripted_follower.attack_splash_radius, 1.5)
        self.assertEqual(mat.scripted_follower.attack_splash_ratio, 0.0)
        for bad_r in (-0.1, float("nan"), float("inf"), True, 1e39, 1e308):
            with self.assertRaises(ValueError):
                PFSPOpponentPool(32, 4, attack_splash_radius=bad_r)

        # P1-2: ScriptedFollowerPolicy accepts numpy float scalars & rejects float32 overflow / NaN / bool
        sf_np = ScriptedFollowerPolicy("balanced", attack_splash_radius=np.float32(2.5), attack_splash_ratio=np.float64(0.5))
        self.assertAlmostEqual(sf_np.attack_splash_radius, 2.5, places=5)
        self.assertAlmostEqual(sf_np.attack_splash_ratio, 0.5, places=5)
        for bad_r in (-0.1, float("nan"), float("inf"), True, np.bool_(True), 1e39, 1e308):
            with self.assertRaises(ValueError):
                ScriptedFollowerPolicy("balanced", attack_splash_radius=bad_r)
        for bad_rat in (-0.1, 1.1, float("nan"), float("inf"), True, np.bool_(True)):
            with self.assertRaises(ValueError):
                ScriptedFollowerPolicy("balanced", attack_splash_ratio=bad_rat)

        # P2-1: _policy_weight_digest_short distinguishes splash-on vs splash-off scripted policies
        p_on = JointTeamPolicy.scripted("balanced", attack_splash_radius=2.5, attack_splash_ratio=1.0)
        p_off = JointTeamPolicy.scripted("balanced", attack_splash_radius=0.0, attack_splash_ratio=0.0)
        self.assertNotEqual(_policy_weight_digest_short(p_on), _policy_weight_digest_short(p_off))

        # Verify normalized anti-clump separation genuinely widens follower nearest-neighbor spacing
        cfg_sep = BattleConfig(max_steps=120)
        res_on = evaluate_matchup(p_on, p_off, num_followers=12, num_squads=3, num_games=4, cfg=cfg_sep, device="cpu", seed=91)
        res_off = evaluate_matchup(p_off, p_off, num_followers=12, num_squads=3, num_games=4, cfg=cfg_sep, device="cpu", seed=91)
        self.assertGreater(res_on["mean_follower_nn_dist"], res_off["mean_follower_nn_dist"] + 0.12)
        self.assertGreater(res_on["win_rate"], res_off["win_rate"])


if __name__ == "__main__":
    unittest.main()
