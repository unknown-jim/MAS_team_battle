"""Tests for v6.1 multi-map curriculum (ScenarioSpec, per-map opponent materialization,
cmd_disconnect_penalty invariants, signature backward compatibility, and multi-map Stage 3/4 warm-start).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from mas_battle.config import (
    BattleConfig,
    ScenarioSpec,
    canonical_best_model_path,
    normalize_scenario_specs,
    parse_scenario_spec,
)
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.mappo import _read_team_checkpoint, promote_canonical_via_h2h
from mas_battle.self_play import (
    JointTeamPolicy,
    PFSPOpponentPool,
    compute_base_protocol_signature,
    evaluate_canonical_team_score,
)
from train import run_training


class V61MultimapCurriculumTests(unittest.TestCase):
    def test_scenario_spec_parsing_validation_and_keys(self):
        cfg = BattleConfig(arena_half=20.0, max_steps=450)
        sc_legacy = parse_scenario_spec("6:2", base_cfg=cfg)
        self.assertEqual(sc_legacy, ScenarioSpec(6, 2, 20.0, 450))
        self.assertEqual(sc_legacy.key(base_arena_half=20.0, base_max_steps=450), "6x2")

        sc_auto_steps = parse_scenario_spec("20:4@40", base_cfg=cfg)
        self.assertEqual(sc_auto_steps, ScenarioSpec(20, 4, 40.0, 900))
        self.assertEqual(sc_auto_steps.key(base_arena_half=20.0, base_max_steps=450), "20x4@40m900")

        sc_explicit = parse_scenario_spec("20:4@40:720", base_cfg=cfg)
        self.assertEqual(sc_explicit, ScenarioSpec(20, 4, 40.0, 720))
        self.assertEqual(sc_explicit.key(base_arena_half=20.0, base_max_steps=450), "20x4@40m720")

        sc_tuple = parse_scenario_spec((12, 3, 40.0, 900), base_cfg=cfg)
        self.assertEqual(sc_tuple, ScenarioSpec(12, 3, 40.0, 900))

        norm = normalize_scenario_specs(["6:2", "12:3", "20:4@40"], base_cfg=cfg)
        self.assertEqual(len(norm), 3)
        self.assertEqual(norm[2].arena_half, 40.0)
        self.assertEqual(norm[2].max_steps, 900)

        # Reject duplicates, invalid map geometry, bad suffixes, float overflow
        for bad in (
            ["6:2", (6, 2, 20.0, 450)],
            ["6:2@1.0"],
            ["6:2@40:0"],
            ["6:2@40:abc"],
            ["6:2@nan"],
            ["6:2@1e308"],
            ["4:3@40"],
        ):
            with self.assertRaises(ValueError):
                normalize_scenario_specs(bad, base_cfg=cfg)

        # Near-equal arena_half must produce strictly distinct lossless keys & distinct signatures (no :g or 1e-9 collision!)
        sc_a, sc_b = normalize_scenario_specs(["6:2@40.000001:900", "6:2@40.000002:900"], base_cfg=cfg)
        self.assertNotEqual(sc_a.key(base_arena_half=20.0, base_max_steps=450), sc_b.key(base_arena_half=20.0, base_max_steps=450))
        sc_base, sc_eps = normalize_scenario_specs(["6:2@20:450", "6:2@20.0000000005:450"], base_cfg=cfg)
        self.assertEqual(sc_base.key(base_arena_half=20.0, base_max_steps=450), "6x2")
        self.assertNotEqual(sc_eps.key(base_arena_half=20.0, base_max_steps=450), "6x2")
        sig_exact = compute_base_protocol_signature(cfg, scales=("6:2",), games_per_anchor=2, seed=2000)
        sig_eps = compute_base_protocol_signature(cfg, scales=("6:2@20.0000000005:450",), games_per_anchor=2, seed=2000)
        self.assertNotEqual(sig_exact, sig_eps)

    def test_protocol_signature_backward_compat_and_multimap_isolation(self):
        cfg_default = BattleConfig()
        # 1) Legacy v6.0/v6.1/v6.2 signatures remain distinct from current defaults,
        #    and current multi-map signature is deterministic and matches committed canonical checkpoints.
        cur_40m_sig = compute_base_protocol_signature(
            cfg_default, scales=((6, 2), (12, 3)), games_per_anchor=8, seed=2000
        )
        cur_mm_sig = compute_base_protocol_signature(
            cfg_default, scales=("6:2", "12:3", "20:4@40:900"), games_per_anchor=8, seed=2000
        )
        self.assertNotEqual(cur_40m_sig, cur_mm_sig)
        self.assertNotEqual(cur_mm_sig, "battle_v1:33fb67f01a7c581a:NM=6x2-12x3-20x4@40m900:g=8:s=2000")
        canon_path = Path(canonical_best_model_path())
        if canon_path.is_file():
            ckpt = _read_team_checkpoint(str(canon_path), map_location="cpu")
            saved_base_sig = str(ckpt.get("base_protocol_signature") or "")
            if saved_base_sig:
                self.assertIn(
                    saved_base_sig,
                    {
                        "battle_v1:1875b18448c2818e:NM=6x2-12x3:g=8:s=2000",
                        "battle_v1:33fb67f01a7c581a:NM=6x2-12x3-20x4@40m900:g=8:s=2000",
                        "battle_v1:de70b010ce3cec0d:NM=6x2-12x3-20x4@40m900:g=8:s=2000",
                        cur_40m_sig,
                        cur_mm_sig,
                    },
                )

        # 2) Multi-map scenarios produce distinct signatures from single-map and from differing max_steps
        sig_40 = compute_base_protocol_signature(cfg_default, scales=("6:2", "20:4"), games_per_anchor=4, seed=2000)
        sig_mix_900 = compute_base_protocol_signature(cfg_default, scales=("6:2", "20:4@40:900"), games_per_anchor=4, seed=2000)
        sig_mix_600 = compute_base_protocol_signature(cfg_default, scales=("6:2", "20:4@40:600"), games_per_anchor=4, seed=2000)
        self.assertNotEqual(sig_40, sig_mix_900)
        self.assertNotEqual(sig_mix_900, sig_mix_600)
        self.assertIn("20x4@40m900", sig_mix_900)

        # 3) Non-zero cmd_disconnect_penalty distinguishes config signature; 0.0 matches default bit-for-bit
        cfg_disc = BattleConfig(cmd_disconnect_penalty=0.004)
        self.assertNotEqual(cfg_default.to_signature_dict(), cfg_disc.to_signature_dict())
        self.assertEqual(cfg_default.to_signature_dict(), BattleConfig(cmd_disconnect_penalty=0.0).to_signature_dict())

    def test_cmd_disconnect_penalty_exact_formula_ideal_zero_and_c2_symmetry(self):
        # 1) Default 0.0 -> r_disc strictly zero
        cfg0 = BattleConfig(arena_half=40.0, max_steps=100, cmd_disconnect_penalty=0.0)
        env0 = BatchedTeamBattleEnv(num_followers=8, num_squads=4, num_envs=2, config=cfg0, device="cpu", auto_reset=False)
        env0.reset(seed=77, symmetric=True)

        # 2) Non-zero penalty on 80m map with intentionally disconnected far followers
        w = 0.005
        cfg_p = BattleConfig(arena_half=40.0, max_steps=100, cmd_disconnect_penalty=w)
        env_p = BatchedTeamBattleEnv(num_followers=8, num_squads=4, num_envs=2, config=cfg_p, device="cpu", auto_reset=False)
        env_p.reset(seed=77, symmetric=True)
        # Move half of followers far outside 8m comm radius in exact C_2 symmetry
        env_p.pos[:, 0, 5:, 0] = 25.0
        env_p.pos[:, 1, 5:, 0] = -25.0
        env0.pos.copy_(env_p.pos)

        z_fm = torch.zeros(2, 2, 8, 2)
        z_ft = torch.ones(2, 2, 8)
        z_fs = torch.zeros(2, 2, 8, dtype=torch.long)
        z_lm = torch.zeros(2, 2, 2)
        z_lw = torch.zeros(2, 2, 4, 2)

        _, rew0, _, info0 = env0.step(z_fm, z_ft, z_fs, z_lm, z_lw)
        _, rewp, _, infop = env_p.step(z_fm, z_ft, z_fs, z_lm, z_lw)

        self.assertTrue(torch.equal(info0["r_disc"], torch.zeros_like(info0["r_disc"])))
        # Half of followers disconnected -> cmd_coverage < 1 -> r_disc strictly negative and exact!
        cov = infop["cmd_coverage"]
        self.assertTrue((cov < 1.0).all().item())
        expected_disc = -w * (1.0 - cov)
        self.assertTrue(torch.allclose(infop["r_disc"], expected_disc, atol=1e-6))
        self.assertTrue(torch.allclose(rewp - rew0, expected_disc, atol=1e-6))
        # Exact C_2 symmetry between team 0 and team 1
        self.assertTrue(torch.allclose(infop["r_disc"][:, 0], infop["r_disc"][:, 1], atol=1e-6))

        # 3) Ideal broadcast forces r_disc == 0.0 even if cmd_disconnect_penalty > 0
        cfg_id = BattleConfig(arena_half=40.0, max_steps=100, ideal_broadcast=True, cmd_disconnect_penalty=w)
        env_id = BatchedTeamBattleEnv(num_followers=8, num_squads=4, num_envs=2, config=cfg_id, device="cpu", auto_reset=False)
        env_id.reset(seed=77, symmetric=True)
        _, _, _, info_id = env_id.step(z_fm, z_ft, z_fs, z_lm, z_lw)
        self.assertTrue(torch.equal(info_id["r_disc"], torch.zeros_like(info_id["r_disc"])))

    def test_pool_materialize_and_policy_for_arena_half(self):
        pool = PFSPOpponentPool(hidden_dim=64, num_heads=4, arena_half=20.0)
        anchor = pool.entries[0]
        p20 = pool.materialize(anchor, device="cpu", arena_half=20.0)
        p40 = pool.materialize(anchor, device="cpu", arena_half=40.0)
        self.assertEqual(p20.scripted_leader.arena_half, 20.0)
        self.assertEqual(p20.scripted_follower.arena_half, 20.0)
        self.assertEqual(p40.scripted_leader.arena_half, 40.0)
        self.assertEqual(p40.scripted_follower.arena_half, 40.0)

        p40_via_view = p20.for_arena_half(40.0)
        self.assertEqual(p40_via_view.scripted_leader.arena_half, 40.0)
        self.assertEqual(p40_via_view.scripted_follower.arena_half, 40.0)
        # Original object untouched
        self.assertEqual(p20.scripted_leader.arena_half, 20.0)

        # Learned team returns exact self (zero-copy)
        canon_path = Path(canonical_best_model_path())
        if canon_path.is_file():
            pol = JointTeamPolicy.from_checkpoint(str(canon_path), device="cpu")
            self.assertIs(pol.for_arena_half(40.0), pol)

    def test_multimap_stage3_and_stage4_warmstart_smoke(self):
        canon_path = Path(canonical_best_model_path())
        self.assertTrue(canon_path.is_file(), "Canonical v6 checkpoint must exist for warm-start smoke")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "run_out"
            out_canon = tmp_path / "canon_multimap.pt"
            out_pool = tmp_path / "pool_multimap"

            # Stage 3 warm-start from v6 canonical on mixed 40m (6:2@20:40) + 80m (8:4@40:60) with scale_weights & r_disc
            summary = run_training(
                stage="3",
                scales=("6:2@20:40", "8:4@40:60"),
                scale_weights=(1, 2),
                cmd_disconnect_penalty=0.004,
                num_envs=4,
                rollout_steps=16,
                stage3_iters=2,
                stage3_critic_warmup_iters=2,
                stage3_freeze_follower_iters=1,
                eval_interval=2,
                eval_games_per_anchor=2,
                seed=19,
                device="cpu",
                out_dir=str(out_dir),
                canonical_path=str(out_canon),
                init_checkpoint=str(canon_path),
                promote_min_anchor_floor=0.0,
            )
            self.assertEqual(len(summary["scenarios"]), 2)
            self.assertEqual(summary["scenarios"][0]["arena_half"], 20.0)
            self.assertEqual(summary["scenarios"][1]["arena_half"], 40.0)
            self.assertEqual(summary["cmd_disconnect_penalty"], 0.004)
            self.assertTrue((out_dir / "stage3_best_model.pt").is_file())

            # Verify stage3_best_model.pt persists base_protocol_signature with cmd_disconnect_penalty stripped (eval_cfg)
            s3_ckpt = _read_team_checkpoint(str(out_dir / "stage3_best_model.pt"), map_location="cpu")
            eval_cfg = BattleConfig(cmd_disconnect_penalty=0.0)
            exp_base_sig = compute_base_protocol_signature(
                eval_cfg, scales=("6:2@20:40", "8:4@40:60"), games_per_anchor=2, seed=2000
            )
            self.assertEqual(s3_ckpt["base_protocol_signature"], exp_base_sig)

            # Verify multi-map eval keys present in history
            rec_last = summary["history"][-1]
            self.assertIn("6x2@20m40", rec_last["per_scale_win_rate"])
            self.assertIn("8x4@40m60", rec_last["per_scale_win_rate"])
            self.assertIn("8x4@40m60", rec_last["per_scale_cmd_coverage"])

            # Stage 4 League continuation + multi-map H2H promotion on the exact same multi-map protocol
            s4_summary = run_training(
                stage="4",
                scales=("6:2@20:40", "8:4@40:60"),
                scale_weights=(1, 2),
                cmd_disconnect_penalty=0.004,
                num_envs=4,
                rollout_steps=16,
                league_generations=1,
                exploiter_iters=2,
                exploiter_critic_warmup_iters=1,
                league_main_iters=2,
                league_eval_games=2,
                eval_interval=2,
                eval_games_per_anchor=2,
                seed=23,
                device="cpu",
                out_dir=str(out_dir / "s4"),
                pool_dir=str(out_pool),
                canonical_path=str(out_canon),
                init_checkpoint=str(out_dir / "stage3_best_model.pt"),
                promote_via_h2h=True,
                h2h_promotion_games=2,
                promote_min_anchor_floor=0.0,
            )
            self.assertIsNotNone(s4_summary["stage4_league"])
            self.assertIn("canonical_result", s4_summary)
            # Base protocol MUST match between Stage 3 canonical and Stage 4 H2H!
            self.assertNotEqual(s4_summary["canonical_result"].get("reason"), "base_protocol_mismatch")

            # Verify evaluate_canonical_team_score multi-map directly
            pol = JointTeamPolicy.from_checkpoint(str(out_dir / "stage3_best_model.pt"), device="cpu")
            ev = evaluate_canonical_team_score(
                pol, cfg=eval_cfg, scales=("6:2@20:40", "8:4@40:60"), games_per_anchor=2, seed=2000, device="cpu"
            )
            self.assertEqual(ev["base_protocol_signature"], exp_base_sig)
            self.assertIn("8x4@40m60", ev["per_scale_cmd_coverage"])

    def test_stage1_anchor_rotation_no_mod3_lock_and_strict_type_validation(self):
        from train import _lookup_scale_env

        # 1) Strict type validation on run_training scalar/weight args (no silent float truncation or bool coercion)
        for bad_kwargs in (
            {"scale_weights": (1.9, 2.7)},
            {"scale_weights": (True, 1)},
            {"cmd_disconnect_penalty": True},
            {"max_steps": True},
        ):
            with self.assertRaises(ValueError):
                run_training(
                    stage="1",
                    scales=("6:2", "8:4@40:60"),
                    num_envs=2,
                    rollout_steps=8,
                    stage1_iters=1,
                    eval_games_per_anchor=2,
                    device="cpu",
                    **bad_kwargs,
                )

        # 2) Legacy env lookup rejects map mismatch
        env20 = BatchedTeamBattleEnv(num_followers=6, num_squads=2, num_envs=2, config=BattleConfig(arena_half=20.0, max_steps=40), device="cpu")
        with self.assertRaises(ValueError):
            _lookup_scale_env({(6, 2): env20}, ScenarioSpec(6, 2, 40.0, 900))

        # 3) Stage 1 with len(weighted_schedule) % 3 == 0 must rotate all 3 anchors per scenario (no mod-3 phase lock!)
        seen_anchors_by_sc = {"6x2@20m16": set(), "8x4@40m16": set()}
        orig_mat = PFSPOpponentPool.materialize

        def _spy_mat(self_pool, entry, device, ideal_broadcast=False, *, arena_half=None):
            if entry.is_anchor and arena_half is not None:
                k = "6x2@20m16" if float(arena_half) == 20.0 else "8x4@40m16"
                seen_anchors_by_sc[k].add(entry.policy_id)
            return orig_mat(self_pool, entry, device, ideal_broadcast=ideal_broadcast, arena_half=arena_half)

        with tempfile.TemporaryDirectory() as tmp:
            PFSPOpponentPool.materialize = _spy_mat  # type: ignore[method-assign]
            try:
                run_training(
                    stage="1",
                    scales=("6:2@20:16", "8:4@40:16"),
                    scale_weights=(1, 2),  # len(weighted_schedule) == 3 (mod 3 == 0!)
                    num_envs=2,
                    rollout_steps=16,
                    stage1_bc_steps=0,
                    stage1_iters=9,  # 3 blocks for 6x2 and 6 blocks for 8x4 -> both MUST hit all 3 anchors!
                    eval_interval=9,
                    eval_games_per_anchor=2,
                    seed=7,
                    device="cpu",
                    out_dir=str(Path(tmp) / "out"),
                    canonical_path=str(Path(tmp) / "canon.pt"),
                    promote_min_anchor_floor=0.0,
                )
            finally:
                PFSPOpponentPool.materialize = orig_mat  # type: ignore[method-assign]

        self.assertEqual(len(seen_anchors_by_sc["6x2@20m16"]), 3)
        self.assertEqual(len(seen_anchors_by_sc["8x4@40m16"]), 3)


if __name__ == "__main__":
    unittest.main()
