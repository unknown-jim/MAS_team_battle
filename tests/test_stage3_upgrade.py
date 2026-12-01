"""Unit and invariant tests for the Stage 3 BC + DAgger, Critic warmup, Follower-freeze, and init-checkpoint upgrade."""

from __future__ import annotations

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from mas_battle.config import BattleConfig, LEADER_ENTITY_FEAT_DIM, LEADER_SELF_DIM, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.mappo import (
    TeamMAPPOTrainer,
    load_team_checkpoint_for_training,
    save_canonical_team_checkpoint,
    save_stage_checkpoint,
)
from mas_battle.networks import FollowerHybridActor, LeaderActor
from mas_battle.scripted import ScriptedLeaderPolicy
from mas_battle.self_play import JointTeamPolicy, PFSPOpponentPool, compute_canonical_eval_signature
import train as train_mod
from train import collect_leader_bc_dataset, collect_on_policy_rollout, run_training


class Stage3UpgradeTests(unittest.TestCase):
    def test_leader_distribution_params_and_padding_invariance(self):
        from mas_battle.config import LEADER_SQUAD_FEAT_DIM
        torch.manual_seed(7)
        actor = LeaderActor(hidden_dim=32, num_heads=4)
        actor.eval()
        B = 4
        l_self = torch.randn(B, LEADER_SELF_DIM)
        af6 = torch.randn(B, 6, LEADER_ENTITY_FEAT_DIM)
        af6[..., 10] = 0.0
        af6[..., 11] = 1.0
        am6 = torch.tensor([[True, True, False, True, False, False]] * B)
        asq6 = torch.tensor([[0, 0, -1, 1, -1, -1]] * B, dtype=torch.long)
        ef7 = torch.randn(B, 7, LEADER_ENTITY_FEAT_DIM)
        ef7[..., 10] = 0.0
        ef7[..., 11] = 1.0
        em7 = torch.tensor([[True, False, True, False, True, False, False]] * B)
        vf = torch.randn(B, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM)
        vm = torch.tensor([[True, True, True, False, False, False]] * B)
        sqf2 = torch.randn(B, 2, LEADER_SQUAD_FEAT_DIM)
        sqm2 = torch.ones(B, 2, dtype=torch.bool)

        mm6, mls6, wm6, wls6 = actor.distribution_params(l_self, af6, am6, asq6, ef7, em7, vf, vm, sqf2, sqm2)
        m_dist, wp_loc, wp_scale, _, _ = actor._distributions_with_ttl(l_self, af6, am6, asq6, ef7, em7, vf, vm, sqf2, sqm2)
        self.assertLess((mm6 - m_dist.loc).abs().max().item(), 1e-6)
        self.assertLess((wm6 - wp_loc).abs().max().item(), 1e-6)
        self.assertLess((torch.exp(torch.clamp(mls6, -4.0, 1.0)) - m_dist.scale).abs().max().item(), 1e-6)
        self.assertLess((torch.exp(torch.clamp(wls6, -4.0, 1.0)) - wp_scale).abs().max().item(), 1e-6)

        # Invalid vantage slots mutated with extreme values must NOT alter outputs
        vf_mut = vf.clone()
        vf_mut[:, 3:] = 999.0
        out_mut = actor.distribution_params(l_self, af6, am6, asq6, ef7, em7, vf_mut, vm, sqf2, sqm2)
        for a, b in zip((mm6, mls6, wm6, wls6), out_mut):
            self.assertLess((a - b).abs().max().item(), 1e-6)

        # Zero-pad N=6 -> N=10 (and M=2 -> M=3) with mask=False & squad_idx=-1: outputs on real squads must match within 1e-6
        af10 = torch.cat([af6, torch.zeros(B, 4, LEADER_ENTITY_FEAT_DIM)], dim=1)
        am10 = torch.cat([am6, torch.zeros(B, 4, dtype=torch.bool)], dim=1)
        asq10 = torch.cat([asq6, torch.full((B, 4), -1, dtype=torch.long)], dim=1)
        ef11 = torch.cat([ef7, torch.zeros(B, 4, LEADER_ENTITY_FEAT_DIM)], dim=1)
        em11 = torch.cat([em7, torch.zeros(B, 4, dtype=torch.bool)], dim=1)
        sqf3 = torch.cat([sqf2, torch.full((B, 1, LEADER_SQUAD_FEAT_DIM), 99.0)], dim=1)
        sqm3 = torch.cat([sqm2, torch.zeros(B, 1, dtype=torch.bool)], dim=1)

        mm10, mls10, wm10, wls10 = actor.distribution_params(l_self, af10, am10, asq10, ef11, em11, vf, vm, sqf3, sqm3)
        for a, b in ((mm6, mm10), (mls6, mls10), (wm6, wm10[:, :2]), (wls6, wls10[:, :2])):
            self.assertLess((a - b).abs().max().item(), 1e-6)
        self.assertEqual(float(wm10[:, 2].abs().max().item()), 0.0)
        self.assertEqual(float(wls10[:, 2].abs().max().item()), 0.0)

        # All-empty masks padded from N=6 -> N=10 must also match exactly
        empty_a6 = torch.zeros(B, 6, dtype=torch.bool)
        empty_asq6 = torch.full((B, 6), -1, dtype=torch.long)
        empty_e7 = torch.zeros(B, 7, dtype=torch.bool)
        empty_a10 = torch.zeros(B, 10, dtype=torch.bool)
        empty_asq10 = torch.full((B, 10), -1, dtype=torch.long)
        empty_e11 = torch.zeros(B, 11, dtype=torch.bool)
        empty_v = torch.zeros(B, MAX_VANTAGE_POINTS, dtype=torch.bool)
        out_e6 = actor.distribution_params(l_self, af6, empty_a6, empty_asq6, ef7, empty_e7, vf, empty_v, sqf2, sqm2)
        out_e10 = actor.distribution_params(l_self, af10, empty_a10, empty_asq10, ef11, empty_e11, vf, empty_v, sqf2, sqm2)
        for a, b in zip(out_e6, out_e10):
            self.assertLess((a - b).abs().max().item(), 1e-6)

    def test_bc_cmd_clock_masking_pfsp_sampling_and_zero_cmd_wp_freeze(self):
        cfg = BattleConfig(max_steps=32, hidden_dim=32, num_heads=4)
        trainer_a = TeamMAPPOTrainer(cfg, device="cpu")
        trainer_b = TeamMAPPOTrainer(cfg, device="cpu")
        trainer_b.leader_actor.load_state_dict(trainer_a.leader_actor.state_dict(), strict=True)
        trainer_b.follower_actor.load_state_dict(trainer_a.follower_actor.state_dict(), strict=True)

        envs = {
            6: BatchedTeamBattleEnv(num_followers=6, num_envs=4, config=cfg, device="cpu", auto_reset=False),
            10: BatchedTeamBattleEnv(num_followers=10, num_envs=4, config=cfg, device="cpu", auto_reset=False),
        }
        pool = PFSPOpponentPool(32, 4, seed=13)
        pool.add_snapshot("s2_ref", trainer_a.follower_actor, leader_kind="scripted")
        expert = ScriptedLeaderPolicy("balanced")

        # Even with blocks_per_scale=1, PFSP readonly sampling respects anchor_prob=0.25 (75% snapshots!)
        snap_hits = 0
        for s_i in range(6):
            _, d_one = collect_leader_bc_dataset(
                envs, [6], trainer_a, pool, expert,
                rollout_steps=8, rollouts_per_opp_block=1,
                use_learned_leader=False, ideal_broadcast=False, seed=100 + s_i, blocks_per_scale=1,
            )
            if d_one["snapshot_rows"] > 0:
                snap_hits += 1
        self.assertGreater(snap_hits, 0)

        ds, diag = collect_leader_bc_dataset(
            envs, [6, 10], trainer_a, pool, expert,
            rollout_steps=16, rollouts_per_opp_block=2,
            use_learned_leader=False, ideal_broadcast=False, seed=41, blocks_per_scale=4,
        )
        self.assertGreater(diag["alive_rows"], 0)
        self.assertGreater(diag["cmd_rows"], 0)
        self.assertGreater(diag["snapshot_rows"], 0)
        self.assertGreater(diag["early_rows"], 0)
        self.assertGreater(diag["late_rows"], 0)
        # Pool stats must NOT be mutated by BC collection
        self.assertTrue(all(e.games_against == 0 for e in pool.entries))

        # Mutate target_wp on non-cmd_active rows -> wp loss and trained weights must be IDENTICAL!
        ds_mut = {k: v.clone() for k, v in ds.items()}
        non_cmd = ~ds_mut["cmd_active"]
        self.assertTrue(non_cmd.any().item())
        ds_mut["target_wp"][non_cmd] = 999.0

        torch.manual_seed(123)
        res_a = trainer_a.train_leader_bc(ds, num_steps=15, batch_size=64)
        torch.manual_seed(123)
        res_b = trainer_b.train_leader_bc(ds_mut, num_steps=15, batch_size=64)

        self.assertAlmostEqual(res_a["wp_mse"], res_b["wp_mse"], places=6)
        self.assertAlmostEqual(res_a["move_mse"], res_b["move_mse"], places=6)
        for k in trainer_a.leader_actor.state_dict():
            self.assertTrue(
                torch.allclose(trainer_a.leader_actor.state_dict()[k], trainer_b.leader_actor.state_dict()[k], atol=1e-6),
                f"Parameter {k} differed after mutating non-cmd_active wp labels!",
            )
        # BC uses a dedicated temporary Adam: trainer.leader_opt.state MUST stay empty!
        self.assertEqual(len(trainer_a.leader_opt.state), 0)

        # Edge case: zero cmd_active rows & weight_decay=0.0 must leave BOTH wp_mean AND wp_log_std bitwise UNCHANGED!
        ds_zero_cmd = {k: v.clone() for k, v in ds.items()}
        ds_zero_cmd["cmd_active"].fill_(False)
        wp_mean_w_before = trainer_a.leader_actor.wp_mean.weight.detach().clone()
        wp_mean_b_before = trainer_a.leader_actor.wp_mean.bias.detach().clone()
        wp_std_w_before = trainer_a.leader_actor.wp_log_std.weight.detach().clone()
        wp_std_b_before = trainer_a.leader_actor.wp_log_std.bias.detach().clone()

        res_zc = trainer_a.train_leader_bc(ds_zero_cmd, num_steps=3, batch_size=64, weight_decay=0.0)
        self.assertEqual(res_zc["cmd_rows"], 0.0)
        self.assertTrue(torch.equal(trainer_a.leader_actor.wp_mean.weight, wp_mean_w_before))
        self.assertTrue(torch.equal(trainer_a.leader_actor.wp_mean.bias, wp_mean_b_before))
        self.assertTrue(torch.equal(trainer_a.leader_actor.wp_log_std.weight, wp_std_w_before))
        self.assertTrue(torch.equal(trainer_a.leader_actor.wp_log_std.bias, wp_std_b_before))

        res_0 = trainer_a.train_leader_bc(ds, num_steps=0)
        self.assertEqual(res_0["steps"], 0.0)

    def test_update_value_only_leaves_actors_and_actor_opts_untouched(self):
        cfg = BattleConfig(max_steps=32, hidden_dim=32, num_heads=4)
        trainer = TeamMAPPOTrainer(cfg, device="cpu", ppo_epochs=3)
        env = BatchedTeamBattleEnv(num_followers=6, num_envs=4, config=cfg, device="cpu", auto_reset=False)
        opp = JointTeamPolicy.scripted("balanced")
        batch, _ = collect_on_policy_rollout(
            env, trainer, opp, rollout_steps=16, leader_kind="learned",
            scripted_leader=ScriptedLeaderPolicy("balanced"), seed=55, reset_env=True,
        )

        f_before = {k: v.clone() for k, v in trainer.follower_actor.state_dict().items()}
        l_before = {k: v.clone() for k, v in trainer.leader_actor.state_dict().items()}
        v_before = {k: v.clone() for k, v in trainer.value_net.state_dict().items()}

        st = trainer.update_value_only(batch, clip_value=False)
        self.assertTrue(torch.isfinite(torch.tensor(st["mse_after"])))
        self.assertLessEqual(st["mse_after"], st["mse_before"] + 1e-4)

        for k, v in trainer.follower_actor.state_dict().items():
            self.assertTrue(torch.equal(v, f_before[k]))
        for k, v in trainer.leader_actor.state_dict().items():
            self.assertTrue(torch.equal(v, l_before[k]))
        self.assertEqual(len(trainer.follower_opt.state), 0)
        self.assertEqual(len(trainer.leader_opt.state), 0)
        self.assertTrue(any(not torch.equal(v, v_before[k]) for k, v in trainer.value_net.state_dict().items()))

    def test_strict_init_loader_atomicity_entry_contracts_and_follower_freeze(self):
        cfg = BattleConfig(max_steps=32, hidden_dim=32, num_heads=4)
        f32 = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l32 = LeaderActor(hidden_dim=32)
        f32_h2 = FollowerHybridActor(hidden_dim=32, num_heads=2)

        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1) Same width (32) but different num_heads (2 vs 4) must be rejected
            bad_heads = tmp_p / "bad_heads.pt"
            save_stage_checkpoint(str(bad_heads), f32_h2, leader_kind="scripted", score=0.5, eval_signature="sig")
            t_check = TeamMAPPOTrainer(cfg, device="cpu")
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(bad_heads), cfg, t_check.follower_actor, t_check.leader_actor)

            # 2) Missing leader_style must be rejected
            no_style = tmp_p / "no_style.pt"
            raw_s2 = tmp_p / "valid_s2.pt"
            save_stage_checkpoint(str(raw_s2), f32, leader_kind="scripted", score=0.8, eval_signature="sig")
            p_ns = torch.load(raw_s2, map_location="cpu", weights_only=True)
            del p_ns["leader_style"]
            torch.save(p_ns, no_style)
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(no_style), cfg, t_check.follower_actor, t_check.leader_actor)

            # 3) Learned checkpoint with missing leader MUST fail atomically (follower_actor bitwise UNCHANGED!)
            f_orig = {k: v.clone() for k, v in t_check.follower_actor.state_dict().items()}
            bad_learned = tmp_p / "bad_learned.pt"
            p_bl = torch.load(raw_s2, map_location="cpu", weights_only=True)
            p_bl["leader_kind"] = "learned"
            p_bl["leader"] = None
            torch.save(p_bl, bad_learned)
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(bad_learned), cfg, t_check.follower_actor, t_check.leader_actor)
            for k, v in t_check.follower_actor.state_dict().items():
                self.assertTrue(torch.equal(v, f_orig[k]), f"Failed load partially mutated follower param {k}!")

            # 4) Learned checkpoint with NaN OR float64(1e100)->float32(Inf) overflow MUST be rejected atomically!
            nan_ckpt = tmp_p / "nan_leader.pt"
            save_stage_checkpoint(str(nan_ckpt), f32, leader_actor=l32, leader_kind="learned", score=0.9, eval_signature="sig")
            p_nan = torch.load(nan_ckpt, map_location="cpu", weights_only=True)
            p_nan["leader"]["wp_mean.bias"] = torch.full_like(p_nan["leader"]["wp_mean.bias"], float("nan"))
            torch.save(p_nan, nan_ckpt)
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(nan_ckpt), cfg, t_check.follower_actor, t_check.leader_actor)
            for k, v in t_check.follower_actor.state_dict().items():
                self.assertTrue(torch.equal(v, f_orig[k]))

            ovf_ckpt = tmp_p / "ovf_leader.pt"
            save_stage_checkpoint(str(ovf_ckpt), f32, leader_actor=l32, leader_kind="learned", score=0.9, eval_signature="sig")
            p_ovf = torch.load(ovf_ckpt, map_location="cpu", weights_only=True)
            p_ovf["leader"]["wp_mean.bias"] = torch.full_like(p_ovf["leader"]["wp_mean.bias"], 1e100, dtype=torch.float64)
            torch.save(p_ovf, ovf_ckpt)
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(ovf_ckpt), cfg, t_check.follower_actor, t_check.leader_actor)
            for k, v in t_check.follower_actor.state_dict().items():
                self.assertTrue(torch.equal(v, f_orig[k]))

            # 4b) Huge int canonical_score (10**400) must NOT raise OverflowError or partially mutate follower
            huge_score_ckpt = tmp_p / "huge_score.pt"
            save_stage_checkpoint(str(huge_score_ckpt), f32, leader_actor=l32, leader_kind="learned", score=0.9, eval_signature="sig")
            p_hs = torch.load(huge_score_ckpt, map_location="cpu", weights_only=True)
            p_hs["canonical_score"] = 10 ** 400
            torch.save(p_hs, huge_score_ckpt)
            hs_meta = load_team_checkpoint_for_training(str(huge_score_ckpt), cfg, t_check.follower_actor, t_check.leader_actor)
            self.assertIsNone(hs_meta["canonical_score"])

            # 5) Learned init_checkpoint with --stage all MUST be rejected;
            #    canonical_path colliding with ANY reserved stage file (case-insensitively!) MUST be rejected
            valid_learned = tmp_p / "valid_learned.pt"
            save_stage_checkpoint(str(valid_learned), f32, leader_actor=l32, leader_kind="learned", score=0.9, eval_signature="sig")
            with self.assertRaises(ValueError):
                run_training(
                    stage="all", scales=(6,), num_envs=2, rollout_steps=8,
                    stage1_iters=1, stage2_iters=1, stage3_iters=1,
                    device="cpu", out_dir=str(tmp_p / "bad_all"), canonical_path=str(tmp_p / "c1.pt"),
                    cfg=cfg, init_checkpoint=str(valid_learned),
                )
            col_dir = tmp_p / "collide"
            col_dir.mkdir(parents=True, exist_ok=True)
            col_dir_upper = tmp_p / "COLLIDE"
            dangling_link = col_dir / "stage3_model.pt"
            dangling_link.symlink_to(tmp_p / "nonexistent_target.pt")
            for bad_path in (
                dangling_link,
                col_dir / "STAGE3_MODEL.PT",
                col_dir / "stage2_model.pt",
                col_dir / "Stage3_Best_Model.pt",
                col_dir_upper / "STAGE3_MODEL.PT",
            ):
                with self.assertRaises(ValueError):
                    run_training(
                        stage="3", scales=(6,), num_envs=2, rollout_steps=8, stage3_iters=1,
                        device="cpu", out_dir=str(col_dir), canonical_path=str(bad_path),
                        cfg=cfg,
                    )

            # 6) Valid Stage 2 scripted checkpoint -> Stage 3 with full follower freeze keeps follower weights bitwise identical
            f_init_state = copy.deepcopy(f32.state_dict())
            out_dir = tmp_p / "s3_run"
            canon = tmp_p / "models" / "best_team_mappo.pt"
            summary = run_training(
                stage="3",
                scales=(6, 10),
                num_envs=4,
                rollout_steps=16,
                stage3_iters=2,
                stage3_bc_steps=3,  # odd steps
                stage3_bc_blocks_per_scale=1,
                stage3_critic_warmup_iters=1,
                stage3_freeze_follower_iters=2,  # freeze entire Stage 3
                eval_interval=2,
                eval_games_per_anchor=2,
                seed=29,
                device="cpu",
                out_dir=str(out_dir),
                canonical_path=str(canon),
                cfg=cfg,
                init_checkpoint=str(raw_s2),
            )
            self.assertEqual([(h["stage"], h["stage_iter"]) for h in summary["history"]], [(3, 0), (3, 2)])
            self.assertTrue(summary["stage3_prep"]["bc"]["ran"])
            self.assertIn("heldout_mse_before_by_scale", summary["stage3_prep"]["critic_warmup"])
            self.assertIn("heldout_mse_after_by_scale", summary["stage3_prep"]["critic_warmup"])
            # Leader-only phase: follower_updates==0 & follower_kl is None; leader_updates==2 & early_stop_rate is float
            last_rec = summary["history"][-1]
            self.assertEqual(last_rec["follower_updates"], 0)
            self.assertIsNone(last_rec["follower_kl"])
            self.assertEqual(last_rec["leader_updates"], 2)
            self.assertIsNotNone(last_rec["leader_early_stop_rate"])

            s3_loaded = torch.load(out_dir / "stage3_model.pt", map_location="cpu", weights_only=True)
            self.assertEqual(s3_loaded["leader_kind"], "learned")
            for k, v in s3_loaded["follower"].items():
                self.assertTrue(torch.equal(v, f_init_state[k]), f"Follower param {k} changed while frozen!")

            # 7) Learned init checkpoint skips BC by default AND runs BC when force_stage3_bc=True
            s3_skip = run_training(
                stage="3", scales=(6,), num_envs=2, rollout_steps=16, stage3_iters=1,
                stage3_bc_steps=4, stage3_bc_blocks_per_scale=1, stage3_critic_warmup_iters=0,
                stage3_freeze_follower_iters=0, eval_interval=1, eval_games_per_anchor=2,
                seed=31, device="cpu", out_dir=str(tmp_p / "s3_skip"),
                canonical_path=str(tmp_p / "canon_skip.pt"), cfg=cfg,
                init_checkpoint=str(out_dir / "stage3_model.pt"),
            )
            self.assertFalse(s3_skip["stage3_prep"]["bc"]["ran"])

            s3_force = run_training(
                stage="3", scales=(6,), num_envs=2, rollout_steps=16, stage3_iters=1,
                stage3_bc_steps=4, stage3_bc_blocks_per_scale=1, stage3_critic_warmup_iters=0,
                stage3_freeze_follower_iters=0, eval_interval=1, eval_games_per_anchor=2,
                seed=31, device="cpu", out_dir=str(tmp_p / "s3_force"),
                canonical_path=str(tmp_p / "canon_force.pt"), cfg=cfg,
                init_checkpoint=str(out_dir / "stage3_model.pt"),
                force_stage3_bc=True,
            )
            self.assertTrue(s3_force["stage3_prep"]["bc"]["ran"])

    def test_iter0_best_weight_cloning_stage3_iters0_and_stage_all_s3_artifacts(self):
        cfg = BattleConfig(max_steps=32, hidden_dim=32, num_heads=4)
        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_dir = tmp_p / "reused_out"
            canon_path = tmp_p / "models" / "best_team_mappo.pt"
            sig = compute_canonical_eval_signature(cfg, scales=(6,), games_per_anchor=2, seed=2000)

            # Pre-seed out_dir/stage3_model.pt with a stale HIGHER score (99.0)
            stale_f = FollowerHybridActor(hidden_dim=32, num_heads=4)
            stale_l = LeaderActor(hidden_dim=32)
            save_stage_checkpoint(
                str(out_dir / "stage3_model.pt"), stale_f, leader_actor=stale_l,
                leader_kind="learned", score=99.0, eval_signature=sig,
            )

            # Capture exact iter-0 BOTH follower AND leader state_dicts inside mocked eval with freeze=0
            # (so BOTH actors mutate after iter 0) and verify canonical restores BOTH bitwise!
            eval_scores = [0.90, 0.20]
            call_idx = {"n": 0}
            captured_iter0_leader = {}
            captured_iter0_follower = {}

            def fake_eval(policy, **kwargs):
                sc = eval_scores[min(call_idx["n"], len(eval_scores) - 1)]
                if call_idx["n"] == 0:
                    if policy.leader_actor is not None:
                        captured_iter0_leader.update({k: v.detach().cpu().clone() for k, v in policy.leader_actor.state_dict().items()})
                    if policy.follower_actor is not None:
                        captured_iter0_follower.update({k: v.detach().cpu().clone() for k, v in policy.follower_actor.state_dict().items()})
                call_idx["n"] += 1
                return {
                    "score": sc,
                    "anchor_score_rate": sc,
                    "anchor_win_rate": sc,
                    "per_scale_win_rate": {6: sc},
                    "mean_hp_margin": 0.0,
                    "mean_comm_attempt_rate": 0.2,
                    "mean_cmd_coverage": 0.95,
                    "eval_signature": sig,
                }

            with patch.object(train_mod, "evaluate_canonical_team_score", side_effect=fake_eval):
                run_training(
                    stage="3", scales=(6,), num_envs=2, rollout_steps=16,
                    stage3_iters=2, stage3_bc_steps=2, stage3_bc_blocks_per_scale=1,
                    stage3_critic_warmup_iters=0, stage3_freeze_follower_iters=0,
                    eval_interval=2, eval_games_per_anchor=2, seed=43, device="cpu",
                    out_dir=str(out_dir), canonical_path=str(canon_path), cfg=cfg,
                )

            st_end = torch.load(out_dir / "stage3_model.pt", map_location="cpu", weights_only=True)
            self.assertAlmostEqual(float(st_end["canonical_score"]), 0.20, places=5)
            best_ck = torch.load(canon_path, map_location="cpu", weights_only=True)
            self.assertAlmostEqual(float(best_ck["canonical_score"]), 0.90, places=5)
            self.assertEqual(best_ck["leader_kind"], "learned")
            for k, v in captured_iter0_leader.items():
                self.assertTrue(torch.equal(best_ck["leader"][k], v), f"Canonical leader param {k} did not match iter-0 peak!")
            for k, v in captured_iter0_follower.items():
                self.assertTrue(torch.equal(best_ck["follower"][k], v), f"Canonical follower param {k} did not match iter-0 peak!")

            # Verify zero-LR critic warmup produces IDENTICAL held-out before/after MSE per scale
            orig_trainer_cls = train_mod.TeamMAPPOTrainer

            def zero_vlr_trainer(*args, **kwargs):
                kwargs["value_lr"] = 0.0
                return orig_trainer_cls(*args, **kwargs)

            with patch.object(train_mod, "TeamMAPPOTrainer", side_effect=zero_vlr_trainer):
                z_sum = run_training(
                    stage="3", scales=(6, 10), num_envs=2, rollout_steps=16,
                    stage3_iters=0, stage3_bc_steps=0, stage3_critic_warmup_iters=2,
                    eval_interval=1, eval_games_per_anchor=2, seed=51, device="cpu",
                    out_dir=str(tmp_p / "zero_vlr"), canonical_path=str(tmp_p / "canon_zvlr.pt"), cfg=cfg,
                )
            cw = z_sum["stage3_prep"]["critic_warmup"]
            self.assertEqual(cw["heldout_mse_before_by_scale"], cw["heldout_mse_after_by_scale"])

            # Verify run_training() history distinguishes normal vs first-minibatch KL early-stop for BOTH actors!
            norm_sum = run_training(
                stage="3", scales=(6,), num_envs=2, rollout_steps=16,
                stage3_iters=2, stage3_bc_steps=0, stage3_critic_warmup_iters=0,
                stage3_freeze_follower_iters=0, eval_interval=2, eval_games_per_anchor=2,
                seed=71, device="cpu", out_dir=str(tmp_p / "norm_hist"),
                canonical_path=str(tmp_p / "canon_norm_hist.pt"), cfg=cfg,
            )
            h_norm = norm_sum["history"][-1]
            self.assertEqual(h_norm["follower_ppo_calls"], 1)
            self.assertEqual(h_norm["follower_updates"], 1)
            self.assertEqual(h_norm["follower_opt_steps"], 4)
            self.assertEqual(h_norm["follower_early_stop_rate"], 0.0)
            self.assertEqual(h_norm["leader_ppo_calls"], 1)
            self.assertEqual(h_norm["leader_updates"], 1)
            self.assertEqual(h_norm["leader_opt_steps"], 4)
            self.assertEqual(h_norm["leader_early_stop_rate"], 0.0)

            real_collect = train_mod.collect_on_policy_rollout

            def perturbed_collect(*args, **kwargs):
                b_out, st_out = real_collect(*args, **kwargs)
                b_out["old_logp"] = b_out["old_logp"] + 5.0
                b_out["leader_old_logp_move"] = b_out["leader_old_logp_move"] + 5.0
                return b_out, st_out

            with patch.object(train_mod, "collect_on_policy_rollout", side_effect=perturbed_collect):
                es_sum = run_training(
                    stage="3", scales=(6,), num_envs=2, rollout_steps=16,
                    stage3_iters=2, stage3_bc_steps=0, stage3_critic_warmup_iters=0,
                    stage3_freeze_follower_iters=0, eval_interval=2, eval_games_per_anchor=2,
                    seed=71, device="cpu", out_dir=str(tmp_p / "es_hist"),
                    canonical_path=str(tmp_p / "canon_es_hist.pt"), cfg=cfg,
                )
            h_es = es_sum["history"][-1]
            self.assertEqual(h_es["follower_ppo_calls"], 1)
            self.assertEqual(h_es["follower_updates"], 0)
            self.assertEqual(h_es["follower_opt_steps"], 0)
            self.assertEqual(h_es["follower_early_stop_rate"], 1.0)
            self.assertGreater(h_es["follower_kl"], 1.0)
            self.assertEqual(h_es["leader_ppo_calls"], 1)
            self.assertEqual(h_es["leader_updates"], 0)
            self.assertEqual(h_es["leader_opt_steps"], 0)
            self.assertEqual(h_es["leader_early_stop_rate"], 1.0)
            self.assertGreater(h_es["leader_move_kl"], 1.0)

            # Verify --stage3-iters 0 also overwrites stale stage3_model.pt cleanly
            save_stage_checkpoint(
                str(out_dir / "stage3_model.pt"), stale_f, leader_actor=stale_l,
                leader_kind="learned", score=88.0, eval_signature=sig,
            )
            run_training(
                stage="3", scales=(6,), num_envs=2, rollout_steps=16,
                stage3_iters=0, stage3_bc_steps=2, stage3_bc_blocks_per_scale=1,
                stage3_critic_warmup_iters=0, eval_interval=1, eval_games_per_anchor=2,
                seed=45, device="cpu", out_dir=str(out_dir),
                canonical_path=str(tmp_p / "canon_zero_iters.pt"), cfg=cfg,
            )
            st_zero = torch.load(out_dir / "stage3_model.pt", map_location="cpu", weights_only=True)
            self.assertLess(float(st_zero["canonical_score"]), 80.0)

            # Verify --stage all where Stage 2 > Stage 3 STILL saves stage3_best_model.pt and computes stage3_vs_ref_h2h!
            all_scores = [0.50, 0.95, 0.60, 0.55]  # S1, S2 (winner), S3 iter0, S3 iter1
            all_idx = {"n": 0}

            def fake_eval_all(policy, **kwargs):
                sc = all_scores[min(all_idx["n"], len(all_scores) - 1)]
                all_idx["n"] += 1
                return {
                    "score": sc, "anchor_score_rate": sc, "anchor_win_rate": sc,
                    "per_scale_win_rate": {6: sc}, "mean_hp_margin": 0.0,
                    "mean_comm_attempt_rate": 0.2, "mean_cmd_coverage": 0.95,
                    "eval_signature": sig,
                }

            all_out = tmp_p / "all_s2_wins"
            all_canon = tmp_p / "all_canon.pt"
            with patch.object(train_mod, "evaluate_canonical_team_score", side_effect=fake_eval_all):
                all_sum = run_training(
                    stage="all", scales=(6,), num_envs=2, rollout_steps=16,
                    stage1_iters=1, stage2_iters=1, stage3_iters=1,
                    stage3_bc_steps=2, stage3_bc_blocks_per_scale=1, stage3_critic_warmup_iters=0,
                    eval_interval=1, eval_games_per_anchor=2, seed=47, device="cpu",
                    out_dir=str(all_out), canonical_path=str(all_canon), cfg=cfg,
                )
            self.assertEqual(all_sum["best_leader_kind"], "scripted")
            self.assertTrue((all_out / "stage3_best_model.pt").is_file())
            self.assertIsNotNone(all_sum["stage3_vs_ref_h2h"])
            s3_best_ck = torch.load(all_out / "stage3_best_model.pt", map_location="cpu", weights_only=True)
            self.assertAlmostEqual(float(s3_best_ck["canonical_score"]), 0.60, places=5)


if __name__ == "__main__":
    unittest.main()
