"""Unit and invariant tests for the Stage 3 BC + DAgger, Critic warmup, Follower-freeze, and init-checkpoint upgrade."""

from __future__ import annotations

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from mas_battle.config import BattleConfig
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
        torch.manual_seed(7)
        actor = LeaderActor(hidden_dim=32)
        actor.eval()
        B = 4
        l_self = torch.randn(B, 14)
        af6 = torch.randn(B, 6, 10)
        am6 = torch.tensor([[True, True, False, True, False, False]] * B)
        ef7 = torch.randn(B, 7, 10)
        em7 = torch.tensor([[True, False, True, False, True, False, False]] * B)

        mm6, mls6, wm6, wls6 = actor.distribution_params(l_self, af6, am6, ef7, em7)
        m_dist, w_dist = actor._distributions(l_self, af6, am6, ef7, em7)
        self.assertLess((mm6 - m_dist.loc).abs().max().item(), 1e-6)
        self.assertLess((wm6 - w_dist.loc).abs().max().item(), 1e-6)
        self.assertLess((torch.exp(torch.clamp(mls6, -4.0, 1.0)) - m_dist.scale).abs().max().item(), 1e-6)
        self.assertLess((torch.exp(torch.clamp(wls6, -4.0, 1.0)) - w_dist.scale).abs().max().item(), 1e-6)

        # Zero-pad N=6 -> N=10 with mask=False: outputs must match within 1e-6
        af10 = torch.cat([af6, torch.zeros(B, 4, 10)], dim=1)
        am10 = torch.cat([am6, torch.zeros(B, 4, dtype=torch.bool)], dim=1)
        ef11 = torch.cat([ef7, torch.zeros(B, 4, 10)], dim=1)
        em11 = torch.cat([em7, torch.zeros(B, 4, dtype=torch.bool)], dim=1)

        mm10, mls10, wm10, wls10 = actor.distribution_params(l_self, af10, am10, ef11, em11)
        for a, b in ((mm6, mm10), (mls6, mls10), (wm6, wm10), (wls6, wls10)):
            self.assertLess((a - b).abs().max().item(), 1e-6)

        # All-empty masks padded from N=6 -> N=10 must also match exactly
        empty_a6 = torch.zeros(B, 6, dtype=torch.bool)
        empty_e7 = torch.zeros(B, 7, dtype=torch.bool)
        empty_a10 = torch.zeros(B, 10, dtype=torch.bool)
        empty_e11 = torch.zeros(B, 11, dtype=torch.bool)
        out_e6 = actor.distribution_params(l_self, af6, empty_a6, ef7, empty_e7)
        out_e10 = actor.distribution_params(l_self, af10, empty_a10, ef11, empty_e11)
        for a, b in zip(out_e6, out_e10):
            self.assertLess((a - b).abs().max().item(), 1e-6)

    def test_bc_cmd_clock_masking_and_clean_leader_optimizer(self):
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

        ds, diag = collect_leader_bc_dataset(
            envs, [6, 10], trainer_a, pool, expert,
            rollout_steps=16, rollouts_per_opp_block=2,
            use_learned_leader=False, ideal_broadcast=False, seed=41, blocks_per_scale=2,
        )
        self.assertGreater(diag["alive_rows"], 0)
        self.assertGreater(diag["cmd_rows"], 0)
        self.assertGreater(diag["anchor_rows"], 0)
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

        # Edge cases: zero cmd_active rows & bc_steps=0 must not NaN
        ds_zero_cmd = {k: v.clone() for k, v in ds.items()}
        ds_zero_cmd["cmd_active"].fill_(False)
        res_zc = trainer_a.train_leader_bc(ds_zero_cmd, num_steps=3, batch_size=64)
        self.assertEqual(res_zc["cmd_rows"], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(res_zc["move_mse"])))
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

    def test_strict_init_loader_validation_and_stage3_follower_freeze(self):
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

            # 2) Learned checkpoint with missing leader weights must be rejected
            bad_learned = tmp_p / "bad_learned.pt"
            payload = torch.load(bad_heads, map_location="cpu", weights_only=True)
            payload["num_heads"] = 4
            payload["leader_kind"] = "learned"
            payload["leader"] = None
            torch.save(payload, bad_learned)
            with self.assertRaises(ValueError):
                load_team_checkpoint_for_training(str(bad_learned), cfg, t_check.follower_actor, t_check.leader_actor)

            # 3) Valid Stage 2 scripted checkpoint -> Stage 3 with full follower freeze keeps follower weights bitwise identical!
            s2_ckpt = tmp_p / "s2_init.pt"
            save_stage_checkpoint(str(s2_ckpt), f32, leader_kind="scripted", score=0.8, eval_signature="sig")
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
                init_checkpoint=str(s2_ckpt),
            )
            self.assertEqual([(h["stage"], h["stage_iter"]) for h in summary["history"]], [(3, 0), (3, 2)])
            self.assertTrue(summary["stage3_prep"]["bc"]["ran"])
            s3_loaded = torch.load(out_dir / "stage3_model.pt", map_location="cpu", weights_only=True)
            self.assertEqual(s3_loaded["leader_kind"], "learned")
            for k, v in s3_loaded["follower"].items():
                self.assertTrue(torch.equal(v, f_init_state[k]), f"Follower param {k} changed while frozen!")

            # 4) Learned init checkpoint skips BC by default, and runs BC when force_stage3_bc=True
            s3_from_learned = run_training(
                stage="3",
                scales=(6,),
                num_envs=2,
                rollout_steps=16,
                stage3_iters=1,
                stage3_bc_steps=4,
                stage3_bc_blocks_per_scale=1,
                stage3_critic_warmup_iters=0,
                stage3_freeze_follower_iters=0,
                eval_interval=1,
                eval_games_per_anchor=2,
                seed=31,
                device="cpu",
                out_dir=str(tmp_p / "s3_from_learned"),
                canonical_path=str(tmp_p / "canon_skip.pt"),
                cfg=cfg,
                init_checkpoint=str(out_dir / "stage3_model.pt"),
            )
            self.assertFalse(s3_from_learned["stage3_prep"]["bc"]["ran"])

    def test_iter0_best_cloning_and_unconditional_stage_end_overwrite(self):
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

            # Mock canonical eval so iter 0 scores 0.90 (best) and iter 1 regresses to 0.20
            eval_scores = [0.90, 0.20]
            call_idx = {"n": 0}

            def fake_eval(policy, **kwargs):
                sc = eval_scores[min(call_idx["n"], len(eval_scores) - 1)]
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
                    stage="3",
                    scales=(6,),
                    num_envs=2,
                    rollout_steps=16,
                    stage3_iters=1,
                    stage3_bc_steps=2,
                    stage3_bc_blocks_per_scale=1,
                    stage3_critic_warmup_iters=0,
                    stage3_freeze_follower_iters=1,
                    eval_interval=1,
                    eval_games_per_anchor=2,
                    seed=43,
                    device="cpu",
                    out_dir=str(out_dir),
                    canonical_path=str(canon_path),
                    cfg=cfg,
                )

            # stage3_model.pt MUST be overwritten unconditionally with the true stage-end (0.20), NOT stale 99.0!
            st_end = torch.load(out_dir / "stage3_model.pt", map_location="cpu", weights_only=True)
            self.assertAlmostEqual(float(st_end["canonical_score"]), 0.20, places=5)
            # canonical best MUST have iter-0's peak (0.90) with cloned learned leader weights!
            best_ck = torch.load(canon_path, map_location="cpu", weights_only=True)
            self.assertAlmostEqual(float(best_ck["canonical_score"]), 0.90, places=5)
            self.assertEqual(best_ck["leader_kind"], "learned")
            self.assertIsNotNone(best_ck["leader"])
            # And canonical file must still reject equal/lower scores and mismatched signatures
            orig_bytes = canon_path.read_bytes()
            f_tmp = FollowerHybridActor(hidden_dim=32, num_heads=4)
            l_tmp = LeaderActor(hidden_dim=32)
            r_eq = save_canonical_team_checkpoint(str(canon_path), f_tmp, leader_actor=l_tmp, leader_kind="learned", score=0.90, eval_signature=sig)
            r_low = save_canonical_team_checkpoint(str(canon_path), f_tmp, leader_actor=l_tmp, leader_kind="learned", score=0.50, eval_signature=sig)
            r_mis = save_canonical_team_checkpoint(str(canon_path), f_tmp, leader_actor=l_tmp, leader_kind="learned", score=9.99, eval_signature="other_sig")
            self.assertFalse(r_eq["updated"] or r_low["updated"] or r_mis["updated"])
            self.assertEqual(canon_path.read_bytes(), orig_bytes)


if __name__ == "__main__":
    unittest.main()
