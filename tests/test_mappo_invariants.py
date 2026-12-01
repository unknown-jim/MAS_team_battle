"""MAPPO, GAE, single-head perturbation, scale invariance, and hardened canonical checkpoint tests."""

from __future__ import annotations

import errno
import io
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import torch

from mas_battle.config import BattleConfig
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle import mappo as mappo_mod
from mas_battle.mappo import TeamMAPPOTrainer, compute_team_gae, save_canonical_team_checkpoint
from mas_battle.networks import FollowerHybridActor, LeaderActor
from mas_battle.scripted import ScriptedLeaderPolicy
from mas_battle.self_play import JointTeamPolicy
from train import collect_on_policy_rollout


class MAPPOInvariantTests(unittest.TestCase):
    def test_gae_sacrifice_credit_and_cross_reset_zero_leak(self):
        # Sacrifice at t=0 -> teammate wins at t=1 (reward +5, terminated=True)
        # Episode 2 starts at t=2 with giant reward +1000 — must NOT leak into t=0 or t=1!
        rewards = torch.tensor([[0.0], [5.0], [1000.0]])
        values = torch.tensor([[0.5], [0.5], [1.0]])
        next_values = torch.tensor([[0.5], [999.0], [0.0]])  # next_values[1]=999 must be zeroed by terminated[1]=True
        terminated = torch.tensor([[False], [True], [True]])
        done = torch.tensor([[False], [True], [True]])

        adv, ret = compute_team_gae(rewards, values, next_values, terminated, done, gamma=0.99, gae_lambda=0.95)
        # At t=1: delta1 = 5.0 + 0 - 0.5 = 4.5 (no leak from t=2's +1000, no bootstrap from 999)
        self.assertAlmostEqual(float(adv[1, 0].item()), 4.5, places=5)
        # At t=0: delta0 = 0 + 0.99*0.5 - 0.5 = -0.005; adv0 = -0.005 + 0.99*0.95*4.5
        expected_adv0 = -0.005 + 0.99 * 0.95 * 4.5
        self.assertAlmostEqual(float(adv[0, 0].item()), expected_adv0, places=5)
        self.assertAlmostEqual(float(ret[1, 0].item()), 5.0, places=5)

    def test_single_head_perturbation_and_exact_on_policy_ratio(self):
        for ideal_flag in (False, True):
            cfg = BattleConfig(ideal_broadcast=ideal_flag, hidden_dim=32)
            env = BatchedTeamBattleEnv(num_followers=6, num_envs=4, config=cfg, device="cpu", auto_reset=False)
            obs = env.reset(seed=21)
            # Bring enemies close so skill_mask has active non-noop slots
            env.pos[:, 0, 1:] = torch.tensor([-0.5, 0.0])
            env.pos[:, 1, 1:] = torch.tensor([0.5, 0.0])
            obs = env.get_observations()

            actor = FollowerHybridActor(hidden_dim=32, num_heads=4)
            actor.eval()
            out = actor.act(
                obs["follower_self"][:, 0], obs["ally_ctx"][:, 0], obs["enemy_ctx"][:, 0],
                obs["skill_cand_feats"][:, 0], obs["skill_mask"][:, 0],
                deterministic=False, ideal_broadcast=ideal_flag,
            )
            B = 4 * 6
            ev0 = actor.evaluate_actions(
                obs["follower_self"][:, 0].reshape(B, -1),
                obs["ally_ctx"][:, 0].reshape(B, 6, -1),
                obs["enemy_ctx"][:, 0].reshape(B, 6, -1),
                obs["skill_cand_feats"][:, 0].reshape(B, 6, -1),
                obs["skill_mask"][:, 0].reshape(B, 7),
                out["pre_move"].reshape(B, 2),
                out["theta"].reshape(B),
                out["skill_slot"].reshape(B),
                ideal_broadcast=ideal_flag,
            )
            lr0 = ev0["logp"] - out["logp"].reshape(B)
            self.assertLess(float(lr0.abs().max().item()), 1e-5)

            # Single-head perturbation: perturb ONLY comm_alpha -> changes ratio ONLY when ideal_broadcast=False!
            with torch.no_grad():
                actor.comm_alpha.bias.add_(0.8)
            ev1 = actor.evaluate_actions(
                obs["follower_self"][:, 0].reshape(B, -1),
                obs["ally_ctx"][:, 0].reshape(B, 6, -1),
                obs["enemy_ctx"][:, 0].reshape(B, 6, -1),
                obs["skill_cand_feats"][:, 0].reshape(B, 6, -1),
                obs["skill_mask"][:, 0].reshape(B, 7),
                out["pre_move"].reshape(B, 2),
                out["theta"].reshape(B),
                out["skill_slot"].reshape(B),
                ideal_broadcast=ideal_flag,
            )
            diff_comm = (ev1["logp"] - out["logp"].reshape(B)).abs().max().item()
            if ideal_flag:
                self.assertLess(diff_comm, 1e-5)
            else:
                self.assertGreater(diff_comm, 1e-2)

    def test_all_dead_minibatch_no_nan_and_multiscale_forward(self):
        cfg = BattleConfig(hidden_dim=32, actor_microbatch_rows=16)
        trainer = TeamMAPPOTrainer(cfg, device="cpu", ppo_epochs=1)
        opp = JointTeamPolicy.scripted("balanced")
        s_lead = ScriptedLeaderPolicy("balanced")

        # Verify same weights run across N=6, 10, 20 seamlessly
        for n in (6, 10, 20):
            env = BatchedTeamBattleEnv(num_followers=n, num_envs=2, config=cfg, device="cpu", auto_reset=False)
            batch, _ = collect_on_policy_rollout(
                env, trainer, opp, rollout_steps=6, leader_kind="learned", scripted_leader=s_lead, seed=n
            )
            f_stats = trainer.update_follower(batch)
            l_stats = trainer.update_leader(batch)
            for k, v in {**f_stats, **l_stats}.items():
                self.assertTrue(torch.isfinite(torch.tensor(v)), f"Non-finite {k}={v} at N={n}")

        # All-dead minibatch must safely return 0 without NaN
        batch["follower_alive"].fill_(False)
        batch["leader_alive"].fill_(False)
        f_dead = trainer.update_follower(batch)
        l_dead = trainer.update_leader(batch)
        self.assertEqual(f_dead["active_rows"], 0.0)
        self.assertEqual(l_dead["cmd_rows"], 0.0)

    def test_leader_independent_waypoint_kl_early_stop(self):
        cfg = BattleConfig(hidden_dim=32, leader_cmd_interval=10)
        trainer = TeamMAPPOTrainer(cfg, device="cpu", ppo_epochs=3, target_kl=10.0, leader_wp_target_kl=1e-4)
        env = BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        opp = JointTeamPolicy.scripted("balanced")
        batch, _ = collect_on_policy_rollout(
            env, trainer, opp, rollout_steps=12, leader_kind="learned",
            scripted_leader=ScriptedLeaderPolicy("balanced"), seed=33,
        )
        # Perturb wp_mean strongly so wp_kl >> leader_wp_target_kl while move_kl == 0!
        with torch.no_grad():
            trainer.leader_actor.wp_mean.bias.add_(1.5)
        l_stats = trainer.update_leader(batch)
        self.assertEqual(l_stats["early_stopped"], 1.0)
        # Triggering wp_kl must be recorded (not 0.0!)
        self.assertGreater(l_stats["wp_kl"], 1.5 * trainer.leader_wp_target_kl)

        # Inactive pre_wp filled with NaN must NOT raise ValueError
        bad_batch = {k: v.clone() for k, v in batch.items()}
        bad_batch["leader_pre_wp"][~bad_batch["cmd_active"]] = float("nan")
        l_stats_nan = trainer.update_leader(bad_batch)
        self.assertTrue(torch.isfinite(torch.tensor(l_stats_nan["wp_kl"])))

    def test_r1_fixes_rollout_continuation_width_gate_and_pfsp_draws(self):
        # 1) Multi-rollout continuation reaches max_steps=250 timeout naturally
        cfg = BattleConfig(max_steps=250, attack_damage=0.0, hidden_dim=32)
        env = BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=99)
        trainer = TeamMAPPOTrainer(cfg, device="cpu", ppo_epochs=1)
        opp = JointTeamPolicy.scripted("balanced")
        s_lead = ScriptedLeaderPolicy("balanced")
        _, st1 = collect_on_policy_rollout(env, trainer, opp, rollout_steps=128, leader_kind="scripted", scripted_leader=s_lead, reset_env=False)
        _, st2 = collect_on_policy_rollout(env, trainer, opp, rollout_steps=128, leader_kind="scripted", scripted_leader=s_lead, reset_env=False)
        self.assertEqual(st1["episodes"], 0.0)
        self.assertEqual(st2["episodes"], 2.0)

        # 2) Different network width must NOT bypass eval_signature or score protection; mismatched follower/leader rejected
        f32 = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l32 = LeaderActor(hidden_dim=32)
        f64 = FollowerHybridActor(hidden_dim=64, num_heads=4)
        l64 = LeaderActor(hidden_dim=64)
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best_team_mappo.pt"
            save_canonical_team_checkpoint(str(ckpt), f32, leader_actor=l32, leader_kind="learned", score=100.0, eval_signature="sig_32")
            orig = ckpt.read_bytes()

            r_diff_sig = save_canonical_team_checkpoint(str(ckpt), f64, leader_actor=l64, leader_kind="learned", score=1.0, eval_signature="sig_64")
            self.assertFalse(r_diff_sig["updated"])
            self.assertEqual(r_diff_sig["reason"], "eval_signature_mismatch")
            self.assertEqual(ckpt.read_bytes(), orig)

            r_diff_low = save_canonical_team_checkpoint(str(ckpt), f64, leader_actor=l64, leader_kind="learned", score=1.0, eval_signature="sig_32")
            self.assertFalse(r_diff_low["updated"])
            self.assertEqual(r_diff_low["reason"], "existing_better_or_equal")
            self.assertEqual(ckpt.read_bytes(), orig)

            with self.assertRaises(ValueError):
                save_canonical_team_checkpoint(str(ckpt), f32, leader_actor=l64, leader_kind="learned", score=200.0, eval_signature="sig_32")
            self.assertEqual(ckpt.read_bytes(), orig)

        # 3) PFSP fractional draw accounting is invariant to batching
        from mas_battle.self_play import PFSPOpponentPool
        p1 = PFSPOpponentPool(32, 4)
        p2 = PFSPOpponentPool(32, 4)
        p1.record_result(p1.entries[0], 2.0, 4, 1000.0)
        for _ in range(4):
            p2.record_result(p2.entries[0], 0.5, 1, 1000.0)
        self.assertAlmostEqual(p1.entries[0].wins_against, 2.0, places=6)
        self.assertAlmostEqual(p2.entries[0].wins_against, 2.0, places=6)

    def test_canonical_checkpoint_protections_stat_eio_short_read_oom_and_zero_rng(self):
        f_actor = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l_actor = LeaderActor(hidden_dim=32)

        with TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "best_team_mappo.pt"
            r0 = save_canonical_team_checkpoint(
                str(ckpt_path), f_actor, leader_actor=l_actor, leader_kind="learned",
                score=100.0, eval_signature="sig_v1", metrics={"anchor_win_rate": 0.9},
            )
            self.assertTrue(r0["updated"])
            healthy_bytes = ckpt_path.read_bytes()

            # 1) Mismatched signature must keep healthy original
            r_sig = save_canonical_team_checkpoint(
                str(ckpt_path), f_actor, leader_actor=l_actor, leader_kind="learned",
                score=200.0, eval_signature="sig_other",
            )
            self.assertFalse(r_sig["updated"])
            self.assertEqual(r_sig["reason"], "eval_signature_mismatch")
            self.assertEqual(ckpt_path.read_bytes(), healthy_bytes)

            # 2) Target-specific os.stat EIO propagates and never clobbers
            real_stat = mappo_mod.os.stat
            stat_hits = {"n": 0}

            def stat_eio(p, *args, **kwargs):
                if str(p) == str(ckpt_path):
                    stat_hits["n"] += 1
                    raise OSError(errno.EIO, "stat EIO")
                return real_stat(p, *args, **kwargs)

            with patch.object(mappo_mod.os, "stat", side_effect=stat_eio):
                with self.assertRaises(OSError) as cm:
                    save_canonical_team_checkpoint(
                        str(ckpt_path), f_actor, leader_actor=l_actor, leader_kind="learned",
                        score=1.0, eval_signature="sig_v1",
                    )
                self.assertEqual(cm.exception.errno, errno.EIO)
            self.assertEqual(stat_hits["n"], 1)
            self.assertEqual(ckpt_path.read_bytes(), healthy_bytes)

            # 3) Single transient short-read triggers re-read verification and keeps 100.0
            real_load = torch.load
            calls = {"n": 0}

            def flaky_load(f, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("PytorchStreamReader failed reading zip archive: failed finding central directory")
                return real_load(f, *args, **kwargs)

            with patch.object(mappo_mod.torch, "load", side_effect=flaky_load):
                r_flaky = save_canonical_team_checkpoint(
                    str(ckpt_path), f_actor, leader_actor=l_actor, leader_kind="learned",
                    score=1.0, eval_signature="sig_v1",
                )
            self.assertFalse(r_flaky["updated"])
            self.assertEqual(r_flaky["reason"], "existing_better_or_equal")
            self.assertEqual(ckpt_path.read_bytes(), healthy_bytes)

            # 4) Typed OOM during validation propagates and never clobbers
            oom_cls = getattr(torch, "OutOfMemoryError", MemoryError)
            with patch.object(mappo_mod.copy, "deepcopy", side_effect=oom_cls("OOM")):
                with self.assertRaises(oom_cls):
                    save_canonical_team_checkpoint(
                        str(ckpt_path), f_actor, leader_actor=l_actor, leader_kind="learned",
                        score=1.0, eval_signature="sig_v1",
                    )
            self.assertEqual(ckpt_path.read_bytes(), healthy_bytes)

            # 5) Zero RNG side-effect even when comparing scripted candidate against learned checkpoint
            torch.manual_seed(7101)
            expected_seq = torch.rand(4)
            torch.manual_seed(7101)
            r_keep = save_canonical_team_checkpoint(
                str(ckpt_path), f_actor, leader_kind="scripted",
                score=1.0, eval_signature="sig_v1",
            )
            actual_seq = torch.rand(4)
            self.assertFalse(r_keep["updated"])
            self.assertTrue(torch.equal(expected_seq, actual_seq))

            # 6) Genuine truncated pickle (struct.error) on existing file recovers cleanly while still validating new bytes
            real_load_6 = mappo_mod.torch.load
            existing_bytes_6 = ckpt_path.read_bytes()

            def _struct_err_on_existing(f_arg, *a, **kw):
                if isinstance(f_arg, (str, Path)) and str(f_arg) == str(ckpt_path):
                    raise struct.error("unpack requires 2 bytes")
                if isinstance(f_arg, io.BytesIO) and f_arg.getvalue() == existing_bytes_6:
                    raise struct.error("unpack requires 2 bytes")
                return real_load_6(f_arg, *a, **kw)

            with patch.object(mappo_mod.torch, "load", side_effect=_struct_err_on_existing):
                r_rec = save_canonical_team_checkpoint(
                    str(ckpt_path), f_actor, leader_actor=l_actor, leader_kind="learned",
                    score=5.0, eval_signature="sig_v1",
                )
            self.assertTrue(r_rec["updated"])
            self.assertEqual(r_rec["reason"], "schema_changed_or_unreadable")
            reloaded = JointTeamPolicy.from_checkpoint(str(ckpt_path), device="cpu")
            self.assertEqual(reloaded.leader_kind, "learned")


if __name__ == "__main__":
    unittest.main()
