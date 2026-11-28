"""End-to-end Stage 1/2/3 smoke training, reload parity, 21v21 scaling eval, and 2D GIF/PNG rendering tests."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluate import evaluate_checkpoint_suite
from mas_battle.config import BattleConfig
from mas_battle.self_play import JointTeamPolicy, evaluate_matchup
from mas_battle.visualize import render_training_and_eval_summary
from train import run_training


class TrainingAndVisualizationTests(unittest.TestCase):
    def test_three_stage_training_reload_21v21_eval_and_gif(self):
        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_dir = tmp_p / "run"
            canon_path = tmp_p / "models" / "best_team_mappo.pt"
            cfg = BattleConfig(max_steps=40, hidden_dim=32, num_heads=4)

            summary = run_training(
                stage="all",
                scales=(6, 10),
                num_envs=4,
                rollout_steps=16,
                stage1_iters=2,
                stage2_iters=2,
                stage3_iters=2,
                stage3_bc_steps=4,
                stage3_bc_blocks_per_scale=1,
                stage3_critic_warmup_iters=1,
                eval_interval=2,
                eval_games_per_anchor=2,
                promote_min_anchor_floor=0.0,
                seed=19,
                device="cpu",
                out_dir=str(out_dir),
                canonical_path=str(canon_path),
                cfg=cfg,
            )

            self.assertTrue(canon_path.is_file())
            self.assertTrue((out_dir / "stage1_model.pt").is_file())
            self.assertTrue((out_dir / "stage2_model.pt").is_file())
            self.assertTrue((out_dir / "stage3_model.pt").is_file())
            self.assertEqual(
                [(h["stage"], h["stage_iter"]) for h in summary["history"]],
                [(1, 2), (2, 2), (3, 0), (3, 2)],
            )

            # Reload stage3 learned-leader checkpoint and verify deterministic re-evaluation parity
            p_a = JointTeamPolicy.from_checkpoint(str(out_dir / "stage3_model.pt"), device="cpu")
            p_b = JointTeamPolicy.from_checkpoint(str(out_dir / "stage3_model.pt"), device="cpu")
            self.assertEqual(p_a.leader_kind, "learned")
            opp = JointTeamPolicy.scripted("balanced")
            m1 = evaluate_matchup(p_a, opp, num_followers=6, num_games=4, cfg=cfg, device="cpu", seed=77, deterministic=True)
            m2 = evaluate_matchup(p_b, opp, num_followers=6, num_games=4, cfg=cfg, device="cpu", seed=77, deterministic=True)
            self.assertEqual(m1["win_rate"], m2["win_rate"])
            self.assertAlmostEqual(m1["mean_hp_margin"], m2["mean_hp_margin"], places=6)

            # Full multi-scale eval including 21v21 zero-shot (N=20) + paired ideal vs gossip + GIF/PNG export
            gif_path = tmp_p / "battle.gif"
            kf_path = tmp_p / "keyframes.png"
            sum_path = tmp_p / "summary.png"
            ev_report = evaluate_checkpoint_suite(
                str(out_dir / "stage3_model.pt"),
                scales=(6, 10, 20),
                games_per_anchor=2,
                ablation_scale=10,
                ablation_games=2,
                seed=500,
                device="cpu",
                replay_gif_path=str(gif_path),
                keyframes_png_path=str(kf_path),
                replay_scale=10,
                cfg=cfg,
            )
            self.assertEqual([r["N"] for r in ev_report["scales"]], [6, 10, 20])
            self.assertTrue(gif_path.is_file() and gif_path.stat().st_size > 1000)
            self.assertTrue(kf_path.is_file() and kf_path.stat().st_size > 1000)

            render_training_and_eval_summary(summary["history"], ev_report, sum_path)
            self.assertTrue(sum_path.is_file() and sum_path.stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
