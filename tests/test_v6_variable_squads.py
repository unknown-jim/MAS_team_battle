"""Comprehensive v6 test suite: variable squad count M, permutation equivariance,
C_2 symmetry on 40m & 80m arenas, zero global leak, mixed-(N, M) BC/PPO, schema hardening,
and 80m x 80m M=4 evaluation & rendering.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from evaluate import evaluate_checkpoint_suite
from mas_battle.config import (
    BattleConfig,
    CRITIC_SQUAD_DIM,
    ENTITY_FEAT_DIM,
    LEADER_ENTITY_FEAT_DIM,
    LEADER_SELF_DIM,
    LEADER_SQUAD_FEAT_DIM,
    MAX_VANTAGE_POINTS,
    OBS_VERSION,
    REPO_ROOT,
    VANTAGE_FEAT_DIM,
    assign_squads_and_roles,
    normalize_scale_specs,
    parse_scale_spec,
)
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.league import save_league_pool_entry
from mas_battle.mappo import (
    CheckpointSchemaMismatchError,
    TeamMAPPOTrainer,
    _validate_actor_buffers,
    promote_canonical_via_h2h,
    save_canonical_team_checkpoint,
    save_stage_checkpoint,
)
from mas_battle.networks import (
    FollowerHybridActor,
    LeaderActor,
    TeamSetValue,
    _MaskedSquadSelfAttention,
    _masked_mean_max,
)
from mas_battle.scripted import ScriptedLeaderPolicy
from mas_battle.self_play import JointTeamPolicy, PFSPOpponentPool, compute_base_protocol_signature
from train import _concat_bc_datasets, collect_leader_bc_dataset, collect_on_policy_rollout, run_training


class V6VariableSquadsTests(unittest.TestCase):
    def test_variable_squad_assignment_scale_specs_and_spawn_feasibility(self):
        # 1) assign_squads_and_roles across arbitrary M >= 1
        for n, m in ((4, 1), (6, 2), (7, 2), (12, 3), (20, 4), (24, 6), (32, 4), (24, 8)):
            roles, squads = assign_squads_and_roles(n, m)
            self.assertEqual(len(roles), 1 + n)
            self.assertEqual(len(squads), 1 + n)
            self.assertEqual(squads[0], -1)
            for sq in range(m):
                members = [i for i in range(1, 1 + n) if squads[i] == sq]
                self.assertGreaterEqual(len(members), 2)
                sq_roles = {roles[i] for i in members}
                self.assertEqual(sq_roles, {1, 2}, f"Squad {sq} must be mixed Attacker+Healer")

        for bad_n, bad_m in ((3, 2), (5, 3), (6, 0), (6, -1), (True, 2), (6, True)):
            with self.assertRaises(ValueError):
                assign_squads_and_roles(bad_n, bad_m)

        # 2) normalize_scale_specs & parse_scale_spec validation (rejects str/bytes/dict & duplicates!)
        self.assertEqual(normalize_scale_specs([6, "12:3", (20, 4), "24x6"]), ((6, 2), (12, 3), (20, 4), (24, 6)))
        self.assertEqual(parse_scale_spec("12:3"), (12, 3))
        for bad_scales in ("6:2", b"6:2", {"6": 2}, [], [6, (6, 2)], [(6, 2), (6, 2)], [(4, 3)]):
            with self.assertRaises(ValueError):
                normalize_scale_specs(bad_scales)  # type: ignore[arg-type]

        # 3) Non-overlapping spawn feasibility across ALL Red-Team stress geometries (P0-3 + P1-4)
        stress_cases = [
            (20.0, 24, 6),
            (20.0, 24, 8),
            (10.0, 12, 4),
            (20.0, 32, 1),
            (20.0, 12, 3),
            (40.0, 20, 4),
            (40.0, 32, 4),
            (5.0, 6, 2),
        ]
        for ah, n, m in stress_cases:
            cfg = BattleConfig(arena_half=ah, vantage_radius=min(2.2, 0.25 * ah))
            env = BatchedTeamBattleEnv(num_followers=n, num_squads=m, num_envs=4, config=cfg, device="cpu", auto_reset=False)
            env.reset(seed=17, symmetric=True)
            _, pen, _ = env._resolve_collisions(env.pos, env.alive, max_iters=1)
            self.assertLessEqual(float(pen.max().item()), cfg.collision_tol, f"Spawn overlap on (ah={ah}, N={n}, M={m})")

        # 4) 80m x 80m M=4 cohesive staging connectivity at t=0: Leader reaches inner squads in 1 hop, all 4 squads in 2 hops!
        cfg80 = BattleConfig(arena_half=40.0, max_steps=900)
        env80 = BatchedTeamBattleEnv(num_followers=20, num_squads=4, num_envs=2, config=cfg80, device="cpu", auto_reset=False)
        env80.reset(seed=23, symmetric=True)
        adj = env80.prev_comm_adj[0, 0]  # (A, A): adj[rx, tx]
        hop1 = adj[1:, 0]  # followers directly receiving from Leader
        self.assertTrue(bool(hop1.any().item()), "Leader must reach at least one squad directly at t=0 on 80m x 80m!")
        hop2 = hop1 | (adj[1:, 1:] & hop1.unsqueeze(0)).any(dim=-1)
        for sq in range(4):
            sq_m = (env80.follower_squads == sq)
            self.assertTrue(bool((hop2 & sq_m).any().item()), f"Squad {sq} unreachable within 2 hops at t=0 on 80m x 80m!")

    def test_exact_c2_mirror_equivariance_for_odd_and_even_m_on_40m_and_80m(self):
        torch.manual_seed(19)
        f_actor = FollowerHybridActor(hidden_dim=32, num_heads=4).eval()
        l_actor = LeaderActor(hidden_dim=32, num_heads=4).eval()
        learned_pol = JointTeamPolicy("learned", "learned", "learned", leader_actor=l_actor, follower_actor=f_actor)

        for ah, n, m in ((20.0, 4, 1), (20.0, 6, 2), (20.0, 12, 3), (20.0, 20, 4), (40.0, 20, 4)):
            cfg = BattleConfig(arena_half=ah, max_steps=40, hidden_dim=32, num_heads=4)
            scripted_pol = JointTeamPolicy.scripted("balanced", arena_half=ah)
            for pol in (scripted_pol, learned_pol):
                env = BatchedTeamBattleEnv(num_followers=n, num_squads=m, num_envs=2, config=cfg, device="cpu", auto_reset=False)
                obs = env.reset(seed=31 + m, symmetric=True)
                for _ in range(5):
                    # Exact C_2 symmetry of canonical obs between team 0 and team 1
                    for k in ("follower_self", "leader_self", "leader_squad_feats", "critic_global", "critic_self_squads"):
                        self.assertLess(float((obs[k][:, 0] - obs[k][:, 1]).abs().max().item()), 1e-5, f"C_2 obs diff in {k} for M={m}")
                    a0 = pol.act(obs, team=0, deterministic=True)
                    a1 = pol.act(obs, team=1, deterministic=True)
                    self.assertLess(float((a0["leader_wp"] - a1["leader_wp"]).abs().max().item()), 1e-5)
                    obs, rew, _, _ = env.step(
                        torch.stack([a0["follower_move"], a1["follower_move"]], dim=1),
                        torch.stack([a0["follower_theta"], a1["follower_theta"]], dim=1),
                        torch.stack([a0["follower_skill"], a1["follower_skill"]], dim=1),
                        torch.stack([a0["leader_move"], a1["leader_move"]], dim=1),
                        torch.stack([a0["leader_wp"], a1["leader_wp"]], dim=1),
                    )
                    self.assertLess(float((env.pos[:, 0] + env.pos[:, 1]).abs().max().item()), 1e-4)
                    self.assertLess(float((env.leader_waypoints[:, 0] + env.leader_waypoints[:, 1]).abs().max().item()), 1e-4)
                    self.assertLess(float((rew[:, 0] - rew[:, 1]).abs().max().item()), 1e-5)

    def test_exact_squad_id_permutation_equivariance_leader_scripted_follower_and_critic(self):
        torch.manual_seed(29)
        cfg = BattleConfig(hidden_dim=32, num_heads=4)
        env = BatchedTeamBattleEnv(num_followers=20, num_squads=4, num_envs=3, config=cfg, device="cpu", auto_reset=False)
        obs = env.reset(seed=41, symmetric=True)
        # Advance 2 ticks with distinct waypoints so commands & beliefs are active
        wp_init = torch.tensor([[[0.2, 0.7], [0.4, 0.25], [0.5, -0.3], [0.1, -0.8]]] * 2, dtype=torch.float32).unsqueeze(0).expand(3, 2, 4, 2)
        obs, _, _, _ = env.step(
            torch.zeros(3, 2, 20, 2), torch.full((3, 2, 20), 0.9), torch.zeros(3, 2, 20, dtype=torch.long),
            torch.zeros(3, 2, 2), wp_init,
        )

        # Arbitrary non-trivial permutation pi of 4 squads: new_sq = inv_perm[old_sq], new_tensor[:, j] = old_tensor[:, perm[j]]
        perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(4, dtype=torch.long)

        def _remap_sq_idx(sq_idx: torch.Tensor) -> torch.Tensor:
            return torch.where(sq_idx >= 0, inv_perm[sq_idx.clamp(min=0)], sq_idx)

        # 1) LeaderActor permutation equivariance
        l_actor = LeaderActor(hidden_dim=32, num_heads=4).eval()
        with torch.no_grad():
            mm0, mls0, wm0, wls0 = l_actor.distribution_params(
                obs["leader_self"][:, 0], obs["leader_ally_feats"][:, 0], obs["leader_ally_mask"][:, 0],
                obs["leader_ally_squad_idx"][:, 0],
                obs["leader_enemy_feats"][:, 0], obs["leader_enemy_mask"][:, 0],
                obs["leader_vantage_feats"][:, 0], obs["leader_vantage_mask"][:, 0],
                obs["leader_squad_feats"][:, 0], obs["leader_squad_mask"][:, 0],
            )
            act0 = l_actor.act(
                obs["leader_self"][:, 0], obs["leader_ally_feats"][:, 0], obs["leader_ally_mask"][:, 0],
                obs["leader_ally_squad_idx"][:, 0],
                obs["leader_enemy_feats"][:, 0], obs["leader_enemy_mask"][:, 0],
                obs["leader_vantage_feats"][:, 0], obs["leader_vantage_mask"][:, 0],
                obs["leader_squad_feats"][:, 0], obs["leader_squad_mask"][:, 0],
                obs["cmd_active"][:, 0], deterministic=True,
            )

            mm1, mls1, wm1, wls1 = l_actor.distribution_params(
                obs["leader_self"][:, 0], obs["leader_ally_feats"][:, 0], obs["leader_ally_mask"][:, 0],
                _remap_sq_idx(obs["leader_ally_squad_idx"][:, 0]),
                obs["leader_enemy_feats"][:, 0], obs["leader_enemy_mask"][:, 0],
                obs["leader_vantage_feats"][:, 0], obs["leader_vantage_mask"][:, 0],
                obs["leader_squad_feats"][:, 0][:, perm], obs["leader_squad_mask"][:, 0][:, perm],
            )
            act1 = l_actor.act(
                obs["leader_self"][:, 0], obs["leader_ally_feats"][:, 0], obs["leader_ally_mask"][:, 0],
                _remap_sq_idx(obs["leader_ally_squad_idx"][:, 0]),
                obs["leader_enemy_feats"][:, 0], obs["leader_enemy_mask"][:, 0],
                obs["leader_vantage_feats"][:, 0], obs["leader_vantage_mask"][:, 0],
                obs["leader_squad_feats"][:, 0][:, perm], obs["leader_squad_mask"][:, 0][:, perm],
                obs["cmd_active"][:, 0], deterministic=True,
            )

        self.assertLess(float((mm0 - mm1).abs().max().item()), 1e-5)
        self.assertLess(float((mls0 - mls1).abs().max().item()), 1e-5)
        self.assertLess(float((act0["eff_ttl_ally"] - act1["eff_ttl_ally"]).abs().max().item()), 1e-5)
        self.assertLess(float((act0["eff_ttl_enemy"] - act1["eff_ttl_enemy"]).abs().max().item()), 1e-5)
        self.assertLess(float((wm0[:, perm] - wm1).abs().max().item()), 1e-5)
        self.assertLess(float((wls0[:, perm] - wls1).abs().max().item()), 1e-5)
        self.assertLess(float((act0["waypoints"][:, perm] - act1["waypoints"]).abs().max().item()), 1e-5)

        # 2) ScriptedLeaderPolicy strict Squad-ID permutation equivariance across ALL 3 styles (P1-2!)
        obs_perm = {k: v.clone() for k, v in obs.items()}
        obs_perm["leader_squad_feats"] = obs["leader_squad_feats"][:, :, perm]
        obs_perm["leader_squad_mask"] = obs["leader_squad_mask"][:, :, perm]
        obs_perm["leader_ally_squad_idx"] = _remap_sq_idx(obs["leader_ally_squad_idx"])
        for style in ("balanced", "aggressive", "defensive"):
            sl = ScriptedLeaderPolicy(style, arena_half=cfg.arena_half)
            lm0, lwp0 = sl.act(obs, team=0)
            lm1, lwp1 = sl.act(obs_perm, team=0)
            self.assertLess(float((lm0 - lm1).abs().max().item()), 1e-5, f"ScriptedLeader({style}) move not invariant")
            self.assertLess(float((lwp0[:, perm] - lwp1).abs().max().item()), 1e-5, f"ScriptedLeader({style}) wp not equivariant")

        # 3) TeamSetValue strict Squad-ID permutation invariance (P1-1: Leader rep_wp must be 0!)
        self.assertEqual(float(obs["critic_self_entities"][:, :, 0, 10:12].abs().max().item()), 0.0)
        self.assertEqual(float(obs["critic_opp_entities"][:, :, 0, 10:12].abs().max().item()), 0.0)
        v_net = TeamSetValue(hidden_dim=32).eval()
        with torch.no_grad():
            v0 = v_net(
                obs["critic_self_entities"][:, 0], obs["critic_self_mask"][:, 0],
                obs["critic_opp_entities"][:, 0], obs["critic_opp_mask"][:, 0],
                obs["critic_self_squads"][:, 0], obs["critic_self_squad_mask"][:, 0],
                obs["critic_opp_squads"][:, 0], obs["critic_opp_squad_mask"][:, 0],
                obs["critic_global"][:, 0], obs["critic_vantage_feats"][:, 0], obs["critic_vantage_mask"][:, 0],
            )
            v1 = v_net(
                obs["critic_self_entities"][:, 0], obs["critic_self_mask"][:, 0],
                obs["critic_opp_entities"][:, 0], obs["critic_opp_mask"][:, 0],
                obs["critic_self_squads"][:, 0][:, perm], obs["critic_self_squad_mask"][:, 0][:, perm],
                obs["critic_opp_squads"][:, 0][:, perm], obs["critic_opp_squad_mask"][:, 0][:, perm],
                obs["critic_global"][:, 0], obs["critic_vantage_feats"][:, 0], obs["critic_vantage_mask"][:, 0],
            )
        self.assertLess(float((v0 - v1).abs().max().item()), 1e-5)

        # 4) Enemy same_squad channel (ch 9) MUST be strictly 0.0 even when Blue squad 0 sees Red squad 0! (P1-5)
        env.pos[0, 1, 1] = env.pos[0, 0, 1] + torch.tensor([1.5, 0.0])  # Red follower 1 (sq 0) right next to Blue follower 1 (sq 0)
        obs_close = env.get_observations()
        self.assertTrue(bool((obs_close["enemy_ctx"][0, 0, 0, :, -1] > 0.5).any().item()))
        self.assertEqual(float(obs_close["enemy_ctx"][:, :, :, :, 9].abs().max().item()), 0.0)

    def test_zero_global_leak_in_leader_squad_tokens_and_ally_squad_idx(self):
        cfg = BattleConfig(hidden_dim=32, num_heads=4)
        env = BatchedTeamBattleEnv(num_followers=12, num_squads=3, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=55, symmetric=False)
        # Put Blue squad 2 (indices 9..12) completely out of Leader FOV and clear belief tables
        env.pos[0, 0, 0] = torch.tensor([-16.0, 0.0])
        env.pos[0, 0, 9:13] = torch.tensor([[14.0, -14.0], [15.0, -14.0], [16.0, -14.0], [17.0, -14.0]])
        env.bel_ally_tick.fill_(-1)
        env.bel_ally_alive.fill_(False)
        env.direct_ally_seen.fill_(False)
        env._refresh_direct_beliefs()
        obs_a = env.get_observations()
        # Unseen allies MUST have leader_ally_mask == False and leader_ally_squad_idx == -1!
        self.assertFalse(bool(obs_a["leader_ally_mask"][0, 0, 8:].any().item()))
        self.assertTrue(bool((obs_a["leader_ally_squad_idx"][0, 0, 8:] == -1).all().item()))

        # Kill and teleport unseen squad 2 members -> Leader obs & LeaderActor outputs MUST NOT CHANGE AT ALL!
        env.alive[0, 0, 9:13] = False
        env.hp[0, 0, 9:13] = 0.0
        env.pos[0, 0, 9:13] = torch.tensor([[0.0, 18.0], [1.0, 18.0], [2.0, 18.0], [3.0, 18.0]])
        obs_b = env.get_observations()
        for k in ("leader_self", "leader_ally_feats", "leader_ally_mask", "leader_ally_squad_idx", "leader_squad_feats", "leader_squad_mask"):
            self.assertTrue(torch.equal(obs_a[k][:, 0], obs_b[k][:, 0]), f"Global leak detected in {k}")

        # Dead Leader -> all-False leader_squad_mask & all-zero leader_squad_feats
        env.alive[0, 0, 0] = False
        obs_dead = env.get_observations()
        self.assertFalse(bool(obs_dead["leader_squad_mask"][0, 0].any().item()))
        self.assertEqual(float(obs_dead["leader_squad_feats"][0, 0].abs().max().item()), 0.0)

    def test_m_zero_edge_cases_nan_inactive_slots_and_mixed_m_bc_padding_isolation(self):
        # 1) M == 0 and B == 0 edge cases (P0-2)
        z_empty = _masked_mean_max(torch.zeros(2, 0, 8, requires_grad=True), torch.zeros(2, 0, dtype=torch.bool))
        self.assertEqual(tuple(z_empty.shape), (2, 16))
        z_empty.sum().backward()

        sq_attn = _MaskedSquadSelfAttention(32, num_heads=4)
        for shp in ((2, 0, 32), (0, 3, 32), (0, 0, 32)):
            x0 = torch.zeros(shp, requires_grad=True)
            m0 = torch.zeros(shp[:2], dtype=torch.bool)
            y0 = sq_attn(x0, m0)
            self.assertEqual(tuple(y0.shape), shp)
            y0.sum().backward()

        l_actor = LeaderActor(hidden_dim=32, num_heads=4)
        mm, mls, wm, wls = l_actor.distribution_params(
            torch.randn(2, LEADER_SELF_DIM),
            torch.randn(2, 4, LEADER_ENTITY_FEAT_DIM), torch.ones(2, 4, dtype=torch.bool), torch.full((2, 4), -1, dtype=torch.long),
            torch.randn(2, 5, LEADER_ENTITY_FEAT_DIM), torch.ones(2, 5, dtype=torch.bool),
            torch.randn(2, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM), torch.ones(2, MAX_VANTAGE_POINTS, dtype=torch.bool),
            torch.zeros(2, 0, LEADER_SQUAD_FEAT_DIM), torch.zeros(2, 0, dtype=torch.bool),
        )
        self.assertEqual(tuple(wm.shape), (2, 0, 2))
        self.assertEqual(tuple(wls.shape), (2, 0, 2))
        act_m0 = l_actor.act(
            torch.randn(2, LEADER_SELF_DIM),
            torch.randn(2, 4, LEADER_ENTITY_FEAT_DIM), torch.ones(2, 4, dtype=torch.bool), torch.full((2, 4), -1, dtype=torch.long),
            torch.randn(2, 5, LEADER_ENTITY_FEAT_DIM), torch.ones(2, 5, dtype=torch.bool),
            torch.randn(2, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM), torch.ones(2, MAX_VANTAGE_POINTS, dtype=torch.bool),
            torch.zeros(2, 0, LEADER_SQUAD_FEAT_DIM), torch.zeros(2, 0, dtype=torch.bool),
            torch.ones(2, dtype=torch.bool),
        )
        self.assertEqual(tuple(act_m0["waypoints"].shape), (2, 0, 2))

        # 2) NaN in inactive pre_wp / old_lp_wp_sq MUST NOT crash or produce NaN gradients (P0-1)
        cfg = BattleConfig(max_steps=30, hidden_dim=32, num_heads=4)
        trainer = TeamMAPPOTrainer(cfg, device="cpu")
        env = BatchedTeamBattleEnv(num_followers=12, num_squads=3, num_envs=4, config=cfg, device="cpu", auto_reset=False)
        opp = JointTeamPolicy.scripted("balanced")
        batch, _ = collect_on_policy_rollout(
            env, trainer, opp, rollout_steps=12, leader_kind="learned",
            scripted_leader=ScriptedLeaderPolicy("balanced"), reset_env=True,
        )
        inactive_sq = (~batch["cmd_active"].unsqueeze(-1)) | (~batch["leader_squad_mask"])
        self.assertTrue(bool(inactive_sq.any().item()))
        batch["leader_pre_wp"][inactive_sq] = float("nan")
        batch["leader_old_logp_wp_sq"][inactive_sq] = float("nan")
        l_st = trainer.update_leader(batch)
        self.assertTrue(all(torch.isfinite(torch.tensor(float(v))).item() for v in l_st.values()))
        for p in trainer.leader_actor.parameters():
            self.assertTrue(bool(torch.isfinite(p).all().item()))

        # 3) Mixed-(N, M) BC padding isolation ((6,2) + (12,3) -> max_N=12, max_M=3) + empty concat alignment (P1-3)
        pool = PFSPOpponentPool(cfg.hidden_dim, cfg.num_heads)
        bc_envs = {
            (6, 2): BatchedTeamBattleEnv(num_followers=6, num_squads=2, num_envs=2, config=cfg, device="cpu", auto_reset=True),
            (12, 3): BatchedTeamBattleEnv(num_followers=12, num_squads=3, num_envs=2, config=cfg, device="cpu", auto_reset=True),
        }
        ds, diag = collect_leader_bc_dataset(
            bc_envs, [(6, 2), (12, 3)], trainer, pool, ScriptedLeaderPolicy("balanced"),
            rollout_steps=12, rollouts_per_opp_block=1, use_learned_leader=False,
            ideal_broadcast=False, seed=37, blocks_per_scale=1,
        )
        self.assertEqual(ds["leader_ally_feats"].shape[1], 12)
        self.assertEqual(ds["leader_squad_feats"].shape[1], 3)
        self.assertEqual(tuple(ds["target_wp"].shape[1:]), (3, 2))
        self.assertIn("6x2", diag["by_scale"])
        self.assertIn("12x3", diag["by_scale"])
        # Verify padded ally_squad_idx on M=2 rows is strictly -1!
        m2_rows = ~ds["leader_squad_mask"][:, 2]
        self.assertTrue(bool(m2_rows.any().item()))
        self.assertTrue(bool((ds["leader_ally_squad_idx"][m2_rows, 6:] == -1).all().item()))

        # Verify padded squad slot target_wp=9999.0 does NOT change BC loss/weights at all (exact zero grad on padded slots!)
        ds_mut = {k: v.clone() for k, v in ds.items()}
        ds_mut["target_wp"][~ds_mut["leader_squad_mask"]] = 9999.0
        ds_mut["leader_squad_feats"][~ds_mut["leader_squad_mask"]] = 9999.0
        t1 = TeamMAPPOTrainer(cfg, device="cpu")
        t2 = TeamMAPPOTrainer(cfg, device="cpu")
        t2.leader_actor.load_state_dict(t1.leader_actor.state_dict(), strict=True)
        torch.manual_seed(101)
        r1 = t1.train_leader_bc(ds, num_steps=5, batch_size=32)
        torch.manual_seed(101)
        r2 = t2.train_leader_bc(ds_mut, num_steps=5, batch_size=32)
        self.assertAlmostEqual(r1["wp_mse"], r2["wp_mse"], places=5)
        for k, v in t1.leader_actor.state_dict().items():
            self.assertTrue(torch.allclose(v, t2.leader_actor.state_dict()[k], atol=1e-6), f"Padded slot leaked into {k}")

        # Verify active_wp all-False (cmd_active=True but leader_squad_mask all-False) produces zero NaN!
        ds_no_sq = {k: v[:4].clone() for k, v in ds.items()}
        ds_no_sq["cmd_active"].fill_(True)
        ds_no_sq["leader_squad_mask"].fill_(False)
        r_nosq = t1.train_leader_bc(ds_no_sq, num_steps=2, batch_size=4)
        self.assertTrue(all(torch.isfinite(torch.tensor(float(v))).item() for v in r_nosq.values()))

        # Verify _concat_bc_datasets aligns even ALL-EMPTY datasets of different (N, M) to global (max_n, max_a, max_m)
        ds_e1, _ = collect_leader_bc_dataset(
            bc_envs, [(6, 2)], trainer, pool, ScriptedLeaderPolicy("balanced"),
            rollout_steps=0, rollouts_per_opp_block=1, use_learned_leader=False, ideal_broadcast=False, seed=1,
        )
        ds_e2, _ = collect_leader_bc_dataset(
            bc_envs, [(12, 3)], trainer, pool, ScriptedLeaderPolicy("balanced"),
            rollout_steps=0, rollouts_per_opp_block=1, use_learned_leader=False, ideal_broadcast=False, seed=2,
        )
        ds_ecat = _concat_bc_datasets([ds_e1, ds_e2])
        self.assertEqual(ds_ecat["leader_ally_feats"].shape[1], 12)
        self.assertEqual(ds_ecat["leader_enemy_feats"].shape[1], 13)
        self.assertEqual(ds_ecat["leader_squad_feats"].shape[1], 3)

    def test_ppo_on_policy_parity_and_m_invariant_kl_guard_across_m1_2_3_4(self):
        torch.manual_seed(73)
        actor = LeaderActor(hidden_dim=32, num_heads=4).eval()
        kl_vals = []
        for m in (1, 2, 3, 4):
            env = BatchedTeamBattleEnv(num_followers=max(4, 3 * m), num_squads=m, num_envs=128, config=BattleConfig(hidden_dim=32, num_heads=4), device="cpu", auto_reset=False)
            obs = env.reset(seed=70 + m, symmetric=True)
            cmd = torch.ones(128, dtype=torch.bool)
            with torch.no_grad():
                out = actor.act(
                    obs["leader_self"][:, 0], obs["leader_ally_feats"][:, 0], obs["leader_ally_mask"][:, 0],
                    obs["leader_ally_squad_idx"][:, 0],
                    obs["leader_enemy_feats"][:, 0], obs["leader_enemy_mask"][:, 0],
                    obs["leader_vantage_feats"][:, 0], obs["leader_vantage_mask"][:, 0],
                    obs["leader_squad_feats"][:, 0], obs["leader_squad_mask"][:, 0],
                    cmd, deterministic=False,
                )
                ev0 = actor.evaluate_actions(
                    obs["leader_self"][:, 0], obs["leader_ally_feats"][:, 0], obs["leader_ally_mask"][:, 0],
                    obs["leader_ally_squad_idx"][:, 0],
                    obs["leader_enemy_feats"][:, 0], obs["leader_enemy_mask"][:, 0],
                    obs["leader_vantage_feats"][:, 0], obs["leader_vantage_mask"][:, 0],
                    obs["leader_squad_feats"][:, 0], obs["leader_squad_mask"][:, 0],
                    out["pre_move"], out["pre_wp"], cmd,
                )
            self.assertTrue(torch.equal(out["logp"], ev0["logp"]))
            self.assertTrue(torch.equal(out["logp_wp_sq"], ev0["logp_wp_sq"]))

            # Uniform per-squad bias shift -> 2-squad equivalent k3_wp stays tightly constant independent of M!
            old_bias = actor.wp_mean.bias.clone()
            with torch.no_grad():
                actor.wp_mean.bias.add_(0.25)
                ev1 = actor.evaluate_actions(
                    obs["leader_self"][:, 0], obs["leader_ally_feats"][:, 0], obs["leader_ally_mask"][:, 0],
                    obs["leader_ally_squad_idx"][:, 0],
                    obs["leader_enemy_feats"][:, 0], obs["leader_enemy_mask"][:, 0],
                    obs["leader_vantage_feats"][:, 0], obs["leader_vantage_mask"][:, 0],
                    obs["leader_squad_feats"][:, 0], obs["leader_squad_mask"][:, 0],
                    out["pre_move"], out["pre_wp"], cmd,
                )
                actor.wp_mean.bias.copy_(old_bias)
            lr_sq = torch.clamp(ev1["logp_wp_sq"] - out["logp_wp_sq"], -20.0, 20.0)
            k3_2eq = float((2.0 * (torch.expm1(lr_sq) - lr_sq).mean()).item())
            self.assertGreater(k3_2eq, 0.0)
            kl_vals.append(k3_2eq)
        # Across M=1..4 with B=128, 2-squad-equivalent KL stays tightly constant (not scaling linearly with M!)
        self.assertLess(max(kl_vals) / max(1e-6, min(kl_vals)), 2.0)

    def test_v6_schema_num_heads_validation_v5_protection_and_80m_m4_eval_viz_smoke(self):
        self.assertEqual(OBS_VERSION, 6)
        cfg = BattleConfig(hidden_dim=32, num_heads=4, max_steps=20)
        f4 = FollowerHybridActor(hidden_dim=32, num_heads=4)
        l4 = LeaderActor(hidden_dim=32, num_heads=4)
        l8 = LeaderActor(hidden_dim=32, num_heads=8)

        # P0-4: num_heads mismatch rejected across ALL 5 save/pool entrypoints + _validate_actor_buffers!
        with self.assertRaises(ValueError):
            _validate_actor_buffers(f4.state_dict(), l8.state_dict(), leader_kind="learned", num_heads=4)
        pool = PFSPOpponentPool(32, 4)
        with self.assertRaises(ValueError):
            pool.add_snapshot("bad_nh", f4, leader_actor=l8, leader_kind="learned")
        with TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            with self.assertRaises(ValueError):
                save_stage_checkpoint(str(tdir / "s.pt"), f4, leader_actor=l8, leader_kind="learned", score=1.0, eval_signature="sig")
            with self.assertRaises(ValueError):
                save_canonical_team_checkpoint(str(tdir / "c.pt"), f4, leader_actor=l8, leader_kind="learned", score=1.0, eval_signature="sig")
            with self.assertRaises(ValueError):
                save_league_pool_entry(str(tdir / "pool"), "e1", f4, leader_actor=l8, leader_kind="learned")
            with self.assertRaises(ValueError):
                promote_canonical_via_h2h(
                    str(tdir / "h.pt"), f4, leader_actor=l8, leader_kind="learned",
                    cfg=cfg, scales=((6, 2),), games_per_anchor=2, h2h_games_per_scale=2,
                    score=1.0, eval_signature="sig",
                )

            # Protocol signature distinguishes (12, 2) vs (12, 3)!
            sig_m2 = compute_base_protocol_signature(cfg, scales=((12, 2),), games_per_anchor=2, seed=2000)
            sig_m3 = compute_base_protocol_signature(cfg, scales=((12, 3),), games_per_anchor=2, seed=2000)
            self.assertNotEqual(sig_m2, sig_m3)

            # Frozen v5 checkpoint protection: _validate_actor_buffers raises CheckpointSchemaMismatchError for obs_version=5!
            f_v5 = {k: v.clone() for k, v in f4.state_dict().items()}
            f_v5["_obs_version"] = torch.tensor(5, dtype=torch.int64)
            with self.assertRaises(CheckpointSchemaMismatchError):
                _validate_actor_buffers(f_v5, None, leader_kind="scripted")

            repo_ckpt = REPO_ROOT / "models" / "best_team_mappo.pt"
            if repo_ckpt.is_file():
                raw_repo = torch.load(repo_ckpt, map_location="cpu", weights_only=True)
                if raw_repo.get("obs_version") == 5:
                    with self.assertRaises(CheckpointSchemaMismatchError):
                        JointTeamPolicy.from_checkpoint(str(repo_ckpt), device="cpu")

            # Custom-TTL checkpoint + 80m x 80m M=4 evaluate_checkpoint_suite + GIF/keyframes rendering! (P2-4)
            l_cust = LeaderActor(hidden_dim=32, num_heads=4, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=15.0)
            ckpt_p = tdir / "v6_cust.pt"
            save_stage_checkpoint(
                str(ckpt_p), f4, leader_actor=l_cust, leader_kind="learned", score=1.2, eval_signature="sig_v6",
                max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=15.0,
            )
            gif_p = tdir / "replay_80m_m4.gif"
            png_p = tdir / "keyframes_80m_m4.png"
            rep = evaluate_checkpoint_suite(
                str(ckpt_p),
                scales=((20, 4),),
                games_per_anchor=2,
                ablation_scale=(20, 4),
                ablation_games=2,
                replay_scale=(20, 4),
                arena_half=40.0,
                max_steps=30,
                replay_gif_path=str(gif_p),
                keyframes_png_path=str(png_p),
                seed=77,
                device="cpu",
            )
            self.assertEqual(rep["arena_half"], 40.0)
            self.assertEqual(rep["max_steps"], 30)
            self.assertEqual(rep["scales"][0]["N"], 20)
            self.assertEqual(rep["scales"][0]["M"], 4)
            self.assertLessEqual(rep["scales"][0]["max_penetration"], 1e-2)
            self.assertTrue(gif_p.is_file() and gif_p.stat().st_size > 1000)
            self.assertTrue(png_p.is_file() and png_p.stat().st_size > 1000)

            # End-to-end 4-stage multi-(N, M) smoke run_training on ((6, 2), (12, 3))!
            summary = run_training(
                stage="all",
                scales=((6, 2), (12, 3)),
                num_envs=2,
                rollout_steps=8,
                stage1_iters=1,
                stage2_iters=1,
                stage3_iters=1,
                eval_interval=1,
                eval_games_per_anchor=2,
                stage1_bc_steps=2,
                stage1_bc_blocks_per_scale=1,
                stage1_critic_warmup_iters=1,
                stage3_bc_steps=2,
                stage3_bc_blocks_per_scale=1,
                stage3_critic_warmup_iters=1,
                stage3_freeze_follower_iters=0,
                league_generations=1,
                exploiter_iters=2,
                exploiter_critic_warmup_iters=1,
                league_main_iters=2,
                league_eval_games=2,
                h2h_promotion_games=2,
                cfg=BattleConfig(hidden_dim=32, num_heads=4, max_steps=16),
                device="cpu",
                out_dir=str(tdir / "run_v6"),
                canonical_path=str(tdir / "canon_v6.pt"),
                pool_dir=str(tdir / "pool_v6"),
                seed=19,
            )
            self.assertEqual(summary["scales"], [[6, 2], [12, 3]])
            self.assertIsNotNone(summary["stage4_league"])


if __name__ == "__main__":
    unittest.main()
