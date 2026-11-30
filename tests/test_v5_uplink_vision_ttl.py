"""Comprehensive v5 tests: asymmetric vantage inbound/outbound links, bidirectional ally+enemy
multi-hop uplink vision gossip, confirmed death propagation & anti-resurrection, LeaderActor
differentiable adaptive TTL & signed-feature-safe weighted pooling, scripted teacher TTL filter,
custom TTL checkpoint/pool/eval contract, and frozen v4 protection.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from evaluate import evaluate_checkpoint_suite
from mas_battle.config import (
    BattleConfig,
    LEADER_ENTITY_FEAT_DIM,
    LEADER_SELF_DIM,
    MAX_VANTAGE_POINTS,
    OBS_VERSION,
    REPO_ROOT,
    VANTAGE_FEAT_DIM,
)
from mas_battle.env import BatchedTeamBattleEnv
from mas_battle.league import (
    load_league_pool_into_pfsp,
    read_league_pool_entries,
    save_league_pool_entry,
)
from mas_battle.mappo import (
    CheckpointSchemaMismatchError,
    TeamMAPPOTrainer,
    _read_team_checkpoint,
    load_team_checkpoint_for_training,
    promote_canonical_via_h2h,
    save_canonical_team_checkpoint,
    save_stage_checkpoint,
)
from mas_battle.networks import (
    FollowerHybridActor,
    LeaderActor,
    _masked_mean_max,
    _weighted_masked_mean_max,
)
from mas_battle.scripted import ScriptedLeaderPolicy
from mas_battle.self_play import (
    JointTeamPolicy,
    PFSPOpponentPool,
    compute_base_protocol_signature,
    compute_canonical_eval_signature,
    evaluate_matchup,
)


def _step_zeros(env: BatchedTeamBattleEnv, theta_norm: float | torch.Tensor = 0.0, wp: torch.Tensor | None = None):
    E, N = env.num_envs, env.num_followers
    fm = torch.zeros(E, 2, N, 2, device=env.device)
    if isinstance(theta_norm, torch.Tensor):
        th = theta_norm.to(env.device)
    else:
        th = torch.full((E, 2, N), float(theta_norm), device=env.device)
    sk = torch.zeros(E, 2, N, dtype=torch.long, device=env.device)
    lm = torch.zeros(E, 2, 2, device=env.device)
    lwp = torch.zeros(E, 2, 2, 2, device=env.device) if wp is None else wp.to(env.device)
    return env.step(fm, th, sk, lm, lwp)


def _clear_and_resense(env: BatchedTeamBattleEnv):
    env.bel_ally_pos.zero_()
    env.bel_ally_vel.zero_()
    env.bel_ally_hp.zero_()
    env.bel_ally_alive.zero_()
    env.bel_ally_tick.fill_(-1)
    env.direct_ally_seen.zero_()
    env.bel_enemy_pos.zero_()
    env.bel_enemy_vel.zero_()
    env.bel_enemy_hp.zero_()
    env.bel_enemy_alive.zero_()
    env.bel_enemy_tick.fill_(-1)
    env.direct_enemy_seen.zero_()
    env.bcast_ally_tick.fill_(-1)
    env.bcast_ally_alive.zero_()
    env.bcast_enemy_tick.fill_(-1)
    env.bcast_enemy_alive.zero_()
    env._refresh_direct_beliefs()


class V5UplinkVisionTTLTests(unittest.TestCase):
    def test_asymmetric_vantage_outbound_16m_vs_inbound_8m_and_two_hop_uplink(self):
        """P0-2 + P1-1 + P2-1: L=(0,0) on vantage, F2=(6,0), F1=(12,0), Enemy=(19,0).
        Verify:
        - Outbound L->F1 is 1-hop (12 <= 16), inbound F1->L is blocked (12 > 8).
        - Only F1 directly sees Enemy (dist 7 <= 8.5; F2 dist 13 > 8.5; L dist 19 > 17).
        - Tick 0->1 (F1 sends): F2 belief table receives Enemy (tick=0), F2 policy inputs STILL blind,
          Leader STILL blind (1-hop/tick + inbound 8m).
        - Tick 1->2 (F2 sends): Leader receives Enemy with original tick=0 (age=2, is_direct=0.0).
        - Loop silence: subsequent mutual relays never refresh tick=0; expires cleanly at age=max_cache_age+1.
        """
        cfg = BattleConfig(max_cache_age=12, min_adaptive_ttl=2.0, scripted_leader_ttl=6.0, comm_cooldown=1)
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=10, symmetric=False)
        env.vantage_mask.zero_()
        env.vantage_pos[0, 0] = torch.tensor([0.0, 0.0])
        env.vantage_mask[0, 0] = True

        # Blue: L=(0,0) on vantage, F1=(12,0) scout, F2=(6,0) relay, F3/F4 isolated at (-18, +-18)
        env.pos[0, 0, 0] = torch.tensor([0.0, 0.0])
        env.pos[0, 0, 1] = torch.tensor([12.0, 0.0])   # F1 (slot 0)
        env.pos[0, 0, 2] = torch.tensor([6.0, 0.0])    # F2 (slot 1)
        env.pos[0, 0, 3] = torch.tensor([-18.0, 18.0])
        env.pos[0, 0, 4] = torch.tensor([-18.0, -18.0])
        # Red: Enemy 1 at (19,0) -> dist to L=19 (>17), F2=13 (>8.5), F1=7 (<=8.5!); others isolated at (-18, y)
        env.pos[0, 1, 0] = torch.tensor([18.0, 18.0])
        env.pos[0, 1, 1] = torch.tensor([19.0, 0.0])   # target enemy 1
        env.pos[0, 1, 2] = torch.tensor([18.0, -18.0])
        env.pos[0, 1, 3] = torch.tensor([16.0, -18.0])
        env.pos[0, 1, 4] = torch.tensor([14.0, -18.0])
        env.vel.zero_()
        env.bcast_pos.copy_(env.pos)
        env.bcast_vel.zero_()
        on_vp = env._leader_on_vantage(env.pos, env.alive)
        self.assertTrue(bool(on_vp[0, 0].item()))
        adj = env._compute_comm_adj(env.pos, env.alive, on_vp)
        # Asymmetric vantage links: adj[rx, tx]
        self.assertTrue(bool(adj[0, 0, 1, 0].item()))   # L -> F1 (12m <= 16m)
        self.assertFalse(bool(adj[0, 0, 0, 1].item()))  # F1 -> L blocked (12m > 8m!)
        self.assertTrue(bool(adj[0, 0, 2, 1].item()))   # F1 -> F2 (6m <= 8m)
        self.assertTrue(bool(adj[0, 0, 0, 2].item()))   # F2 -> L (6m <= 8m)
        env.prev_comm_adj.copy_(adj)
        _clear_and_resense(env)

        # At t=0: ONLY F1 directly sees Enemy 1; F2 and Leader do NOT
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 1, 1].item()), 0)
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 2, 1].item()), -1)
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 0, 1].item()), -1)
        obs0 = env.get_observations()
        self.assertFalse(bool(obs0["leader_enemy_mask"][0, 0, 1].item()))
        # F1 is also outside L's 17m? No, 12m <= 17m so L sees F1 directly; move F1->no, F1 is at 12m (direct for L)

        # Move Enemy 1 out of ALL FOVs AFTER t=0 sensing so F1 ONLY ever observed Enemy 1 at t=0
        env.pos[0, 1, 1] = torch.tensor([19.5, 10.0])

        # Tick 0->1: allow ONLY F1 to send (theta_norm=1.0 on F1, 0.0 on F2 so F2 stays silent & off cooldown)
        th0 = torch.zeros(1, 2, 4)
        th0[0, 0, 0] = 1.0  # F1 triggers (has new enemy + ally intel -> delta >= 0.56 > 0.05)
        obs1, _, _, _ = _step_zeros(env, theta_norm=th0)
        # Downlink 1-hop: Leader issued seq=1 at t=0->1 and reached F1 directly (12m <= 16m)!
        self.assertEqual(int(env.known_cmd_seq[0, 0, 1].item()), 1)
        # Uplink hop 1: F2's belief table received Enemy 1 with ORIGINAL obs_tick=0!
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 2, 1].item()), 0)
        # Boundary A vs B: F2's own policy inputs (enemy_ctx & skill_cand_feats) MUST remain strictly direct FOV (blind to E1!)
        self.assertEqual(float(obs1["enemy_ctx"][0, 0, 1, :, 9].sum().item()), 0.0)
        self.assertFalse(bool(obs1["skill_mask"][0, 0, 1, 1:].any().item()))
        # Strict 1-hop/tick + inbound 8m: Leader STILL has NOT received Enemy 1!
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 0, 1].item()), -1)
        self.assertFalse(bool(obs1["leader_enemy_mask"][0, 0, 1].item()))

        # Tick 1->2: F2 triggers (theta_norm=1.0 on F2) -> delivers Enemy 1 (tick=0) to Leader!
        th1 = torch.zeros(1, 2, 4)
        th1[0, 0, 1] = 1.0  # F2 triggers
        obs2, _, _, _ = _step_zeros(env, theta_norm=th1)
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 0, 1].item()), 0)
        self.assertTrue(bool(obs2["leader_enemy_mask"][0, 0, 1].item()))
        self.assertAlmostEqual(float(obs2["leader_enemy_feats"][0, 0, 1, 10].item()), 2.0 / 12.0, places=5)
        self.assertEqual(float(obs2["leader_enemy_feats"][0, 0, 1, 11].item()), 0.0)  # relayed, NOT direct!

        # Loop silence & exact cache-age boundary: run until t=12 (age=12 == max_cache_age -> visible), then t=13 (expired!)
        for _ in range(10):
            obs_loop, _, _, _ = _step_zeros(env, theta_norm=1.0)
        self.assertEqual(int(env.step_count[0].item()), 12)
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 0, 1].item()), 0)  # NEVER refreshed by mutual relay!
        self.assertTrue(bool(obs_loop["leader_enemy_mask"][0, 0, 1].item()))
        self.assertAlmostEqual(float(obs_loop["leader_enemy_feats"][0, 0, 1, 10].item()), 1.0, places=5)

        obs_exp, _, _, _ = _step_zeros(env, theta_norm=1.0)
        self.assertEqual(int(env.step_count[0].item()), 13)
        self.assertFalse(bool(obs_exp["leader_enemy_mask"][0, 0, 1].item()))
        self.assertTrue(torch.equal(obs_exp["leader_enemy_feats"][0, 0, 1], torch.zeros(LEADER_ENTITY_FEAT_DIM)))

    def test_reset_does_not_fake_broadcast_history_and_unknown_slots_do_not_trigger(self):
        """P0-1 regression: reset never marks direct sightings as already broadcast; unknown slots never trigger."""
        cfg = BattleConfig(max_cache_age=20, min_adaptive_ttl=3.0, scripted_leader_ttl=10.0)
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=22, symmetric=False)
        # After reset, bcast_*_tick MUST be -1 everywhere (never faked to 0!)
        self.assertTrue((env.bcast_ally_tick == -1).all().item())
        self.assertTrue((env.bcast_enemy_tick == -1).all().item())

        # Setup env 0: F1 sees Enemy 1 ONLY at t=0, suppressed at t=0 by theta=0.50 (only enemy weight=0.36, isolate ally)
        cfg_e = BattleConfig(
            max_cache_age=20, min_adaptive_ttl=3.0, scripted_leader_ttl=10.0,
            uplink_enemy_weight=0.36, uplink_ally_weight=0.0, cmd_relay_weight=0.0, new_neighbor_boost=0.0,
        )
        env_e = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg_e, device="cpu", auto_reset=False)
        env_e.reset(seed=23, symmetric=False)
        for e_id in (0, 1):
            env_e.pos[e_id, 0, 0] = torch.tensor([-12.0, 0.0])
            env_e.pos[e_id, 0, 1] = torch.tensor([-6.0, 0.0])    # 6m from L (in 8m uplink range)
            env_e.pos[e_id, 0, 2] = torch.tensor([-18.0, 15.0])
            env_e.pos[e_id, 0, 3] = torch.tensor([-18.0, -15.0])
            env_e.pos[e_id, 0, 4] = torch.tensor([-15.0, -15.0])
            for k in range(5):
                env_e.pos[e_id, 1, k] = torch.tensor([18.0, -12.0 + 3.0 * k])
        # Put Enemy 1 inside F1's FOV ONLY in env 0 (not env 1, and NOT in Leader's 10.5m FOV: dist L->E1 = 13m)
        env_e.pos[0, 1, 1] = torch.tensor([1.0, 0.0])  # dist F1->E1 = 7m <= 8.5m; dist L->E1 = 13m > 10.5m
        env_e.vantage_mask.zero_()
        env_e.vantage_pos[:, 0] = torch.tensor([18.0, 18.0])
        env_e.vantage_mask[:, 0] = True
        env_e.vel.zero_()
        env_e.bcast_pos.copy_(env_e.pos)
        env_e.bcast_vel.zero_()
        env_e.prev_comm_adj.copy_(env_e._compute_comm_adj(env_e.pos, env_e.alive, env_e._leader_on_vantage(env_e.pos, env_e.alive)))
        _clear_and_resense(env_e)
        # Move Enemy 1 out of F1's FOV right after t=0 sensing so F1 ONLY ever has its t=0 sighting
        env_e.pos[0, 1, 1] = torch.tensor([18.0, 0.0])

        # Tick 0->1 with theta_norm=0.0 (theta=0.50 > 0.36): F1 does NOT send -> bcast_enemy_tick stays -1!
        _step_zeros(env_e, theta_norm=0.0)
        self.assertEqual(int(env_e.bcast_enemy_tick[0, 0, 0, 1].item()), -1)
        self.assertEqual(int(env_e.bel_enemy_tick[0, 0, 0, 1].item()), -1)

        # Tick 1->2 with theta_norm=0.5 (theta=0.275 < 0.36):
        # Env 0 F1 MUST trigger on its unsent t=0 sighting and deliver to Leader!
        # Env 1 F1 has ALL unknown enemy slots (bel_enemy_tick == -1) -> MUST NOT trigger!
        _step_zeros(env_e, theta_norm=0.5)
        self.assertEqual(int(env_e.bcast_enemy_tick[0, 0, 0, 1].item()), 0)
        self.assertEqual(int(env_e.bel_enemy_tick[0, 0, 0, 1].item()), 0)
        self.assertEqual(int(env_e.silent_steps[1, 0, 1].item()), 2)  # Env 1 F1 never triggered!

        # Partial reset(env_ids=[1]) must NOT disturb Env 0's belief/bcast state!
        env_e.reset(env_ids=torch.tensor([1]), seed=99)
        self.assertEqual(int(env_e.bel_enemy_tick[0, 0, 0, 1].item()), 0)
        self.assertEqual(int(env_e.bcast_enemy_tick[0, 0, 0, 1].item()), 0)
        self.assertTrue((env_e.bcast_enemy_tick[1] == -1).all().item())

    def test_confirmed_death_propagation_anti_resurrection_and_unobserved_death_expiry(self):
        """P1-3 + P0-2: confirmed corpse clears Leader mask & rejects older alive replay;
        unobserved death never leaks until max_cache_age; ghost inside Leader FOV has is_direct=0.
        """
        cfg = BattleConfig(max_cache_age=6, min_adaptive_ttl=2.0, scripted_leader_ttl=4.0, comm_cooldown=0)
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=31, symmetric=False)
        env.vantage_mask.zero_()
        env.vantage_pos[0, 0] = torch.tensor([18.0, 18.0])
        env.vantage_mask[0, 0] = True

        # Blue L=(-12,0), F1=(-5,0) [7m from L], F2=(-12, 6) [6m from L, out of F1 range 9.2m]
        env.pos[0, 0, 0] = torch.tensor([-12.0, 0.0])
        env.pos[0, 0, 1] = torch.tensor([-5.0, 0.0])
        env.pos[0, 0, 2] = torch.tensor([-12.0, 6.0])
        env.pos[0, 0, 3] = torch.tensor([-18.0, -18.0])
        env.pos[0, 0, 4] = torch.tensor([-16.0, -18.0])
        # Red: E1=(1,0) [6m from F1, 13m from L], E2=(2,0) [7m from F1, 14m from L], others isolated
        env.pos[0, 1, 0] = torch.tensor([18.0, 18.0])
        env.pos[0, 1, 1] = torch.tensor([1.0, 0.0])
        env.pos[0, 1, 2] = torch.tensor([2.0, 0.0])
        env.pos[0, 1, 3] = torch.tensor([18.0, -15.0])
        env.pos[0, 1, 4] = torch.tensor([16.0, -15.0])
        env.vel.zero_()
        env.bcast_pos.copy_(env.pos)
        env.bcast_vel.zero_()
        env.prev_comm_adj.copy_(env._compute_comm_adj(env.pos, env.alive, env._leader_on_vantage(env.pos, env.alive)))
        _clear_and_resense(env)

        # Tick 0->1: F1 relays BOTH E1 and E2 (alive, tick=0) to Leader
        obs1, _, _, _ = _step_zeros(env, theta_norm=1.0)
        self.assertTrue(bool(obs1["leader_enemy_mask"][0, 0, 1].item()))
        self.assertTrue(bool(obs1["leader_enemy_mask"][0, 0, 2].item()))

        # Plant a stale alive belief for E1 (tick=0) in F2 to test anti-resurrection later
        env.bel_enemy_alive[0, 0, 2, 1] = True
        env.bel_enemy_tick[0, 0, 2, 1] = 0
        env.bel_enemy_hp[0, 0, 2, 1] = 1.0
        env.bel_enemy_pos[0, 0, 2, 1] = torch.tensor([1.0, 0.0])

        # Kill E1 INSIDE F1's FOV (observed death); move E2 OUT of all FOVs and kill E2 (unobserved death!)
        env.alive[0, 1, 1] = False
        env.hp[0, 1, 1] = 0.0
        env.pos[0, 1, 2] = torch.tensor([18.0, 0.0])
        env.alive[0, 1, 2] = False
        env.hp[0, 1, 2] = 0.0

        # Tick 1->2: F1 observes E1's corpse at t=2 (tick=2, alive=False) during post-gossip sensing
        obs2, _, _, _ = _step_zeros(env, theta_norm=0.0)
        self.assertFalse(bool(env.bel_enemy_alive[0, 0, 1, 1].item()))
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 1, 1].item()), 2)
        # Unobserved E2 STILL visible in Leader's cache (ZERO global self.alive leak!)
        self.assertTrue(bool(obs2["leader_enemy_mask"][0, 0, 2].item()))

        # Tick 2->3: BOTH F1 (death tick=2) and F2 (stale alive tick=0) broadcast to Leader!
        # Confirmed death (tick=2) MUST clear E1's mask; stale alive (tick=0) MUST NOT resurrect E1!
        obs3, _, _, _ = _step_zeros(env, theta_norm=1.0)
        self.assertFalse(bool(obs3["leader_enemy_mask"][0, 0, 1].item()))
        self.assertFalse(bool(env.bel_enemy_alive[0, 0, 0, 1].item()))
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 0, 1].item()), 2)

        # Replay F2's stale alive tick=0 again on tick 3->4 -> STILL rejected!
        obs4, _, _, _ = _step_zeros(env, theta_norm=1.0)
        self.assertFalse(bool(obs4["leader_enemy_mask"][0, 0, 1].item()))
        self.assertFalse(bool(env.bel_enemy_alive[0, 0, 0, 1].item()))

        # Ghost inside Leader FOV radius (P0-2): teleport Leader's cached pos of E2 right next to Leader (-10, 0)
        # while real E2 is at (18, 0) outside FOV -> is_direct_sight (ch 11) MUST STILL be 0.0!
        env.bel_enemy_pos[0, 0, 0, 2] = torch.tensor([-10.0, 0.0])
        obs_ghost = env.get_observations()
        self.assertTrue(bool(obs_ghost["leader_enemy_mask"][0, 0, 2].item()))
        self.assertEqual(float(obs_ghost["leader_enemy_feats"][0, 0, 2, 11].item()), 0.0)

        # Unobserved E2 expires cleanly once age > max_cache_age (age == max_cache_age visible, max_cache_age + 1 expired)
        e2_tick = int(env.bel_enemy_tick[0, 0, 0, 2].item())
        while int(env.step_count[0].item()) - e2_tick < cfg.max_cache_age:
            obs_e2, _, _, _ = _step_zeros(env, theta_norm=0.0)
        self.assertTrue(bool(obs_e2["leader_enemy_mask"][0, 0, 2].item()))
        obs_e2_exp, _, _, _ = _step_zeros(env, theta_norm=0.0)
        self.assertFalse(bool(obs_e2_exp["leader_enemy_mask"][0, 0, 2].item()))

        # Dead Leader outputs all-False masks even if internal belief table is populated
        env.bel_enemy_alive[0, 0, 0, 0] = True
        env.bel_enemy_tick[0, 0, 0, 0] = env.step_count[0]
        env.alive[0, 0, 0] = False
        env.hp[0, 0, 0] = 0.0
        obs_dead_l = env.get_observations()
        self.assertFalse(bool(obs_dead_l["leader_ally_mask"][0, 0].any().item()))
        self.assertFalse(bool(obs_dead_l["leader_enemy_mask"][0, 0].any().item()))

    def test_zero_leak_positive_negative_uplink_control_and_exact_c2_equivariance(self):
        """P2-2: Positive -> Negative -> Legal Uplink zero-leak control + multi-hop C_2 mirror equivariance."""
        cfg = BattleConfig()
        env = BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=41, symmetric=True)
        # Positive -> Negative -> Uplink test on env 0
        env.vantage_mask[0].zero_()
        env.vantage_pos[0, 0] = torch.tensor([18.0, 18.0])
        env.vantage_mask[0, 0] = True
        env.pos[0, 0, 0] = torch.tensor([-15.0, 0.0])   # L
        env.pos[0, 0, 1] = torch.tensor([-8.0, 0.0])    # F1 (7m from L -> 1-hop uplink)
        for j in range(2, 7):
            env.pos[0, 0, j] = torch.tensor([-16.0, -14.0 + 4.0 * (j - 2)])
        for k in range(7):
            env.pos[0, 1, k] = torch.tensor([16.0, -12.0 + 3.5 * k])
        env.vel.zero_()
        env.bcast_pos.copy_(env.pos)
        env.bcast_vel.zero_()
        env.prev_comm_adj.copy_(env._compute_comm_adj(env.pos, env.alive, env._leader_on_vantage(env.pos, env.alive)))
        _clear_and_resense(env)

        obs_base = env.get_observations()
        # Negative control: mutate Enemy 2 well outside ALL Blue FOVs -> Blue Leader & F1 obs bitwise identical!
        env.pos[0, 1, 2] = torch.tensor([12.0, 12.0])
        env.vel[0, 1, 2] = torch.tensor([-1.5, 1.0])
        env.hp[0, 1, 2] = 17.0
        env.alive[0, 1, 2] = False
        env._refresh_direct_beliefs(env_ids=torch.tensor([0]))
        obs_neg = env.get_observations()
        for k in ("leader_self", "leader_ally_feats", "leader_ally_mask", "leader_enemy_feats", "leader_enemy_mask"):
            self.assertTrue(torch.equal(obs_base[k][0, 0], obs_neg[k][0, 0]), f"Leak in {k}")
        for k in ("follower_self", "ally_ctx", "enemy_ctx", "skill_cand_feats", "skill_mask", "skill_cand_ids"):
            self.assertTrue(torch.equal(obs_base[k][0, 0, 0], obs_neg[k][0, 0, 0]), f"Leak in follower {k}")

        # Legal uplink control: place alive Enemy 2 inside F1's FOV (dist 6m from F1, 13m > 10.5m from L) -> 1 hop reaches L!
        env.alive[0, 1, 2] = True
        env.hp[0, 1, 2] = 80.0
        env.pos[0, 1, 2] = torch.tensor([-2.0, 0.0])
        env._refresh_direct_beliefs(env_ids=torch.tensor([0]))
        self.assertFalse(bool(env.get_observations()["leader_enemy_mask"][0, 0, 2].item()))
        obs_up, _, _, _ = _step_zeros(env, theta_norm=1.0)
        self.assertTrue(bool(obs_up["leader_enemy_mask"][0, 0, 2].item()))
        self.assertEqual(float(obs_up["leader_enemy_feats"][0, 0, 2, 11].item()), 0.0)

        # Exact C_2 mirror equivariance across 25 ticks with active multi-hop uplink of BOTH allies and enemies
        env_c2 = BatchedTeamBattleEnv(num_followers=6, num_envs=3, config=cfg, device="cpu", auto_reset=False)
        obs = env_c2.reset(seed=77, symmetric=True)
        pol = JointTeamPolicy.scripted("balanced", arena_half=cfg.arena_half)
        for _ in range(25):
            a0 = pol.act(obs, team=0, deterministic=True)
            a1 = pol.act(obs, team=1, deterministic=True)
            obs, rew, _, _ = env_c2.step(
                torch.stack([a0["follower_move"], a1["follower_move"]], dim=1),
                torch.stack([a0["follower_theta"], a1["follower_theta"]], dim=1),
                torch.stack([a0["follower_skill"], a1["follower_skill"]], dim=1),
                torch.stack([a0["leader_move"], a1["leader_move"]], dim=1),
                torch.stack([a0["leader_wp"], a1["leader_wp"]], dim=1),
            )
            # Discrete masks, ticks, direct bits, and bcast trackers must be EXACTLY equal across Team 0 vs Team 1
            for t_attr in ("bel_ally_tick", "bel_enemy_tick", "bel_ally_alive", "bel_enemy_alive", "direct_ally_seen", "direct_enemy_seen", "bcast_ally_tick", "bcast_enemy_tick"):
                ten = getattr(env_c2, t_attr)
                self.assertTrue(torch.equal(ten[:, 0], ten[:, 1]), f"C_2 discrete mismatch in {t_attr}")
            for obs_k in ("leader_ally_mask", "leader_enemy_mask", "skill_mask", "skill_cand_ids"):
                self.assertTrue(torch.equal(obs[obs_k][:, 0], obs[obs_k][:, 1]), f"C_2 obs discrete mismatch in {obs_k}")
            for obs_f in ("leader_self", "leader_ally_feats", "leader_enemy_feats", "follower_self", "ally_ctx", "enemy_ctx"):
                self.assertLess((obs[obs_f][:, 0] - obs[obs_f][:, 1]).abs().max().item(), 1e-5, f"C_2 float mismatch in {obs_f}")
            self.assertLess((rew[:, 0] - rew[:, 1]).abs().max().item(), 1e-5)

    def test_ideal_broadcast_uplink_uses_prev_tick_direct_fov_only_and_no_global_leak(self):
        """P1-4: ideal_broadcast merges strictly alive followers' previous-tick direct FOV sightings (zero global leak)."""
        cfg = BattleConfig(ideal_broadcast=True, max_cache_age=20, min_adaptive_ttl=3.0, scripted_leader_ttl=10.0)
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=51, symmetric=False)
        env.vantage_mask.zero_()
        env.vantage_pos[0, 0] = torch.tensor([18.0, 18.0])
        env.vantage_mask[0, 0] = True

        # Blue L=(-18,0), F1=(0,0) [18m from L], F2=(0,12), F3/F4=(-18, +-16)
        env.pos[0, 0, 0] = torch.tensor([-18.0, 0.0])
        env.pos[0, 0, 1] = torch.tensor([0.0, 0.0])
        env.pos[0, 0, 2] = torch.tensor([0.0, 12.0])
        env.pos[0, 0, 3] = torch.tensor([-18.0, 16.0])
        env.pos[0, 0, 4] = torch.tensor([-18.0, -16.0])
        # Red: E1=(6,0) seen by F1; E2=(6,12) seen by F2 (who dies before step); E3=(18,-18) unseen by ALL!
        env.pos[0, 1, 0] = torch.tensor([18.0, 16.0])
        env.pos[0, 1, 1] = torch.tensor([6.0, 0.0])
        env.pos[0, 1, 2] = torch.tensor([6.0, 12.0])
        env.pos[0, 1, 3] = torch.tensor([18.0, -18.0])
        env.pos[0, 1, 4] = torch.tensor([16.0, -18.0])
        env.vel.zero_()
        _clear_and_resense(env)

        # Kill F2 before step -> F2 must NOT transmit E2 even in ideal_broadcast=True
        env.alive[0, 0, 2] = False
        env.hp[0, 0, 2] = 0.0

        obs1, _, _, info1 = _step_zeros(env, theta_norm=0.0)
        self.assertTrue(bool(obs1["leader_enemy_mask"][0, 0, 1].item()))       # E1 from alive F1 (tick=0)
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 0, 1].item()), 0)
        self.assertEqual(float(obs1["leader_enemy_feats"][0, 0, 1, 11].item()), 0.0)
        self.assertFalse(bool(obs1["leader_enemy_mask"][0, 0, 2].item()))      # E2 NOT from dead F2
        self.assertFalse(bool(obs1["leader_enemy_mask"][0, 0, 3].item()))      # E3 ZERO global leak!
        self.assertEqual(float(info1["r_comm"][0, 0].item()), 0.0)

    def test_leader_actor_adaptive_ttl_pooling_signed_safety_gradients_and_logp_parity(self):
        """P0-3 + P1-6 + P1-7: signed-feature-safe weighted pooling, TTL gradients, direct protection, exact PPO ratio."""
        # 1) Direct pooling unit tests
        feats = torch.tensor([[[-0.5, 0.3], [-0.8, 0.9]]])  # (1, 2, 2)
        mask = torch.tensor([[True, True]])
        # All-direct (w=1) must match _masked_mean_max identically
        w_one = torch.ones(1, 2)
        p_w = _weighted_masked_mean_max(feats, mask, w_one)
        p_ref = _masked_mean_max(feats, mask)
        self.assertLess((p_w - p_ref).abs().max().item(), 1e-6)

        # Signed negative-value counterexample: fresh (-0.5, w=1.0) vs stale (-0.8, w=0.01) -> fresh MUST win!
        w_mix = torch.tensor([[1.0, 0.01]])
        p_mix = _weighted_masked_mean_max(feats, mask, w_mix)
        self.assertAlmostEqual(float(p_mix[0, 2].item()), -0.5, places=5)  # max ch 0 = fresh -0.5, NOT -0.008!
        self.assertAlmostEqual(float(p_mix[0, 3].item()), 0.3, places=5)   # max ch 1 = fresh 0.3 (0.9 + log(0.01) = -3.7 < 0.3)

        # Single stale slot (w -> 0): BOTH mean and max smoothly decay toward 0 (empty set)!
        m_one = torch.tensor([[False, True]])
        w_tiny = torch.tensor([[0.0, 1e-4]], requires_grad=True)
        p_tiny = _weighted_masked_mean_max(feats, m_one, w_tiny)
        self.assertLess(p_tiny.abs().max().item(), 1e-3)
        p_tiny.sum().backward()
        self.assertTrue(torch.isfinite(w_tiny.grad).all().item())

        # Empty mask & exact zero weights: exact finite zero forward + finite backward
        w_zero = torch.zeros(1, 2, requires_grad=True)
        p_empty = _weighted_masked_mean_max(feats, torch.zeros(1, 2, dtype=torch.bool), w_zero)
        self.assertTrue(torch.equal(p_empty, torch.zeros_like(p_empty)))
        p_empty.sum().backward()
        self.assertTrue(torch.isfinite(w_zero.grad).all().item())

        # 2) LeaderActor gradients: pure-direct -> ZERO ttl_head grad; relayed ally / enemy -> non-zero finite grad!
        torch.manual_seed(11)
        actor = LeaderActor(hidden_dim=32, max_cache_age=80, min_adaptive_ttl=5.0)
        B = 4
        l_self = torch.randn(B, LEADER_SELF_DIM)
        af = torch.randn(B, 6, LEADER_ENTITY_FEAT_DIM)
        ef = torch.randn(B, 7, LEADER_ENTITY_FEAT_DIM)
        am = torch.ones(B, 6, dtype=torch.bool)
        em = torch.ones(B, 7, dtype=torch.bool)
        vf = torch.randn(B, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM)
        vm = torch.tensor([[True, True, False, False, False, False]] * B)

        # Pure direct batch -> exact zero grad on ttl_head
        af_dir = af.clone()
        af_dir[..., 10] = 0.0
        af_dir[..., 11] = 1.0
        ef_dir = ef.clone()
        ef_dir[..., 10] = 0.0
        ef_dir[..., 11] = 1.0
        actor.zero_grad(set_to_none=True)
        out_dir = actor.distribution_params(l_self, af_dir, am, ef_dir, em, vf, vm)
        sum(x.pow(2).mean() for x in out_dir).backward()
        ttl_grad_dir = actor.ttl_head[-1].bias.grad
        self.assertTrue(ttl_grad_dir is None or float(ttl_grad_dir.abs().max().item()) == 0.0)

        # Relayed ally-only -> finite non-zero grad on ally bias [0], zero on enemy bias [1]
        af_rel = af_dir.clone()
        af_rel[:, 0, 10] = 0.45
        af_rel[:, 0, 11] = 0.0
        actor.zero_grad(set_to_none=True)
        out_ra = actor.distribution_params(l_self, af_rel, am, ef_dir, em, vf, vm)
        sum(x.pow(2).mean() for x in out_ra).backward()
        g_ra = actor.ttl_head[-1].bias.grad
        self.assertIsNotNone(g_ra)
        self.assertTrue(torch.isfinite(g_ra).all().item())
        self.assertGreater(abs(float(g_ra[0].item())), 1e-8)
        self.assertEqual(float(g_ra[1].item()), 0.0)

        # Relayed enemy-only -> finite non-zero grad on enemy bias [1], zero on ally bias [0]
        ef_rel = ef_dir.clone()
        ef_rel[:, 0, 10] = 0.45
        ef_rel[:, 0, 11] = 0.0
        actor.zero_grad(set_to_none=True)
        out_re = actor.distribution_params(l_self, af_dir, am, ef_rel, em, vf, vm)
        sum(x.pow(2).mean() for x in out_re).backward()
        g_re = actor.ttl_head[-1].bias.grad
        self.assertIsNotNone(g_re)
        self.assertTrue(torch.isfinite(g_re).all().item())
        self.assertEqual(float(g_re[0].item()), 0.0)
        self.assertGreater(abs(float(g_re[1].item())), 1e-8)

        # Direct-sight protection: even pushing ttl_head bias to -20 leaves pure-direct outputs IDENTICAL!
        actor.eval()
        with torch.no_grad():
            ref_direct = actor.distribution_params(l_self, af_dir, am, ef_dir, em, vf, vm)
            old_bias = actor.ttl_head[-1].bias.clone()
            actor.ttl_head[-1].bias.fill_(-20.0)
            after_direct = actor.distribution_params(l_self, af_dir, am, ef_dir, em, vf, vm)
            for a_t, b_t in zip(ref_direct, after_direct):
                self.assertLess((a_t - b_t).abs().max().item(), 1e-6)
            actor.ttl_head[-1].bias.copy_(old_bias)

        # 3) Exact PPO act() vs evaluate_actions() logp parity on mixed cmd_active batch
        cmd_active = torch.tensor([True, False, True, False])
        with torch.no_grad():
            act_out = actor.act(l_self, af_rel, am, ef_rel, em, vf, vm, cmd_active, deterministic=False)
            ev_out = actor.evaluate_actions(
                l_self, af_rel, am, ef_rel, em, vf, vm,
                act_out["pre_move"], act_out["pre_wp"], cmd_active,
            )
        for k in ("logp_move", "logp_wp", "logp"):
            self.assertLess((act_out[k] - ev_out[k]).abs().max().item(), 1e-6, f"logp mismatch in {k}")
        ratio = torch.exp(ev_out["logp"] - act_out["logp"])
        self.assertLess((ratio - 1.0).abs().max().item(), 1e-6)
        self.assertTrue(((act_out["eff_ttl_ally"] >= 5.0) & (act_out["eff_ttl_ally"] <= 80.0)).all().item())
        self.assertTrue(((act_out["eff_ttl_enemy"] >= 5.0) & (act_out["eff_ttl_enemy"] <= 80.0)).all().item())

    def test_scripted_leader_ttl_filter_boundary_and_non_mutation(self):
        """P1-5: ScriptedLeaderPolicy keeps age==35, filters age==36, keeps direct, never mutates obs."""
        cfg = BattleConfig(max_cache_age=80, scripted_leader_ttl=35.0)
        env = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg, device="cpu", auto_reset=False)
        env.reset(seed=61, symmetric=False)
        env.vantage_mask.zero_()
        env.vantage_pos[0, 0] = torch.tensor([-11.0, 6.0])  # nearby safe vantage slightly right/up of Leader
        env.vantage_mask[0, 0] = True
        env.pos[0, 0, 0] = torch.tensor([-12.0, 0.0])
        for i in range(1, 5):
            env.pos[0, 0, i] = torch.tensor([-14.0, -4.0 + 2.0 * i])
        for k in range(5):
            env.pos[0, 1, k] = torch.tensor([18.0, -10.0 + 4.0 * k])
        _clear_and_resense(env)

        # Inject a relayed enemy leader at (-9, 0) (dist 3m < 5m danger trigger!) at age=35 vs age=36
        env.step_count[0] = 40
        env.bel_enemy_pos[0, 0, 0, 0] = torch.tensor([-9.0, 0.0])
        env.bel_enemy_hp[0, 0, 0, 0] = 1.0
        env.bel_enemy_alive[0, 0, 0, 0] = True
        env.direct_enemy_seen[0, 0, 0, 0] = False

        pol = ScriptedLeaderPolicy("balanced", arena_half=cfg.arena_half, max_cache_age=80, scripted_leader_ttl=35.0)

        # Age = 35 (tick=5) -> INCLUDED -> Leader flees left (x < 0) and issues waypoints targeting enemy (-9, 0) (x < 0)
        env.bel_enemy_tick[0, 0, 0, 0] = 5
        obs35 = env.get_observations()
        mask35_before = obs35["leader_enemy_mask"].clone()
        mv35, wp35 = pol.act(obs35, team=0)
        self.assertTrue(torch.equal(obs35["leader_enemy_mask"], mask35_before))
        self.assertLess(float(mv35[0, 0].item()), -0.3)
        self.assertLess(float(wp35[0, 0, 0].item()), 0.0)

        # Age = 36 (tick=4) -> FILTERED OUT (non-mutating!) -> Leader ignores threat, moves toward vantage, scouts forward (x > 0)
        env.bel_enemy_tick[0, 0, 0, 0] = 4
        obs36 = env.get_observations()
        mask36_before = obs36["leader_enemy_mask"].clone()
        self.assertTrue(bool(mask36_before[0, 0, 0].item()))  # raw mask still True
        mv36, wp36 = pol.act(obs36, team=0)
        self.assertTrue(torch.equal(obs36["leader_enemy_mask"], mask36_before))  # NOT mutated!
        self.assertGreater(float(mv36[0, 0].item()), 0.0)
        self.assertGreater(float(wp36[0, 0, 0].item()), 0.0)

    def test_custom_ttl_contract_roundtrip_mismatch_rejection_signatures_and_v4_protection(self):
        """P0-4 + P1-9 + P2-3: Full round-trip with custom (40, 7.0), strict conflict rejection with zero
        weight/RNG mutation, signature sensitivity, TTL telemetry, and frozen v4 protection.
        """
        self.assertEqual(OBS_VERSION, 5)
        cfg_custom = BattleConfig(
            hidden_dim=32, num_heads=4, max_steps=20,
            max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=15.0,
        )
        cfg_conflict_min = BattleConfig(
            hidden_dim=32, num_heads=4, max_steps=20,
            max_cache_age=40, min_adaptive_ttl=6.0, scripted_leader_ttl=15.0,
        )
        cfg_default = BattleConfig(hidden_dim=32, num_heads=4, max_steps=20)

        # Signature sensitivity
        b_c1 = compute_base_protocol_signature(cfg_custom, scales=(6,), games_per_anchor=2, seed=2000)
        b_c2 = compute_base_protocol_signature(cfg_custom, scales=(6,), games_per_anchor=2, seed=2000)
        b_cf = compute_base_protocol_signature(cfg_conflict_min, scales=(6,), games_per_anchor=2, seed=2000)
        b_df = compute_base_protocol_signature(cfg_default, scales=(6,), games_per_anchor=2, seed=2000)
        self.assertEqual(b_c1, b_c2)
        self.assertNotEqual(b_c1, b_cf)
        self.assertNotEqual(b_c1, b_df)
        self.assertNotEqual(
            compute_canonical_eval_signature(cfg_custom, scales=(6,), games_per_anchor=2, seed=2000),
            compute_canonical_eval_signature(cfg_conflict_min, scales=(6,), games_per_anchor=2, seed=2000),
        )

        trainer = TeamMAPPOTrainer(cfg_custom, device="cpu")
        self.assertEqual(int(trainer.leader_actor._max_cache_age.item()), 40)
        self.assertEqual(float(trainer.leader_actor._min_adaptive_ttl.item()), 7.0)

        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_p = tmp_p / "custom_ttl.pt"
            canon_p = tmp_p / "canon_custom.pt"
            pool_p = tmp_p / "pool_custom"

            save_stage_checkpoint(
                str(ckpt_p), trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                score=1.5, eval_signature="sig_c",
            )
            save_canonical_team_checkpoint(
                str(canon_p), trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                score=1.5, eval_signature="sig_c", base_protocol_signature=b_c1,
            )
            save_league_pool_entry(
                pool_p, "gen0_custom", trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                score=1.5, eval_signature="sig_c", base_protocol_signature=b_c1,
            )

            # Round-trip load across all paths
            pol_rt = JointTeamPolicy.from_checkpoint(
                str(ckpt_p), device="cpu",
                expected_max_cache_age=40, expected_min_adaptive_ttl=7.0,
            )
            self.assertEqual(int(pol_rt.leader_actor._max_cache_age.item()), 40)
            self.assertEqual(float(pol_rt.leader_actor._min_adaptive_ttl.item()), 7.0)

            pfsp = PFSPOpponentPool(32, 4, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=15.0)
            loaded = load_league_pool_into_pfsp(pool_p, pfsp)
            self.assertEqual(len(loaded), 1)
            mat_p = pfsp.materialize([e for e in pfsp.entries if not e.is_anchor][0], device="cpu")
            self.assertEqual(float(mat_p.leader_actor._min_adaptive_ttl.item()), 7.0)

            # evaluate_checkpoint_suite auto-infers (40, 7.0) when cfg=None AND accepts explicit cfg_custom
            ev_auto = evaluate_checkpoint_suite(
                str(ckpt_p), scales=(4,), games_per_anchor=2,
                ablation_scale=4, ablation_games=2, device="cpu",
                cfg=None, pool_dir=str(pool_p), pool_games=2,
            )
            self.assertIsNotNone(ev_auto["scales"][0]["mean_leader_ttl_ally"])
            self.assertIsNotNone(ev_auto["scales"][0]["mean_leader_ttl_enemy"])
            self.assertGreaterEqual(ev_auto["scales"][0]["mean_leader_ttl_ally"], 7.0)
            self.assertLessEqual(ev_auto["scales"][0]["mean_leader_ttl_ally"], 40.0)

            # Scripted leader telemetry reports None (NOT 0.0!)
            ev_scr = evaluate_matchup(
                JointTeamPolicy.scripted("balanced", max_cache_age=40, scripted_leader_ttl=15.0),
                JointTeamPolicy.scripted("balanced", max_cache_age=40, scripted_leader_ttl=15.0),
                num_followers=4, num_games=2, cfg=cfg_custom, device="cpu",
            )
            self.assertIsNone(ev_scr["mean_leader_ttl_ally"])
            self.assertIsNone(ev_scr["mean_leader_ttl_enemy"])

            # Conflict rejection BEFORE loading any actor weights (zero actor mutation + zero CPU RNG mutation!)
            tr_bad = TeamMAPPOTrainer(cfg_conflict_min, device="cpu")
            f_before = {k: v.clone() for k, v in tr_bad.follower_actor.state_dict().items()}
            l_before = {k: v.clone() for k, v in tr_bad.leader_actor.state_dict().items()}
            rng_before = torch.get_rng_state()

            with self.assertRaises(CheckpointSchemaMismatchError):
                load_team_checkpoint_for_training(str(ckpt_p), cfg_conflict_min, tr_bad.follower_actor, tr_bad.leader_actor)
            with self.assertRaises(CheckpointSchemaMismatchError):
                JointTeamPolicy.from_checkpoint(str(ckpt_p), device="cpu", expected_max_cache_age=40, expected_min_adaptive_ttl=6.0)
            with self.assertRaises(CheckpointSchemaMismatchError):
                evaluate_checkpoint_suite(
                    str(ckpt_p), scales=(4,), games_per_anchor=2, ablation_scale=4, ablation_games=2,
                    device="cpu", cfg=cfg_conflict_min,
                )
            pfsp_bad = PFSPOpponentPool(32, 4, max_cache_age=40, min_adaptive_ttl=6.0)
            with self.assertRaises(ValueError):
                load_league_pool_into_pfsp(pool_p, pfsp_bad)
            # Zero weight mutation & zero CPU RNG mutation on rejection!
            for k in f_before:
                self.assertTrue(torch.equal(f_before[k], tr_bad.follower_actor.state_dict()[k]))
            for k in l_before:
                self.assertTrue(torch.equal(l_before[k], tr_bad.leader_actor.state_dict()[k]))
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))

            # Tamper ONLY _min_adaptive_ttl buffer in serialized file -> rejected everywhere!
            tampered_p = tmp_p / "tampered_min_ttl.pt"
            raw_c = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            raw_c["leader"]["_min_adaptive_ttl"] = torch.tensor(6.0, dtype=torch.float64)
            torch.save(raw_c, tampered_p)
            with self.assertRaises(CheckpointSchemaMismatchError):
                _read_team_checkpoint(str(tampered_p))

            # Frozen repo v4 artifacts (if present at obs_version==4) are strictly rejected and byte-protected!
            repo_canon = REPO_ROOT / "models" / "best_team_mappo.pt"
            if repo_canon.is_file():
                raw_repo = torch.load(repo_canon, map_location="cpu", weights_only=True)
                if raw_repo.get("obs_version") != OBS_VERSION:
                    sha_before = hashlib.sha256(repo_canon.read_bytes()).hexdigest()
                    with self.assertRaises(CheckpointSchemaMismatchError):
                        _read_team_checkpoint(str(repo_canon))
                    res_prot = save_canonical_team_checkpoint(
                        str(repo_canon), trainer.follower_actor,
                        leader_actor=trainer.leader_actor, leader_kind="learned",
                        score=2.0, eval_signature="sig_c", allow_schema_upgrade=False,
                    )
                    self.assertFalse(res_prot["updated"])
                    self.assertEqual(res_prot["reason"], "schema_version_mismatch")
                    self.assertEqual(hashlib.sha256(repo_canon.read_bytes()).hexdigest(), sha_before)

            repo_pool = REPO_ROOT / "models" / "league_pool"
            if (repo_pool / "manifest.json").is_file():
                import json as _json
                m_raw = _json.loads((repo_pool / "manifest.json").read_text(encoding="utf-8"))
                if m_raw.get("obs_version") != OBS_VERSION:
                    with self.assertRaises(ValueError):
                        read_league_pool_entries(repo_pool)


if __name__ == "__main__":
    unittest.main()
