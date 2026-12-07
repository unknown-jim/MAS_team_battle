"""Comprehensive v5 tests: asymmetric vantage inbound/outbound links, bidirectional ally+enemy
multi-hop uplink vision gossip, confirmed death propagation & anti-resurrection, LeaderActor
differentiable adaptive TTL & signed-feature-safe weighted pooling, scripted teacher TTL filter,
custom TTL checkpoint/pool/eval contract, and frozen v4 protection.
"""

from __future__ import annotations

import copy
import hashlib
import math
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from unittest.mock import patch

import torch

import evaluate as eval_mod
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
    _pack_float64_bits,
    _unpack_float64_bits,
    _weighted_masked_mean_max,
)
from mas_battle.scripted import ScriptedLeaderPolicy
from mas_battle.self_play import (
    JointTeamPolicy,
    PFSPOpponentPool,
    _policy_weight_digest_short,
    compute_base_protocol_signature,
    compute_canonical_eval_signature,
    evaluate_matchup,
)
from train import collect_on_policy_rollout, run_training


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
    env.bel_ally_from_uplink.zero_()
    env.direct_ally_seen.zero_()
    env.bel_enemy_pos.zero_()
    env.bel_enemy_vel.zero_()
    env.bel_enemy_hp.zero_()
    env.bel_enemy_alive.zero_()
    env.bel_enemy_tick.fill_(-1)
    env.bel_enemy_from_uplink.zero_()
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
        cfg = BattleConfig(
            max_cache_age=12,
            min_adaptive_ttl=2.0,
            scripted_leader_ttl=6.0,
            comm_cooldown=1,
            vantage_leader_vision_radius=17.0,
            vantage_leader_vision_arena_scale=0.0,
        )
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

        # Force F2 to genuinely transmit stale alive tick=0 on tick 3->4 (P2-1: prove F2 actually sent!)
        self.assertTrue(bool(env.prev_comm_adj[0, 0, 0, 2].item()))  # F2 -> L link exists (6m <= 8m)
        env.bcast_enemy_tick[0, 0, 1, 1] = -1  # mark F2's stale tick=0 as unsent so F2 triggers uplink
        env.comm_cd[0, 0, 2] = 0
        obs4, _, _, _ = _step_zeros(env, theta_norm=1.0)
        self.assertEqual(int(env.bcast_enemy_tick[0, 0, 1, 1].item()), 0)  # Verified F2 ACTUALLY sent tick=0!
        self.assertFalse(bool(obs4["leader_enemy_mask"][0, 0, 1].item()))
        self.assertFalse(bool(env.bel_enemy_alive[0, 0, 0, 1].item()))
        self.assertEqual(int(env.bel_enemy_tick[0, 0, 0, 1].item()), 2)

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

        # Exact C_2 mirror equivariance with EXPLICIT 2-hop multi-hop uplink for BOTH ally AND enemy (P2-2)
        env_c2 = BatchedTeamBattleEnv(num_followers=6, num_envs=2, config=cfg, device="cpu", auto_reset=False)
        env_c2.reset(seed=77, symmetric=True)
        env_c2.vantage_mask.zero_()
        env_c2.vantage_pos[:, 0] = torch.tensor([0.0, 16.0])
        env_c2.vantage_pos[:, 1] = torch.tensor([0.0, -16.0])
        env_c2.vantage_mask[:, :2] = True
        # Symmetric 2-hop chain for BOTH ally (F3, slot 2) AND enemy (Red F2, agent 2):
        # L=(-18,0) --7m-- F1=(-11,0) --7m-- F2=(-4,0) sees F3=(-1.5,4.5)[5.15m] & Red F2=(+4,0)[8.0m]
        # Neither L nor F1 can directly see F3 (>10.5m) or Red F2 (>=15m)!
        blue_pts = [
            [-18.0, 0.0],   # L (agent 0)
            [-11.0, 0.0],   # F1 (agent 1, slot 0: relay)
            [-4.0, 0.0],    # F2 (agent 2, slot 1: scout)
            [-1.5, 4.5],    # F3 (agent 3, slot 2: remote ally outside F1 & L FOV)
            [-18.0, 14.0],
            [-18.0, -14.0],
            [-15.0, -14.0],
        ]
        for idx_p, (px, py) in enumerate(blue_pts):
            env_c2.pos[:, 0, idx_p] = torch.tensor([px, py])
            env_c2.pos[:, 1, idx_p] = torch.tensor([-px, -py])
        env_c2.vel.zero_()
        env_c2.bcast_pos.copy_(env_c2.pos)
        env_c2.bcast_vel.zero_()
        env_c2.prev_comm_adj.copy_(env_c2._compute_comm_adj(env_c2.pos, env_c2.alive, env_c2._leader_on_vantage(env_c2.pos, env_c2.alive)))
        _clear_and_resense(env_c2)
        # At t=0: L & F1 do NOT know ally F3 (slot 2) nor Red F2 (agent 2); F2 knows both at tick=0!
        self.assertTrue((env_c2.bel_ally_tick[:, :, 0, 2] == -1).all().item())
        self.assertTrue((env_c2.bel_enemy_tick[:, :, 0, 2] == -1).all().item())
        self.assertTrue((env_c2.bel_ally_tick[:, :, 1, 2] == -1).all().item())
        self.assertTrue((env_c2.bel_enemy_tick[:, :, 1, 2] == -1).all().item())
        self.assertTrue((env_c2.bel_ally_tick[:, :, 2, 2] == 0).all().item())
        self.assertTrue((env_c2.bel_enemy_tick[:, :, 2, 2] == 0).all().item())

        def _assert_c2_step(obs_cur, rew_cur, tag: str):
            for t_attr in (
                "bel_ally_tick", "bel_enemy_tick", "bel_ally_alive", "bel_enemy_alive",
                "bel_ally_from_uplink", "bel_enemy_from_uplink",
                "direct_ally_seen", "direct_enemy_seen", "bcast_ally_tick", "bcast_enemy_tick",
            ):
                ten = getattr(env_c2, t_attr)
                self.assertTrue(torch.equal(ten[:, 0], ten[:, 1]), f"[{tag}] C_2 discrete mismatch in {t_attr}")
            # Assert EVERY observation key's shape AND values (including critic_* & vantage & alive masks!)
            for obs_k, obs_v in obs_cur.items():
                self.assertIsInstance(obs_v, torch.Tensor, f"[{tag}] non-tensor obs {obs_k}")
                self.assertGreaterEqual(obs_v.ndim, 2, f"[{tag}] obs {obs_k} ndim < 2: {obs_v.shape}")
                self.assertEqual(obs_v.shape[1], 2, f"[{tag}] obs {obs_k} team dim != 2: {obs_v.shape}")
                if obs_v.is_floating_point():
                    self.assertLess((obs_v[:, 0] - obs_v[:, 1]).abs().max().item(), 1e-5, f"[{tag}] C_2 float mismatch in {obs_k}")
                else:
                    self.assertTrue(torch.equal(obs_v[:, 0], obs_v[:, 1]), f"[{tag}] C_2 discrete mismatch in {obs_k}")
            if rew_cur is not None:
                self.assertLess((rew_cur[:, 0] - rew_cur[:, 1]).abs().max().item(), 1e-5, f"[{tag}] C_2 reward mismatch")

        # Hop 1 (t=0->1): F2 sends -> F1 receives BOTH ally F3 (tick=0) and enemy Red F2 (tick=0); L still blind!
        th_h1 = torch.zeros(2, 2, 6)
        th_h1[:, :, 1] = 1.0  # F2 (follower idx 1) triggers
        obs_h1, rew_h1, _, _ = _step_zeros(env_c2, theta_norm=th_h1)
        self.assertTrue((env_c2.bel_ally_tick[:, :, 1, 2] == 0).all().item())
        self.assertTrue((env_c2.bel_enemy_tick[:, :, 1, 2] == 0).all().item())
        self.assertTrue((env_c2.bel_ally_tick[:, :, 0, 2] == -1).all().item())
        self.assertTrue((env_c2.bel_enemy_tick[:, :, 0, 2] == -1).all().item())
        _assert_c2_step(obs_h1, rew_h1, "hop1")

        # Hop 2 (t=1->2): F1 sends -> BOTH Leaders receive ally F3 (tick=0) AND enemy Red F2 (tick=0) via 2-hop!
        th_h2 = torch.zeros(2, 2, 6)
        th_h2[:, :, 0] = 1.0  # F1 (follower idx 0) triggers
        obs, rew, _, _ = _step_zeros(env_c2, theta_norm=th_h2)
        self.assertTrue((env_c2.bel_ally_tick[:, :, 0, 2] == 0).all().item())
        self.assertTrue((env_c2.bel_enemy_tick[:, :, 0, 2] == 0).all().item())
        self.assertTrue(env_c2.bel_ally_from_uplink[:, :, 0, 2].all().item())
        self.assertTrue(env_c2.bel_enemy_from_uplink[:, :, 0, 2].all().item())
        _assert_c2_step(obs, rew, "hop2_arrival")

        pol = JointTeamPolicy.scripted("balanced", arena_half=cfg.arena_half)
        for step_i in range(20):
            a0 = pol.act(obs, team=0, deterministic=True)
            a1 = pol.act(obs, team=1, deterministic=True)
            obs, rew, _, _ = env_c2.step(
                torch.stack([a0["follower_move"], a1["follower_move"]], dim=1),
                torch.stack([a0["follower_theta"], a1["follower_theta"]], dim=1),
                torch.stack([a0["follower_skill"], a1["follower_skill"]], dim=1),
                torch.stack([a0["leader_move"], a1["leader_move"]], dim=1),
                torch.stack([a0["leader_wp"], a1["leader_wp"]], dim=1),
            )
            _assert_c2_step(obs, rew, f"rollout_{step_i}")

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

        # Empty mask & exact zero weights + M == 0 autograd + FP16 no overflow (P2-5)
        w_zero = torch.zeros(1, 2, requires_grad=True)
        p_empty = _weighted_masked_mean_max(feats, torch.zeros(1, 2, dtype=torch.bool), w_zero)
        self.assertTrue(torch.equal(p_empty, torch.zeros_like(p_empty)))
        p_empty.sum().backward()
        self.assertTrue(torch.isfinite(w_zero.grad).all().item())

        f_m0 = torch.zeros(2, 0, 4, requires_grad=True)
        m_m0 = torch.zeros(2, 0, dtype=torch.bool)
        w_m0 = torch.zeros(2, 0, requires_grad=True)
        p_m0 = _weighted_masked_mean_max(f_m0, m_m0, w_m0)
        self.assertEqual(tuple(p_m0.shape), (2, 8))
        p_m0.sum().backward()
        self.assertIsNotNone(f_m0.grad)
        self.assertIsNotNone(w_m0.grad)

        f_fp16 = feats.to(torch.float16).detach().requires_grad_(True)
        w_fp16 = torch.tensor([[1.0, 0.01]], dtype=torch.float16, requires_grad=True)
        p_fp16 = _weighted_masked_mean_max(f_fp16, mask, w_fp16)
        self.assertTrue(torch.isfinite(p_fp16).all().item())
        p_fp16.sum().backward()
        self.assertTrue(torch.isfinite(f_fp16.grad).all().item())
        self.assertTrue(torch.isfinite(w_fp16.grad).all().item())

        # Large-M FP16 accumulation (M=65520 ones) MUST NOT overflow FP16 sum to NaN (R2 P2-5)!
        f_big16 = torch.ones(1, 65520, 2, dtype=torch.float16)
        m_big16 = torch.ones(1, 65520, dtype=torch.bool)
        w_big16 = torch.ones(1, 65520, dtype=torch.float16)
        p_big16 = _weighted_masked_mean_max(f_big16, m_big16, w_big16)
        self.assertEqual(p_big16.dtype, torch.float16)
        self.assertTrue(torch.equal(p_big16, torch.ones(1, 4, dtype=torch.float16)))

        # 2) LeaderActor gradients: pure-direct -> ZERO ttl_head grad; relayed ally / enemy -> non-zero finite grad!
        from mas_battle.config import LEADER_SQUAD_FEAT_DIM
        torch.manual_seed(11)
        actor = LeaderActor(hidden_dim=32, num_heads=4, max_cache_age=80, min_adaptive_ttl=5.0)
        B = 4
        l_self = torch.randn(B, LEADER_SELF_DIM)
        af = torch.randn(B, 6, LEADER_ENTITY_FEAT_DIM)
        ef = torch.randn(B, 7, LEADER_ENTITY_FEAT_DIM)
        am = torch.ones(B, 6, dtype=torch.bool)
        asq = torch.tensor([[0, 0, 0, 1, 1, 1]] * B, dtype=torch.long)
        em = torch.ones(B, 7, dtype=torch.bool)
        vf = torch.randn(B, MAX_VANTAGE_POINTS, VANTAGE_FEAT_DIM)
        vm = torch.tensor([[True, True, False, False, False, False]] * B)
        sqf = torch.randn(B, 2, LEADER_SQUAD_FEAT_DIM)
        sqm = torch.ones(B, 2, dtype=torch.bool)

        # Pure direct batch -> exact zero grad on ttl_head
        af_dir = af.clone()
        af_dir[..., 10] = 0.0
        af_dir[..., 11] = 1.0
        ef_dir = ef.clone()
        ef_dir[..., 10] = 0.0
        ef_dir[..., 11] = 1.0
        actor.zero_grad(set_to_none=True)
        out_dir = actor.distribution_params(l_self, af_dir, am, asq, ef_dir, em, vf, vm, sqf, sqm)
        sum(x.pow(2).mean() for x in out_dir).backward()
        ttl_grad_dir = actor.ttl_head[-1].bias.grad
        self.assertTrue(ttl_grad_dir is None or float(ttl_grad_dir.abs().max().item()) == 0.0)

        # Relayed ally-only -> finite non-zero grad on ally bias [0], zero on enemy bias [1]
        af_rel = af_dir.clone()
        af_rel[:, 0, 10] = 0.45
        af_rel[:, 0, 11] = 0.0
        actor.zero_grad(set_to_none=True)
        out_ra = actor.distribution_params(l_self, af_rel, am, asq, ef_dir, em, vf, vm, sqf, sqm)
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
        out_re = actor.distribution_params(l_self, af_dir, am, asq, ef_rel, em, vf, vm, sqf, sqm)
        sum(x.pow(2).mean() for x in out_re).backward()
        g_re = actor.ttl_head[-1].bias.grad
        self.assertIsNotNone(g_re)
        self.assertTrue(torch.isfinite(g_re).all().item())
        self.assertEqual(float(g_re[0].item()), 0.0)
        self.assertGreater(abs(float(g_re[1].item())), 1e-8)

        # Direct-sight protection: even pushing ttl_head bias to -20 leaves pure-direct outputs IDENTICAL!
        actor.eval()
        with torch.no_grad():
            ref_direct = actor.distribution_params(l_self, af_dir, am, asq, ef_dir, em, vf, vm, sqf, sqm)
            old_bias = actor.ttl_head[-1].bias.clone()
            actor.ttl_head[-1].bias.fill_(-20.0)
            after_direct = actor.distribution_params(l_self, af_dir, am, asq, ef_dir, em, vf, vm, sqf, sqm)
            for a_t, b_t in zip(ref_direct, after_direct):
                self.assertLess((a_t - b_t).abs().max().item(), 1e-6)
            actor.ttl_head[-1].bias.copy_(old_bias)

        # 3) Exact PPO act() vs evaluate_actions() logp parity on mixed cmd_active batch (bitwise torch.equal!)
        cmd_active = torch.tensor([True, False, True, False])
        with torch.no_grad():
            act_out = actor.act(l_self, af_rel, am, asq, ef_rel, em, vf, vm, sqf, sqm, cmd_active, deterministic=False)
            ev_out = actor.evaluate_actions(
                l_self, af_rel, am, asq, ef_rel, em, vf, vm, sqf, sqm,
                act_out["pre_move"], act_out["pre_wp"], cmd_active,
            )
        for k in ("logp_move", "logp_wp", "logp"):
            self.assertTrue(torch.equal(act_out[k], ev_out[k]), f"Exact logp mismatch in {k}")
        ratio = torch.exp(ev_out["logp"] - act_out["logp"])
        self.assertTrue(torch.equal(ratio, torch.ones_like(ratio)))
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

        # P1-6 counterexamples: (max=80, ttl=34.99999, age=35) and (max=1_000_000, ttl=35.0, age=36) MUST filter!
        pol_frac = ScriptedLeaderPolicy("balanced", arena_half=cfg.arena_half, max_cache_age=80, scripted_leader_ttl=34.99999)
        mv_frac, wp_frac = pol_frac.act(obs35, team=0)
        self.assertGreater(float(mv_frac[0, 0].item()), 0.0)
        self.assertGreater(float(wp_frac[0, 0, 0].item()), 0.0)

        cfg_big = BattleConfig(max_cache_age=1_000_000, scripted_leader_ttl=35.0)
        env_big = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_big, device="cpu", auto_reset=False)
        env_big.reset(seed=62, symmetric=False)
        env_big.vantage_mask.zero_()
        env_big.vantage_pos[0, 0] = torch.tensor([-11.0, 6.0])
        env_big.vantage_mask[0, 0] = True
        env_big.pos[0, 0, 0] = torch.tensor([-12.0, 0.0])
        for i in range(1, 5):
            env_big.pos[0, 0, i] = torch.tensor([-14.0, -4.0 + 2.0 * i])
        for k in range(5):
            env_big.pos[0, 1, k] = torch.tensor([18.0, -10.0 + 4.0 * k])
        _clear_and_resense(env_big)
        env_big.step_count[0] = 40
        env_big.bel_enemy_pos[0, 0, 0, 0] = torch.tensor([-9.0, 0.0])
        env_big.bel_enemy_hp[0, 0, 0, 0] = 1.0
        env_big.bel_enemy_alive[0, 0, 0, 0] = True
        env_big.direct_enemy_seen[0, 0, 0, 0] = False
        env_big.bel_enemy_tick[0, 0, 0, 0] = 4  # age=36 > 35!
        pol_big = ScriptedLeaderPolicy("balanced", arena_half=cfg_big.arena_half, max_cache_age=1_000_000, scripted_leader_ttl=35.0)
        mv_big36, wp_big36 = pol_big.act(env_big.get_observations(), team=0)
        self.assertGreater(float(mv_big36[0, 0].item()), 0.0)
        self.assertGreater(float(wp_big36[0, 0, 0].item()), 0.0)

    def test_receive_tick_expiry_cutoff_uplink_denominators_and_local_cache_separation(self):
        """P1-4 + P1-5 + P2-3:
        - Record expiring on arrival (t_prev=3 -> t_next=4, tick=0, max=3) is NOT written & NOT counted as delivered.
        - Identical 5-unit team where only Leader receives new intel reports leader_uplink_delivery_rate==1.0
          and team_uplink_delivery_rate==0.2 in BOTH Gossip and Ideal!
        - Target seen ONLY by Leader and then leaving Leader FOV counts as cached_local (NOT relayed!).
        """
        cfg_g = BattleConfig(max_cache_age=3, min_adaptive_ttl=1.0, scripted_leader_ttl=2.0, comm_cooldown=0)
        env_g = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_g, device="cpu", auto_reset=False)
        env_g.reset(seed=71, symmetric=False)
        env_g.vantage_mask.zero_()
        env_g.vantage_pos[0, 0] = torch.tensor([18.0, 18.0])
        env_g.vantage_mask[0, 0] = True
        env_g.pos[0, 0, 0] = torch.tensor([-12.0, 0.0])
        env_g.pos[0, 0, 1] = torch.tensor([-6.0, 0.0])    # 6m from L
        env_g.pos[0, 0, 2] = torch.tensor([-18.0, 16.0])
        env_g.pos[0, 0, 3] = torch.tensor([-18.0, -16.0])
        env_g.pos[0, 0, 4] = torch.tensor([-16.0, -16.0])
        for k in range(5):
            env_g.pos[0, 1, k] = torch.tensor([18.0, -12.0 + 4.0 * k])
        env_g.pos[0, 1, 1] = torch.tensor([1.0, 0.0])  # F1 sees E1 at t=0
        env_g.vel.zero_()
        env_g.bcast_pos.copy_(env_g.pos)
        env_g.bcast_vel.zero_()
        env_g.prev_comm_adj.copy_(env_g._compute_comm_adj(env_g.pos, env_g.alive, env_g._leader_on_vantage(env_g.pos, env_g.alive)))
        _clear_and_resense(env_g)

        # Move E1 out of all FOVs, jump step_count to 3 (so at t_next=4, tick=0 has age=4 > max_cache_age=3!)
        env_g.pos[0, 1, 1] = torch.tensor([18.0, 0.0])
        env_g.step_count[0] = 3
        # Force F1 to trigger via displacement
        env_g.bcast_pos[0, 0, 1] = torch.tensor([0.0, 0.0])
        obs_exp, _, _, info_exp = _step_zeros(env_g, theta_norm=1.0)
        self.assertEqual(int(env_g.bel_enemy_tick[0, 0, 0, 1].item()), -1)  # NOT written!
        self.assertFalse(bool(obs_exp["leader_enemy_mask"][0, 0, 1].item()))
        self.assertEqual(float(info_exp["leader_uplink_delivery_rate"][0, 0].item()), 0.0)
        self.assertEqual(float(info_exp["team_uplink_delivery_rate"][0, 0].item()), 0.0)

        # P1-5: Identical 5-unit setup where ONLY Leader receives E1 from F1 -> BOTH Gossip & Ideal report 1.0 leader / 0.2 team!
        for ideal_flag in (False, True):
            cfg_cmp = BattleConfig(ideal_broadcast=ideal_flag, max_cache_age=20, min_adaptive_ttl=2.0, scripted_leader_ttl=10.0)
            ec = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_cmp, device="cpu", auto_reset=False)
            ec.reset(seed=72, symmetric=False)
            ec.vantage_mask.zero_()
            ec.vantage_pos[0, 0] = torch.tensor([18.0, 18.0])
            ec.vantage_mask[0, 0] = True
            ec.pos[0, 0, 0] = torch.tensor([-12.0, 0.0])
            ec.pos[0, 0, 1] = torch.tensor([-6.0, 0.0])
            ec.pos[0, 0, 2] = torch.tensor([-18.0, 16.0])
            ec.pos[0, 0, 3] = torch.tensor([-18.0, -16.0])
            ec.pos[0, 0, 4] = torch.tensor([-16.0, -16.0])
            for k in range(5):
                ec.pos[0, 1, k] = torch.tensor([18.0, -12.0 + 4.0 * k])
            ec.pos[0, 1, 1] = torch.tensor([1.0, 0.0])
            ec.vel.zero_()
            ec.bcast_pos.copy_(ec.pos)
            ec.bcast_vel.zero_()
            ec.prev_comm_adj.copy_(ec._compute_comm_adj(ec.pos, ec.alive, ec._leader_on_vantage(ec.pos, ec.alive)))
            _clear_and_resense(ec)
            # Suppress other followers so ONLY F1 sends to Leader (no follower-to-follower receive)
            th = torch.zeros(1, 2, 4)
            th[0, 0, 0] = 1.0
            _, _, _, inf = _step_zeros(ec, theta_norm=th)
            self.assertAlmostEqual(float(inf["leader_uplink_delivery_rate"][0, 0].item()), 1.0, places=5)
            self.assertAlmostEqual(float(inf["team_uplink_delivery_rate"][0, 0].item()), 0.2, places=5)

        # P2-3 + R2 P1-7: Enemy seen ONLY by Leader at t=0 then moves outside FOV -> cached_local==1, relayed==0
        # AND collect_on_policy_rollout reports relayed_slot_count == 0 (never mistakes local cache for uplink)!
        cfg_loc = BattleConfig(max_cache_age=20, min_adaptive_ttl=2.0, scripted_leader_ttl=10.0, hidden_dim=32, num_heads=4)
        el = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_loc, device="cpu", auto_reset=False)
        el.reset(seed=73, symmetric=False)
        el.vantage_mask.zero_()
        el.vantage_pos[0, 0] = torch.tensor([18.0, 18.0])
        el.vantage_mask[0, 0] = True
        el.pos[0, 0, 0] = torch.tensor([0.0, 0.0])
        for i in range(1, 5):
            el.pos[0, 0, i] = torch.tensor([-18.0, -14.0 + 4.0 * i])
        for k in range(5):
            el.pos[0, 1, k] = torch.tensor([18.0, -12.0 + 4.0 * k])
        el.pos[0, 1, 1] = torch.tensor([5.0, 0.0])  # ONLY Leader sees E1 at t=0!
        el.vel.zero_()
        _clear_and_resense(el)
        el.pos[0, 1, 1] = torch.tensor([18.0, 0.0])  # leaves Leader FOV before step
        _, _, _, inf_l = _step_zeros(el, theta_norm=0.0)
        self.assertEqual(float(inf_l["leader_direct_enemy_count"][0, 0].item()), 0.0)
        self.assertEqual(float(inf_l["leader_relayed_enemy_count"][0, 0].item()), 0.0)
        self.assertEqual(float(inf_l["leader_cached_local_enemy_count"][0, 0].item()), 1.0)
        tr_loc = TeamMAPPOTrainer(cfg_loc, device="cpu")
        sp_loc = JointTeamPolicy.scripted("balanced", max_cache_age=20, scripted_leader_ttl=10.0)
        _, rs_loc = collect_on_policy_rollout(
            el, tr_loc, sp_loc, rollout_steps=1, leader_kind="learned",
            scripted_leader=ScriptedLeaderPolicy("balanced", max_cache_age=20, scripted_leader_ttl=10.0),
            reset_env=False,
        )
        self.assertEqual(int(rs_loc["relayed_slot_count"]), 0)

    def test_custom_ttl_contract_roundtrip_mismatch_rejection_signatures_and_v4_protection(self):
        """P0-4 + P1-9 + P2-3: Full round-trip with custom (40, 7.0), strict conflict rejection with zero
        weight/RNG mutation, signature sensitivity, TTL telemetry, and frozen v4 protection.
        """
        self.assertEqual(OBS_VERSION, 6)
        cfg_custom = BattleConfig(
            hidden_dim=32, num_heads=4, max_steps=20,
            max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=15.0,
        )
        cfg_conflict_min = BattleConfig(
            hidden_dim=32, num_heads=4, max_steps=20,
            max_cache_age=40, min_adaptive_ttl=6.0, scripted_leader_ttl=15.0,
        )
        cfg_default = BattleConfig(hidden_dim=32, num_heads=4, max_steps=20)

        # Signature sensitivity + numeric-type canonicalization (R2 P2-extra: 15 vs 15.0 vs np.float32(15) identical!)
        cfg_int_ttl = BattleConfig(
            hidden_dim=32, num_heads=4, max_steps=20,
            max_cache_age=40, min_adaptive_ttl=7, scripted_leader_ttl=15,
        )
        cfg_np32_ttl = BattleConfig(
            hidden_dim=32, num_heads=4, max_steps=20,
            max_cache_age=40, min_adaptive_ttl=np.float32(7.0), scripted_leader_ttl=np.float32(15.0),
        )
        b_c1 = compute_base_protocol_signature(cfg_custom, scales=(6,), games_per_anchor=2, seed=2000)
        b_c2 = compute_base_protocol_signature(cfg_custom, scales=(6,), games_per_anchor=2, seed=2000)
        self.assertEqual(b_c1, compute_base_protocol_signature(cfg_int_ttl, scales=(6,), games_per_anchor=2, seed=2000))
        self.assertEqual(b_c1, compute_base_protocol_signature(cfg_np32_ttl, scales=(6,), games_per_anchor=2, seed=2000))
        b_cf = compute_base_protocol_signature(cfg_conflict_min, scales=(6,), games_per_anchor=2, seed=2000)
        b_df = compute_base_protocol_signature(cfg_default, scales=(6,), games_per_anchor=2, seed=2000)
        self.assertEqual(b_c1, b_c2)
        self.assertNotEqual(b_c1, b_cf)
        self.assertNotEqual(b_c1, b_df)
        self.assertNotEqual(
            compute_canonical_eval_signature(cfg_custom, scales=(6,), games_per_anchor=2, seed=2000),
            compute_canonical_eval_signature(cfg_conflict_min, scales=(6,), games_per_anchor=2, seed=2000),
        )

        # R2 P2-6: JointTeamPolicy.scripted rejects non-int float max_cache_age=40.99!
        with self.assertRaises(ValueError):
            JointTeamPolicy.scripted("balanced", max_cache_age=40.99)

        trainer = TeamMAPPOTrainer(cfg_custom, device="cpu")
        self.assertEqual(int(trainer.leader_actor._max_cache_age.item()), 40)
        self.assertEqual(_unpack_float64_bits(int(trainer.leader_actor._min_adaptive_ttl_bits.item())), 7.0)
        # P2-6: Module.float() must NEVER corrupt exact int64 TTL bit buffer!
        trainer.leader_actor.float()
        self.assertEqual(trainer.leader_actor._min_adaptive_ttl_bits.dtype, torch.int64)
        self.assertEqual(_unpack_float64_bits(int(trainer.leader_actor._min_adaptive_ttl_bits.item())), 7.0)

        # P2-4: Pure-scripted opponent weight digest reflects scripted_leader_ttl!
        sp_15 = JointTeamPolicy.scripted("balanced", policy_id="same_id", max_cache_age=40, scripted_leader_ttl=15.0)
        sp_16 = JointTeamPolicy.scripted("balanced", policy_id="same_id", max_cache_age=40, scripted_leader_ttl=16.0)
        self.assertNotEqual(_policy_weight_digest_short(sp_15), _policy_weight_digest_short(sp_16))

        # P1-7: collect_on_policy_rollout returns training-side TTL percentiles, edge_frac, and relayed age stats
        env_roll = BatchedTeamBattleEnv(num_followers=4, num_envs=2, config=cfg_custom, device="cpu", auto_reset=False)
        _, rstats = collect_on_policy_rollout(
            env_roll, trainer, sp_15, rollout_steps=6, leader_kind="learned",
            scripted_leader=ScriptedLeaderPolicy("balanced", max_cache_age=40, scripted_leader_ttl=15.0),
            seed=99, reset_env=True,
        )
        self.assertIsNotNone(rstats["leader_ttl_ally_stats"])
        self.assertIsNotNone(rstats["leader_ttl_enemy_stats"])
        for k_s in ("mean", "std", "p10", "p50", "p90", "edge_frac", "count"):
            self.assertIn(k_s, rstats["leader_ttl_ally_stats"])
            self.assertIn(k_s, rstats["leader_ttl_enemy_stats"])

        # R3 P1 + P2: Non-integer max_steps=3.5 rejected; np.float32(15) canonicalized and accepted by TeamMAPPOTrainer!
        with self.assertRaises(ValueError):
            BattleConfig(max_steps=3.5)
        cfg_np32 = BattleConfig(hidden_dim=32, num_heads=4, max_steps=20, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=np.float32(15))
        self.assertIsInstance(cfg_np32.scripted_leader_ttl, float)
        tr_np32 = TeamMAPPOTrainer(cfg_np32, device="cpu")
        self.assertEqual(tr_np32.leader_actor.scripted_leader_ttl, 15.0)

        with TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_p = tmp_p / "custom_ttl.pt"
            canon_p = tmp_p / "canon_custom.pt"
            pool_p = tmp_p / "pool_custom"

            save_stage_checkpoint(
                str(ckpt_p), trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                score=1.5, eval_signature="sig_c",
                scripted_leader_ttl=cfg_custom.scripted_leader_ttl,
            )
            save_league_pool_entry(
                pool_p, "gen0_custom", trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                score=1.5, eval_signature="sig_c", base_protocol_signature=b_c1,
                scripted_leader_ttl=cfg_custom.scripted_leader_ttl,
            )

            # P0-2 + R3 P0-B (FP16 candidate + default_dtype=float16 vs FP32 70000.0 existing on disk!):
            # Inject 70000.0 BEFORE first save to canon_p and verify it is genuinely persisted!
            p0_name, p0_param = next(trainer.follower_actor.named_parameters())
            p0_orig = p0_param.detach().view(-1)[0].item()
            with torch.no_grad():
                p0_param.view(-1)[0] = 70000.0
            try:
                res_init_canon = save_canonical_team_checkpoint(
                    str(canon_p), trainer.follower_actor,
                    leader_actor=trainer.leader_actor, leader_kind="learned",
                    score=2.0, eval_signature="sig_c", base_protocol_signature=b_c1,
                    scripted_leader_ttl=cfg_custom.scripted_leader_ttl,
                )
                self.assertTrue(res_init_canon["updated"])
            finally:
                with torch.no_grad():
                    p0_param.view(-1)[0] = p0_orig
            raw_persisted_canon = torch.load(canon_p, map_location="cpu", weights_only=True)
            self.assertEqual(float(raw_persisted_canon["follower"][p0_name].view(-1)[0].item()), 70000.0)

            tr_def = TeamMAPPOTrainer(cfg_default, device="cpu")
            canon_sha_before = hashlib.sha256(canon_p.read_bytes()).hexdigest()
            res_diff_ttl = save_canonical_team_checkpoint(
                str(canon_p), tr_def.follower_actor,
                leader_actor=tr_def.leader_actor, leader_kind="learned",
                score=0.1, eval_signature="sig_def", base_protocol_signature=b_df,
                allow_schema_upgrade=False,
                scripted_leader_ttl=cfg_default.scripted_leader_ttl,
            )
            self.assertFalse(res_diff_ttl["updated"])
            self.assertEqual(res_diff_ttl["reason"], "schema_version_mismatch")
            self.assertEqual(hashlib.sha256(canon_p.read_bytes()).hexdigest(), canon_sha_before)

            # Same check with FP16 candidate under BOTH default FP32 AND torch.set_default_dtype(torch.float16)!
            # Also verify R4 P1: actual materialized actors under global FP16 preserve FP32 70000.0 (never inf)!
            import mas_battle.mappo as mappo_mod
            f_fp16_cand = FollowerHybridActor(hidden_dim=32, num_heads=4).half()
            l_fp16_cand = LeaderActor(hidden_dim=32, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=16.0).half()
            for def_dt in (torch.float32, torch.float16):
                prev_dt = torch.get_default_dtype()
                torch.set_default_dtype(def_dt)
                try:
                    res_diff_fp16 = save_canonical_team_checkpoint(
                        str(canon_p), f_fp16_cand,
                        leader_actor=l_fp16_cand, leader_kind="learned",
                        score=0.1, eval_signature="sig_fp16", base_protocol_signature=b_df,
                        allow_schema_upgrade=False,
                    )
                    # Materialize 70000.0 FP32 canonical across all 3 public loaders under def_dt
                    p_a = JointTeamPolicy.from_checkpoint(str(canon_p), device="cpu")
                    p_b = JointTeamPolicy.from_checkpoint_dict(raw_persisted_canon, device="cpu")
                    p_c = mappo_mod._materialize_ckpt_policy_zero_rng(
                        raw_persisted_canon, device=torch.device("cpu"),
                        ideal_broadcast=False, arena_half=cfg_custom.arena_half, policy_id="fp16_env_test",
                    )
                    for pol_m in (p_a, p_b, p_c):
                        p_val = dict(pol_m.follower_actor.named_parameters())[p0_name].detach().view(-1)[0].item()
                        self.assertEqual(float(p_val), 70000.0)
                        self.assertTrue(math.isfinite(p_val))
                finally:
                    torch.set_default_dtype(prev_dt)
                self.assertFalse(res_diff_fp16["updated"])
                self.assertEqual(res_diff_fp16["reason"], "schema_version_mismatch")
                self.assertEqual(hashlib.sha256(canon_p.read_bytes()).hexdigest(), canon_sha_before)

            # R3 P0-A: Valid legacy R2 v5 canonical (missing _scripted_leader_ttl_bits buffer) MUST NEVER be overwritten!
            legacy_r2_p = tmp_p / "legacy_r2_v5_canon.pt"
            raw_r2 = torch.load(canon_p, map_location="cpu", weights_only=True)
            raw_r2["leader"].pop("_scripted_leader_ttl_bits")
            torch.save(raw_r2, legacy_r2_p)
            legacy_sha = hashlib.sha256(legacy_r2_p.read_bytes()).hexdigest()
            res_leg_save = save_canonical_team_checkpoint(
                str(legacy_r2_p), tr_def.follower_actor,
                leader_actor=tr_def.leader_actor, leader_kind="learned",
                score=0.1, eval_signature="sig_def", base_protocol_signature=b_df,
                allow_schema_upgrade=False,
            )
            self.assertFalse(res_leg_save["updated"])
            self.assertEqual(res_leg_save["reason"], "schema_version_mismatch")
            self.assertEqual(hashlib.sha256(legacy_r2_p.read_bytes()).hexdigest(), legacy_sha)
            res_leg_h2h = promote_canonical_via_h2h(
                str(legacy_r2_p), trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                cfg=cfg_custom, scales=(4,), games_per_anchor=2, h2h_games_per_scale=2,
                score=0.1, eval_signature="sig_c", min_anchor_floor=0.0,
                allow_schema_upgrade=False,
            )
            self.assertFalse(res_leg_h2h["updated"])
            self.assertEqual(res_leg_h2h["reason"], "schema_version_mismatch")
            self.assertEqual(hashlib.sha256(legacy_r2_p.read_bytes()).hexdigest(), legacy_sha)

            # R3/R4 P0-C: Non-corruption RuntimeErrors (allocator OOM OR backend fault inside load_state_dict)
            # MUST propagate with ZERO overwrite!
            real_val_sd = mappo_mod._validate_actor_state_dicts_zero_rng
            val_call_n = {"n": 0}

            def _oom_on_existing(*args, **kwargs):
                val_call_n["n"] += 1
                if val_call_n["n"] == 2:
                    raise RuntimeError("DefaultCPUAllocator: cannot allocate memory")
                return real_val_sd(*args, **kwargs)

            with patch.object(mappo_mod, "_validate_actor_state_dicts_zero_rng", side_effect=_oom_on_existing):
                with self.assertRaises(RuntimeError):
                    save_canonical_team_checkpoint(
                        str(canon_p), trainer.follower_actor,
                        leader_actor=trainer.leader_actor, leader_kind="learned",
                        score=0.1, eval_signature="sig_c", base_protocol_signature=b_c1,
                        allow_schema_upgrade=False,
                    )
            self.assertEqual(hashlib.sha256(canon_p.read_bytes()).hexdigest(), canon_sha_before)

            # R6 P0: Valid finite FP64 archive with value 1e39 (> FP32 max) MUST NEVER be treated as corrupt
            # and overwritten when allow_schema_upgrade=False (both save_canonical and promote_canonical_via_h2h)!
            fp64_hi_p = tmp_p / "fp64_1e39_canon.pt"
            raw_fp64_hi = torch.load(canon_p, map_location="cpu", weights_only=True)
            for sd_k in ("follower", "leader"):
                raw_fp64_hi[sd_k] = {
                    k: (v.double() if v.is_floating_point() else v.clone())
                    for k, v in raw_fp64_hi[sd_k].items()
                }
            raw_fp64_hi["follower"][p0_name].view(-1)[0] = 1e39
            torch.save(raw_fp64_hi, fp64_hi_p)
            fp64_hi_sha = hashlib.sha256(fp64_hi_p.read_bytes()).hexdigest()
            res_fp64_save = save_canonical_team_checkpoint(
                str(fp64_hi_p), trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                score=0.1, eval_signature="sig_c", base_protocol_signature=b_c1,
                allow_schema_upgrade=False,
            )
            self.assertFalse(res_fp64_save["updated"])
            self.assertEqual(res_fp64_save["reason"], "schema_version_mismatch")
            self.assertEqual(hashlib.sha256(fp64_hi_p.read_bytes()).hexdigest(), fp64_hi_sha)
            res_fp64_h2h = promote_canonical_via_h2h(
                str(fp64_hi_p), trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                cfg=cfg_custom, scales=(4,), games_per_anchor=2, h2h_games_per_scale=2,
                score=0.1, eval_signature="sig_c", min_anchor_floor=0.0,
                allow_schema_upgrade=False,
            )
            self.assertFalse(res_fp64_h2h["updated"])
            self.assertEqual(res_fp64_h2h["reason"], "schema_version_mismatch")
            self.assertEqual(hashlib.sha256(fp64_hi_p.read_bytes()).hexdigest(), fp64_hi_sha)
            # R7 P1: With allow_schema_upgrade=True but allow_protocol_migration=False and differing base_protocol_signature,
            # H2H MUST STILL refuse overwrite with base_protocol_mismatch!
            raw_fp64_diff_proto = torch.load(fp64_hi_p, map_location="cpu", weights_only=True)
            raw_fp64_diff_proto["base_protocol_signature"] = "other_protocol_sig"
            fp64_dp_p = tmp_p / "fp64_1e39_diff_proto.pt"
            torch.save(raw_fp64_diff_proto, fp64_dp_p)
            fp64_dp_sha = hashlib.sha256(fp64_dp_p.read_bytes()).hexdigest()
            res_fp64_dp = promote_canonical_via_h2h(
                str(fp64_dp_p), trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                cfg=cfg_custom, scales=(4,), games_per_anchor=2, h2h_games_per_scale=2,
                score=0.1, eval_signature="sig_c", min_anchor_floor=0.0,
                allow_schema_upgrade=True, allow_protocol_migration=False,
            )
            self.assertFalse(res_fp64_dp["updated"])
            self.assertEqual(res_fp64_dp["reason"], "base_protocol_mismatch")
            self.assertEqual(hashlib.sha256(fp64_dp_p.read_bytes()).hexdigest(), fp64_dp_sha)

            # R5 P1: FP16 / BF16 / FP64 checkpoints load cleanly to FP32 AND execute real act(obs) across all loaders!
            env_act_chk = BatchedTeamBattleEnv(num_followers=4, num_envs=1, config=cfg_custom, device="cpu", auto_reset=False)
            obs_act_chk = env_act_chk.reset(seed=7, symmetric=True)
            for src_dt, dt_tag in ((torch.float16, "fp16"), (torch.bfloat16, "bf16"), (torch.float64, "fp64")):
                f_cast = copy.deepcopy(trainer.follower_actor).to(dtype=src_dt)
                l_cast = copy.deepcopy(trainer.leader_actor).to(dtype=src_dt)
                cast_p = tmp_p / f"ckpt_{dt_tag}.pt"
                save_stage_checkpoint(
                    str(cast_p), f_cast, leader_actor=l_cast, leader_kind="learned",
                    score=1.2, eval_signature="sig_c",
                )
                cast_d = torch.load(cast_p, map_location="cpu", weights_only=True)
                p_from_f = JointTeamPolicy.from_checkpoint(str(cast_p), device="cpu")
                p_from_d = JointTeamPolicy.from_checkpoint_dict(cast_d, device="cpu")
                p_from_h = mappo_mod._materialize_ckpt_policy_zero_rng(
                    cast_d, device=torch.device("cpu"),
                    ideal_broadcast=False, arena_half=cfg_custom.arena_half, policy_id=f"h2h_{dt_tag}",
                )
                pfsp_cast = PFSPOpponentPool(32, 4, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=15.0)
                pfsp_cast.add_snapshot(f"snap_{dt_tag}", f_cast, leader_actor=l_cast, leader_kind="learned")
                p_from_pfsp = pfsp_cast.materialize(pfsp_cast.entries[-1], device="cpu")
                for pol_act in (p_from_f, p_from_d, p_from_h, p_from_pfsp):
                    out_act = pol_act.act(obs_act_chk, team=0, deterministic=True)
                    self.assertTrue(torch.isfinite(out_act["follower_move"]).all().item())
                    self.assertTrue(torch.isfinite(out_act["leader_move"]).all().item())

            real_lsd_fault = torch.nn.Module.load_state_dict
            lsd_n = {"n": 0}

            def _backend_fault_on_existing_probe(self_m, *args, **kwargs):
                lsd_n["n"] += 1
                if lsd_n["n"] == 3:  # 1,2 = candidate follower+leader probes; 3 = existing follower probe
                    raise RuntimeError("While copying the parameter named \"x\" ... an exception occurred : ('backend worker terminated: corrupted device context',)")
                return real_lsd_fault(self_m, *args, **kwargs)

            with patch.object(torch.nn.Module, "load_state_dict", _backend_fault_on_existing_probe):
                with self.assertRaises(RuntimeError):
                    save_canonical_team_checkpoint(
                        str(canon_p), trainer.follower_actor,
                        leader_actor=trainer.leader_actor, leader_kind="learned",
                        score=0.1, eval_signature="sig_c", base_protocol_signature=b_c1,
                        allow_schema_upgrade=False,
                    )
            self.assertEqual(hashlib.sha256(canon_p.read_bytes()).hexdigest(), canon_sha_before)

            # P1-1: League pool MUST reject heterogeneous TTL entry (leaving pool untouched!)
            pool_files_before = sorted(p.name for p in pool_p.iterdir() if p.suffix == ".pt")
            with self.assertRaises(CheckpointSchemaMismatchError):
                save_league_pool_entry(
                    pool_p, "gen1_mismatch", tr_def.follower_actor,
                    leader_actor=tr_def.leader_actor, leader_kind="learned",
                    score=1.8, eval_signature="sig_def", base_protocol_signature=b_df,
                    scripted_leader_ttl=cfg_default.scripted_leader_ttl,
                )
            self.assertEqual(sorted(p.name for p in pool_p.iterdir() if p.suffix == ".pt"), pool_files_before)

            # R2 P0-1: Materialized learned policy retains FULL (40, 7.0, 15.0) across re-save, PFSP, and H2H!
            pol_rt = JointTeamPolicy.from_checkpoint(
                str(ckpt_p), device="cpu",
                expected_max_cache_age=40, expected_min_adaptive_ttl=7.0, expected_scripted_leader_ttl=15.0,
            )
            self.assertEqual(int(pol_rt.leader_actor._max_cache_age.item()), 40)
            self.assertEqual(_unpack_float64_bits(int(pol_rt.leader_actor._min_adaptive_ttl_bits.item())), 7.0)
            self.assertEqual(_unpack_float64_bits(int(pol_rt.leader_actor._scripted_leader_ttl_bits.item())), 15.0)

            resave_p = tmp_p / "resave_omitted_sttl.pt"
            save_stage_checkpoint(
                str(resave_p), pol_rt.follower_actor,
                leader_actor=pol_rt.leader_actor, leader_kind="learned",
                score=1.5, eval_signature="sig_c",
            )
            resave_hdr = _read_team_checkpoint(str(resave_p))
            self.assertEqual(float(resave_hdr["scripted_leader_ttl"]), 15.0)  # Inherited 15.0, NOT 35.0!

            pfsp_16 = PFSPOpponentPool(32, 4, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=16.0)
            with self.assertRaises(CheckpointSchemaMismatchError):
                pfsp_16.add_snapshot("bad_15_into_16", pol_rt.follower_actor, leader_actor=pol_rt.leader_actor, leader_kind="learned")
            self.assertEqual(len(pfsp_16.entries), 3)

            cfg_16 = BattleConfig(hidden_dim=32, num_heads=4, max_steps=20, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=16.0)
            with self.assertRaises(CheckpointSchemaMismatchError):
                promote_canonical_via_h2h(
                    str(tmp_p / "empty_h2h.pt"), pol_rt.follower_actor,
                    leader_actor=pol_rt.leader_actor, leader_kind="learned",
                    cfg=cfg_16, scales=(4,), games_per_anchor=2, h2h_games_per_scale=2,
                    score=1.5, eval_signature="sig_16", min_anchor_floor=0.0,
                )
            self.assertFalse((tmp_p / "empty_h2h.pt").exists())

            # Conflicting expected_scripted_leader_ttl vs scripted_leader_ttl alias MUST fail (never silently ignore!)
            raw_ckpt_d = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            with self.assertRaises(CheckpointSchemaMismatchError):
                JointTeamPolicy.from_checkpoint_dict(
                    raw_ckpt_d, device="cpu", expected_scripted_leader_ttl=15.0, scripted_leader_ttl=16.0
                )

            # R2/R3 P1-2 + P2-6: NaN Leader weight -> ZERO load_state_dict calls (even on probes!) AND ZERO CPU RNG mutation!
            nan_p = tmp_p / "nan_leader.pt"
            raw_nan = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            first_l_float_k = next(k for k, v in raw_nan["leader"].items() if v.is_floating_point())
            raw_nan["leader"][first_l_float_k] = raw_nan["leader"][first_l_float_k].clone()
            raw_nan["leader"][first_l_float_k].view(-1)[0] = float("nan")
            torch.save(raw_nan, nan_p)
            rng_nan_before = torch.get_rng_state()
            load_calls = {"n": 0}
            real_load_sd = torch.nn.Module.load_state_dict

            def _counting_load_sd(self_m, *args, **kwargs):
                load_calls["n"] += 1
                return real_load_sd(self_m, *args, **kwargs)

            with patch.object(torch.nn.Module, "load_state_dict", _counting_load_sd):
                with self.assertRaises(ValueError):
                    JointTeamPolicy.from_checkpoint_dict(raw_nan, device="cpu")
                with self.assertRaises(ValueError):
                    JointTeamPolicy.from_checkpoint(str(nan_p), device="cpu")
                with self.assertRaises(ValueError):
                    mappo_mod._materialize_ckpt_policy_zero_rng(
                        raw_nan,
                        device=torch.device("cpu"),
                        ideal_broadcast=False,
                        arena_half=cfg_custom.arena_half,
                        policy_id="nan_test",
                    )
            self.assertEqual(load_calls["n"], 0)
            with self.assertRaises(ValueError):
                run_training(
                    stage="3", scales=(4,), num_envs=2, rollout_steps=4, stage3_iters=1,
                    device="cpu", out_dir=str(tmp_p / "nan_run"), cfg=cfg_custom,
                    init_checkpoint=str(nan_p), pool_dir="",
                )
            # Also bad pool_dir (TTL mismatch, regular file, invalid manifest elo) fails BEFORE seeding with ZERO RNG mutation!
            with self.assertRaises(CheckpointSchemaMismatchError):
                run_training(
                    stage="all", scales=(4,), num_envs=2, rollout_steps=4, stage1_iters=1, stage2_iters=1, stage3_iters=1,
                    league_generations=1, device="cpu", out_dir=str(tmp_p / "bad_pool_run"),
                    cfg=cfg_16, pool_dir=str(pool_p),
                )
            reg_file_pool = tmp_p / "not_a_dir.txt"
            reg_file_pool.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                run_training(
                    stage="all", scales=(4,), num_envs=2, rollout_steps=4, stage1_iters=1, stage2_iters=1, stage3_iters=1,
                    league_generations=1, device="cpu", out_dir=str(tmp_p / "regfile_pool_run"),
                    cfg=cfg_custom, pool_dir=str(reg_file_pool),
                )
            bad_elo_pool = tmp_p / "bad_elo_pool"
            save_league_pool_entry(
                bad_elo_pool, "gen0_bad_elo", trainer.follower_actor,
                leader_actor=trainer.leader_actor, leader_kind="learned",
                score=1.5, eval_signature="sig_c", base_protocol_signature=b_c1,
                scripted_leader_ttl=cfg_custom.scripted_leader_ttl,
            )
            import json as _json
            m_bad = _json.loads((bad_elo_pool / "manifest.json").read_text(encoding="utf-8"))
            m_bad["entries"][0]["elo"] = "bad"
            (bad_elo_pool / "manifest.json").write_text(_json.dumps(m_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_training(
                    stage="all", scales=(4,), num_envs=2, rollout_steps=4, stage1_iters=1, stage2_iters=1, stage3_iters=1,
                    league_generations=1, device="cpu", out_dir=str(tmp_p / "bad_elo_run"),
                    cfg=cfg_custom, pool_dir=str(bad_elo_pool),
                )
            # Also explicit anchor_win_rate=None in manifest rejected BEFORE seeding with ZERO RNG mutation!
            m_bad["entries"][0]["elo"] = 1000.0
            m_bad["entries"][0]["anchor_win_rate"] = None
            (bad_elo_pool / "manifest.json").write_text(_json.dumps(m_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_training(
                    stage="all", scales=(4,), num_envs=2, rollout_steps=4, stage1_iters=1, stage2_iters=1, stage3_iters=1,
                    league_generations=1, device="cpu", out_dir=str(tmp_p / "bad_awr_run"),
                    cfg=cfg_custom, pool_dir=str(bad_elo_pool),
                )
            self.assertTrue(torch.equal(rng_nan_before, torch.get_rng_state()))

            # R3 P1-7: Exploiter generation TTL stats & relayed age share ONE consistent full-generation sample window!
            s4_res = run_training(
                stage="4", scales=(4,), num_envs=2, rollout_steps=6,
                league_generations=1, exploiter_iters=3, exploiter_critic_warmup_iters=1,
                league_main_iters=1, eval_interval=1, eval_games_per_anchor=2, league_eval_games=2,
                device="cpu", out_dir=str(tmp_p / "s4_ttl_window"),
                canonical_path=str(tmp_p / "s4_canon.pt"),
                init_checkpoint=str(ckpt_p), pool_dir=str(tmp_p / "s4_pool"),
                cfg=cfg_custom, promote_min_anchor_floor=0.0,
            )
            gen0_rep = s4_res["stage4_league"]["generations"][0]
            self.assertIsNotNone(gen0_rep["exploiter_ttl_ally_stats"])
            self.assertIsNotNone(gen0_rep["exploiter_ttl_enemy_stats"])
            # 3 rollouts * 6 steps * 2 envs = 36 leader ticks (strictly > single rollout's 12!)
            self.assertGreater(gen0_rep["exploiter_ttl_ally_stats"]["count"], 12)
            self.assertEqual(gen0_rep["exploiter_ttl_ally_stats"]["count"], gen0_rep["exploiter_ttl_enemy_stats"]["count"])

            pfsp = PFSPOpponentPool(32, 4, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=15.0)
            loaded = load_league_pool_into_pfsp(pool_p, pfsp)
            self.assertEqual(len(loaded), 1)
            mat_p = pfsp.materialize([e for e in pfsp.entries if not e.is_anchor][0], device="cpu")
            self.assertEqual(_unpack_float64_bits(int(mat_p.leader_actor._min_adaptive_ttl_bits.item())), 7.0)

            # P0-1 + P1-3: evaluate_checkpoint_suite(cfg=None) reads ckpt ONCE and restores exact scripted_leader_ttl=15.0!
            seen_cfgs = []
            real_read = eval_mod._read_file_bytes_exact
            read_calls = []

            def _counting_read(p_s):
                read_calls.append(p_s)
                return real_read(p_s)

            real_eval_m = eval_mod.evaluate_matchup

            def _spy_eval_m(*args, **kwargs):
                if kwargs.get("cfg") is not None:
                    seen_cfgs.append(kwargs["cfg"])
                return real_eval_m(*args, **kwargs)

            with patch.object(eval_mod, "_read_file_bytes_exact", side_effect=_counting_read), \
                 patch.object(eval_mod, "evaluate_matchup", side_effect=_spy_eval_m):
                ev_auto = evaluate_checkpoint_suite(
                    str(ckpt_p), scales=(4,), games_per_anchor=2,
                    ablation_scale=4, ablation_games=2, device="cpu",
                    cfg=None, pool_dir=str(pool_p), pool_games=2,
                )
            self.assertEqual(read_calls.count(str(ckpt_p)), 1)  # Single read for main ckpt!
            self.assertTrue(all(c.scripted_leader_ttl == 15.0 for c in seen_cfgs))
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

            # P0-1 + P1-2 + P2-6: Conflict rejection on min_ttl (6.0), scripted_leader_ttl (16.0), float max (40.99),
            # tampered dict obs_version/obs_layout/dim, and run_training cold start — ALL with ZERO weight & RNG mutation!
            cfg_conflict_scripted = BattleConfig(
                hidden_dim=32, num_heads=4, max_steps=20,
                max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=16.0,
            )
            tr_bad = TeamMAPPOTrainer(cfg_conflict_min, device="cpu")
            tr_bad_s = TeamMAPPOTrainer(cfg_conflict_scripted, device="cpu")
            f_before = {k: v.clone() for k, v in tr_bad.follower_actor.state_dict().items()}
            l_before = {k: v.clone() for k, v in tr_bad.leader_actor.state_dict().items()}
            fs_before = {k: v.clone() for k, v in tr_bad_s.follower_actor.state_dict().items()}
            ls_before = {k: v.clone() for k, v in tr_bad_s.leader_actor.state_dict().items()}
            rng_before = torch.get_rng_state()

            with self.assertRaises(CheckpointSchemaMismatchError):
                load_team_checkpoint_for_training(str(ckpt_p), cfg_conflict_min, tr_bad.follower_actor, tr_bad.leader_actor)
            with self.assertRaises(CheckpointSchemaMismatchError):
                load_team_checkpoint_for_training(str(ckpt_p), cfg_conflict_scripted, tr_bad_s.follower_actor, tr_bad_s.leader_actor)
            with self.assertRaises(CheckpointSchemaMismatchError):
                JointTeamPolicy.from_checkpoint(str(ckpt_p), device="cpu", expected_max_cache_age=40, expected_min_adaptive_ttl=6.0)
            with self.assertRaises(CheckpointSchemaMismatchError):
                JointTeamPolicy.from_checkpoint(str(ckpt_p), device="cpu", expected_max_cache_age=40, expected_min_adaptive_ttl=7.0, expected_scripted_leader_ttl=16.0)
            with self.assertRaises(ValueError):
                JointTeamPolicy.from_checkpoint(str(ckpt_p), device="cpu", expected_max_cache_age=40.99)
            with self.assertRaises(CheckpointSchemaMismatchError):
                evaluate_checkpoint_suite(
                    str(ckpt_p), scales=(4,), games_per_anchor=2, ablation_scale=4, ablation_games=2,
                    device="cpu", cfg=cfg_conflict_min,
                )
            with self.assertRaises(CheckpointSchemaMismatchError):
                evaluate_checkpoint_suite(
                    str(ckpt_p), scales=(4,), games_per_anchor=2, ablation_scale=4, ablation_games=2,
                    device="cpu", cfg=cfg_conflict_scripted,
                )
            with self.assertRaises(CheckpointSchemaMismatchError):
                run_training(
                    stage="3", scales=(4,), num_envs=2, rollout_steps=4, stage3_iters=1,
                    device="cpu", out_dir=str(tmp_p / "bad_run"), cfg=cfg_conflict_scripted,
                    init_checkpoint=str(ckpt_p), pool_dir="",
                )
            pfsp_bad = PFSPOpponentPool(32, 4, max_cache_age=40, min_adaptive_ttl=6.0, scripted_leader_ttl=15.0)
            pfsp_bad_s = PFSPOpponentPool(32, 4, max_cache_age=40, min_adaptive_ttl=7.0, scripted_leader_ttl=16.0)
            with self.assertRaises(CheckpointSchemaMismatchError):
                load_league_pool_into_pfsp(pool_p, pfsp_bad)
            with self.assertRaises(CheckpointSchemaMismatchError):
                load_league_pool_into_pfsp(pool_p, pfsp_bad_s)
            # P1-2: from_checkpoint_dict rejects tampered obs_version / obs_layout / leader_entity_feat_dim!
            raw_dict = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            for bad_k, bad_v in (("obs_version", 4), ("obs_layout", "wrong_layout"), ("leader_entity_feat_dim", 999)):
                mut_d = dict(raw_dict)
                mut_d[bad_k] = bad_v
                with self.assertRaises(CheckpointSchemaMismatchError):
                    JointTeamPolicy.from_checkpoint_dict(mut_d, device="cpu")

            # Zero weight mutation & zero CPU RNG mutation on ALL rejections!
            for k in f_before:
                self.assertTrue(torch.equal(f_before[k], tr_bad.follower_actor.state_dict()[k]))
                self.assertTrue(torch.equal(fs_before[k], tr_bad_s.follower_actor.state_dict()[k]))
            for k in l_before:
                self.assertTrue(torch.equal(l_before[k], tr_bad.leader_actor.state_dict()[k]))
                self.assertTrue(torch.equal(ls_before[k], tr_bad_s.leader_actor.state_dict()[k]))
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))

            # Tamper ONLY _min_adaptive_ttl_bits buffer in serialized file -> rejected everywhere!
            tampered_p = tmp_p / "tampered_min_ttl.pt"
            raw_c = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            raw_c["leader"]["_min_adaptive_ttl_bits"] = torch.tensor(_pack_float64_bits(6.0), dtype=torch.int64)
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
