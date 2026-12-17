"""Benchmark evaluation, 21v21 zero-shot scaling, paired Gossip vs Ideal ablation, and 2D replay export."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from mas_battle.config import (
    BattleConfig,
    DEFAULT_DEVICE,
    DEFAULT_EVAL_SCALES,
    canonical_best_model_path,
    normalize_scale_specs,
    parse_scale_spec,
    scale_key,
)
from mas_battle.league import read_league_pool_entries
from mas_battle.mappo import _read_file_bytes_exact, _validate_checkpoint_payload_bytes, _validate_team_checkpoint_dict
from mas_battle.self_play import JointTeamPolicy, evaluate_matchup
from mas_battle.visualize import render_battle_gif, render_battle_keyframes


@torch.no_grad()
def evaluate_checkpoint_suite(
    ckpt_path: str,
    *,
    scales: Tuple[int | str | Tuple[int, int], ...] = DEFAULT_EVAL_SCALES,
    games_per_anchor: int = 12,
    ablation_scale: int | str | Tuple[int, int] = (12, 3),
    ablation_games: int = 16,
    seed: int = 3000,
    device: str | torch.device = DEFAULT_DEVICE,
    replay_gif_path: Optional[str] = None,
    keyframes_png_path: Optional[str] = None,
    replay_scale: int | str | Tuple[int, int] = (12, 3),
    cfg: Optional[BattleConfig] = None,
    arena_half: Optional[float] = None,
    max_steps: Optional[int] = None,
    pool_dir: Optional[str] = None,
    pool_games: int = 8,
) -> Dict[str, object]:
    """Run comprehensive multi-(N, M) scale + paired Gossip vs Ideal Broadcast evaluation."""
    dev = torch.device(device)
    norm_scales = normalize_scale_specs(scales)
    ab_n, ab_m = parse_scale_spec(ablation_scale)
    rep_n, rep_m = parse_scale_spec(replay_scale)

    # P1-3: Read & freeze main checkpoint bytes ONCE so Gossip, Ideal, and H2H ALWAYS evaluate identical weights!
    raw_main_bytes = _read_file_bytes_exact(str(ckpt_path))
    if cfg is None:
        frozen_main_ckpt = _validate_checkpoint_payload_bytes(raw_main_bytes)
        base_cfg = BattleConfig(
            ideal_broadcast=False,
            hidden_dim=int(frozen_main_ckpt["hidden_dim"]),
            num_heads=int(frozen_main_ckpt["num_heads"]),
            max_cache_age=int(frozen_main_ckpt["max_cache_age"]),
            min_adaptive_ttl=float(frozen_main_ckpt["min_adaptive_ttl"]),
            scripted_leader_ttl=float(frozen_main_ckpt["scripted_leader_ttl"]),
        )
    else:
        base_cfg = cfg
        frozen_main_ckpt = _validate_checkpoint_payload_bytes(
            raw_main_bytes,
            expected_max_cache_age=base_cfg.max_cache_age,
            expected_min_adaptive_ttl=base_cfg.min_adaptive_ttl,
            expected_scripted_leader_ttl=base_cfg.scripted_leader_ttl,
        )
    if arena_half is not None:
        base_cfg = replace(base_cfg, arena_half=float(arena_half))
    if max_steps is not None:
        base_cfg = replace(base_cfg, max_steps=int(max_steps))

    # Pre-validate ALL explicit pool_dir entries against base_cfg TTL 3-tuple BEFORE materializing main or opponents!
    pool_entries_raw: Optional[List[Tuple[dict, dict]]] = None
    if pool_dir is not None:
        pool_path = Path(pool_dir)
        if not pool_path.is_dir() or not (pool_path / "manifest.json").is_file():
            raise FileNotFoundError(f"League pool directory or manifest.json not found: {pool_dir}")
        pool_entries_raw = read_league_pool_entries(pool_path)
        for rec, ckpt in pool_entries_raw:
            _validate_team_checkpoint_dict(
                ckpt,
                expected_max_cache_age=base_cfg.max_cache_age,
                expected_min_adaptive_ttl=base_cfg.min_adaptive_ttl,
                expected_scripted_leader_ttl=base_cfg.scripted_leader_ttl,
                source_label=f"{pool_dir}:{rec['filename']}",
            )

    policy_gossip = JointTeamPolicy.from_checkpoint_dict(
        frozen_main_ckpt,
        device=dev,
        ideal_broadcast=False,
        policy_id="learner_gossip",
        arena_half=base_cfg.arena_half,
        source_label=str(ckpt_path),
        expected_max_cache_age=base_cfg.max_cache_age,
        expected_min_adaptive_ttl=base_cfg.min_adaptive_ttl,
        expected_scripted_leader_ttl=base_cfg.scripted_leader_ttl,
    )
    policy_ideal = JointTeamPolicy.from_checkpoint_dict(
        frozen_main_ckpt,
        device=dev,
        ideal_broadcast=True,
        policy_id="learner_ideal",
        arena_half=base_cfg.arena_half,
        source_label=str(ckpt_path),
        expected_max_cache_age=base_cfg.max_cache_age,
        expected_min_adaptive_ttl=base_cfg.min_adaptive_ttl,
        expected_scripted_leader_ttl=base_cfg.scripted_leader_ttl,
    )

    loaded_pool_policies: Optional[List[Tuple[dict, JointTeamPolicy]]] = None
    if pool_entries_raw is not None:
        loaded_pool_policies = []
        for rec, ckpt in pool_entries_raw:
            eid = str(rec["entry_id"])
            opp_p = JointTeamPolicy.from_checkpoint_dict(
                ckpt,
                device=dev,
                ideal_broadcast=False,
                policy_id=eid,
                arena_half=base_cfg.arena_half,
                source_label=f"{pool_dir}:{rec['filename']}",
                expected_max_cache_age=base_cfg.max_cache_age,
                expected_min_adaptive_ttl=base_cfg.min_adaptive_ttl,
                expected_scripted_leader_ttl=base_cfg.scripted_leader_ttl,
            )
            loaded_pool_policies.append((rec, opp_p))

    anchors = ("balanced", "aggressive", "defensive")

    scale_reports: List[dict] = []
    replay_frames: List[dict] = []

    for s_idx, (n, m) in enumerate(norm_scales):
        per_anchor = {}
        wrs, kos, srs, margins, comms, dels, up_dels, team_up_dels, dir_es, rel_es, rel_as, covs, ages, heals, dmgs, splash_dmgs, nn_ds, clumps, lens, vps, col_fbs = ([] for _ in range(21))
        rel_age_num = 0.0
        rel_age_den = 0.0
        ttl_a_num = 0.0
        ttl_a_den = 0
        ttl_e_num = 0.0
        ttl_e_den = 0
        max_pen_scale = 0.0
        for a_idx, style in enumerate(anchors):
            opp = JointTeamPolicy.scripted(
                style,
                arena_half=base_cfg.arena_half,
                max_cache_age=base_cfg.max_cache_age,
                scripted_leader_ttl=base_cfg.scripted_leader_ttl,
                attack_splash_radius=base_cfg.attack_splash_radius,
                attack_splash_ratio=base_cfg.attack_splash_ratio,
            )
            want_replay = (replay_gif_path is not None or keyframes_png_path is not None) and ((n, m) == (rep_n, rep_m)) and (style == "balanced") and (not replay_frames)
            res = evaluate_matchup(
                policy_gossip, opp,
                num_followers=n,
                num_squads=m,
                num_games=games_per_anchor,
                cfg=base_cfg,
                device=dev,
                seed=seed + 100 * s_idx + 17 * a_idx,
                deterministic=True,
                swap_sides=True,
                record_replay_first=want_replay,
            )
            if want_replay:
                replay_frames = res["replay_frames"]
            per_anchor[style] = {k: v for k, v in res.items() if k != "replay_frames"}
            wrs.append(res["win_rate"])
            kos.append(res["ko_win_rate"])
            srs.append(res["score_rate"])
            margins.append(res["mean_hp_margin"])
            comms.append(res["mean_comm_attempt_rate"])
            dels.append(res["mean_comm_delivery_rate"])
            up_dels.append(res["mean_leader_uplink_delivery_rate"])
            team_up_dels.append(res["mean_team_uplink_delivery_rate"])
            dir_es.append(res["mean_direct_enemies"])
            rel_es.append(res["mean_relayed_enemies"])
            rel_as.append(res["mean_relayed_allies"])
            if res["mean_relayed_age"] is not None and res["total_relayed_slots"] > 0:
                rel_age_num += float(res["mean_relayed_age"]) * float(res["total_relayed_slots"])
                rel_age_den += float(res["total_relayed_slots"])
            ta_st = res.get("leader_ttl_ally_stats")
            if isinstance(ta_st, dict) and int(ta_st.get("count", 0)) > 0:
                ttl_a_num += float(ta_st["mean"]) * int(ta_st["count"])
                ttl_a_den += int(ta_st["count"])
            te_st = res.get("leader_ttl_enemy_stats")
            if isinstance(te_st, dict) and int(te_st.get("count", 0)) > 0:
                ttl_e_num += float(te_st["mean"]) * int(te_st["count"])
                ttl_e_den += int(te_st["count"])
            covs.append(res["mean_cmd_coverage"])
            ages.append(res["mean_cmd_age"])
            heals.append(res["mean_healing_done"])
            dmgs.append(res["mean_damage_dealt"])
            splash_dmgs.append(res["mean_splash_damage_dealt"])
            nn_ds.append(res["mean_follower_nn_dist"])
            clumps.append(res["mean_follower_clump_rate"])
            lens.append(res["mean_ep_len"])
            vps.append(res["mean_leader_vantage_rate"])
            col_fbs.append(res["collision_fallback_rate"])
            max_pen_scale = max(max_pen_scale, float(res["max_penetration"]))

        scale_reports.append({
            "N": int(n),
            "M": int(m),
            "scale_key": scale_key(n, m),
            "team_size": f"{1 + int(n)}v{1 + int(n)}",
            "win_rate": float(np.mean(wrs)),
            "ko_win_rate": float(np.mean(kos)),
            "score_rate": float(np.mean(srs)),
            "mean_hp_margin": float(np.mean(margins)),
            "mean_comm_attempt_rate": float(np.mean(comms)),
            "mean_comm_delivery_rate": float(np.mean(dels)),
            "mean_uplink_delivery_rate": float(np.mean(up_dels)),
            "mean_leader_uplink_delivery_rate": float(np.mean(up_dels)),
            "mean_team_uplink_delivery_rate": float(np.mean(team_up_dels)),
            "mean_direct_enemies": float(np.mean(dir_es)),
            "mean_relayed_enemies": float(np.mean(rel_es)),
            "mean_relayed_allies": float(np.mean(rel_as)),
            "mean_relayed_age": float(rel_age_num / rel_age_den) if rel_age_den > 0.0 else None,
            "mean_leader_ttl_ally": float(ttl_a_num / ttl_a_den) if ttl_a_den > 0 else None,
            "mean_leader_ttl_enemy": float(ttl_e_num / ttl_e_den) if ttl_e_den > 0 else None,
            "mean_cmd_coverage": float(np.mean(covs)),
            "mean_cmd_age": float(np.mean(ages)),
            "mean_healing_done": float(np.mean(heals)),
            "mean_damage_dealt": float(np.mean(dmgs)),
            "mean_splash_damage_dealt": float(np.mean(splash_dmgs)),
            "splash_damage_share": float(np.sum(splash_dmgs) / max(1e-6, float(np.sum(dmgs)))),
            "mean_follower_nn_dist": float(np.mean(nn_ds)),
            "mean_follower_clump_rate": float(np.mean(clumps)),
            "mean_ep_len": float(np.mean(lens)),
            "mean_leader_vantage_rate": float(np.mean(vps)),
            "collision_fallback_rate": float(np.mean(col_fbs)),
            "max_penetration": float(max_pen_scale),
            "per_anchor": per_anchor,
        })

    # Paired transmission ablation (P1-2 & P1-3): preserve ALL caller base_cfg fields & EXACT same frozen weights!
    opp_bal = JointTeamPolicy.scripted(
        "balanced",
        arena_half=base_cfg.arena_half,
        max_cache_age=base_cfg.max_cache_age,
        scripted_leader_ttl=base_cfg.scripted_leader_ttl,
        attack_splash_radius=base_cfg.attack_splash_radius,
        attack_splash_ratio=base_cfg.attack_splash_ratio,
    )
    cfg_gossip = replace(base_cfg, ideal_broadcast=False)
    cfg_ideal = replace(base_cfg, ideal_broadcast=True)

    ab_gossip = evaluate_matchup(
        policy_gossip, opp_bal,
        num_followers=ab_n, num_squads=ab_m, num_games=ablation_games,
        cfg=cfg_gossip, device=dev, seed=seed + 900, deterministic=True, swap_sides=True,
    )
    ab_ideal = evaluate_matchup(
        policy_ideal, opp_bal,
        num_followers=ab_n, num_squads=ab_m, num_games=ablation_games,
        cfg=cfg_ideal, device=dev, seed=seed + 900, deterministic=True, swap_sides=True,
    )

    artifacts = {}
    if replay_frames:
        if replay_gif_path:
            artifacts["replay_gif"] = render_battle_gif(
                replay_frames, replay_gif_path,
                title_prefix=f"MAS {1+rep_n}v{1+rep_n} M={rep_m} ({policy_gossip.leader_kind} leader)",
            )
        if keyframes_png_path:
            artifacts["keyframes_png"] = render_battle_keyframes(
                replay_frames, keyframes_png_path,
                suptitle=f"MAS_team_battle — {1+rep_n}v{1+rep_n} M={rep_m} ({policy_gossip.leader_kind} Leader) vs Scripted Balanced",
            )

    league_h2h_report: Optional[Dict[str, object]] = None
    if loaded_pool_policies is not None:
        if loaded_pool_policies:
            per_entry: Dict[str, object] = {}
            all_srs: List[float] = []
            all_wrs: List[float] = []
            for p_idx, (rec, opp_p) in enumerate(loaded_pool_policies):
                eid = str(rec["entry_id"])
                by_scale: Dict[str, dict] = {}
                e_srs, e_wrs, e_mgs = [], [], []
                for s_idx, (n, m) in enumerate(norm_scales):
                    rh = evaluate_matchup(
                        policy_gossip, opp_p,
                        num_followers=n, num_squads=m, num_games=int(pool_games),
                        cfg=base_cfg, device=dev, seed=seed + 5000 + 100 * p_idx + 17 * s_idx,
                        deterministic=True, swap_sides=True,
                    )
                    by_scale[scale_key(n, m)] = {k: v for k, v in rh.items() if k != "replay_frames"}
                    e_srs.append(float(rh["score_rate"]))
                    e_wrs.append(float(rh["win_rate"]))
                    e_mgs.append(float(rh["mean_hp_margin"]))
                mean_sr = float(np.mean(e_srs))
                mean_wr = float(np.mean(e_wrs))
                all_srs.append(mean_sr)
                all_wrs.append(mean_wr)
                per_entry[eid] = {
                    "role": rec.get("role"),
                    "generation": rec.get("generation"),
                    "sha256": rec.get("sha256"),
                    "mean_score_rate": mean_sr,
                    "mean_win_rate": mean_wr,
                    "mean_hp_margin": float(np.mean(e_mgs)),
                    "by_scale": by_scale,
                }
            league_h2h_report = {
                "pool_dir": str(pool_dir),
                "num_opponents": len(loaded_pool_policies),
                "mean_score_rate": float(np.mean(all_srs)),
                "mean_win_rate": float(np.mean(all_wrs)),
                "per_entry": per_entry,
            }
        else:
            league_h2h_report = {
                "pool_dir": str(pool_dir),
                "num_opponents": 0,
                "mean_score_rate": None,
                "mean_win_rate": None,
                "per_entry": {},
            }

    return {
        "checkpoint": str(ckpt_path),
        "leader_kind": policy_gossip.leader_kind,
        "arena_half": float(base_cfg.arena_half),
        "max_steps": int(base_cfg.max_steps),
        "scales": scale_reports,
        "comm_ablation": {
            "N": int(ab_n),
            "M": int(ab_m),
            "scale_key": scale_key(ab_n, ab_m),
            "gossip": {k: v for k, v in ab_gossip.items() if k != "replay_frames"},
            "ideal": {k: v for k, v in ab_ideal.items() if k != "replay_frames"},
        },
        "league_h2h": league_h2h_report,
        "artifacts": artifacts,
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate MAS_team_battle v6 checkpoint")
    p.add_argument("--checkpoint", default=canonical_best_model_path())
    p.add_argument("--scales", nargs="+", default=["6:2", "12:3", "20:4"])
    p.add_argument("--games", type=int, default=12)
    p.add_argument("--ablation-scale", default="12:3")
    p.add_argument("--ablation-games", type=int, default=16)
    p.add_argument("--replay-scale", default="12:3")
    p.add_argument("--arena-half", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--replay-gif", default=None)
    p.add_argument("--keyframes-png", default=None)
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--pool-games", type=int, default=8)
    p.add_argument("--output-json", default=None)
    p.add_argument("--seed", type=int, default=3000)
    p.add_argument("--device", default=str(DEFAULT_DEVICE))
    args = p.parse_args()

    report = evaluate_checkpoint_suite(
        args.checkpoint,
        scales=normalize_scale_specs(args.scales),
        games_per_anchor=args.games,
        ablation_scale=parse_scale_spec(args.ablation_scale),
        ablation_games=args.ablation_games,
        seed=args.seed,
        device=args.device,
        replay_gif_path=args.replay_gif,
        keyframes_png_path=args.keyframes_png,
        replay_scale=parse_scale_spec(args.replay_scale),
        arena_half=args.arena_half,
        max_steps=args.max_steps,
        pool_dir=args.pool_dir,
        pool_games=args.pool_games,
    )
    text = json.dumps(report, indent=2)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
