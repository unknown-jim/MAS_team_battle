"""Benchmark evaluation, 21v21 zero-shot scaling, paired Gossip vs Ideal ablation, and 2D replay export."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from mas_battle.config import BattleConfig, DEFAULT_DEVICE, canonical_best_model_path
from mas_battle.league import read_league_pool_entries
from mas_battle.self_play import JointTeamPolicy, evaluate_matchup
from mas_battle.visualize import render_battle_gif, render_battle_keyframes


@torch.no_grad()
def evaluate_checkpoint_suite(
    ckpt_path: str,
    *,
    scales: Tuple[int, ...] = (6, 10, 20),
    games_per_anchor: int = 12,
    ablation_scale: int = 10,
    ablation_games: int = 16,
    seed: int = 3000,
    device: str | torch.device = DEFAULT_DEVICE,
    replay_gif_path: Optional[str] = None,
    keyframes_png_path: Optional[str] = None,
    replay_scale: int = 10,
    cfg: Optional[BattleConfig] = None,
    pool_dir: Optional[str] = None,
    pool_games: int = 8,
) -> Dict[str, object]:
    """Run comprehensive multi-scale + paired Gossip vs Ideal Broadcast evaluation."""
    base_cfg = cfg if cfg is not None else BattleConfig(ideal_broadcast=False)
    dev = torch.device(device)

    # Validate & materialize explicit pool_dir UPFRONT (under lock, zero-RNG, before expensive anchor eval!)
    loaded_pool_policies: Optional[List[Tuple[dict, JointTeamPolicy]]] = None
    if pool_dir is not None:
        pool_path = Path(pool_dir)
        if not pool_path.is_dir() or not (pool_path / "manifest.json").is_file():
            raise FileNotFoundError(f"League pool directory or manifest.json not found: {pool_dir}")
        pool_entries = read_league_pool_entries(pool_path)
        loaded_pool_policies = []
        for rec, ckpt in pool_entries:
            eid = str(rec["entry_id"])
            opp_p = JointTeamPolicy.from_checkpoint_dict(
                ckpt,
                device=dev,
                ideal_broadcast=False,
                policy_id=eid,
                arena_half=base_cfg.arena_half,
                source_label=f"{pool_dir}:{rec['filename']}",
            )
            loaded_pool_policies.append((rec, opp_p))

    policy_gossip = JointTeamPolicy.from_checkpoint(
        ckpt_path, device=dev, ideal_broadcast=False, policy_id="learner_gossip", arena_half=base_cfg.arena_half
    )
    anchors = ("balanced", "aggressive", "defensive")

    scale_reports: List[dict] = []
    replay_frames: List[dict] = []

    for s_idx, n in enumerate(scales):
        per_anchor = {}
        wrs, kos, srs, margins, comms, dels, covs, ages, heals, dmgs, lens, vps, col_fbs = ([] for _ in range(13))
        max_pen_scale = 0.0
        for a_idx, style in enumerate(anchors):
            opp = JointTeamPolicy.scripted(style, arena_half=base_cfg.arena_half)
            want_replay = (replay_gif_path is not None or keyframes_png_path is not None) and (n == replay_scale) and (style == "balanced") and (not replay_frames)
            res = evaluate_matchup(
                policy_gossip, opp,
                num_followers=n,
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
            covs.append(res["mean_cmd_coverage"])
            ages.append(res["mean_cmd_age"])
            heals.append(res["mean_healing_done"])
            dmgs.append(res["mean_damage_dealt"])
            lens.append(res["mean_ep_len"])
            vps.append(res["mean_leader_vantage_rate"])
            col_fbs.append(res["collision_fallback_rate"])
            max_pen_scale = max(max_pen_scale, float(res["max_penetration"]))

        scale_reports.append({
            "N": int(n),
            "team_size": f"{1 + int(n)}v{1 + int(n)}",
            "win_rate": float(np.mean(wrs)),
            "ko_win_rate": float(np.mean(kos)),
            "score_rate": float(np.mean(srs)),
            "mean_hp_margin": float(np.mean(margins)),
            "mean_comm_attempt_rate": float(np.mean(comms)),
            "mean_comm_delivery_rate": float(np.mean(dels)),
            "mean_cmd_coverage": float(np.mean(covs)),
            "mean_cmd_age": float(np.mean(ages)),
            "mean_healing_done": float(np.mean(heals)),
            "mean_damage_dealt": float(np.mean(dmgs)),
            "mean_ep_len": float(np.mean(lens)),
            "mean_leader_vantage_rate": float(np.mean(vps)),
            "collision_fallback_rate": float(np.mean(col_fbs)),
            "max_penetration": float(max_pen_scale),
            "per_anchor": per_anchor,
        })

    # Paired transmission ablation (P1-2): preserve ALL caller base_cfg fields, toggling ONLY ideal_broadcast
    opp_bal = JointTeamPolicy.scripted("balanced", arena_half=base_cfg.arena_half)
    cfg_gossip = replace(base_cfg, ideal_broadcast=False)
    cfg_ideal = replace(base_cfg, ideal_broadcast=True)
    policy_ideal = JointTeamPolicy.from_checkpoint(
        ckpt_path, device=dev, ideal_broadcast=True, policy_id="learner_ideal", arena_half=base_cfg.arena_half
    )

    ab_gossip = evaluate_matchup(
        policy_gossip, opp_bal,
        num_followers=ablation_scale, num_games=ablation_games,
        cfg=cfg_gossip, device=dev, seed=seed + 900, deterministic=True, swap_sides=True,
    )
    ab_ideal = evaluate_matchup(
        policy_ideal, opp_bal,
        num_followers=ablation_scale, num_games=ablation_games,
        cfg=cfg_ideal, device=dev, seed=seed + 900, deterministic=True, swap_sides=True,
    )

    artifacts = {}
    if replay_frames:
        if replay_gif_path:
            artifacts["replay_gif"] = render_battle_gif(
                replay_frames, replay_gif_path,
                title_prefix=f"MAS {1+replay_scale}v{1+replay_scale} ({policy_gossip.leader_kind} leader)",
            )
        if keyframes_png_path:
            artifacts["keyframes_png"] = render_battle_keyframes(
                replay_frames, keyframes_png_path,
                suptitle=f"MAS_team_battle — {1+replay_scale}v{1+replay_scale} ({policy_gossip.leader_kind} Leader) vs Scripted Balanced",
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
                for s_idx, n in enumerate(scales):
                    rh = evaluate_matchup(
                        policy_gossip, opp_p,
                        num_followers=n, num_games=int(pool_games),
                        cfg=base_cfg, device=dev, seed=seed + 5000 + 100 * p_idx + 17 * s_idx,
                        deterministic=True, swap_sides=True,
                    )
                    by_scale[str(n)] = {k: v for k, v in rh.items() if k != "replay_frames"}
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
        "scales": scale_reports,
        "comm_ablation": {
            "N": int(ablation_scale),
            "gossip": {k: v for k, v in ab_gossip.items() if k != "replay_frames"},
            "ideal": {k: v for k, v in ab_ideal.items() if k != "replay_frames"},
        },
        "league_h2h": league_h2h_report,
        "artifacts": artifacts,
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate MAS_team_battle checkpoint")
    p.add_argument("--checkpoint", default=canonical_best_model_path())
    p.add_argument("--scales", type=int, nargs="+", default=[6, 10, 20])
    p.add_argument("--games", type=int, default=12)
    p.add_argument("--ablation-scale", type=int, default=10)
    p.add_argument("--ablation-games", type=int, default=16)
    p.add_argument("--replay-scale", type=int, default=10)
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
        scales=tuple(args.scales),
        games_per_anchor=args.games,
        ablation_scale=args.ablation_scale,
        ablation_games=args.ablation_games,
        seed=args.seed,
        device=args.device,
        replay_gif_path=args.replay_gif,
        keyframes_png_path=args.keyframes_png,
        replay_scale=args.replay_scale,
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
