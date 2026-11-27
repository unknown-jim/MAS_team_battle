"""2D battlefield animation (GIF), keyframe storyboard, and training/evaluation charts."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from .config import ROLE_ATTACKER, ROLE_HEALER, ROLE_LEADER


def _draw_arena_frame(ax, frame: dict, title: str = "", show_legend: bool = False):
    pos = frame["pos"]            # (2, A, 2)
    hp = frame["hp"]              # (2, A)
    max_hp = frame["max_hp"]      # (A,)
    alive = frame["alive"]        # (2, A)
    roles = frame["roles"]        # (A,)
    squads = frame["squads"]      # (A,)
    wps = frame["waypoints"]      # (2, 2, 2)
    comm_adj = frame["comm_adj"]  # (2, A, A)
    step = int(frame["step"])

    ax.set_xlim(-10.6, 10.6)
    ax.set_ylim(-10.6, 10.6)
    ax.set_aspect("equal")
    ax.set_facecolor("#f8fafc")
    ax.grid(True, alpha=0.25, linestyle="--")

    team_colors = ("#2563eb", "#dc2626")
    team_light = ("#93c5fd", "#fca5a5")

    # 1. Dynamic communication links (faint lines between alive connected teammates)
    for t_id in (0, 1):
        A = pos.shape[1]
        adj = comm_adj[t_id]
        for i in range(A):
            if not alive[t_id, i]:
                continue
            for j in range(i + 1, A):
                if alive[t_id, j] and (adj[i, j] or adj[j, i]):
                    ax.plot(
                        [pos[t_id, i, 0], pos[t_id, j, 0]],
                        [pos[t_id, i, 1], pos[t_id, j, 1]],
                        color=team_light[t_id],
                        alpha=0.35,
                        lw=0.8,
                        zorder=1,
                    )

    # 2. Leader waypoints (A/B tactical anchors)
    for t_id in (0, 1):
        if frame["leader_seq"][t_id] > 0:
            for sq in (0, 1):
                wx, wy = wps[t_id, sq]
                ax.scatter(
                    [wx], [wy],
                    marker="D", s=68, facecolors="none",
                    edgecolors=team_colors[t_id], linewidths=1.8, zorder=3,
                )
                ax.text(
                    wx + 0.32, wy + 0.28, f"{'B' if t_id == 0 else 'R'}{sq}",
                    fontsize=7.5, fontweight="bold", color=team_colors[t_id], zorder=4,
                )
                if alive[t_id, 0]:
                    ax.plot(
                        [pos[t_id, 0, 0], wx], [pos[t_id, 0, 1], wy],
                        color=team_colors[t_id], ls=":", lw=1.0, alpha=0.45, zorder=2,
                    )

    # 3. Units + HP bars
    for t_id in (0, 1):
        c = team_colors[t_id]
        A = pos.shape[1]
        for i in range(A):
            x, y = pos[t_id, i]
            r = int(roles[i])
            if not alive[t_id, i]:
                ax.scatter([x], [y], marker="x", s=34, color="#94a3b8", alpha=0.65, lw=1.2, zorder=2)
                continue

            if r == ROLE_LEADER:
                ax.scatter([x], [y], marker="*", s=240, color=c, edgecolors="#f59e0b", linewidths=1.6, zorder=6)
            elif r == ROLE_ATTACKER:
                mk = "^" if int(squads[i]) == 0 else "v"
                ax.scatter([x], [y], marker=mk, s=75, color=c, edgecolors="white", linewidths=0.8, zorder=5)
            else:
                ax.scatter([x], [y], marker="P", s=85, color=c, edgecolors="#10b981", linewidths=1.1, zorder=5)

            # Mini HP bar
            frac = float(np.clip(hp[t_id, i] / max(1e-6, float(max_hp[i])), 0.0, 1.0))
            bw = 1.25 if r == ROLE_LEADER else 0.9
            by = y + (0.62 if r == ROLE_LEADER else 0.48)
            ax.plot([x - bw / 2, x + bw / 2], [by, by], color="#cbd5e1", lw=2.4, solid_capstyle="butt", zorder=7)
            hp_col = "#16a34a" if frac > 0.5 else ("#f59e0b" if frac > 0.25 else "#ef4444")
            ax.plot([x - bw / 2, x - bw / 2 + bw * frac], [by, by], color=hp_col, lw=2.4, solid_capstyle="butt", zorder=8)

    b_alive = int(alive[0, 1:].sum())
    r_alive = int(alive[1, 1:].sum())
    b_lhp = int(round(float(hp[0, 0])))
    r_lhp = int(round(float(hp[1, 0])))
    hdr = title or f"Step {step} ({step * 0.1:.1f}s)"
    ax.set_title(
        f"{hdr}\nBlue L:{b_lhp} ({b_alive}f)  vs  Red L:{r_lhp} ({r_alive}f)",
        fontsize=9.5,
        fontweight="bold",
        pad=6,
    )

    if show_legend:
        handles = [
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#2563eb", markeredgecolor="#f59e0b", markersize=11, label="Blue Leader"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#2563eb", markersize=8, label="Attacker (Sq0/Sq1)"),
            Line2D([0], [0], marker="P", color="w", markerfacecolor="#2563eb", markeredgecolor="#10b981", markersize=8, label="Healer"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor="#2563eb", markersize=7, label="Squad Waypoint"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#dc2626", markeredgecolor="#f59e0b", markersize=11, label="Red Leader"),
            Line2D([0], [0], marker="x", color="#94a3b8", linestyle="none", markersize=7, label="Fallen"),
        ]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.0, frameon=True)


def render_battle_gif(
    frames: Sequence[dict],
    save_path: str | Path,
    *,
    stride: int = 2,
    fps: int = 10,
    title_prefix: str = "MAS 2D Hierarchical Battle",
) -> str:
    """Render recorded episode frames to an animated GIF."""
    if not frames:
        raise ValueError("Cannot render GIF from empty frames list")
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    indices = list(range(0, len(frames), max(1, int(stride))))
    if indices[-1] != len(frames) - 1:
        indices.append(len(frames) - 1)

    pil_images: List[Image.Image] = []
    fig, ax = plt.subplots(figsize=(6.4, 6.8), dpi=110)
    for idx in indices:
        ax.clear()
        f = frames[idx]
        _draw_arena_frame(ax, f, title=f"{title_prefix} — Step {f['step']}", show_legend=True)
        fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.98])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        buf.seek(0)
        pil_images.append(Image.open(buf).convert("RGB").copy())
        buf.close()
    plt.close(fig)

    duration_ms = max(40, int(round(1000.0 / max(1, int(fps)))))
    pil_images[0].save(
        str(out_path),
        save_all=True,
        append_images=pil_images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return str(out_path)


def render_battle_keyframes(
    frames: Sequence[dict],
    save_path: str | Path,
    *,
    suptitle: str = "2D Hierarchical Team Battle — Keyframe Storyboard & HP Timeline",
) -> str:
    """Render a 4-keyframe 2D storyboard + bottom HP & alive timeline PNG."""
    if not frames:
        raise ValueError("Cannot render keyframes from empty frames list")
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(frames)
    picks = sorted(set([0, min(n - 1, n // 4), min(n - 1, (3 * n) // 5), n - 1]))
    while len(picks) < 4:
        picks.append(n - 1)
    picks = picks[:4]

    fig = plt.figure(figsize=(18.5, 8.2), dpi=160)
    gs = fig.add_gridspec(2, 4, height_ratios=[3.2, 1.35], hspace=0.35, wspace=0.22)

    labels = ["Start", "Early Skirmish", "Mid-Fight", "Finish"]
    for col, (pidx, lbl) in enumerate(zip(picks, labels)):
        ax = fig.add_subplot(gs[0, col])
        _draw_arena_frame(ax, frames[pidx], title=f"{lbl} (t={frames[pidx]['step']*0.1:.1f}s)", show_legend=(col == 1))

    # Bottom panel 1: Team total HP & Leader HP over time
    ax_hp = fig.add_subplot(gs[1, 0:2])
    ts = [f["step"] * 0.1 for f in frames]
    b_tot = [float(f["hp"][0].sum()) for f in frames]
    r_tot = [float(f["hp"][1].sum()) for f in frames]
    b_lead = [float(f["hp"][0, 0]) for f in frames]
    r_lead = [float(f["hp"][1, 0]) for f in frames]
    ax_hp.plot(ts, b_tot, color="#2563eb", lw=2.0, label="Blue Total HP")
    ax_hp.plot(ts, r_tot, color="#dc2626", lw=2.0, label="Red Total HP")
    ax_hp.plot(ts, b_lead, color="#2563eb", lw=1.4, ls="--", label="Blue Leader HP")
    ax_hp.plot(ts, r_lead, color="#dc2626", lw=1.4, ls="--", label="Red Leader HP")
    ax_hp.set_xlabel("Time (s)")
    ax_hp.set_ylabel("HP")
    ax_hp.set_title("Team Total HP & Leader HP Progression", fontweight="bold")
    ax_hp.grid(True, alpha=0.28, ls="--")
    ax_hp.legend(loc="upper right", ncol=2, fontsize=8.5)

    # Bottom panel 2: Alive Followers & Blue Command Coverage
    ax_al = fig.add_subplot(gs[1, 2:4])
    b_al = [int(f["alive"][0, 1:].sum()) for f in frames]
    r_al = [int(f["alive"][1, 1:].sum()) for f in frames]
    b_cov = [
        float(((f["known_seq"][0, 1:] == f["leader_seq"][0]) & (f["leader_seq"][0] > 0) & f["alive"][0, 1:]).sum())
        / max(1, int(f["alive"][0, 1:].sum()))
        * 100.0
        for f in frames
    ]
    ax_al.plot(ts, b_al, color="#2563eb", lw=2.0, label="Blue Alive Followers")
    ax_al.plot(ts, r_al, color="#dc2626", lw=2.0, label="Red Alive Followers")
    ax_al.set_xlabel("Time (s)")
    ax_al.set_ylabel("Alive Followers")
    ax_al.set_title("Alive Units & Blue Latest-Command Coverage", fontweight="bold")
    ax_al.grid(True, alpha=0.28, ls="--")
    ax_al2 = ax_al.twinx()
    ax_al2.plot(ts, b_cov, color="#d97706", lw=1.5, ls=":", label="Blue Cmd Coverage (%)")
    ax_al2.set_ylim(-5, 110)
    ax_al2.set_ylabel("Cmd Coverage (%)", color="#d97706")
    ax_al2.tick_params(axis="y", colors="#d97706")
    h1, l1 = ax_al.get_legend_handles_labels()
    h2, l2 = ax_al2.get_legend_handles_labels()
    ax_al.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.2)

    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(str(out_path), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def render_training_and_eval_summary(
    history: List[dict],
    eval_report: Dict[str, object],
    save_path: str | Path,
) -> str:
    """Render training progression (Stage 1/2/3 win rate & Elo) + multi-scale & ideal-vs-gossip eval bars."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=160)

    # Panel 1: Training Anchor Win Rate & Elo across stages
    ax = axes[0]
    if history:
        xs = [h["iter"] for h in history]
        wrs = [h["anchor_win_rate"] * 100.0 for h in history]
        elos = [h["elo"] for h in history]
        stages = [h["stage"] for h in history]
        ax.plot(xs, wrs, color="#2563eb", lw=2.0, marker="o", ms=3.5, label="Anchor Win Rate (%)")
        ax.axhline(70.0, color="#16a34a", ls="--", lw=1.1, alpha=0.8, label="Stage 1 Target (70%)")
        # Shade stage transitions
        for st_id, col in ((2, "#fef3c7"), (3, "#ede9fe")):
            st_xs = [x for x, s in zip(xs, stages) if s == st_id]
            if st_xs:
                ax.axvspan(min(st_xs), max(st_xs), color=col, alpha=0.35, zorder=0)
        ax.set_ylim(-5, 108)
        ax.set_xlabel("Training Iteration")
        ax.set_ylabel("Anchor Win Rate (%)")
        ax2 = ax.twinx()
        ax2.plot(xs, elos, color="#d97706", lw=1.6, ls="-.", label="PFSP Elo")
        ax2.set_ylabel("Elo Rating", color="#d97706")
        ax2.tick_params(axis="y", colors="#d97706")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.0)
    ax.set_title("Stage 1 -> 2 -> 3 Training Progression", fontweight="bold")
    ax.grid(True, alpha=0.28, ls="--")

    # Panel 2: Multi-scale zero-shot generalization (7v7, 11v11, 21v21)
    ax = axes[1]
    scale_rows = eval_report.get("scales", [])
    if scale_rows:
        labels = [f"{1+r['N']}v{1+r['N']}\n(N={r['N']})" for r in scale_rows]
        wrs = [r["win_rate"] * 100.0 for r in scale_rows]
        kos = [r["ko_win_rate"] * 100.0 for r in scale_rows]
        x = np.arange(len(labels))
        w = 0.35
        b1 = ax.bar(x - w / 2, wrs, width=w, color="#2563eb", label="Total Win Rate (%)")
        b2 = ax.bar(x + w / 2, kos, width=w, color="#0ea5e9", label="KO Win Rate (%)")
        for bar in list(b1) + list(b2):
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 124)
        ax.legend(loc="upper right", fontsize=8.2)
    ax.set_ylabel("Win Rate vs Scripted Anchors (%)")
    ax.set_title("Scale Generalization (21v21 = Zero-Shot)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28, ls="--")

    # Panel 3: Paired Local Gossip vs Ideal Broadcast Transfer Comparison
    ax = axes[2]
    ab = eval_report.get("comm_ablation", {})
    if ab:
        modes = ["Local Gossip\n(Event-Triggered)", "Ideal Broadcast\n(Zero-Loss)"]
        vals_wr = [ab["gossip"]["win_rate"] * 100.0, ab["ideal"]["win_rate"] * 100.0]
        vals_cov = [ab["gossip"]["mean_cmd_coverage"] * 100.0, ab["ideal"]["mean_cmd_coverage"] * 100.0]
        x = np.arange(2)
        w = 0.34
        b1 = ax.bar(x - w / 2, vals_wr, width=w, color="#2563eb", label="Win Rate (%)")
        b2 = ax.bar(x + w / 2, vals_cov, width=w, color="#f59e0b", label="Latest Cmd Coverage (%)")
        for bar in list(b1) + list(b2):
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0)
        ax.set_xticks(x)
        ax.set_xticklabels(modes)
        ax.set_ylim(0, 128)
        ax.legend(loc="upper center", ncol=2, fontsize=8.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Paired Transfer: Gossip vs Ideal Broadcast", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28, ls="--")

    fig.suptitle("MAS_team_battle — 3-Stage Training, Scale Generalization & Communication Analysis", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)
