"""Persistent, content-addressed, concurrency-safe cross-run League Opponent Pool.

Design invariants:
- Immutable content-addressed checkpoint filenames: `<entry_id>_<sha256[:12]>.pt`.
- Single atomic commit point: `manifest.json` is atomically replaced ONLY AFTER the `.pt`
  file is written and verified; previously owned unreferenced `.pt` files are unlinked
  ONLY AFTER the new manifest is committed.
- Both readers and writers hold the pool-level lock while accessing `manifest.json` and
  loading `.pt` bytes, preventing concurrent pruning from racing readers.
- Strict batch-atomic loading into `PFSPOpponentPool` with zero CPU RNG side-effects.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Dict, List, Optional, Tuple

import torch

from .config import (
    BattleConfig,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    MAX_VANTAGE_POINTS,
    OBS_LAYOUT,
    OBS_VERSION,
)
from .mappo import (
    _atomic_save_payload,
    _canonical_file_lock,
    _checkpoint_schema,
    _module_weights_loadable,
    _read_file_bytes_exact,
    _read_team_checkpoint,
    _to_builtin_primitive,
    _valid_arch_dims,
    _validate_actor_buffers,
)
from .networks import FollowerHybridActor, LeaderActor
from .self_play import JointTeamPolicy, PFSPPoolEntry, PFSPOpponentPool

MANIFEST_VERSION = 1
_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_VALID_ROLES = ("main_snapshot", "exploiter")


def _validate_entry_id(entry_id: str) -> str:
    if not isinstance(entry_id, str) or not _ENTRY_ID_RE.match(entry_id):
        raise ValueError(
            f"Invalid league entry_id {entry_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$"
        )
    if ".." in entry_id:
        raise ValueError(f"Invalid league entry_id containing '..': {entry_id!r}")
    return entry_id


def _validate_single_segment_filename(filename: str) -> str:
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or filename.startswith(".")
        or not filename.endswith(".pt")
        or Path(filename).name != filename
    ):
        raise ValueError(f"Invalid single-segment checkpoint filename: {filename!r}")
    return filename


def _atomic_write_json(path_str: str, data: dict):
    parent = os.path.dirname(path_str) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_file = None
    replaced = False
    try:
        tmp_file = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=".tmp_manifest_", suffix=".json", dir=parent, delete=False
        )
        try:
            json.dump(data, tmp_file, indent=2, sort_keys=False)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        finally:
            tmp_file.close()
        os.replace(tmp_file.name, path_str)
        replaced = True
    finally:
        if tmp_file is not None and not replaced:
            try:
                os.remove(tmp_file.name)
            except OSError:
                pass


def _atomic_write_bytes(path_str: str, raw_bytes: bytes):
    parent = os.path.dirname(path_str) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_file = None
    replaced = False
    try:
        tmp_file = tempfile.NamedTemporaryFile(prefix=".tmp_pool_", suffix=".pt", dir=parent, delete=False)
        try:
            tmp_file.write(raw_bytes)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        finally:
            tmp_file.close()
        os.replace(tmp_file.name, path_str)
        replaced = True
    finally:
        if tmp_file is not None and not replaced:
            try:
                os.remove(tmp_file.name)
            except OSError:
                pass


def _serialize_payload_bytes(payload: dict) -> Tuple[bytes, str]:
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    return raw, digest


def _read_manifest_unlocked(pool_path: Path) -> dict:
    m_path = pool_path / "manifest.json"
    if not m_path.exists():
        return {
            "manifest_version": MANIFEST_VERSION,
            "obs_version": int(OBS_VERSION),
            "obs_layout": str(OBS_LAYOUT),
            "entries": [],
        }
    raw = json.loads(m_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
        raise ValueError(f"Corrupt league manifest at {m_path}")
    return raw


def _validate_ckpt_zero_rng(ckpt: dict) -> Tuple[int, int]:
    h = ckpt.get("hidden_dim")
    nh = ckpt.get("num_heads")
    if not _valid_arch_dims(h, nh):
        raise ValueError(f"Invalid checkpoint dims in league pool: hidden_dim={h!r}, num_heads={nh!r}")
    l_kind = ckpt.get("leader_kind")
    if l_kind not in ("scripted", "learned"):
        raise ValueError(f"Invalid leader_kind in league pool: {l_kind!r}")
    with torch.device("meta"):
        tmp_f = FollowerHybridActor(hidden_dim=h, num_heads=nh, init_weights=False)
    f_probe = tmp_f.to_empty(device="cpu")
    if not _module_weights_loadable(ckpt.get("follower"), f_probe):
        raise ValueError("League pool checkpoint follower weights failed validation")
    if l_kind == "learned":
        with torch.device("meta"):
            tmp_l = LeaderActor(hidden_dim=h, init_weights=False)
        l_probe = tmp_l.to_empty(device="cpu")
        if not _module_weights_loadable(ckpt.get("leader"), l_probe):
            raise ValueError("League pool checkpoint leader weights failed validation")
    return int(h), int(nh)


def save_league_pool_entry(
    pool_dir: str | Path,
    entry_id: str,
    follower_actor: FollowerHybridActor,
    *,
    leader_actor: Optional[LeaderActor] = None,
    leader_kind: str = "learned",
    leader_style: str = "balanced",
    role: str = "main_snapshot",
    generation: int = 0,
    elo: float = 1000.0,
    anchor_win_rate: float = 0.0,
    league_score_rate: Optional[float] = None,
    score: float = 0.0,
    eval_signature: str = "",
    base_protocol_signature: str = "",
    metrics: Optional[dict] = None,
) -> dict:
    """Atomically archive an immutable content-addressed snapshot into `pool_dir`."""
    eid = _validate_entry_id(entry_id)
    if role not in _VALID_ROLES:
        raise ValueError(f"role must be in {_VALID_ROLES}, got {role!r}")
    if leader_kind not in ("scripted", "learned"):
        raise ValueError(f"leader_kind must be 'scripted' or 'learned', got {leader_kind!r}")
    if leader_style not in ("balanced", "aggressive", "defensive"):
        raise ValueError(f"leader_style must be balanced/aggressive/defensive, got {leader_style!r}")
    if leader_kind == "learned" and leader_actor is None:
        raise ValueError("leader_actor is required when leader_kind='learned'")
    if not _valid_arch_dims(follower_actor.hidden_dim, follower_actor.num_heads):
        raise ValueError("Invalid follower_actor dimensions")
    if leader_kind == "learned" and int(leader_actor.hidden_dim) != int(follower_actor.hidden_dim):
        raise ValueError("leader_actor.hidden_dim must match follower_actor.hidden_dim")

    f_state_cpu = {k: v.detach().cpu() for k, v in follower_actor.state_dict().items()}
    l_state_cpu = (
        {k: v.detach().cpu() for k, v in leader_actor.state_dict().items()}
        if leader_kind == "learned" and leader_actor is not None
        else None
    )
    _validate_actor_buffers(f_state_cpu, l_state_cpu, leader_kind=leader_kind)

    clean_metrics = {}
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            coerced = _to_builtin_primitive(v)
            if coerced is not None or v is None:
                clean_metrics[str(k)] = coerced

    payload = {
        **_checkpoint_schema(follower_actor, leader_kind),
        "leader_style": str(leader_style),
        "follower": f_state_cpu,
        "leader": l_state_cpu,
        "canonical_score": float(score),
        "eval_signature": str(eval_signature),
        "base_protocol_signature": str(base_protocol_signature),
        "canonical_metrics": clean_metrics,
        "league_role": str(role),
        "league_generation": int(generation),
    }
    raw_bytes, sha256_hex = _serialize_payload_bytes(payload)
    # Self-verify serialized bytes before touching disk
    _read_team_checkpoint(io.BytesIO(raw_bytes), map_location="cpu")

    filename = f"{eid}_{sha256_hex[:12]}.pt"
    pool_path = Path(pool_dir)
    pool_path.mkdir(parents=True, exist_ok=True)
    lock_target = str(pool_path / ".league_pool")

    new_rec = {
        "entry_id": eid,
        "filename": filename,
        "role": str(role),
        "generation": int(generation),
        "leader_kind": str(leader_kind),
        "leader_style": str(leader_style),
        "hidden_dim": int(follower_actor.hidden_dim),
        "num_heads": int(follower_actor.num_heads),
        "elo": float(elo),
        "anchor_win_rate": float(anchor_win_rate),
        "league_score_rate": None if league_score_rate is None else float(league_score_rate),
        "canonical_score": float(score),
        "eval_signature": str(eval_signature),
        "base_protocol_signature": str(base_protocol_signature),
        "sha256": sha256_hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with _canonical_file_lock(lock_target):
        manifest = _read_manifest_unlocked(pool_path)
        prev_entries = list(manifest.get("entries", []))
        prev_owned_files = {
            str(e["filename"]) for e in prev_entries if isinstance(e, dict) and isinstance(e.get("filename"), str)
        }

        # 1) Write immutable content-addressed file FIRST (never clobbers an older filename!)
        ckpt_file = pool_path / filename
        if ckpt_file.exists():
            existing_bytes = _read_file_bytes_exact(str(ckpt_file))
            if hashlib.sha256(existing_bytes).hexdigest() != sha256_hex:
                _atomic_write_bytes(str(ckpt_file), raw_bytes)
        else:
            _atomic_write_bytes(str(ckpt_file), raw_bytes)

        # 2) Replace existing entry with same entry_id or same sha256 cleanly in new manifest
        kept = [
            e for e in prev_entries
            if isinstance(e, dict) and e.get("entry_id") != eid and e.get("sha256") != sha256_hex
        ]
        kept.append(new_rec)
        new_manifest = {
            "manifest_version": MANIFEST_VERSION,
            "obs_version": int(OBS_VERSION),
            "obs_layout": str(OBS_LAYOUT),
            "entries": kept,
        }
        # 3) Single atomic commit point: swap manifest.json
        _atomic_write_json(str(pool_path / "manifest.json"), new_manifest)

        # 4) ONLY AFTER manifest commits, reclaim old previously-owned files no longer referenced
        new_owned_files = {str(e["filename"]) for e in kept}
        for stale_fn in prev_owned_files - new_owned_files:
            try:
                _validate_single_segment_filename(stale_fn)
                stale_path = pool_path / stale_fn
                if stale_path.is_file():
                    stale_path.unlink()
            except (ValueError, OSError):
                pass

    return new_rec


def read_league_pool_entries(pool_dir: str | Path) -> List[Tuple[dict, dict]]:
    """Atomically read and strictly validate all entries + checkpoints from `pool_dir` under lock.

    Returns list of `(manifest_entry_dict, loaded_ckpt_dict)` with zero CPU RNG side-effects.
    If `pool_dir` or `manifest.json` does not exist, returns an empty list.
    """
    pool_path = Path(pool_dir)
    if not pool_path.exists() or not (pool_path / "manifest.json").exists():
        return []

    lock_target = str(pool_path / ".league_pool")
    staged: List[Tuple[dict, dict]] = []
    with _canonical_file_lock(lock_target):
        manifest = _read_manifest_unlocked(pool_path)
        if manifest.get("obs_version") != int(OBS_VERSION) or manifest.get("obs_layout") != str(OBS_LAYOUT):
            raise ValueError(
                f"Incompatible league manifest schema at {pool_path}: "
                f"obs_version={manifest.get('obs_version')!r}, obs_layout={manifest.get('obs_layout')!r}"
            )
        seen_ids = set()
        seen_shas = set()
        for rec in manifest.get("entries", []):
            if not isinstance(rec, dict):
                raise ValueError("Invalid non-dict entry in league manifest")
            eid = _validate_entry_id(str(rec.get("entry_id", "")))
            fn = _validate_single_segment_filename(str(rec.get("filename", "")))
            role = str(rec.get("role", ""))
            if role not in _VALID_ROLES:
                raise ValueError(f"Invalid role {role!r} in league manifest entry {eid!r}")
            expected_sha = str(rec.get("sha256", ""))
            if len(expected_sha) != 64:
                raise ValueError(f"Invalid sha256 for league manifest entry {eid!r}")
            if eid in seen_ids or expected_sha in seen_shas:
                raise ValueError(f"Duplicate entry_id or sha256 in league manifest: {eid!r}")
            seen_ids.add(eid)
            seen_shas.add(expected_sha)

            f_path = pool_path / fn
            if not f_path.is_file():
                raise ValueError(f"Missing checkpoint file referenced by league manifest: {f_path}")
            raw_bytes = _read_file_bytes_exact(str(f_path))
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA256 mismatch for league checkpoint {f_path}: expected {expected_sha}, got {actual_sha}"
                )
            ckpt = _read_team_checkpoint(io.BytesIO(raw_bytes), map_location="cpu")
            _validate_ckpt_zero_rng(ckpt)
            staged.append((dict(rec), ckpt))

    return staged


def load_league_pool_into_pfsp(
    pool_dir: str | Path,
    pfsp_pool: PFSPOpponentPool,
    *,
    pin_loaded: bool = True,
) -> List[dict]:
    """Batch-atomically validate and load all persisted v4 entries from `pool_dir` into `pfsp_pool`.

    If ANY entry fails validation (wrong version, wrong dims, corrupt SHA256), raises `ValueError`
    without mutating `pfsp_pool.entries` or global CPU RNG.
    """
    loaded_pairs = read_league_pool_entries(pool_dir)
    if not loaded_pairs:
        return []

    # Pre-validate ALL entries against pfsp_pool dims BEFORE mutating pfsp_pool
    staged_entries: List[PFSPPoolEntry] = []
    loaded_meta: List[dict] = []
    for rec, ckpt in loaded_pairs:
        h = int(ckpt["hidden_dim"])
        nh = int(ckpt["num_heads"])
        if h != pfsp_pool.hidden_dim or nh != pfsp_pool.num_heads:
            raise ValueError(
                f"League pool entry {rec['entry_id']!r} dims ({h}, {nh}) do not match "
                f"PFSP pool dims ({pfsp_pool.hidden_dim}, {pfsp_pool.num_heads})"
            )
        l_kind = str(ckpt["leader_kind"])
        expected_schema = pfsp_pool._expected_snapshot_schema(l_kind)
        staged_entries.append(
            PFSPPoolEntry(
                policy_id=str(rec["entry_id"]),
                leader_kind=l_kind,
                follower_kind="learned",
                follower_state={k: v.detach().cpu().clone() for k, v in ckpt["follower"].items()},
                leader_state=(
                    {k: v.detach().cpu().clone() for k, v in ckpt["leader"].items()}
                    if l_kind == "learned" and isinstance(ckpt.get("leader"), dict)
                    else None
                ),
                leader_style=str(ckpt["leader_style"]),
                elo=float(rec.get("elo", 1000.0)),
                is_anchor=False,
                schema=expected_schema,
                eval_signature=str(rec.get("eval_signature", "")),
                role=str(rec["role"]),
                generation=int(rec.get("generation", 0)),
                sha256=str(rec["sha256"]),
                pinned=bool(pin_loaded),
            )
        )
        loaded_meta.append(rec)

    # All entries passed: commit atomically into pfsp_pool, deduplicating by sha256
    existing_shas = {e.sha256 for e in pfsp_pool.entries if not e.is_anchor and e.sha256}
    added = 0
    for entry in staged_entries:
        if entry.sha256 and entry.sha256 in existing_shas:
            continue
        pfsp_pool.entries.append(entry)
        existing_shas.add(entry.sha256)
        added += 1

    # Ensure max_snapshots has headroom above pinned loaded entries so in-run snapshots don't evict them
    pinned_cnt = sum(1 for e in pfsp_pool.entries if (not e.is_anchor) and e.pinned)
    if pfsp_pool.max_snapshots < pinned_cnt + 6:
        pfsp_pool.max_snapshots = pinned_cnt + 6

    return loaded_meta


def curate_league_pool(
    pool_dir: str | Path,
    *,
    max_entries: int = 6,
    max_exploiters: int = 2,
) -> dict:
    """Prune `pool_dir` to a compact, diverse curated set (default 4 Mains + 2 Exploiters) atomically.

    Stratifies Main snapshots across generations (preserving earliest milestone, latest champion,
    and highest-Elo intermediates) and keeps top/most-recent Exploiters across distinct generations.
    Only unlinks `.pt` files previously owned by pruned manifest entries AFTER manifest commit.
    """
    if max_entries < 1 or max_exploiters < 0 or max_exploiters > max_entries:
        raise ValueError(f"Invalid curation caps: max_entries={max_entries}, max_exploiters={max_exploiters}")

    pool_path = Path(pool_dir)
    if not pool_path.exists() or not (pool_path / "manifest.json").exists():
        return {"kept": [], "removed": []}

    lock_target = str(pool_path / ".league_pool")
    with _canonical_file_lock(lock_target):
        manifest = _read_manifest_unlocked(pool_path)
        entries = [dict(e) for e in manifest.get("entries", []) if isinstance(e, dict)]
        if len(entries) <= max_entries:
            return {"kept": [e["entry_id"] for e in entries], "removed": []}

        prev_owned_files = {str(e["filename"]) for e in entries if isinstance(e.get("filename"), str)}

        exploiters = [e for e in entries if e.get("role") == "exploiter"]
        mains = [e for e in entries if e.get("role") != "exploiter"]

        # Select up to max_exploiters preferring highest generation then Elo
        exploiters_sorted = sorted(
            exploiters,
            key=lambda e: (int(e.get("generation", 0)), float(e.get("elo", 1000.0)), str(e.get("created_at", ""))),
            reverse=True,
        )
        kept_exp: List[dict] = []
        seen_exp_gens = set()
        for e in exploiters_sorted:
            if len(kept_exp) >= max_exploiters:
                break
            g = int(e.get("generation", 0))
            if g not in seen_exp_gens:
                kept_exp.append(e)
                seen_exp_gens.add(g)
        for e in exploiters_sorted:
            if len(kept_exp) >= max_exploiters:
                break
            if e not in kept_exp:
                kept_exp.append(e)

        # Select remaining slots for Mains stratified across evolutionary lineage
        main_cap = max_entries - len(kept_exp)
        mains_by_time = sorted(
            mains,
            key=lambda e: (int(e.get("generation", 0)), str(e.get("created_at", "")), str(e.get("entry_id", ""))),
        )
        kept_mains: List[dict] = []
        if mains_by_time and main_cap > 0:
            # 1) Always preserve latest champion
            latest = mains_by_time[-1]
            kept_mains.append(latest)
            # 2) Preserve earliest milestone (for anti-forgetting lineage anchor)
            if len(kept_mains) < main_cap and len(mains_by_time) >= 2:
                earliest = mains_by_time[0]
                if earliest not in kept_mains:
                    kept_mains.append(earliest)
            # 3) Fill remaining with highest-score/Elo intermediates
            remaining = [e for e in mains_by_time if e not in kept_mains]
            remaining.sort(
                key=lambda e: (float(e.get("elo", 1000.0)), float(e.get("canonical_score", 0.0)), int(e.get("generation", 0))),
                reverse=True,
            )
            for e in remaining:
                if len(kept_mains) >= main_cap:
                    break
                kept_mains.append(e)

        # If mains didn't fill main_cap, backfill from remaining exploiters
        kept_all = kept_mains + kept_exp
        if len(kept_all) < max_entries:
            for e in exploiters_sorted:
                if len(kept_all) >= max_entries:
                    break
                if e not in kept_all:
                    kept_all.append(e)

        kept_all.sort(key=lambda e: (int(e.get("generation", 0)), str(e.get("role", "")), str(e.get("entry_id", ""))))
        kept_ids = {e["entry_id"] for e in kept_all}
        removed_ids = [e["entry_id"] for e in entries if e["entry_id"] not in kept_ids]

        new_manifest = {
            "manifest_version": MANIFEST_VERSION,
            "obs_version": int(OBS_VERSION),
            "obs_layout": str(OBS_LAYOUT),
            "entries": kept_all,
        }
        # Single atomic commit point
        _atomic_write_json(str(pool_path / "manifest.json"), new_manifest)

        # ONLY AFTER manifest commit, unlink unreferenced previously owned files
        kept_files = {str(e["filename"]) for e in kept_all}
        for stale_fn in prev_owned_files - kept_files:
            try:
                _validate_single_segment_filename(stale_fn)
                p_stale = pool_path / stale_fn
                if p_stale.is_file():
                    p_stale.unlink()
            except (ValueError, OSError):
                pass

    return {"kept": [e["entry_id"] for e in kept_all], "removed": removed_ids}
