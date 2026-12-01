"""Persistent, content-addressed, concurrency-safe cross-run League Opponent Pool.

Design invariants:
- Immutable content-addressed checkpoint filenames strictly bound to `(entry_id, sha256)`:
  `<entry_id>_<sha256[:12]>.pt` (symlinks and 12-hex prefix collisions are refused, never overwritten).
- Single atomic commit point: `manifest.json` is atomically replaced + parent-dir fsynced ONLY AFTER
  the `.pt` file is strictly validated (full two-actor finite zero-RNG check), written, and fsynced;
  previously owned unreferenced `.pt` files are unlinked ONLY AFTER verifying managed filename binding,
  non-symlink status, and exact on-disk SHA256 match AFTER manifest commit.
- Both readers and writers hold the cross-process pool lock while accessing `manifest.json` and `.pt` bytes.
- Strict batch-atomic loading into `PFSPOpponentPool` with zero CPU RNG side-effects.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Dict, List, Optional, Tuple

import torch

from .config import OBS_LAYOUT, OBS_VERSION
from .mappo import (
    CheckpointSchemaMismatchError,
    _canonical_file_lock,
    _checkpoint_schema,
    _fsync_dir,
    _read_file_bytes_exact,
    _resolve_ttl_contract,
    _serialize_and_validate_checkpoint_payload,
    _to_builtin_primitive,
    _valid_arch_dims,
    _valid_ttl_contract,
    _validate_actor_buffers,
    _validate_checkpoint_payload_bytes,
)
from .networks import FollowerHybridActor, LeaderActor
from .self_play import PFSPPoolEntry, PFSPOpponentPool

MANIFEST_VERSION = 1
_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_ROLES = ("main_snapshot", "exploiter")


def _validate_entry_id(entry_id: str) -> str:
    if not isinstance(entry_id, str) or not _ENTRY_ID_RE.match(entry_id):
        raise ValueError(
            f"Invalid league entry_id {entry_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$"
        )
    if ".." in entry_id:
        raise ValueError(f"Invalid league entry_id containing '..': {entry_id!r}")
    return entry_id


def _validate_sha256_hex(sha256: str) -> str:
    if not isinstance(sha256, str) or not _SHA256_RE.match(sha256):
        raise ValueError(f"Invalid sha256 digest: {sha256!r}")
    return sha256


def _expected_managed_filename(entry_id: str, sha256: str) -> str:
    eid = _validate_entry_id(entry_id)
    sha = _validate_sha256_hex(sha256)
    return f"{eid}_{sha[:12]}.pt"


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
        _fsync_dir(parent)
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
        _fsync_dir(parent)
    finally:
        if tmp_file is not None and not replaced:
            try:
                os.remove(tmp_file.name)
            except OSError:
                pass


def _validate_manifest_structure(manifest: object, pool_path: Path) -> List[dict]:
    """Strictly validate manifest schema, version, and every entry's managed filename binding."""
    if not isinstance(manifest, dict):
        raise ValueError(f"Corrupt league manifest (not a JSON object) at {pool_path}")
    mv = manifest.get("manifest_version")
    if isinstance(mv, bool) or mv != int(MANIFEST_VERSION):
        raise ValueError(
            f"Unsupported league manifest_version at {pool_path}: got {mv!r}, expected {MANIFEST_VERSION}"
        )
    if manifest.get("obs_version") != int(OBS_VERSION) or manifest.get("obs_layout") != str(OBS_LAYOUT):
        raise CheckpointSchemaMismatchError(
            f"Incompatible league manifest schema at {pool_path}: "
            f"obs_version={manifest.get('obs_version')!r}, obs_layout={manifest.get('obs_layout')!r}"
        )
    raw_entries = manifest.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError(f"Corrupt league manifest entries list at {pool_path}")

    seen_ids = set()
    seen_shas = set()
    seen_files = set()
    validated: List[dict] = []
    for rec in raw_entries:
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid non-dict entry in league manifest at {pool_path}")
        eid = _validate_entry_id(rec.get("entry_id"))
        sha = _validate_sha256_hex(rec.get("sha256"))
        fn = _validate_single_segment_filename(rec.get("filename"))
        expected_fn = _expected_managed_filename(eid, sha)
        if fn != expected_fn:
            raise ValueError(
                f"League manifest entry {eid!r} has unmanaged/mismatched filename {fn!r} (expected {expected_fn!r})"
            )
        role = rec.get("role")
        if role not in _VALID_ROLES:
            raise ValueError(f"Invalid role {role!r} in league manifest entry {eid!r}")
        gen = rec.get("generation")
        if isinstance(gen, bool) or not isinstance(gen, int):
            raise ValueError(f"Invalid generation {gen!r} in league manifest entry {eid!r}")
        if eid in seen_ids or sha in seen_shas or fn in seen_files:
            raise ValueError(f"Duplicate entry_id/sha256/filename in league manifest: {eid!r}")
        seen_ids.add(eid)
        seen_shas.add(sha)
        seen_files.add(fn)
        validated.append(dict(rec))
    return validated


def _read_manifest_unlocked(pool_path: Path) -> dict:
    m_path = pool_path / "manifest.json"
    if m_path.is_symlink():
        raise ValueError(f"Refusing symlinked league manifest at {m_path}")
    if not m_path.exists():
        return {
            "manifest_version": MANIFEST_VERSION,
            "obs_version": int(OBS_VERSION),
            "obs_layout": str(OBS_LAYOUT),
            "entries": [],
        }
    raw = json.loads(m_path.read_text(encoding="utf-8"))
    _validate_manifest_structure(raw, pool_path)
    return raw


def _verify_existing_pool_entries_locked(pool_path: Path) -> List[Tuple[dict, dict]]:
    """Verify manifest structure AND every referenced snapshot's bytes/SHA256/actors/metadata under lock."""
    manifest = _read_manifest_unlocked(pool_path)
    entries = _validate_manifest_structure(manifest, pool_path)
    staged: List[Tuple[dict, dict]] = []
    for rec in entries:
        eid = rec["entry_id"]
        fn = rec["filename"]
        expected_sha = rec["sha256"]
        f_path = pool_path / fn
        if f_path.is_symlink():
            raise ValueError(f"Refusing symlinked checkpoint referenced by league manifest: {f_path}")
        if not f_path.is_file():
            raise ValueError(f"Missing checkpoint file referenced by league manifest: {f_path}")
        raw_bytes = _read_file_bytes_exact(str(f_path))
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA256 mismatch for league checkpoint {f_path}: expected {expected_sha}, got {actual_sha}"
            )
        ckpt = _validate_checkpoint_payload_bytes(raw_bytes)
        if ckpt.get("leader_kind") != rec.get("leader_kind"):
            raise ValueError(f"League entry {eid!r} leader_kind mismatch between manifest and payload")
        if ckpt.get("leader_style") != rec.get("leader_style"):
            raise ValueError(f"League entry {eid!r} leader_style mismatch between manifest and payload")
        if ckpt.get("hidden_dim") != rec.get("hidden_dim") or ckpt.get("num_heads") != rec.get("num_heads"):
            raise ValueError(f"League entry {eid!r} architecture dims mismatch between manifest and payload")
        rec_mca = rec.get("max_cache_age")
        rec_min = rec.get("min_adaptive_ttl")
        rec_sttl = rec.get("scripted_leader_ttl")
        if rec_sttl is None or not _valid_ttl_contract(rec_mca, rec_min, rec_sttl):
            raise ValueError(
                f"League entry {eid!r} has invalid manifest TTL contract: ({rec_mca!r}, {rec_min!r}, {rec_sttl!r})"
            )
        if (
            ckpt.get("max_cache_age") != rec_mca
            or float(ckpt.get("min_adaptive_ttl")) != float(rec_min)
            or float(ckpt.get("scripted_leader_ttl")) != float(rec_sttl)
        ):
            raise ValueError(f"League entry {eid!r} TTL contract mismatch between manifest and payload")
        if staged:
            ref_rec = staged[0][0]
            if (
                int(rec_mca) != int(ref_rec["max_cache_age"])
                or float(rec_min) != float(ref_rec["min_adaptive_ttl"])
                or float(rec_sttl) != float(ref_rec["scripted_leader_ttl"])
            ):
                raise CheckpointSchemaMismatchError(
                    f"Heterogeneous TTL contracts inside league pool at {pool_path}: "
                    f"{eid!r} has ({rec_mca}, {rec_min}, {rec_sttl}) != "
                    f"({ref_rec['max_cache_age']}, {ref_rec['min_adaptive_ttl']}, {ref_rec['scripted_leader_ttl']})"
                )
        if ckpt.get("league_role") != rec.get("role"):
            raise ValueError(
                f"League entry {eid!r} role mismatch: manifest={rec.get('role')!r} vs payload={ckpt.get('league_role')!r}"
            )
        if ckpt.get("league_generation") != rec.get("generation"):
            raise ValueError(
                f"League entry {eid!r} generation mismatch: manifest={rec.get('generation')!r} vs payload={ckpt.get('league_generation')!r}"
            )
        if "league_entry_id" in ckpt and ckpt.get("league_entry_id") != eid:
            raise ValueError(
                f"League entry_id mismatch: manifest={eid!r} vs payload={ckpt.get('league_entry_id')!r}"
            )
        if str(ckpt.get("eval_signature", "")) != str(rec.get("eval_signature", "")):
            raise ValueError(f"League entry {eid!r} eval_signature mismatch between manifest and payload")
        if str(ckpt.get("base_protocol_signature", "")) != str(rec.get("base_protocol_signature", "")):
            raise ValueError(f"League entry {eid!r} base_protocol_signature mismatch between manifest and payload")
        rec_sc = rec.get("canonical_score")
        ckpt_sc = ckpt.get("canonical_score")
        if (
            isinstance(rec_sc, bool)
            or not isinstance(rec_sc, (int, float))
            or not math.isfinite(float(rec_sc))
            or isinstance(ckpt_sc, bool)
            or not isinstance(ckpt_sc, (int, float))
            or not math.isfinite(float(ckpt_sc))
            or float(rec_sc) != float(ckpt_sc)
        ):
            raise ValueError(
                f"League entry {eid!r} canonical_score mismatch: manifest={rec_sc!r} vs payload={ckpt_sc!r}"
            )
        raw_elo = rec.get("elo", 1000.0)
        if (
            isinstance(raw_elo, bool)
            or not isinstance(raw_elo, (int, float))
            or not math.isfinite(float(raw_elo))
        ):
            raise ValueError(f"League entry {eid!r} has invalid elo in manifest: {raw_elo!r}")
        if "anchor_win_rate" in rec:
            raw_awr = rec["anchor_win_rate"]
            if isinstance(raw_awr, bool) or not isinstance(raw_awr, (int, float)) or not math.isfinite(float(raw_awr)):
                raise ValueError(f"League entry {eid!r} has invalid anchor_win_rate in manifest: {raw_awr!r}")
        if "league_score_rate" in rec and rec["league_score_rate"] is not None:
            raw_lsr = rec["league_score_rate"]
            if isinstance(raw_lsr, bool) or not isinstance(raw_lsr, (int, float)) or not math.isfinite(float(raw_lsr)):
                raise ValueError(f"League entry {eid!r} has invalid league_score_rate in manifest: {raw_lsr!r}")
        staged.append((dict(rec), ckpt))
    return staged


def _safe_unlink_managed_record(pool_path: Path, rec: dict):
    """Unlink a retired pool snapshot ONLY IF it matches exact managed naming, is NOT a symlink, and matches sha256.

    Propagates real I/O errors (e.g. EIO on unlink or directory fsync); ignores only already-absent files.
    """
    try:
        eid = _validate_entry_id(rec.get("entry_id"))
        sha = _validate_sha256_hex(rec.get("sha256"))
        fn = _validate_single_segment_filename(rec.get("filename"))
    except ValueError:
        return
    if fn != _expected_managed_filename(eid, sha):
        return
    target = pool_path / fn
    try:
        st = os.lstat(str(target))
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return
    try:
        actual_sha = hashlib.sha256(_read_file_bytes_exact(str(target))).hexdigest()
    except FileNotFoundError:
        return
    if actual_sha != sha:
        return
    try:
        target.unlink()
    except FileNotFoundError:
        return
    _fsync_dir(str(pool_path))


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
    max_cache_age: Optional[int] = None,
    min_adaptive_ttl: Optional[float] = None,
    scripted_leader_ttl: Optional[float] = None,
) -> dict:
    """Atomically archive an immutable content-addressed snapshot into `pool_dir`."""
    eid = _validate_entry_id(entry_id)
    if role not in _VALID_ROLES:
        raise ValueError(f"role must be in {_VALID_ROLES}, got {role!r}")
    if isinstance(generation, bool) or not isinstance(generation, int):
        raise ValueError(f"generation must be an int, got {generation!r}")
    if leader_kind not in ("scripted", "learned"):
        raise ValueError(f"leader_kind must be 'scripted' or 'learned', got {leader_kind!r}")
    if leader_style not in ("balanced", "aggressive", "defensive"):
        raise ValueError(f"leader_style must be balanced/aggressive/defensive, got {leader_style!r}")
    if leader_kind == "learned" and leader_actor is None:
        raise ValueError("leader_actor is required when leader_kind='learned'")
    if not _valid_arch_dims(follower_actor.hidden_dim, follower_actor.num_heads):
        raise ValueError("Invalid follower_actor dimensions")
    if leader_kind == "learned":
        if int(leader_actor.hidden_dim) != int(follower_actor.hidden_dim):
            raise ValueError("leader_actor.hidden_dim must match follower_actor.hidden_dim")
        if int(leader_actor.num_heads) != int(follower_actor.num_heads):
            raise ValueError("leader_actor.num_heads must match follower_actor.num_heads")
    for fname, fval in (
        ("score", score),
        ("elo", elo),
        ("anchor_win_rate", anchor_win_rate),
    ):
        if isinstance(fval, bool) or not isinstance(fval, (int, float)) or not math.isfinite(float(fval)):
            raise ValueError(f"League entry {fname} must be a finite number, got {fval!r}")
    if league_score_rate is not None and (
        isinstance(league_score_rate, bool)
        or not isinstance(league_score_rate, (int, float))
        or not math.isfinite(float(league_score_rate))
    ):
        raise ValueError(f"League entry league_score_rate must be finite or None, got {league_score_rate!r}")

    eff_max_age, eff_min_ttl, eff_scripted_ttl = _resolve_ttl_contract(
        leader_actor, leader_kind, max_cache_age, min_adaptive_ttl, scripted_leader_ttl
    )
    f_state_cpu = {k: v.detach().cpu().clone() for k, v in follower_actor.state_dict().items()}
    l_state_cpu = (
        {k: v.detach().cpu().clone() for k, v in leader_actor.state_dict().items()}
        if leader_kind == "learned" and leader_actor is not None
        else None
    )
    _validate_actor_buffers(
        f_state_cpu,
        l_state_cpu,
        leader_kind=leader_kind,
        num_heads=int(follower_actor.num_heads),
        max_cache_age=eff_max_age,
        min_adaptive_ttl=eff_min_ttl,
        scripted_leader_ttl=eff_scripted_ttl,
    )

    clean_metrics = {}
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            coerced = _to_builtin_primitive(v)
            if coerced is not None or v is None:
                clean_metrics[str(k)] = coerced

    payload = {
        **_checkpoint_schema(
            follower_actor,
            leader_kind,
            leader_actor=leader_actor,
            max_cache_age=eff_max_age,
            min_adaptive_ttl=eff_min_ttl,
            scripted_leader_ttl=eff_scripted_ttl,
        ),
        "leader_style": str(leader_style),
        "follower": f_state_cpu,
        "leader": l_state_cpu,
        "canonical_score": float(score),
        "eval_signature": str(eval_signature),
        "base_protocol_signature": str(base_protocol_signature),
        "canonical_metrics": clean_metrics,
        "league_entry_id": eid,
        "league_role": str(role),
        "league_generation": int(generation),
    }
    # Strict full-payload two-actor finite validation on EXACT bytes BEFORE acquiring lock or touching disk!
    raw_bytes, sha256_hex, _ = _serialize_and_validate_checkpoint_payload(payload)

    filename = _expected_managed_filename(eid, sha256_hex)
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
        "max_cache_age": int(eff_max_age),
        "min_adaptive_ttl": float(eff_min_ttl),
        "scripted_leader_ttl": float(eff_scripted_ttl),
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
        # Strictly verify existing manifest AND every existing referenced snapshot BEFORE any write or unlink!
        prev_pairs = _verify_existing_pool_entries_locked(pool_path)
        prev_entries = [rec for rec, _ in prev_pairs]

        # P1-1: Refuse mixing heterogeneous TTL 3-tuples inside the same league pool BEFORE writing any file!
        if prev_entries:
            ref = prev_entries[0]
            if (
                int(eff_max_age) != int(ref["max_cache_age"])
                or float(eff_min_ttl) != float(ref["min_adaptive_ttl"])
                or float(eff_scripted_ttl) != float(ref["scripted_leader_ttl"])
            ):
                raise CheckpointSchemaMismatchError(
                    f"Cannot save league entry {eid!r} with TTL contract "
                    f"({eff_max_age}, {eff_min_ttl!r}, {eff_scripted_ttl!r}) into pool {pool_path} "
                    f"whose existing entries use ({ref['max_cache_age']}, {ref['min_adaptive_ttl']!r}, {ref['scripted_leader_ttl']!r})"
                )

        # 1) Write immutable content-addressed file FIRST; refuse symlinks and 12-hex collisions!
        ckpt_file = pool_path / filename
        if ckpt_file.is_symlink():
            raise ValueError(f"Refusing symlink at managed snapshot target {ckpt_file}")
        if ckpt_file.exists():
            existing_bytes = _read_file_bytes_exact(str(ckpt_file))
            existing_sha = hashlib.sha256(existing_bytes).hexdigest()
            if existing_sha != sha256_hex:
                raise FileExistsError(
                    f"Immutable snapshot filename collision at {ckpt_file}: "
                    f"existing sha256={existing_sha} != new sha256={sha256_hex}"
                )
        else:
            _atomic_write_bytes(str(ckpt_file), raw_bytes)

        # 2) Replace existing entry with same entry_id or same sha256 cleanly in new manifest
        kept = [
            e for e in prev_entries
            if e["entry_id"] != eid and e["sha256"] != sha256_hex
        ]
        kept.append(new_rec)
        new_manifest = {
            "manifest_version": MANIFEST_VERSION,
            "obs_version": int(OBS_VERSION),
            "obs_layout": str(OBS_LAYOUT),
            "entries": kept,
        }
        # 3) Single atomic commit point: swap manifest.json + fsync parent dir
        _atomic_write_json(str(pool_path / "manifest.json"), new_manifest)

        # 4) ONLY AFTER manifest commits, safely reclaim retired previously-owned files
        new_shas = {e["sha256"] for e in kept}
        for old_rec in prev_entries:
            if old_rec["sha256"] not in new_shas:
                _safe_unlink_managed_record(pool_path, old_rec)

    return new_rec


def read_league_pool_entries(pool_dir: str | Path) -> List[Tuple[dict, dict]]:
    """Atomically read and strictly validate all entries + checkpoints from `pool_dir` under lock.

    Verifies manifest_version, managed filename binding, non-symlink files (including dangling manifest symlink),
    exact SHA256, strict zero-RNG two-actor finite loadability, and record-vs-payload metadata parity.
    If `pool_dir` or `manifest.json` does not exist (and is not a symlink), returns an empty list.
    """
    pool_path = Path(pool_dir)
    if pool_path.is_symlink() and not pool_path.is_dir():
        raise ValueError(f"League pool path is not a directory: {pool_path}")
    if pool_path.exists() and not pool_path.is_dir():
        raise ValueError(f"League pool path is not a directory: {pool_path}")
    m_path = pool_path / "manifest.json"
    if m_path.is_symlink():
        raise ValueError(f"Refusing symlinked league manifest at {m_path}")
    if not pool_path.exists() or not m_path.exists():
        return []

    lock_target = str(pool_path / ".league_pool")
    with _canonical_file_lock(lock_target):
        return _verify_existing_pool_entries_locked(pool_path)


def stage_verified_pool_entries_into_pfsp(
    loaded_pairs: List[Tuple[dict, dict]],
    pfsp_pool: PFSPOpponentPool,
    *,
    pin_loaded: bool = True,
) -> List[dict]:
    """Batch-atomically validate and load already-read pool entries into `pfsp_pool` with ZERO extra I/O."""
    if not loaded_pairs:
        return []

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
        c_max_age = int(ckpt["max_cache_age"])
        c_min_ttl = float(ckpt["min_adaptive_ttl"])
        c_scripted_ttl = float(ckpt["scripted_leader_ttl"])
        if (
            c_max_age != pfsp_pool.max_cache_age
            or c_min_ttl != pfsp_pool.min_adaptive_ttl
            or c_scripted_ttl != pfsp_pool.scripted_leader_ttl
        ):
            raise CheckpointSchemaMismatchError(
                f"League pool entry {rec['entry_id']!r} TTL contract ({c_max_age}, {c_min_ttl!r}, {c_scripted_ttl!r}) "
                f"does not match PFSP pool ({pfsp_pool.max_cache_age}, {pfsp_pool.min_adaptive_ttl!r}, {pfsp_pool.scripted_leader_ttl!r})"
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
                generation=int(rec["generation"]),
                sha256=str(rec["sha256"]),
                pinned=bool(pin_loaded),
            )
        )
        loaded_meta.append(rec)

    existing_shas = {e.sha256 for e in pfsp_pool.entries if not e.is_anchor and e.sha256}
    existing_by_id = {e.policy_id: idx for idx, e in enumerate(pfsp_pool.entries) if not e.is_anchor}
    for entry in staged_entries:
        if entry.sha256 and entry.sha256 in existing_shas:
            continue
        if entry.policy_id in existing_by_id:
            pfsp_pool.entries[existing_by_id[entry.policy_id]] = entry
        else:
            existing_by_id[entry.policy_id] = len(pfsp_pool.entries)
            pfsp_pool.entries.append(entry)
        existing_shas.add(entry.sha256)

    pinned_cnt = sum(1 for e in pfsp_pool.entries if (not e.is_anchor) and e.pinned)
    if pfsp_pool.max_snapshots < pinned_cnt + 6:
        pfsp_pool.max_snapshots = pinned_cnt + 6

    return loaded_meta


def load_league_pool_into_pfsp(
    pool_dir: str | Path,
    pfsp_pool: PFSPOpponentPool,
    *,
    pin_loaded: bool = True,
) -> List[dict]:
    """Batch-atomically validate and load all persisted entries from `pool_dir` into `pfsp_pool`.

    If ANY entry fails validation (wrong version, wrong dims, corrupt SHA256, metadata mismatch),
    raises `ValueError` without mutating `pfsp_pool.entries` or global CPU RNG.
    """
    loaded_pairs = read_league_pool_entries(pool_dir)
    return stage_verified_pool_entries_into_pfsp(loaded_pairs, pfsp_pool, pin_loaded=pin_loaded)


def curate_league_pool(
    pool_dir: str | Path,
    *,
    max_entries: int = 6,
    max_exploiters: int = 2,
) -> dict:
    """Prune `pool_dir` to a compact, diverse curated set (strictly honoring both `max_entries` & `max_exploiters`).

    Always enforces `max_exploiters` even when total entries <= `max_entries`, and never backfills
    extra Exploiters beyond `max_exploiters` when Main snapshots are fewer than `max_entries - len(kept_exp)`.
    Only unlinks verified managed `.pt` files AFTER manifest commit.
    """
    if max_entries < 1 or max_exploiters < 0 or max_exploiters > max_entries:
        raise ValueError(f"Invalid curation caps: max_entries={max_entries}, max_exploiters={max_exploiters}")

    pool_path = Path(pool_dir)
    m_path = pool_path / "manifest.json"
    if m_path.is_symlink():
        raise ValueError(f"Refusing symlinked league manifest at {m_path}")
    if not pool_path.exists() or not m_path.exists():
        return {"kept": [], "removed": []}

    lock_target = str(pool_path / ".league_pool")
    with _canonical_file_lock(lock_target):
        # Verify ALL existing snapshots are intact BEFORE pruning (corrupt pool must NEVER delete healthy entries!)
        verified_pairs = _verify_existing_pool_entries_locked(pool_path)
        entries = [rec for rec, _ in verified_pairs]

        exploiters = [e for e in entries if e["role"] == "exploiter"]
        mains = [e for e in entries if e["role"] != "exploiter"]

        if len(entries) <= max_entries and len(exploiters) <= max_exploiters:
            return {"kept": [e["entry_id"] for e in entries], "removed": []}

        # 1) Strictly select at most max_exploiters preferring distinct highest generations then Elo
        exploiters_sorted = sorted(
            exploiters,
            key=lambda e: (int(e["generation"]), float(e.get("elo", 1000.0)), str(e.get("created_at", "")), e["entry_id"]),
            reverse=True,
        )
        kept_exp: List[dict] = []
        seen_exp_ids = set()
        seen_exp_gens = set()
        for e in exploiters_sorted:
            if len(kept_exp) >= max_exploiters:
                break
            g = int(e["generation"])
            if g not in seen_exp_gens:
                kept_exp.append(e)
                seen_exp_ids.add(e["entry_id"])
                seen_exp_gens.add(g)
        for e in exploiters_sorted:
            if len(kept_exp) >= max_exploiters:
                break
            if e["entry_id"] not in seen_exp_ids:
                kept_exp.append(e)
                seen_exp_ids.add(e["entry_id"])

        # 2) Select remaining slots for Mains stratified across evolutionary lineage (NO exploiter overflow backfill!)
        main_cap = max_entries - len(kept_exp)
        mains_by_time = sorted(
            mains,
            key=lambda e: (int(e["generation"]), str(e.get("created_at", "")), e["entry_id"]),
        )
        kept_mains: List[dict] = []
        seen_main_ids = set()
        if mains_by_time and main_cap > 0:
            latest = mains_by_time[-1]
            kept_mains.append(latest)
            seen_main_ids.add(latest["entry_id"])
            if len(kept_mains) < main_cap and len(mains_by_time) >= 2:
                earliest = mains_by_time[0]
                if earliest["entry_id"] not in seen_main_ids:
                    kept_mains.append(earliest)
                    seen_main_ids.add(earliest["entry_id"])
            remaining = [e for e in mains_by_time if e["entry_id"] not in seen_main_ids]
            remaining.sort(
                key=lambda e: (float(e.get("elo", 1000.0)), float(e.get("canonical_score", 0.0)), int(e["generation"]), e["entry_id"]),
                reverse=True,
            )
            for e in remaining:
                if len(kept_mains) >= main_cap:
                    break
                kept_mains.append(e)
                seen_main_ids.add(e["entry_id"])

        kept_all = kept_mains + kept_exp
        kept_all.sort(key=lambda e: (int(e["generation"]), str(e["role"]), str(e["entry_id"])))
        kept_ids = {e["entry_id"] for e in kept_all}
        kept_shas = {e["sha256"] for e in kept_all}
        removed_recs = [e for e in entries if e["entry_id"] not in kept_ids]
        removed_ids = [e["entry_id"] for e in removed_recs]

        new_manifest = {
            "manifest_version": MANIFEST_VERSION,
            "obs_version": int(OBS_VERSION),
            "obs_layout": str(OBS_LAYOUT),
            "entries": kept_all,
        }
        # Single atomic commit point
        _atomic_write_json(str(pool_path / "manifest.json"), new_manifest)

        # ONLY AFTER manifest commit, safely unlink verified retired managed files
        for old_rec in removed_recs:
            if old_rec["sha256"] not in kept_shas:
                _safe_unlink_managed_record(pool_path, old_rec)

    return {"kept": [e["entry_id"] for e in kept_all], "removed": removed_ids}
