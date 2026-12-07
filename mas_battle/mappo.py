"""Masked Per-Agent CTDE-MAPPO for Follower & Leader + hardened canonical checkpoint persistence.

Implements all DEA Step 1.5 Red Team v2 invariants:
- Team-level GAE computed strictly once per (env, tick):
    bootstrap_mask = 1 - terminated (finite-horizon 250-step & KO are true terminal)
    gae_cont_mask  = 1 - done       (never leaks GAE across episode resets)
- Team-level advantage normalization across (E, T) with population std (unbiased=False)
  so larger teams never dominate advantage statistics.
- Active-row selection BEFORE distribution evaluation (zero NaN from dead/inactive rows).
- Per-team-tick actor weighting + exact weighted microbatching (<= 4096 rows).
- Independent KL early-stopping thresholds for Leader movement vs slow waypoint head.
- Hardened single canonical checkpoint persistence (`models/best_team_mappo.pt`):
  cross-process flock + thread lock, atomic NamedTemporaryFile with close-interrupt-safe
  cleanup, os.stat/fstat EIO propagation, short-read re-verification, typed OOM protection,
  and zero-RNG copy.deepcopy strict loadability verification.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
import errno
import hashlib
import io
import math
import os
import pickle
import stat
import struct
import tempfile
from threading import Lock
from typing import Dict, List, Optional, Tuple
import zipfile

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .config import (
    BattleConfig,
    DEFAULT_DEVICE,
    DEFAULT_TRAIN_SCALES,
    ENTITY_FEAT_DIM,
    FOLLOWER_SELF_DIM,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    LEADER_ENTITY_FEAT_DIM,
    LEADER_SELF_DIM,
    LEADER_SQUAD_FEAT_DIM,
    MAX_VANTAGE_POINTS,
    OBS_LAYOUT,
    OBS_VERSION,
    ScenarioSpec,
    normalize_scale_specs,
    normalize_scenario_specs,
    scale_key,
)
from .networks import (
    FollowerHybridActor,
    LeaderActor,
    TeamSetValue,
    _pack_float64_bits,
    _unpack_float64_bits,
)

_CANONICAL_LOCKS_GUARD = Lock()
_CANONICAL_THREAD_LOCKS: Dict[str, Lock] = {}

_OOM_TYPES = tuple(
    exc
    for exc in (
        MemoryError,
        getattr(torch, "OutOfMemoryError", None),
        getattr(torch.cuda, "OutOfMemoryError", None),
    )
    if isinstance(exc, type) and issubclass(exc, BaseException)
)


_UNSUPPORTED_DIR_FSYNC_ERRNOS = frozenset(
    e for e in (errno.EINVAL, errno.EBADF, errno.EROFS, errno.ENOSYS, getattr(errno, "EOPNOTSUPP", errno.EINVAL))
)


def _fsync_dir(dir_path: str):
    """Fsync parent directory entry after atomic rename/unlink; propagate real I/O errors like EIO."""
    dir_fd = os.open(dir_path or ".", os.O_RDONLY)
    try:
        try:
            os.fsync(dir_fd)
        except OSError as exc:
            if exc.errno not in _UNSUPPORTED_DIR_FSYNC_ERRNOS:
                raise
    finally:
        os.close(dir_fd)


@contextmanager
def _canonical_file_lock(path_str: str):
    if fcntl is None:
        raise RuntimeError(
            "Cross-process fcntl file locking is unavailable on this platform; "
            "cannot safely perform concurrent canonical/league-pool operations."
        )
    abs_path = os.path.abspath(path_str)
    parent = os.path.dirname(abs_path) or "."
    os.makedirs(parent, exist_ok=True)
    lock_path = os.path.join(parent, f".{os.path.basename(abs_path)}.lock")
    with _CANONICAL_LOCKS_GUARD:
        tlock = _CANONICAL_THREAD_LOCKS.setdefault(abs_path, Lock())
    with tlock:
        with open(lock_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _to_builtin_primitive(val):
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        v = float(val)
        return v if math.isfinite(v) else None
    if isinstance(val, (str, np.str_)):
        return str(val)
    return None


def _read_file_bytes_exact(path_str: str) -> bytes:
    with open(path_str, "rb") as f:
        expected_size = None
        try:
            fd = f.fileno()
        except (AttributeError, io.UnsupportedOperation):
            fd = None
        if isinstance(fd, int) and fd >= 0:
            st = os.fstat(fd)
            if stat.S_ISREG(st.st_mode):
                expected_size = int(st.st_size)
        chunks = []
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks)
        if expected_size is not None and len(data) != expected_size:
            raise OSError(f"Short read verifying {path_str}: got {len(data)} of {expected_size} bytes")
        return data


class CheckpointSchemaMismatchError(ValueError):
    """Raised when a readable checkpoint uses a different obs/schema version or layout."""


def _is_corruption_error(exc: BaseException) -> bool:
    if isinstance(exc, (_OOM_TYPES, CheckpointSchemaMismatchError)):
        return False
    if isinstance(
        exc,
        (ValueError, EOFError, IndexError, struct.error, pickle.UnpicklingError, zipfile.BadZipFile, KeyError, TypeError),
    ):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if any(tok in msg for tok in ("memory", "alloc")):
            return False
        markers = (
            "pytorchstreamreader",
            "failed finding central directory",
            "invalid load key",
            "unexpected eof",
            "zip archive",
            "magic number",
            "inline_container",
        )
        return any(m in msg for m in markers)
    return False


def _state_dict_precheck(weights: object, template_module: nn.Module) -> bool:
    """Pure-dict structural & finiteness precheck with ZERO load_state_dict() calls."""
    expected = template_module.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        return False
    for key, param in expected.items():
        tensor = weights.get(key)
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.is_meta
            or tensor.layout != torch.strided
            or tensor.shape != param.shape
        ):
            return False
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(torch.isfinite(tensor).all().item()):
            return False
    return True


def _probe_load_state_dict_finite(weights: dict, probe: nn.Module) -> str:
    """Load prechecked weights into a FP32 probe.

    Returns:
      - "ok": loaded cleanly and all floating/complex tensors remain finite in FP32
      - "fp32_overflow": source tensors were finite, but narrowing to FP32 overflowed to +/-inf
        (valid non-FP32 archive — treat as CheckpointSchemaMismatchError, NEVER file corruption!)
      - "invalid": structural/type load error
    """
    try:
        probe.load_state_dict(weights, strict=True)
        for p_tensor in probe.state_dict().values():
            if (p_tensor.is_floating_point() or p_tensor.is_complex()) and not bool(torch.isfinite(p_tensor).all().item()):
                return "fp32_overflow"
    except _OOM_TYPES:
        raise
    except RuntimeError as exc:
        # Only genuine structural state_dict mismatches (missing/unexpected keys, size mismatch)
        # indicate corrupt weights. Exceptions wrapped by PyTorch during param.copy_
        # ("While copying/swapping ... an exception occurred") or other RuntimeErrors
        # (allocator OOM, backend/worker faults, CUDA errors) MUST propagate!
        msg_l = str(exc).lower()
        if (
            "error(s) in loading state_dict" in msg_l
            and "an exception occurred" not in msg_l
            and any(tok in msg_l for tok in ("missing key(s)", "unexpected key(s)", "size mismatch"))
        ):
            return "invalid"
        raise
    except (ValueError, TypeError):
        return "invalid"
    return "ok"


def _module_weights_loadable(weights: object, template_module: nn.Module) -> bool:
    if not _state_dict_precheck(weights, template_module):
        return False
    probe = copy.deepcopy(template_module).to("cpu")
    return _probe_load_state_dict_finite(weights, probe) == "ok"


def _module_weights_load_status(weights: object, template_module: nn.Module) -> str:
    if not _state_dict_precheck(weights, template_module):
        return "invalid"
    probe = copy.deepcopy(template_module).to("cpu")
    return _probe_load_state_dict_finite(weights, probe)


def _atomic_save_bytes(path_str: str, raw_bytes: bytes):
    parent = os.path.dirname(path_str) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_file = None
    replaced = False
    try:
        tmp_file = tempfile.NamedTemporaryFile(prefix=".tmp_ckpt_", suffix=".pt", dir=parent, delete=False)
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
        if tmp_file is not None:
            try:
                try:
                    tmp_file.close()
                finally:
                    raw_file = getattr(tmp_file, "file", None)
                    if raw_file is not None and not raw_file.closed:
                        raw_file.close()
            finally:
                if not replaced:
                    try:
                        os.remove(tmp_file.name)
                    except OSError:
                        pass


def _serialize_and_validate_checkpoint_payload(payload: dict) -> Tuple[bytes, str, dict]:
    """Serialize payload to exact bytes and strictly validate BOTH actors (finite + zero-RNG) BEFORE disk write."""
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    ckpt = _validate_checkpoint_payload_bytes(raw_bytes)
    return raw_bytes, sha256_hex, ckpt


def _is_strict_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val: object) -> bool:
    return (
        not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, float, np.number))
        and math.isfinite(float(val))
    )


def _valid_ttl_contract(
    max_cache_age: object,
    min_adaptive_ttl: object,
    scripted_leader_ttl: object = None,
) -> bool:
    base_ok = (
        _is_strict_int(max_cache_age)
        and 1 <= max_cache_age <= 1_000_000
        and _is_finite_real(min_adaptive_ttl)
        and 0.0 < float(min_adaptive_ttl) < float(max_cache_age)
    )
    if not base_ok:
        return False
    if scripted_leader_ttl is None:
        return True
    return (
        _is_finite_real(scripted_leader_ttl)
        and 0.0 < float(scripted_leader_ttl) <= float(max_cache_age)
    )


def _resolve_ttl_contract(
    leader_actor: Optional[LeaderActor],
    leader_kind: str,
    max_cache_age: Optional[int],
    min_adaptive_ttl: Optional[float],
    scripted_leader_ttl: Optional[float] = None,
) -> Tuple[int, float, float]:
    if max_cache_age is not None and not _is_strict_int(max_cache_age):
        raise ValueError(f"max_cache_age must be an int, got {max_cache_age!r}")
    if min_adaptive_ttl is not None and not _is_finite_real(min_adaptive_ttl):
        raise ValueError(f"min_adaptive_ttl must be a finite real, got {min_adaptive_ttl!r}")
    if scripted_leader_ttl is not None and not _is_finite_real(scripted_leader_ttl):
        raise ValueError(f"scripted_leader_ttl must be a finite real, got {scripted_leader_ttl!r}")

    if leader_kind == "learned" and leader_actor is not None:
        l_max = int(leader_actor._max_cache_age.item())
        l_min = _unpack_float64_bits(int(leader_actor._min_adaptive_ttl_bits.item()))
        l_sttl = _unpack_float64_bits(int(leader_actor._scripted_leader_ttl_bits.item()))
        if not _valid_ttl_contract(l_max, l_min, l_sttl):
            raise ValueError(f"Invalid leader_actor TTL buffers: max={l_max!r}, min={l_min!r}, scripted={l_sttl!r}")
        if max_cache_age is not None and max_cache_age != l_max:
            raise CheckpointSchemaMismatchError(
                f"leader_actor max_cache_age ({l_max}) conflicts with explicit max_cache_age ({max_cache_age})"
            )
        if min_adaptive_ttl is not None and float(min_adaptive_ttl) != l_min:
            raise CheckpointSchemaMismatchError(
                f"leader_actor min_adaptive_ttl ({l_min!r}) conflicts with explicit min_adaptive_ttl ({min_adaptive_ttl!r})"
            )
        if scripted_leader_ttl is not None and float(scripted_leader_ttl) != l_sttl:
            raise CheckpointSchemaMismatchError(
                f"leader_actor scripted_leader_ttl ({l_sttl!r}) conflicts with explicit scripted_leader_ttl ({scripted_leader_ttl!r})"
            )
        return int(l_max), float(l_min), float(l_sttl)

    eff_max = BattleConfig.max_cache_age if max_cache_age is None else max_cache_age
    eff_min = BattleConfig.min_adaptive_ttl if min_adaptive_ttl is None else float(min_adaptive_ttl)
    eff_scripted = (
        min(float(BattleConfig.scripted_leader_ttl), float(eff_max))
        if scripted_leader_ttl is None
        else float(scripted_leader_ttl)
    )
    if not _valid_ttl_contract(eff_max, eff_min, eff_scripted):
        raise ValueError(
            f"Invalid TTL contract: max_cache_age={eff_max!r}, "
            f"min_adaptive_ttl={eff_min!r}, scripted_leader_ttl={eff_scripted!r}"
        )
    return int(eff_max), float(eff_min), float(eff_scripted)


def _validate_actor_state_dicts_zero_rng(
    f_state: dict,
    l_state: Optional[dict],
    *,
    hidden_dim: int,
    num_heads: int,
    leader_kind: str,
    max_cache_age: int = BattleConfig.max_cache_age,
    min_adaptive_ttl: float = BattleConfig.min_adaptive_ttl,
    scripted_leader_ttl: Optional[float] = None,
):
    """Strictly validate in-memory actor state_dicts (buffers, shapes, finiteness) with ZERO CPU RNG or torch.load."""
    if not _valid_arch_dims(hidden_dim, num_heads):
        raise ValueError(f"Invalid checkpoint architecture dims: hidden_dim={hidden_dim!r}, num_heads={num_heads!r}")
    eff_sttl = (
        min(float(BattleConfig.scripted_leader_ttl), float(max_cache_age))
        if (scripted_leader_ttl is None and _is_strict_int(max_cache_age) and max_cache_age >= 1)
        else scripted_leader_ttl
    )
    if not _valid_ttl_contract(max_cache_age, min_adaptive_ttl, eff_sttl):
        raise ValueError(
            f"Invalid checkpoint TTL contract: max_cache_age={max_cache_age!r}, "
            f"min_adaptive_ttl={min_adaptive_ttl!r}, scripted_leader_ttl={scripted_leader_ttl!r}"
        )
    _validate_actor_buffers(
        f_state,
        l_state,
        leader_kind=leader_kind,
        num_heads=int(num_heads),
        max_cache_age=int(max_cache_age),
        min_adaptive_ttl=float(min_adaptive_ttl),
        scripted_leader_ttl=float(eff_sttl),
    )
    with torch.device("meta"):
        tmp_f = FollowerHybridActor(hidden_dim=hidden_dim, num_heads=num_heads, init_weights=False)
        tmp_l = (
            LeaderActor(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                max_cache_age=int(max_cache_age),
                min_adaptive_ttl=float(min_adaptive_ttl),
                scripted_leader_ttl=float(eff_sttl),
                init_weights=False,
            )
            if leader_kind == "learned"
            else None
        )
    # Thread-local FP32 probe cast (never mutates process-global torch.set_default_dtype!)
    f_probe = tmp_f.to_empty(device="cpu").to(dtype=torch.float32)
    l_probe = tmp_l.to_empty(device="cpu").to(dtype=torch.float32) if tmp_l is not None else None
    # P1-2: Precheck BOTH state_dicts completely BEFORE calling load_state_dict on EITHER probe
    # (so e.g. a NaN leader weight causes ZERO follower load_state_dict calls!)
    if not _state_dict_precheck(f_state, f_probe):
        raise ValueError("Checkpoint follower weights failed strict validation (missing/shape/non-finite)")
    if l_probe is not None and not _state_dict_precheck(l_state, l_probe):
        raise ValueError("Checkpoint leader weights failed strict validation (missing/shape/non-finite)")
    f_status = _module_weights_load_status(f_state, f_probe)
    if f_status == "fp32_overflow":
        raise CheckpointSchemaMismatchError(
            "Checkpoint follower weights contain finite high-precision values outside float32 range"
        )
    if f_status != "ok":
        raise ValueError("Checkpoint follower weights failed strict validation (missing/shape/non-finite)")
    if l_probe is not None:
        l_status = _module_weights_load_status(l_state, l_probe)
        if l_status == "fp32_overflow":
            raise CheckpointSchemaMismatchError(
                "Checkpoint leader weights contain finite high-precision values outside float32 range"
            )
        if l_status != "ok":
            raise ValueError("Checkpoint leader weights failed strict validation (missing/shape/non-finite)")


def _validate_checkpoint_payload_bytes(
    raw_bytes: bytes,
    *,
    expected_max_cache_age: Optional[int] = None,
    expected_min_adaptive_ttl: Optional[float] = None,
    expected_scripted_leader_ttl: Optional[float] = None,
) -> dict:
    """Strictly validate exact serialized checkpoint bytes with zero CPU RNG side-effects.

    Verifies schema, buffers, full TTL 3-tuple contract, architecture dimensions, strict
    state_dict loadability, and finiteness of ALL floating/complex parameters in both actors.
    """
    ckpt = _read_team_checkpoint(
        io.BytesIO(raw_bytes),
        map_location="cpu",
        expected_max_cache_age=expected_max_cache_age,
        expected_min_adaptive_ttl=expected_min_adaptive_ttl,
        expected_scripted_leader_ttl=expected_scripted_leader_ttl,
    )
    _validate_actor_state_dicts_zero_rng(
        ckpt.get("follower"),
        ckpt.get("leader"),
        hidden_dim=ckpt.get("hidden_dim"),
        num_heads=ckpt.get("num_heads"),
        leader_kind=str(ckpt["leader_kind"]),
        max_cache_age=int(ckpt["max_cache_age"]),
        min_adaptive_ttl=float(ckpt["min_adaptive_ttl"]),
        scripted_leader_ttl=float(ckpt["scripted_leader_ttl"]),
    )
    return ckpt


def _weights_digest_sha256(follower_state: dict, leader_state: Optional[dict], leader_kind: str) -> str:
    """Deterministic SHA256 digest strictly over actor weights & leader_kind (independent of metrics/timestamps)."""
    h = hashlib.sha256()
    h.update(f"leader_kind={leader_kind}\n".encode("utf-8"))
    for prefix, st_dict in (("f", follower_state), ("l", leader_state if leader_kind == "learned" else None)):
        if st_dict is None:
            continue
        for k in sorted(st_dict.keys()):
            t = st_dict[k].detach().cpu().contiguous()
            h.update(f"{prefix}:{k}:{t.dtype}:{tuple(t.shape)}\n".encode("utf-8"))
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _atomic_save_payload(path_str: str, payload: dict):
    raw_bytes, _, _ = _serialize_and_validate_checkpoint_payload(payload)
    _atomic_save_bytes(path_str, raw_bytes)


def _checkpoint_schema(
    follower_actor: FollowerHybridActor,
    leader_kind: str,
    *,
    leader_actor: Optional[LeaderActor] = None,
    max_cache_age: Optional[int] = None,
    min_adaptive_ttl: Optional[float] = None,
    scripted_leader_ttl: Optional[float] = None,
) -> dict:
    eff_max, eff_min, eff_scripted = _resolve_ttl_contract(
        leader_actor, leader_kind, max_cache_age, min_adaptive_ttl, scripted_leader_ttl
    )
    return {
        "algorithm": "TEAM_MAPPO",
        "obs_version": int(OBS_VERSION),
        "obs_layout": str(OBS_LAYOUT),
        "hidden_dim": int(follower_actor.hidden_dim),
        "num_heads": int(follower_actor.num_heads),
        "k_ctx_allies": int(K_CTX_ALLIES),
        "k_ctx_enemies": int(K_CTX_ENEMIES),
        "k_skill_cands": int(K_SKILL_CANDS),
        "entity_feat_dim": int(ENTITY_FEAT_DIM),
        "leader_self_dim": int(LEADER_SELF_DIM),
        "leader_entity_feat_dim": int(LEADER_ENTITY_FEAT_DIM),
        "leader_squad_feat_dim": int(LEADER_SQUAD_FEAT_DIM),
        "max_vantage_points": int(MAX_VANTAGE_POINTS),
        "max_cache_age": int(eff_max),
        "min_adaptive_ttl": float(eff_min),
        "scripted_leader_ttl": float(eff_scripted),
        "leader_kind": str(leader_kind),
    }


def _check_scalar_int64_buffer(state: dict, key: str, expected: int, owner: str):
    v = state.get(key)
    if (
        not isinstance(v, torch.Tensor)
        or v.is_meta
        or v.layout != torch.strided
        or v.shape != ()
        or v.dtype != torch.int64
        or v.item() != int(expected)
    ):
        raise ValueError(f"Invalid {owner} buffer {key}: expected {expected}")


def _check_obs_version_buffer_mismatch(state: dict, owner: str):
    """Classify valid legacy int64 `_obs_version != OBS_VERSION` as CheckpointSchemaMismatchError BEFORE new-buffer checks."""
    v = state.get("_obs_version")
    if (
        isinstance(v, torch.Tensor)
        and not v.is_meta
        and v.layout == torch.strided
        and v.shape == ()
        and v.dtype == torch.int64
    ):
        ver = int(v.item())
        if ver > 0 and ver != int(OBS_VERSION):
            raise CheckpointSchemaMismatchError(
                f"Incompatible {owner} _obs_version buffer {ver} (expected {OBS_VERSION})"
            )


def _validate_actor_buffers(
    follower_state: dict,
    leader_state: Optional[dict] = None,
    *,
    leader_kind: str = "scripted",
    num_heads: Optional[int] = None,
    max_cache_age: Optional[int] = None,
    min_adaptive_ttl: Optional[float] = None,
    scripted_leader_ttl: Optional[float] = None,
):
    if num_heads is not None and (not _is_strict_int(num_heads) or num_heads <= 0):
        raise ValueError(f"num_heads must be a positive int, got {num_heads!r}")
    if max_cache_age is not None and not _is_strict_int(max_cache_age):
        raise ValueError(f"max_cache_age must be an int, got {max_cache_age!r}")
    if min_adaptive_ttl is not None and not _is_finite_real(min_adaptive_ttl):
        raise ValueError(f"min_adaptive_ttl must be a finite real, got {min_adaptive_ttl!r}")
    if scripted_leader_ttl is not None and not _is_finite_real(scripted_leader_ttl):
        raise ValueError(f"scripted_leader_ttl must be a finite real, got {scripted_leader_ttl!r}")
    if not isinstance(follower_state, dict):
        raise ValueError("Missing follower state_dict")
    _check_obs_version_buffer_mismatch(follower_state, "follower")
    _check_scalar_int64_buffer(follower_state, "_obs_version", OBS_VERSION, "follower")
    _check_scalar_int64_buffer(follower_state, "_k_skill", K_SKILL_CANDS, "follower")
    _check_scalar_int64_buffer(follower_state, "_entity_feat_dim", ENTITY_FEAT_DIM, "follower")
    _check_scalar_int64_buffer(follower_state, "_follower_self_dim", FOLLOWER_SELF_DIM, "follower")
    if num_heads is not None:
        _check_scalar_int64_buffer(follower_state, "_num_heads", int(num_heads), "follower")
    else:
        f_nh = follower_state.get("_num_heads")
        if (
            not isinstance(f_nh, torch.Tensor)
            or f_nh.is_meta
            or f_nh.layout != torch.strided
            or f_nh.shape != ()
            or f_nh.dtype != torch.int64
            or int(f_nh.item()) <= 0
        ):
            raise ValueError("Invalid follower buffer _num_heads")
    if leader_kind == "learned":
        if not isinstance(leader_state, dict):
            raise ValueError("Missing leader state_dict for leader_kind='learned'")
        _check_obs_version_buffer_mismatch(leader_state, "leader")
        _check_scalar_int64_buffer(leader_state, "_obs_version", OBS_VERSION, "leader")
        _check_scalar_int64_buffer(leader_state, "_max_vp", MAX_VANTAGE_POINTS, "leader")
        _check_scalar_int64_buffer(leader_state, "_leader_self_dim", LEADER_SELF_DIM, "leader")
        _check_scalar_int64_buffer(leader_state, "_leader_entity_dim", LEADER_ENTITY_FEAT_DIM, "leader")
        _check_scalar_int64_buffer(leader_state, "_leader_squad_dim", LEADER_SQUAD_FEAT_DIM, "leader")
        exp_nh = int(num_heads) if num_heads is not None else int(follower_state["_num_heads"].item())
        _check_scalar_int64_buffer(leader_state, "_num_heads", exp_nh, "leader")
        v_max = leader_state.get("_max_cache_age")
        v_min_bits = leader_state.get("_min_adaptive_ttl_bits")
        v_sttl_bits = leader_state.get("_scripted_leader_ttl_bits")
        if "_scripted_leader_ttl_bits" not in leader_state:
            # Valid pre-_scripted_leader_ttl_bits checkpoints carried scripted_leader_ttl
            # in header only; classify as schema mismatch rather than file corruption so existing
            # canonical files are NEVER silently overwritten when allow_schema_upgrade=False!
            if (
                isinstance(v_max, torch.Tensor)
                and not v_max.is_meta
                and v_max.layout == torch.strided
                and v_max.shape == ()
                and v_max.dtype == torch.int64
                and isinstance(v_min_bits, torch.Tensor)
                and not v_min_bits.is_meta
                and v_min_bits.layout == torch.strided
                and v_min_bits.shape == ()
                and v_min_bits.dtype == torch.int64
                and _valid_ttl_contract(int(v_max.item()), _unpack_float64_bits(int(v_min_bits.item())))
            ):
                raise CheckpointSchemaMismatchError(
                    "Legacy leader state_dict is missing _scripted_leader_ttl_bits buffer"
                )
        for b_name, b_val in (
            ("_max_cache_age", v_max),
            ("_min_adaptive_ttl_bits", v_min_bits),
            ("_scripted_leader_ttl_bits", v_sttl_bits),
        ):
            if (
                not isinstance(b_val, torch.Tensor)
                or b_val.is_meta
                or b_val.layout != torch.strided
                or b_val.shape != ()
                or b_val.dtype != torch.int64
            ):
                raise ValueError(f"Invalid leader buffer {b_name}")
        buf_max = int(v_max.item())
        buf_min = _unpack_float64_bits(int(v_min_bits.item()))
        buf_sttl = _unpack_float64_bits(int(v_sttl_bits.item()))
        if not _valid_ttl_contract(buf_max, buf_min, buf_sttl):
            raise ValueError(
                f"Invalid leader TTL buffers: max_cache_age={buf_max!r}, "
                f"min_adaptive_ttl={buf_min!r}, scripted_leader_ttl={buf_sttl!r}"
            )
        if max_cache_age is not None and buf_max != max_cache_age:
            raise CheckpointSchemaMismatchError(
                f"Leader buffer _max_cache_age ({buf_max}) != expected ({max_cache_age})"
            )
        if min_adaptive_ttl is not None and int(v_min_bits.item()) != _pack_float64_bits(float(min_adaptive_ttl)):
            raise CheckpointSchemaMismatchError(
                f"Leader buffer _min_adaptive_ttl_bits ({buf_min!r}) != expected ({min_adaptive_ttl!r})"
            )
        if scripted_leader_ttl is not None and int(v_sttl_bits.item()) != _pack_float64_bits(float(scripted_leader_ttl)):
            raise CheckpointSchemaMismatchError(
                f"Leader buffer _scripted_leader_ttl_bits ({buf_sttl!r}) != expected ({scripted_leader_ttl!r})"
            )


def _valid_arch_dims(h: object, nh: object) -> bool:
    return (
        isinstance(h, int) and not isinstance(h, bool) and h > 0 and (h % 2 == 0)
        and isinstance(nh, int) and not isinstance(nh, bool) and nh > 0
        and (h % nh == 0)
    )


def _validate_team_checkpoint_dict(
    ckpt: object,
    *,
    expected_max_cache_age: Optional[int] = None,
    expected_min_adaptive_ttl: Optional[float] = None,
    expected_scripted_leader_ttl: Optional[float] = None,
    source_label: str = "<ckpt>",
) -> dict:
    """Unified no-I/O checkpoint dict schema, TTL 3-tuple, and actor-buffer validator (ZERO RNG side-effect)."""
    if expected_max_cache_age is not None and not _is_strict_int(expected_max_cache_age):
        raise ValueError(f"expected_max_cache_age must be an int, got {expected_max_cache_age!r}")
    if expected_min_adaptive_ttl is not None and not _is_finite_real(expected_min_adaptive_ttl):
        raise ValueError(f"expected_min_adaptive_ttl must be finite real, got {expected_min_adaptive_ttl!r}")
    if expected_scripted_leader_ttl is not None and not _is_finite_real(expected_scripted_leader_ttl):
        raise ValueError(f"expected_scripted_leader_ttl must be finite real, got {expected_scripted_leader_ttl!r}")
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected team checkpoint dictionary: {source_label}")
    if ckpt.get("algorithm") != "TEAM_MAPPO":
        raise ValueError(f"Unsupported checkpoint algorithm {ckpt.get('algorithm')!r}")
    obs_ver = ckpt.get("obs_version")
    if isinstance(obs_ver, bool) or not isinstance(obs_ver, int) or obs_ver <= 0:
        raise ValueError(f"Corrupt obs_version {obs_ver!r}")
    if obs_ver != int(OBS_VERSION):
        raise CheckpointSchemaMismatchError(f"Incompatible obs_version {obs_ver!r} (expected {OBS_VERSION})")
    if ckpt.get("obs_layout") != str(OBS_LAYOUT):
        raise CheckpointSchemaMismatchError(f"Incompatible obs_layout {ckpt.get('obs_layout')!r} (expected {OBS_LAYOUT!r})")
    for k, expected in (
        ("k_ctx_allies", K_CTX_ALLIES),
        ("k_ctx_enemies", K_CTX_ENEMIES),
        ("k_skill_cands", K_SKILL_CANDS),
        ("entity_feat_dim", ENTITY_FEAT_DIM),
        ("leader_self_dim", LEADER_SELF_DIM),
        ("leader_entity_feat_dim", LEADER_ENTITY_FEAT_DIM),
        ("leader_squad_feat_dim", LEADER_SQUAD_FEAT_DIM),
        ("max_vantage_points", MAX_VANTAGE_POINTS),
    ):
        if ckpt.get(k) != int(expected):
            raise CheckpointSchemaMismatchError(f"Incompatible checkpoint {k}: got {ckpt.get(k)!r}, expected {expected}")
    ckpt_max_age = ckpt.get("max_cache_age")
    ckpt_min_ttl = ckpt.get("min_adaptive_ttl")
    ckpt_scripted_ttl = ckpt.get("scripted_leader_ttl")
    if ckpt_scripted_ttl is None or not _valid_ttl_contract(ckpt_max_age, ckpt_min_ttl, ckpt_scripted_ttl):
        raise CheckpointSchemaMismatchError(
            f"Incompatible or invalid checkpoint TTL contract: max_cache_age={ckpt_max_age!r}, "
            f"min_adaptive_ttl={ckpt_min_ttl!r}, scripted_leader_ttl={ckpt_scripted_ttl!r}"
        )
    if expected_max_cache_age is not None and ckpt_max_age != expected_max_cache_age:
        raise CheckpointSchemaMismatchError(
            f"Checkpoint max_cache_age ({ckpt_max_age}) != expected ({expected_max_cache_age})"
        )
    if expected_min_adaptive_ttl is not None and float(ckpt_min_ttl) != float(expected_min_adaptive_ttl):
        raise CheckpointSchemaMismatchError(
            f"Checkpoint min_adaptive_ttl ({ckpt_min_ttl!r}) != expected ({expected_min_adaptive_ttl!r})"
        )
    if expected_scripted_leader_ttl is not None and float(ckpt_scripted_ttl) != float(expected_scripted_leader_ttl):
        raise CheckpointSchemaMismatchError(
            f"Checkpoint scripted_leader_ttl ({ckpt_scripted_ttl!r}) != expected ({expected_scripted_leader_ttl!r})"
        )
    if ckpt.get("leader_kind") not in ("scripted", "learned"):
        raise ValueError(f"Invalid checkpoint leader_kind: {ckpt.get('leader_kind')!r}")
    if "leader_style" not in ckpt:
        raise ValueError(f"Checkpoint missing required metadata key 'leader_style': {source_label}")
    if ckpt.get("leader_style") not in ("balanced", "aggressive", "defensive"):
        raise ValueError(f"Invalid checkpoint leader_style: {ckpt.get('leader_style')!r}")
    ckpt_nh = ckpt.get("num_heads")
    if not _valid_arch_dims(ckpt.get("hidden_dim"), ckpt_nh):
        raise ValueError(
            f"Invalid checkpoint architecture dims: hidden_dim={ckpt.get('hidden_dim')!r}, num_heads={ckpt_nh!r}"
        )
    _validate_actor_buffers(
        ckpt.get("follower"),
        ckpt.get("leader"),
        leader_kind=str(ckpt.get("leader_kind")),
        num_heads=int(ckpt_nh),
        max_cache_age=int(ckpt_max_age),
        min_adaptive_ttl=float(ckpt_min_ttl),
        scripted_leader_ttl=float(ckpt_scripted_ttl),
    )
    return ckpt


def _read_team_checkpoint(
    path_or_buf,
    *,
    map_location="cpu",
    expected_max_cache_age: Optional[int] = None,
    expected_min_adaptive_ttl: Optional[float] = None,
    expected_scripted_leader_ttl: Optional[float] = None,
) -> dict:
    ckpt = torch.load(path_or_buf, map_location=map_location, weights_only=True)
    return _validate_team_checkpoint_dict(
        ckpt,
        expected_max_cache_age=expected_max_cache_age,
        expected_min_adaptive_ttl=expected_min_adaptive_ttl,
        expected_scripted_leader_ttl=expected_scripted_leader_ttl,
        source_label=str(path_or_buf),
    )


def _valid_rate_01(val: object) -> bool:
    return (
        not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, float, np.number))
        and math.isfinite(float(val))
        and 0.0 <= float(val) <= 1.0
    )


def save_canonical_team_checkpoint(
    path: str,
    follower_actor: FollowerHybridActor,
    *,
    leader_actor: Optional[LeaderActor] = None,
    leader_kind: str = "scripted",
    leader_style: str = "balanced",
    score: float,
    eval_signature: str,
    base_protocol_signature: str = "",
    metrics: Optional[dict] = None,
    anchor_win_rate: Optional[float] = None,
    min_anchor_floor: Optional[float] = None,
    allow_eval_signature_replace: bool = False,
    allow_schema_upgrade: bool = False,
    max_cache_age: Optional[int] = None,
    min_adaptive_ttl: Optional[float] = None,
    scripted_leader_ttl: Optional[float] = None,
) -> dict:
    """Atomically maintain single canonical best joint team checkpoint in repo."""
    if leader_kind not in ("scripted", "learned"):
        raise ValueError(f"leader_kind must be 'scripted' or 'learned', got {leader_kind!r}")
    if leader_style not in ("balanced", "aggressive", "defensive"):
        raise ValueError(f"leader_style must be balanced/aggressive/defensive, got {leader_style!r}")
    if leader_kind == "learned" and leader_actor is None:
        raise ValueError("leader_actor must be provided when leader_kind='learned'")
    if leader_kind == "learned" and leader_actor is not None:
        if int(leader_actor.hidden_dim) != int(follower_actor.hidden_dim):
            raise ValueError(
                f"leader_actor.hidden_dim ({leader_actor.hidden_dim}) must match "
                f"follower_actor.hidden_dim ({follower_actor.hidden_dim})"
            )
        if int(leader_actor.num_heads) != int(follower_actor.num_heads):
            raise ValueError(
                f"leader_actor.num_heads ({leader_actor.num_heads}) must match "
                f"follower_actor.num_heads ({follower_actor.num_heads})"
            )
    if not _valid_arch_dims(follower_actor.hidden_dim, follower_actor.num_heads):
        raise ValueError(
            f"Invalid follower_actor dims: hidden_dim={follower_actor.hidden_dim}, num_heads={follower_actor.num_heads}"
        )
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
    if isinstance(score, (bool, np.bool_)) or not isinstance(score, (int, float, np.number)) or not math.isfinite(float(score)):
        raise ValueError(f"score must be a finite number, got {score!r}")

    score_val = float(score)
    cur_sig = "" if eval_signature is None else str(eval_signature)
    path_str = str(path)

    # Strictly validate candidate weights in-memory (finite params + zero-RNG two-actor load) BEFORE qualification/lock!
    _validate_actor_state_dicts_zero_rng(
        f_state_cpu,
        l_state_cpu,
        hidden_dim=int(follower_actor.hidden_dim),
        num_heads=int(follower_actor.num_heads),
        leader_kind=leader_kind,
        max_cache_age=eff_max_age,
        min_adaptive_ttl=eff_min_ttl,
        scripted_leader_ttl=eff_scripted_ttl,
    )

    # Unified qualification gate when min_anchor_floor is specified (rejects NaN / out-of-range / below-floor with ZERO writes!)
    if min_anchor_floor is not None:
        if not _valid_rate_01(min_anchor_floor):
            raise ValueError(f"min_anchor_floor must be finite in [0, 1], got {min_anchor_floor!r}")
        if not (_valid_rate_01(anchor_win_rate) and float(anchor_win_rate) >= float(min_anchor_floor)):
            return {
                "updated": False,
                "reason": "anchor_floor_failed",
                "path": path_str,
                "new_score": score_val,
                "previous_score": None,
                "cand_anchor_win_rate": None if anchor_win_rate is None else float(anchor_win_rate),
                "min_anchor_floor": float(min_anchor_floor),
            }

    expected_schema = _checkpoint_schema(
        follower_actor,
        leader_kind,
        leader_actor=leader_actor,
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
        **expected_schema,
        "leader_style": str(leader_style),
        "follower": f_state_cpu,
        "leader": l_state_cpu,
        "canonical_score": score_val,
        "eval_signature": cur_sig,
        "base_protocol_signature": str(base_protocol_signature),
        "canonical_metrics": clean_metrics,
    }
    previous_score = None
    reason = "created"

    with _canonical_file_lock(path_str):
        try:
            os.stat(path_str)
            file_exists = True
        except FileNotFoundError:
            file_exists = False

        if file_exists:
            existing = None
            try:
                existing = _read_team_checkpoint(path_str, map_location="cpu")
            except _OOM_TYPES:
                raise
            except CheckpointSchemaMismatchError:
                if not allow_schema_upgrade:
                    return {
                        "updated": False,
                        "reason": "schema_version_mismatch",
                        "path": path_str,
                        "new_score": score_val,
                        "previous_score": None,
                    }
                reason = "schema_upgraded"
            except Exception as first_exc:
                if not _is_corruption_error(first_exc):
                    raise
                raw_bytes = _read_file_bytes_exact(path_str)
                try:
                    existing = _read_team_checkpoint(io.BytesIO(raw_bytes), map_location="cpu")
                except _OOM_TYPES:
                    raise
                except CheckpointSchemaMismatchError:
                    if not allow_schema_upgrade:
                        return {
                            "updated": False,
                            "reason": "schema_version_mismatch",
                            "path": path_str,
                            "new_score": score_val,
                            "previous_score": None,
                        }
                    reason = "schema_upgraded"
                except Exception as second_exc:
                    if not _is_corruption_error(second_exc):
                        raise
                    reason = "schema_changed_or_unreadable"

            if existing is not None:
                # P0-2: Validate existing checkpoint using standard dtype-independent FP32 CPU probes
                # (NEVER validate existing FP32 weights against a candidate's FP16/BF16 template!)
                ex_h = existing.get("hidden_dim")
                ex_nh = existing.get("num_heads")
                actors_ok = False
                existing_schema_mismatch = False
                if _valid_arch_dims(ex_h, ex_nh):
                    try:
                        _validate_actor_state_dicts_zero_rng(
                            existing.get("follower"),
                            existing.get("leader"),
                            hidden_dim=int(ex_h),
                            num_heads=int(ex_nh),
                            leader_kind=str(existing.get("leader_kind")),
                            max_cache_age=int(existing["max_cache_age"]),
                            min_adaptive_ttl=float(existing["min_adaptive_ttl"]),
                            scripted_leader_ttl=float(existing["scripted_leader_ttl"]),
                        )
                        actors_ok = True
                    except _OOM_TYPES:
                        raise
                    except CheckpointSchemaMismatchError:
                        existing_schema_mismatch = True
                        actors_ok = False
                    except (ValueError, TypeError, KeyError):
                        # Only genuine schema/weight validation errors (missing/shape/non-finite) mark actors corrupt;
                        # RuntimeErrors (allocator OOM, backend/device copy faults) MUST ALWAYS propagate!
                        actors_ok = False

                raw_prev = existing.get("canonical_score")
                valid_prev = (
                    not isinstance(raw_prev, (bool, np.bool_))
                    and isinstance(raw_prev, (int, float, np.number))
                    and math.isfinite(float(raw_prev))
                )
                existing_valid = actors_ok and valid_prev
                same_protocol = existing_valid and all(
                    existing.get(k) == expected_schema[k]
                    for k in (
                        "algorithm", "obs_version", "obs_layout",
                        "k_ctx_allies", "k_ctx_enemies", "k_skill_cands",
                        "entity_feat_dim", "leader_self_dim",
                        "leader_entity_feat_dim", "leader_squad_feat_dim",
                        "max_vantage_points",
                        "max_cache_age", "min_adaptive_ttl", "scripted_leader_ttl",
                    )
                )
                if existing_schema_mismatch:
                    if not allow_schema_upgrade:
                        return {
                            "updated": False,
                            "reason": "schema_version_mismatch",
                            "path": path_str,
                            "new_score": score_val,
                            "previous_score": float(raw_prev) if valid_prev else None,
                        }
                    reason = "schema_upgraded"
                elif existing_valid and not same_protocol:
                    # P0-2: Valid checkpoint with a differing TTL/protocol contract must NEVER be treated as corrupt!
                    if not allow_schema_upgrade:
                        return {
                            "updated": False,
                            "reason": "schema_version_mismatch",
                            "path": path_str,
                            "new_score": score_val,
                            "previous_score": float(raw_prev),
                        }
                    reason = "schema_upgraded"
                elif same_protocol:
                    previous_score = float(raw_prev)
                    prev_sig = "" if existing.get("eval_signature") is None else str(existing.get("eval_signature"))
                    if cur_sig != prev_sig and not allow_eval_signature_replace:
                        return {
                            "updated": False,
                            "reason": "eval_signature_mismatch",
                            "path": path_str,
                            "new_score": score_val,
                            "previous_score": previous_score,
                        }
                    if score_val <= previous_score:
                        return {
                            "updated": False,
                            "reason": "existing_better_or_equal",
                            "path": path_str,
                            "new_score": score_val,
                            "previous_score": previous_score,
                        }
                    reason = "improved"
                else:
                    reason = "schema_changed_or_unreadable"

        cand_bytes, cand_sha256, _ = _serialize_and_validate_checkpoint_payload(payload)
        _atomic_save_bytes(path_str, cand_bytes)
        return {
            "updated": True,
            "reason": reason,
            "path": path_str,
            "new_score": score_val,
            "previous_score": previous_score,
            "published_sha256": cand_sha256,
        }


def save_stage_checkpoint(
    path: str,
    follower_actor: FollowerHybridActor,
    *,
    leader_actor: Optional[LeaderActor] = None,
    leader_kind: str = "scripted",
    leader_style: str = "balanced",
    score: float,
    eval_signature: str,
    base_protocol_signature: str = "",
    metrics: Optional[dict] = None,
    max_cache_age: Optional[int] = None,
    min_adaptive_ttl: Optional[float] = None,
    scripted_leader_ttl: Optional[float] = None,
) -> dict:
    """Unconditionally and atomically save an end-of-stage snapshot (never retains stale prior files)."""
    if leader_kind not in ("scripted", "learned"):
        raise ValueError(f"leader_kind must be 'scripted' or 'learned', got {leader_kind!r}")
    if leader_style not in ("balanced", "aggressive", "defensive"):
        raise ValueError(f"leader_style must be balanced/aggressive/defensive, got {leader_style!r}")
    if leader_kind == "learned" and leader_actor is None:
        raise ValueError("leader_actor must be provided when leader_kind='learned'")
    if leader_kind == "learned" and leader_actor is not None:
        if int(leader_actor.hidden_dim) != int(follower_actor.hidden_dim):
            raise ValueError(
                f"leader_actor.hidden_dim ({leader_actor.hidden_dim}) must match "
                f"follower_actor.hidden_dim ({follower_actor.hidden_dim})"
            )
        if int(leader_actor.num_heads) != int(follower_actor.num_heads):
            raise ValueError(
                f"leader_actor.num_heads ({leader_actor.num_heads}) must match "
                f"follower_actor.num_heads ({follower_actor.num_heads})"
            )
    if not _valid_arch_dims(follower_actor.hidden_dim, follower_actor.num_heads):
        raise ValueError(
            f"Invalid follower_actor dims: hidden_dim={follower_actor.hidden_dim}, num_heads={follower_actor.num_heads}"
        )
    eff_max_age, eff_min_ttl, eff_scripted_ttl = _resolve_ttl_contract(
        leader_actor, leader_kind, max_cache_age, min_adaptive_ttl, scripted_leader_ttl
    )
    f_state_cpu = {k: v.detach().cpu() for k, v in follower_actor.state_dict().items()}
    l_state_cpu = (
        {k: v.detach().cpu() for k, v in leader_actor.state_dict().items()}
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
    if isinstance(score, (bool, np.bool_)) or not isinstance(score, (int, float, np.number)) or not math.isfinite(float(score)):
        raise ValueError(f"score must be a finite number, got {score!r}")

    clean_metrics = {}
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            coerced = _to_builtin_primitive(v)
            if coerced is not None or v is None:
                clean_metrics[str(k)] = coerced

    path_str = str(path)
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
        "eval_signature": "" if eval_signature is None else str(eval_signature),
        "base_protocol_signature": "" if base_protocol_signature is None else str(base_protocol_signature),
        "canonical_metrics": clean_metrics,
    }
    with _canonical_file_lock(path_str):
        _atomic_save_payload(path_str, payload)
    return {
        "updated": True,
        "reason": "stage_snapshot",
        "path": path_str,
        "score": float(score),
        "leader_kind": leader_kind,
    }


def _materialize_ckpt_policy_zero_rng(
    ckpt: dict,
    *,
    device: torch.device,
    ideal_broadcast: bool,
    arena_half: float,
    policy_id: str,
    expected_max_cache_age: Optional[int] = None,
    expected_min_adaptive_ttl: Optional[float] = None,
    expected_scripted_leader_ttl: Optional[float] = None,
    scripted_leader_ttl: Optional[float] = None,
    _skip_actor_validation: bool = False,
):
    """Instantiate a JointTeamPolicy from an already-validated checkpoint dict with ZERO CPU RNG mutation."""
    from .scripted import ScriptedLeaderPolicy
    from .self_play import JointTeamPolicy

    if (
        expected_scripted_leader_ttl is not None
        and scripted_leader_ttl is not None
        and (
            not _is_finite_real(expected_scripted_leader_ttl)
            or not _is_finite_real(scripted_leader_ttl)
            or float(expected_scripted_leader_ttl) != float(scripted_leader_ttl)
        )
    ):
        raise CheckpointSchemaMismatchError(
            f"Conflicting scripted_leader_ttl arguments: expected={expected_scripted_leader_ttl!r} vs alias={scripted_leader_ttl!r}"
        )
    eff_exp_scripted = (
        expected_scripted_leader_ttl if expected_scripted_leader_ttl is not None else scripted_leader_ttl
    )
    _validate_team_checkpoint_dict(
        ckpt,
        expected_max_cache_age=expected_max_cache_age,
        expected_min_adaptive_ttl=expected_min_adaptive_ttl,
        expected_scripted_leader_ttl=eff_exp_scripted,
        source_label=str(policy_id),
    )

    h = ckpt.get("hidden_dim")
    nh = ckpt.get("num_heads")
    l_kind = str(ckpt["leader_kind"])
    l_style = str(ckpt["leader_style"])
    ckpt_max_age = int(ckpt["max_cache_age"])
    ckpt_min_ttl = float(ckpt["min_adaptive_ttl"])
    ckpt_scripted_ttl = float(ckpt["scripted_leader_ttl"])

    # P1-2: Validate BOTH actors in full BEFORE allocating/loading either returned actor!
    if not _skip_actor_validation:
        _validate_actor_state_dicts_zero_rng(
            ckpt.get("follower"),
            ckpt.get("leader"),
            hidden_dim=h,
            num_heads=nh,
            leader_kind=l_kind,
            max_cache_age=ckpt_max_age,
            min_adaptive_ttl=ckpt_min_ttl,
            scripted_leader_ttl=ckpt_scripted_ttl,
        )

    with torch.device("meta"):
        tmp_f = FollowerHybridActor(hidden_dim=int(h), num_heads=int(nh), init_weights=False)
    f_actor = tmp_f.to_empty(device="cpu").to(dtype=torch.float32)
    f_actor.load_state_dict(ckpt["follower"], strict=True)
    f_actor = f_actor.to(device)
    f_actor.eval()

    l_actor = None
    s_leader = None
    if l_kind == "learned":
        with torch.device("meta"):
            tmp_l = LeaderActor(
                hidden_dim=int(h),
                num_heads=int(nh),
                max_cache_age=ckpt_max_age,
                min_adaptive_ttl=ckpt_min_ttl,
                scripted_leader_ttl=ckpt_scripted_ttl,
                init_weights=False,
            )
        l_actor = tmp_l.to_empty(device="cpu").to(dtype=torch.float32)
        l_actor.load_state_dict(ckpt["leader"], strict=True)
        l_actor = l_actor.to(device)
        l_actor.eval()
    else:
        s_leader = ScriptedLeaderPolicy(
            l_style,
            arena_half=arena_half,
            max_cache_age=ckpt_max_age,
            scripted_leader_ttl=ckpt_scripted_ttl,
        )

    return JointTeamPolicy(
        policy_id=policy_id,
        leader_kind=l_kind,
        follower_kind="learned",
        leader_actor=l_actor,
        follower_actor=f_actor,
        scripted_leader=s_leader,
        ideal_broadcast=ideal_broadcast,
    )


@torch.no_grad()
def promote_canonical_via_h2h(
    path: str,
    follower_actor: FollowerHybridActor,
    *,
    leader_actor: Optional[LeaderActor] = None,
    leader_kind: str = "learned",
    leader_style: str = "balanced",
    cfg: BattleConfig,
    scales: Tuple[int, ...] = (6, 10),
    games_per_anchor: int = 8,
    h2h_games_per_scale: int = 16,
    seed: int = 2000,
    device: torch.device | str = "cpu",
    score: float,
    eval_signature: str,
    base_protocol_signature: str = "",
    metrics: Optional[dict] = None,
    min_anchor_floor: float = 0.75,
    max_anchor_drop: float = 0.05,
    allow_schema_upgrade: bool = False,
    allow_protocol_migration: bool = False,
    max_cas_retries: int = 3,
) -> dict:
    """Atomically promote a frozen candidate to canonical `path` via Compare-And-Swap (CAS) paired H2H.

    Prevents:
    - Evaluated-vs-published weight drift (freezes & strictly validates immutable candidate payload FIRST;
      all anchor checks, H2H games, CAS retries, and final disk writes use ONLY that frozen payload).
    - TOCTOU concurrent overwrite (re-verifies incumbent file SHA256 under lock before commit; retries if changed).
    - Non-reentrant lock deadlock (never nests `_canonical_file_lock`).
    - Cross-schema / base-protocol overwrite (recomputes base_protocol_signature from actual `cfg/scales/seed`,
      protects v2/v3 baselines unless `allow_schema_upgrade=True`, and rejects base-protocol drift unless
      `allow_protocol_migration=True`).
    - Catastrophic forgetting (enforces `cand_anchor >= min_anchor_floor` on EVERY publish path including
      created/upgraded/recovered, and strict AND `cand_anchor >= inc_anchor - max_anchor_drop` on H2H).
    """
    from .self_play import (
        compute_base_protocol_signature,
        evaluate_canonical_team_score,
        evaluate_matchup,
    )

    if leader_kind not in ("scripted", "learned"):
        raise ValueError(f"leader_kind must be 'scripted' or 'learned', got {leader_kind!r}")
    if leader_style not in ("balanced", "aggressive", "defensive"):
        raise ValueError(f"leader_style must be balanced/aggressive/defensive, got {leader_style!r}")
    if leader_kind == "learned" and leader_actor is None:
        raise ValueError("leader_actor must be provided when leader_kind='learned'")
    if not _valid_arch_dims(follower_actor.hidden_dim, follower_actor.num_heads):
        raise ValueError("Invalid follower_actor dimensions")
    if leader_kind == "learned":
        if int(leader_actor.hidden_dim) != int(follower_actor.hidden_dim):
            raise ValueError("leader_actor.hidden_dim must match follower_actor.hidden_dim")
        if int(leader_actor.num_heads) != int(follower_actor.num_heads):
            raise ValueError("leader_actor.num_heads must match follower_actor.num_heads")
    norm_scales = normalize_scenario_specs(scales, base_cfg=cfg)
    if isinstance(games_per_anchor, (bool, np.bool_)) or int(games_per_anchor) < 2 or (int(games_per_anchor) % 2 != 0):
        raise ValueError(f"games_per_anchor must be an even integer >= 2, got {games_per_anchor!r}")
    if h2h_games_per_scale < 2 or (h2h_games_per_scale % 2 != 0):
        raise ValueError(f"h2h_games_per_scale must be an even integer >= 2, got {h2h_games_per_scale}")
    if not _valid_rate_01(min_anchor_floor):
        raise ValueError(f"min_anchor_floor must be finite in [0, 1], got {min_anchor_floor!r}")
    if isinstance(max_anchor_drop, (bool, np.bool_)) or not isinstance(max_anchor_drop, (int, float, np.number)) or not math.isfinite(float(max_anchor_drop)) or float(max_anchor_drop) < 0.0:
        raise ValueError(f"max_anchor_drop must be finite and >= 0, got {max_anchor_drop!r}")
    if isinstance(score, (bool, np.bool_)) or not isinstance(score, (int, float, np.number)) or not math.isfinite(float(score)):
        raise ValueError(f"score must be finite, got {score!r}")

    expected_base_sig = compute_base_protocol_signature(
        cfg, scales=norm_scales, games_per_anchor=int(games_per_anchor), seed=int(seed)
    )
    if base_protocol_signature and str(base_protocol_signature) != expected_base_sig:
        raise ValueError(
            f"Candidate base_protocol_signature ({base_protocol_signature!r}) does not match "
            f"recomputed protocol signature ({expected_base_sig!r})"
        )

    # 1) Freeze immutable candidate weights & validate full serialized payload (finite params + zero-RNG!) BEFORE ANY eval or I/O
    eff_max_age, eff_min_ttl, eff_scripted_ttl = _resolve_ttl_contract(
        leader_actor, leader_kind, cfg.max_cache_age, cfg.min_adaptive_ttl, cfg.scripted_leader_ttl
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
    cand_weights_sha = _weights_digest_sha256(f_state_cpu, l_state_cpu, leader_kind)

    dev = torch.device(device)
    path_str = str(path)
    expected_schema = _checkpoint_schema(
        follower_actor,
        leader_kind,
        leader_actor=leader_actor,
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
    clean_metrics["candidate_weights_sha256"] = cand_weights_sha

    def _build_validated_bytes(extra_metrics: Optional[dict] = None) -> Tuple[bytes, str, dict]:
        merged = dict(clean_metrics)
        if extra_metrics:
            for ek, ev in extra_metrics.items():
                coerced = _to_builtin_primitive(ev)
                if coerced is not None or ev is None:
                    merged[str(ek)] = coerced
        payload = {
            **expected_schema,
            "leader_style": str(leader_style),
            "follower": f_state_cpu,
            "leader": l_state_cpu,
            "canonical_score": float(score),
            "eval_signature": str(eval_signature),
            "base_protocol_signature": expected_base_sig,
            "canonical_metrics": merged,
        }
        return _serialize_and_validate_checkpoint_payload(payload)

    # Validate candidate payload immediately (rejects NaN/Inf/corrupt BEFORE any eval or disk write!)
    _, _, frozen_cand_ckpt = _build_validated_bytes({"promotion_mode": "staged"})

    # Materialize candidate policy strictly from the FROZEN validated checkpoint dict (zero RNG, immune to caller mutation!)
    cand_policy = _materialize_ckpt_policy_zero_rng(
        frozen_cand_ckpt,
        device=dev,
        ideal_broadcast=cfg.ideal_broadcast,
        arena_half=cfg.arena_half,
        policy_id=f"h2h_candidate_{cand_weights_sha[:8]}",
        expected_max_cache_age=eff_max_age,
        expected_min_adaptive_ttl=eff_min_ttl,
        expected_scripted_leader_ttl=eff_scripted_ttl,
    )

    # Evaluate frozen candidate against scripted anchors ONCE upfront (enforced on ALL publish paths!)
    cand_anchor_ev = evaluate_canonical_team_score(
        cand_policy,
        cfg=cfg,
        scales=norm_scales,
        games_per_anchor=games_per_anchor,
        seed=seed,
        device=dev,
        anchor_floor=float(min_anchor_floor),
    )
    cand_awr = float(cand_anchor_ev["anchor_win_rate"])
    if not (_valid_rate_01(cand_awr) and cand_awr >= float(min_anchor_floor)):
        return {
            "updated": False,
            "reason": "anchor_floor_failed",
            "path": path_str,
            "candidate_weights_sha256": cand_weights_sha,
            "cand_anchor_win_rate": cand_awr,
            "min_anchor_floor": float(min_anchor_floor),
        }

    for _attempt in range(max(1, int(max_cas_retries))):
        # Phase 1: Inspect & snapshot current incumbent under lock
        incumbent_sha = None
        incumbent_policy = None
        with _canonical_file_lock(path_str):
            try:
                os.stat(path_str)
                file_exists = True
            except FileNotFoundError:
                file_exists = False

            if not file_exists:
                pub_bytes, pub_sha, _ = _build_validated_bytes(
                    {"promotion_mode": "created", "cand_anchor_win_rate": cand_awr}
                )
                _atomic_save_bytes(path_str, pub_bytes)
                return {
                    "updated": True,
                    "reason": "created",
                    "path": path_str,
                    "new_score": float(score),
                    "candidate_weights_sha256": cand_weights_sha,
                    "published_sha256": pub_sha,
                    "cand_anchor_win_rate": cand_awr,
                }

            raw_bytes = _read_file_bytes_exact(path_str)
            incumbent_sha = hashlib.sha256(raw_bytes).hexdigest()
            inc_ckpt = None
            try:
                # Stage 1: Archive decode + header schema check (archive RuntimeErrors may indicate corrupt zip/pickle)
                inc_ckpt = _read_team_checkpoint(
                    io.BytesIO(raw_bytes),
                    map_location="cpu",
                    expected_max_cache_age=eff_max_age,
                    expected_min_adaptive_ttl=eff_min_ttl,
                    expected_scripted_leader_ttl=eff_scripted_ttl,
                )
            except _OOM_TYPES:
                raise
            except CheckpointSchemaMismatchError:
                if not allow_schema_upgrade:
                    return {
                        "updated": False,
                        "reason": "schema_version_mismatch",
                        "path": path_str,
                        "new_score": float(score),
                        "candidate_weights_sha256": cand_weights_sha,
                    }
                pub_bytes, pub_sha, _ = _build_validated_bytes(
                    {"promotion_mode": "schema_upgraded", "cand_anchor_win_rate": cand_awr}
                )
                _atomic_save_bytes(path_str, pub_bytes)
                return {
                    "updated": True,
                    "reason": "schema_upgraded",
                    "path": path_str,
                    "new_score": float(score),
                    "candidate_weights_sha256": cand_weights_sha,
                    "published_sha256": pub_sha,
                    "cand_anchor_win_rate": cand_awr,
                }
            except Exception as decode_exc:
                if not _is_corruption_error(decode_exc):
                    raise
                inc_ckpt = None

            if inc_ckpt is not None:
                try:
                    # Stage 2: Validate actor integrity BEFORE checking base_protocol_signature so
                    # genuinely corrupted weight archives recover cleanly, while RuntimeErrors ALWAYS propagate!
                    _validate_actor_state_dicts_zero_rng(
                        inc_ckpt.get("follower"),
                        inc_ckpt.get("leader"),
                        hidden_dim=inc_ckpt.get("hidden_dim"),
                        num_heads=inc_ckpt.get("num_heads"),
                        leader_kind=str(inc_ckpt["leader_kind"]),
                        max_cache_age=int(inc_ckpt["max_cache_age"]),
                        min_adaptive_ttl=float(inc_ckpt["min_adaptive_ttl"]),
                        scripted_leader_ttl=float(inc_ckpt["scripted_leader_ttl"]),
                    )
                    inc_base_sig = str(inc_ckpt.get("base_protocol_signature") or "")
                    if inc_base_sig != expected_base_sig and not allow_protocol_migration:
                        return {
                            "updated": False,
                            "reason": "base_protocol_mismatch",
                            "path": path_str,
                            "candidate_weights_sha256": cand_weights_sha,
                            "expected_base_protocol_signature": expected_base_sig,
                            "incumbent_base_protocol_signature": inc_base_sig,
                        }
                    incumbent_policy = _materialize_ckpt_policy_zero_rng(
                        inc_ckpt,
                        device=dev,
                        ideal_broadcast=cfg.ideal_broadcast,
                        arena_half=cfg.arena_half,
                        policy_id=f"incumbent_{incumbent_sha[:8]}",
                        expected_max_cache_age=eff_max_age,
                        expected_min_adaptive_ttl=eff_min_ttl,
                        expected_scripted_leader_ttl=eff_scripted_ttl,
                        _skip_actor_validation=True,
                    )
                except _OOM_TYPES:
                    raise
                except CheckpointSchemaMismatchError:
                    if not allow_schema_upgrade:
                        return {
                            "updated": False,
                            "reason": "schema_version_mismatch",
                            "path": path_str,
                            "new_score": float(score),
                            "candidate_weights_sha256": cand_weights_sha,
                        }
                    # Valid same-obs_version archive (e.g. finite FP64 > FP32 range): still enforce
                    # allow_protocol_migration BEFORE allowing schema_upgraded overwrite!
                    inc_base_sig = str(inc_ckpt.get("base_protocol_signature") or "")
                    if inc_base_sig != expected_base_sig and not allow_protocol_migration:
                        return {
                            "updated": False,
                            "reason": "base_protocol_mismatch",
                            "path": path_str,
                            "candidate_weights_sha256": cand_weights_sha,
                            "expected_base_protocol_signature": expected_base_sig,
                            "incumbent_base_protocol_signature": inc_base_sig,
                        }
                    pub_bytes, pub_sha, _ = _build_validated_bytes(
                        {"promotion_mode": "schema_upgraded", "cand_anchor_win_rate": cand_awr}
                    )
                    _atomic_save_bytes(path_str, pub_bytes)
                    return {
                        "updated": True,
                        "reason": "schema_upgraded",
                        "path": path_str,
                        "new_score": float(score),
                        "candidate_weights_sha256": cand_weights_sha,
                        "published_sha256": pub_sha,
                        "cand_anchor_win_rate": cand_awr,
                    }
                except (ValueError, TypeError, KeyError):
                    incumbent_policy = None

            if inc_ckpt is None or incumbent_policy is None:
                pub_bytes, pub_sha, _ = _build_validated_bytes(
                    {"promotion_mode": "recovered_corrupt", "cand_anchor_win_rate": cand_awr}
                )
                _atomic_save_bytes(path_str, pub_bytes)
                return {
                    "updated": True,
                    "reason": "schema_changed_or_unreadable",
                    "path": path_str,
                    "new_score": float(score),
                    "candidate_weights_sha256": cand_weights_sha,
                    "published_sha256": pub_sha,
                    "cand_anchor_win_rate": cand_awr,
                }

        # Phase 2: Evaluate incumbent anchor & paired H2H outside lock (using ONLY frozen cand_policy!)
        inc_anchor_ev = evaluate_canonical_team_score(
            incumbent_policy,
            cfg=cfg,
            scales=norm_scales,
            games_per_anchor=games_per_anchor,
            seed=seed,
            device=dev,
            anchor_floor=float(min_anchor_floor),
        )
        inc_awr = float(inc_anchor_ev["anchor_win_rate"])

        h2h_srs, h2h_wrs, h2h_margins = [], [], []
        h2h_by_scale = {}
        for s_idx, sc in enumerate(norm_scales):
            sc_cfg = sc.config_for(cfg)
            sc_k = sc.key(base_arena_half=cfg.arena_half, base_max_steps=cfg.max_steps)
            r_h = evaluate_matchup(
                cand_policy.for_arena_half(sc_cfg.arena_half),
                incumbent_policy.for_arena_half(sc_cfg.arena_half),
                num_followers=int(sc.num_followers),
                num_squads=int(sc.num_squads),
                num_games=int(h2h_games_per_scale),
                cfg=sc_cfg,
                device=dev,
                seed=seed + 7700 + 37 * s_idx,
                deterministic=True,
                swap_sides=True,
            )
            h2h_srs.append(float(r_h["score_rate"]))
            h2h_wrs.append(float(r_h["win_rate"]))
            h2h_margins.append(float(r_h["mean_hp_margin"]))
            h2h_by_scale[sc_k] = {
                "N": int(sc.num_followers),
                "M": int(sc.num_squads),
                "arena_half": float(sc.arena_half),
                "max_steps": int(sc.max_steps),
                "win_rate": float(r_h["win_rate"]),
                "score_rate": float(r_h["score_rate"]),
                "ko_win_rate": float(r_h["ko_win_rate"]),
                "mean_hp_margin": float(r_h["mean_hp_margin"]),
            }

        mean_h2h_sr = float(np.mean(h2h_srs))
        mean_h2h_wr = float(np.mean(h2h_wrs))
        mean_h2h_margin = float(np.mean(h2h_margins))

        # Strict AND non-forgetting qualification (positive finite checks so NaN can NEVER pass!)
        anchor_ok = (
            _valid_rate_01(cand_awr)
            and _valid_rate_01(inc_awr)
            and (cand_awr >= float(min_anchor_floor))
            and (cand_awr >= inc_awr - float(max_anchor_drop))
        )
        h2h_beats = (
            _valid_rate_01(mean_h2h_sr)
            and math.isfinite(mean_h2h_margin)
            and (
                (mean_h2h_sr > 0.50)
                or (abs(mean_h2h_sr - 0.50) <= 1e-9 and mean_h2h_margin > 0.05 and cand_awr >= inc_awr)
            )
        )
        if not anchor_ok:
            return {
                "updated": False,
                "reason": "anchor_floor_failed",
                "path": path_str,
                "candidate_weights_sha256": cand_weights_sha,
                "cand_anchor_win_rate": cand_awr,
                "incumbent_anchor_win_rate": inc_awr,
                "h2h_score_rate": mean_h2h_sr,
                "h2h_win_rate": mean_h2h_wr,
                "h2h_hp_margin": mean_h2h_margin,
                "h2h_by_scale": h2h_by_scale,
            }
        if not h2h_beats:
            return {
                "updated": False,
                "reason": "h2h_not_improved",
                "path": path_str,
                "candidate_weights_sha256": cand_weights_sha,
                "cand_anchor_win_rate": cand_awr,
                "incumbent_anchor_win_rate": inc_awr,
                "h2h_score_rate": mean_h2h_sr,
                "h2h_win_rate": mean_h2h_wr,
                "h2h_hp_margin": mean_h2h_margin,
                "h2h_by_scale": h2h_by_scale,
            }

        # Phase 3: CAS commit under lock — verify incumbent bytes did NOT change while we evaluated!
        pub_bytes, pub_sha, _ = _build_validated_bytes({
            "promotion_mode": "h2h_promoted",
            "replaced_incumbent_sha256": incumbent_sha,
            "h2h_score_rate": mean_h2h_sr,
            "h2h_win_rate": mean_h2h_wr,
            "h2h_hp_margin": mean_h2h_margin,
            "cand_anchor_win_rate": cand_awr,
            "incumbent_anchor_win_rate": inc_awr,
        })
        with _canonical_file_lock(path_str):
            try:
                cur_bytes = _read_file_bytes_exact(path_str)
                cur_sha = hashlib.sha256(cur_bytes).hexdigest()
            except FileNotFoundError:
                cur_sha = None
            if cur_sha != incumbent_sha:
                # Incumbent changed concurrently -> retry H2H against the NEW incumbent!
                continue
            _atomic_save_bytes(path_str, pub_bytes)
            return {
                "updated": True,
                "reason": "h2h_promoted",
                "path": path_str,
                "candidate_weights_sha256": cand_weights_sha,
                "published_sha256": pub_sha,
                "replaced_incumbent_sha256": incumbent_sha,
                "cand_anchor_win_rate": cand_awr,
                "incumbent_anchor_win_rate": inc_awr,
                "h2h_score_rate": mean_h2h_sr,
                "h2h_win_rate": mean_h2h_wr,
                "h2h_hp_margin": mean_h2h_margin,
                "h2h_by_scale": h2h_by_scale,
            }

    return {
        "updated": False,
        "reason": "concurrent_incumbent_changed",
        "path": path_str,
        "new_score": float(score),
        "candidate_weights_sha256": cand_weights_sha,
    }


def load_team_checkpoint_dict_for_training(
    ckpt: dict,
    cfg: BattleConfig,
    follower_actor: FollowerHybridActor,
    leader_actor: LeaderActor,
    *,
    source_label: str = "<ckpt>",
) -> dict:
    """Strictly validate and load actor weights from an already-read checkpoint dict (single-read, atomic)."""
    _validate_team_checkpoint_dict(
        ckpt,
        expected_max_cache_age=cfg.max_cache_age,
        expected_min_adaptive_ttl=cfg.min_adaptive_ttl,
        expected_scripted_leader_ttl=cfg.scripted_leader_ttl,
        source_label=source_label,
    )
    if (
        int(leader_actor._max_cache_age.item()) != int(cfg.max_cache_age)
        or int(leader_actor._min_adaptive_ttl_bits.item()) != _pack_float64_bits(float(cfg.min_adaptive_ttl))
        or int(leader_actor._scripted_leader_ttl_bits.item()) != _pack_float64_bits(float(cfg.scripted_leader_ttl))
    ):
        raise CheckpointSchemaMismatchError(
            "Target leader_actor TTL buffers do not match training cfg "
            f"(actor=({int(leader_actor._max_cache_age.item())}, "
            f"{_unpack_float64_bits(int(leader_actor._min_adaptive_ttl_bits.item()))!r}, "
            f"{_unpack_float64_bits(int(leader_actor._scripted_leader_ttl_bits.item()))!r}) "
            f"vs cfg=({cfg.max_cache_age}, {cfg.min_adaptive_ttl!r}, {cfg.scripted_leader_ttl!r}))"
        )

    h_dim = ckpt.get("hidden_dim")
    n_heads = ckpt.get("num_heads")
    if not _valid_arch_dims(h_dim, n_heads):
        raise ValueError(f"Invalid checkpoint architecture dims: hidden_dim={h_dim!r}, num_heads={n_heads!r}")
    if h_dim != int(cfg.hidden_dim) or n_heads != int(cfg.num_heads):
        raise ValueError(
            f"Checkpoint architecture (hidden_dim={h_dim}, num_heads={n_heads}) does not match "
            f"training config (hidden_dim={cfg.hidden_dim}, num_heads={cfg.num_heads})"
        )
    if int(follower_actor.num_heads) != int(cfg.num_heads) or int(leader_actor.num_heads) != int(cfg.num_heads):
        raise ValueError(
            f"Target actors num_heads (follower={follower_actor.num_heads}, leader={leader_actor.num_heads}) "
            f"must match training config num_heads={cfg.num_heads}"
        )

    leader_kind = str(ckpt["leader_kind"])
    leader_style = str(ckpt["leader_style"])

    # Validate ALL required weights BEFORE mutating either actor (atomic load-or-fail)
    f_state = ckpt.get("follower")
    if not _module_weights_loadable(f_state, follower_actor):
        raise ValueError(f"Checkpoint follower weights failed strict validation: {source_label}")

    l_state = None
    if leader_kind == "learned":
        l_state = ckpt.get("leader")
        if not isinstance(l_state, dict) or not _module_weights_loadable(l_state, leader_actor):
            raise ValueError(f"Checkpoint declares leader_kind='learned' but leader weights are missing or invalid: {source_label}")

    raw_score = ckpt.get("canonical_score")
    score_val = None
    if isinstance(raw_score, (int, float, np.number)) and not isinstance(raw_score, (bool, np.bool_)):
        try:
            cand_score = float(raw_score)
        except OverflowError:
            cand_score = float("nan")
        if math.isfinite(cand_score):
            score_val = cand_score
    result = {
        "path": str(source_label),
        "leader_kind": leader_kind,
        "leader_style": leader_style,
        "hidden_dim": int(h_dim),
        "num_heads": int(n_heads),
        "eval_signature": "" if ckpt.get("eval_signature") is None else str(ckpt.get("eval_signature")),
        "canonical_score": score_val,
    }

    follower_actor.load_state_dict(f_state, strict=True)
    if leader_kind == "learned" and l_state is not None:
        leader_actor.load_state_dict(l_state, strict=True)

    return result


def load_team_checkpoint_for_training(
    path: str,
    cfg: BattleConfig,
    follower_actor: FollowerHybridActor,
    leader_actor: LeaderActor,
    *,
    device: torch.device | str = "cpu",
) -> dict:
    """Strictly validate and load actor weights from a team checkpoint for actor-only warm start."""
    dev = torch.device(device)
    ckpt = _read_team_checkpoint(
        str(path),
        map_location=dev,
        expected_max_cache_age=cfg.max_cache_age,
        expected_min_adaptive_ttl=cfg.min_adaptive_ttl,
        expected_scripted_leader_ttl=cfg.scripted_leader_ttl,
    )
    return load_team_checkpoint_dict_for_training(
        ckpt, cfg, follower_actor, leader_actor, source_label=str(path)
    )


def inspect_canonical_checkpoint(path: str) -> Optional[dict]:
    """Read-only summary of an existing canonical checkpoint (returns None if missing or unreadable)."""
    p_str = str(path)
    if not os.path.isfile(p_str):
        return None
    try:
        ckpt = _read_team_checkpoint(p_str, map_location="cpu")
    except Exception:
        return None
    return {
        "path": p_str,
        "leader_kind": ckpt.get("leader_kind"),
        "leader_style": ckpt.get("leader_style"),
        "hidden_dim": ckpt.get("hidden_dim"),
        "num_heads": ckpt.get("num_heads"),
        "eval_signature": ckpt.get("eval_signature"),
        "canonical_score": ckpt.get("canonical_score"),
    }


def compute_team_gae(
    rewards: torch.Tensor,         # (T, E)
    values: torch.Tensor,          # (T, E)
    next_values: torch.Tensor,     # (T, E) value of s_{t+1} BEFORE reset (zeroed by bootstrap_mask when terminated)
    terminated: torch.Tensor,      # (T, E) bool — true terminal stops bootstrap
    done: torch.Tensor,            # (T, E) bool — episode boundary stops GAE recursion
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact team-level GAE and returns strictly once per (tick, env)."""
    T, E = rewards.shape
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(E, dtype=rewards.dtype, device=rewards.device)
    bootstrap_mask = (~terminated).to(rewards.dtype)
    cont_mask = (~done).to(rewards.dtype)

    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * bootstrap_mask[t] * next_values[t] - values[t]
        gae = delta + gamma * gae_lambda * cont_mask[t] * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns


class TeamMAPPOTrainer:
    """CTDE-MAPPO optimizer supporting both FollowerHybridActor and LeaderActor with shared TeamSetValue."""

    def __init__(
        self,
        cfg: BattleConfig,
        *,
        device: torch.device | str = DEFAULT_DEVICE,
        follower_lr: float = 3e-4,
        leader_lr: float = 2e-4,
        value_lr: float = 5e-4,
        clip_eps: float = 0.18,
        ppo_epochs: int = 4,
        entropy_coef: float = 0.012,
        leader_entropy_coef: float = 0.01,
        target_kl: float = 0.02,
        leader_wp_target_kl: float = 0.03,
        max_grad_norm: float = 0.5,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.base_follower_lr = float(follower_lr)
        self.base_leader_lr = float(leader_lr)
        self.clip_eps = float(clip_eps)
        self.ppo_epochs = int(ppo_epochs)
        self.entropy_coef = float(entropy_coef)
        self.leader_entropy_coef = float(leader_entropy_coef)
        self.target_kl = float(target_kl)
        self.leader_wp_target_kl = float(leader_wp_target_kl)
        self.max_grad_norm = float(max_grad_norm)

        self.follower_actor = FollowerHybridActor(hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads).to(self.device)
        self.leader_actor = LeaderActor(
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            max_cache_age=cfg.max_cache_age,
            min_adaptive_ttl=cfg.min_adaptive_ttl,
            scripted_leader_ttl=cfg.scripted_leader_ttl,
        ).to(self.device)
        self.value_net = TeamSetValue(hidden_dim=cfg.hidden_dim).to(self.device)

        self.follower_opt = optim.Adam(self.follower_actor.parameters(), lr=self.base_follower_lr, eps=1e-5)
        self.leader_opt = optim.Adam(self.leader_actor.parameters(), lr=self.base_leader_lr, eps=1e-5)
        self.value_opt = optim.Adam(self.value_net.parameters(), lr=value_lr, eps=1e-5)

    def reset_leader_optimizer(self, lr: Optional[float] = None):
        """Recreate leader Adam optimizer cleanly (ensures zero supervised/stale momentum enters PPO)."""
        new_lr = float(self.base_leader_lr if lr is None else lr)
        self.leader_opt = optim.Adam(self.leader_actor.parameters(), lr=new_lr, eps=1e-5)

    def set_leader_lr(self, lr: float):
        """Idempotently set leader optimizer LR."""
        target_lr = float(lr)
        for pg in self.leader_opt.param_groups:
            pg["lr"] = target_lr

    def set_follower_lr_scale(self, scale: float):
        """Idempotently set follower optimizer LR relative to base_follower_lr."""
        target_lr = self.base_follower_lr * float(scale)
        for pg in self.follower_opt.param_groups:
            pg["lr"] = target_lr

    @torch.no_grad()
    def predict_value(self, obs: Dict[str, torch.Tensor], team: int) -> torch.Tensor:
        return self.value_net(
            obs["critic_self_entities"][:, team],
            obs["critic_self_mask"][:, team],
            obs["critic_opp_entities"][:, team],
            obs["critic_opp_mask"][:, team],
            obs["critic_self_squads"][:, team],
            obs["critic_self_squad_mask"][:, team],
            obs["critic_opp_squads"][:, team],
            obs["critic_opp_squad_mask"][:, team],
            obs["critic_global"][:, team],
            obs["critic_vantage_feats"][:, team],
            obs["critic_vantage_mask"][:, team],
        )

    def _update_value(
        self,
        batch: Dict[str, torch.Tensor],
        returns: torch.Tensor,     # (T, E)
        old_values: torch.Tensor,  # (T, E)
        *,
        clip_value: bool = True,
    ) -> float:
        T, E = returns.shape
        N_tot = T * E
        mb_size = min(256, N_tot)

        s_ent = batch["critic_self_entities"].reshape(N_tot, *batch["critic_self_entities"].shape[2:])
        s_m = batch["critic_self_mask"].reshape(N_tot, -1)
        o_ent = batch["critic_opp_entities"].reshape(N_tot, *batch["critic_opp_entities"].shape[2:])
        o_m = batch["critic_opp_mask"].reshape(N_tot, -1)
        s_sq = batch["critic_self_squads"].reshape(N_tot, *batch["critic_self_squads"].shape[2:])
        s_sqm = batch["critic_self_squad_mask"].reshape(N_tot, -1)
        o_sq = batch["critic_opp_squads"].reshape(N_tot, *batch["critic_opp_squads"].shape[2:])
        o_sqm = batch["critic_opp_squad_mask"].reshape(N_tot, -1)
        g_feat = batch["critic_global"].reshape(N_tot, -1)
        v_feat = batch["critic_vantage_feats"].reshape(N_tot, *batch["critic_vantage_feats"].shape[2:])
        v_m = batch["critic_vantage_mask"].reshape(N_tot, -1)
        ret_flat = returns.reshape(N_tot)
        old_v_flat = old_values.reshape(N_tot)

        losses = []
        for _ in range(self.ppo_epochs):
            perm = torch.randperm(N_tot, device=self.device)
            for start in range(0, N_tot, mb_size):
                idx = perm[start : start + mb_size]
                pred = self.value_net(
                    s_ent[idx], s_m[idx], o_ent[idx], o_m[idx],
                    s_sq[idx], s_sqm[idx], o_sq[idx], o_sqm[idx],
                    g_feat[idx], v_feat[idx], v_m[idx],
                )
                loss_unclipped = (pred - ret_flat[idx]) ** 2
                if clip_value:
                    v_clipped = old_v_flat[idx] + torch.clamp(pred - old_v_flat[idx], -self.clip_eps, self.clip_eps)
                    loss_clipped = (v_clipped - ret_flat[idx]) ** 2
                    v_loss = 0.5 * torch.max(loss_unclipped, loss_clipped).mean()
                else:
                    v_loss = 0.5 * loss_unclipped.mean()

                self.value_opt.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
                self.value_opt.step()
                losses.append(float(v_loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def update_value_only(self, batch: Dict[str, torch.Tensor], *, clip_value: bool = False) -> Dict[str, float]:
        """Calibrate TeamSetValue ONLY without touching FollowerHybridActor, LeaderActor, or their optimizers."""
        rewards = batch["rewards"]
        old_values = batch["values"]
        next_values = batch["next_values"]
        terminated = batch["terminated"]
        done = batch["done"]

        _, returns = compute_team_gae(
            rewards, old_values, next_values, terminated, done,
            gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda,
        )
        with torch.no_grad():
            mse_before = float(((old_values - returns) ** 2).mean().item())

        v_loss = self._update_value(batch, returns, old_values, clip_value=clip_value)

        with torch.no_grad():
            T, E = returns.shape
            N_tot = T * E
            s_ent = batch["critic_self_entities"].reshape(N_tot, *batch["critic_self_entities"].shape[2:])
            s_m = batch["critic_self_mask"].reshape(N_tot, -1)
            o_ent = batch["critic_opp_entities"].reshape(N_tot, *batch["critic_opp_entities"].shape[2:])
            o_m = batch["critic_opp_mask"].reshape(N_tot, -1)
            s_sq = batch["critic_self_squads"].reshape(N_tot, *batch["critic_self_squads"].shape[2:])
            s_sqm = batch["critic_self_squad_mask"].reshape(N_tot, -1)
            o_sq = batch["critic_opp_squads"].reshape(N_tot, *batch["critic_opp_squads"].shape[2:])
            o_sqm = batch["critic_opp_squad_mask"].reshape(N_tot, -1)
            g_feat = batch["critic_global"].reshape(N_tot, -1)
            v_feat = batch["critic_vantage_feats"].reshape(N_tot, *batch["critic_vantage_feats"].shape[2:])
            v_m = batch["critic_vantage_mask"].reshape(N_tot, -1)
            preds = []
            for start in range(0, N_tot, 512):
                end = min(N_tot, start + 512)
                preds.append(
                    self.value_net(
                        s_ent[start:end], s_m[start:end], o_ent[start:end], o_m[start:end],
                        s_sq[start:end], s_sqm[start:end], o_sq[start:end], o_sqm[start:end],
                        g_feat[start:end], v_feat[start:end], v_m[start:end],
                    )
                )
            pred_after = torch.cat(preds, dim=0).reshape(T, E)
            mse_after = float(((pred_after - returns) ** 2).mean().item())

        return {
            "value_loss": v_loss,
            "mse_before": mse_before,
            "mse_after": mse_after,
            "terminals": float(terminated.sum().item()),
        }

    def train_follower_bc(
        self,
        dataset: Dict[str, torch.Tensor],
        *,
        num_steps: int = 200,
        batch_size: int = 512,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        logit_reg: float = 1e-3,
        std_reg: float = 0.05,
        target_move_log_std: float = -0.9,
    ) -> Dict[str, float]:
        """Supervised BC warm-start for FollowerHybridActor using a dedicated temporary optimizer.

        Prevents cold-start partial-observability cowardice (wall-hugging under strict local FOV)
        by initializing waypoint-following, combat targeting, healing, and gossip relaying before PPO.
        """
        f_self = dataset["follower_self"].to(self.device)
        M = int(f_self.shape[0])
        if M == 0 or int(num_steps) <= 0:
            return {
                "steps": 0.0,
                "alive_rows": float(M),
                "move_mse": 0.0,
                "comm_mse": 0.0,
                "skill_acc": 0.0,
                "move_std_mean": 0.0,
            }
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive for non-empty follower BC training, got {batch_size}")

        ally_ctx = dataset["ally_ctx"].to(self.device)
        enemy_ctx = dataset["enemy_ctx"].to(self.device)
        skill_feats = dataset["skill_cand_feats"].to(self.device)
        skill_mask = dataset["skill_mask"].to(self.device, dtype=torch.bool)
        target_move = dataset["target_move"].to(self.device)
        target_theta = dataset["target_theta"].to(self.device)
        target_skill = dataset["target_skill"].to(self.device, dtype=torch.long)

        mb = min(int(batch_size), M)
        # Dedicated temporary Adam so supervised moments NEVER pollute self.follower_opt!
        bc_opt = optim.Adam(self.follower_actor.parameters(), lr=float(lr), weight_decay=float(weight_decay))

        was_training = self.follower_actor.training
        self.follower_actor.train()
        try:
            for _ in range(int(num_steps)):
                if mb < M:
                    idx = torch.randint(0, M, (mb,), device=self.device)
                else:
                    idx = torch.arange(M, device=self.device)

                m_mean, m_log_std_raw, c_alpha, c_beta, s_logits = self.follower_actor.distribution_params(
                    f_self[idx], ally_ctx[idx], enemy_ctx[idx], skill_feats[idx], skill_mask[idx]
                )
                pred_move = torch.tanh(m_mean)
                move_loss = F.mse_loss(pred_move, target_move[idx])
                skill_loss = F.cross_entropy(s_logits, target_skill[idx])

                if self.cfg.ideal_broadcast:
                    comm_loss = torch.zeros((), device=self.device)
                else:
                    pred_theta = c_alpha / (c_alpha + c_beta)
                    comm_loss = F.mse_loss(pred_theta, target_theta[idx])

                reg_std = (m_log_std_raw - float(target_move_log_std)).pow(2).mean()
                reg_logit = m_mean.pow(2).mean()
                loss = move_loss + 0.5 * skill_loss + comm_loss + float(logit_reg) * reg_logit + float(std_reg) * reg_std

                bc_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.follower_actor.parameters(), 1.0)
                bc_opt.step()
        finally:
            self.follower_actor.train(was_training)

        self.follower_actor.eval()
        with torch.no_grad():
            m_mse_sum = 0.0
            c_mse_sum = 0.0
            s_correct = 0
            m_std_sum = 0.0
            for start in range(0, M, 1024):
                end = min(M, start + 1024)
                mm, mls, ca, cb, sl = self.follower_actor.distribution_params(
                    f_self[start:end], ally_ctx[start:end], enemy_ctx[start:end],
                    skill_feats[start:end], skill_mask[start:end],
                )
                n_b = end - start
                m_mse_sum += float(((torch.tanh(mm) - target_move[start:end]) ** 2).mean().item()) * n_b
                if not self.cfg.ideal_broadcast:
                    c_mse_sum += float((((ca / (ca + cb)) - target_theta[start:end]) ** 2).mean().item()) * n_b
                s_correct += int((sl.argmax(dim=-1) == target_skill[start:end]).sum().item())
                m_std_sum += float(torch.exp(torch.clamp(mls, -4.0, 1.0)).mean().item()) * n_b
        self.follower_actor.train(was_training)

        return {
            "steps": float(num_steps),
            "alive_rows": float(M),
            "move_mse": m_mse_sum / max(1, M),
            "comm_mse": c_mse_sum / max(1, M),
            "skill_acc": float(s_correct) / max(1, M),
            "move_std_mean": m_std_sum / max(1, M),
        }

    def train_leader_bc(
        self,
        dataset: Dict[str, torch.Tensor],
        *,
        num_steps: int = 100,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        logit_reg: float = 1e-3,
        std_reg: float = 0.05,
        target_move_log_std: float = -1.1,
        target_wp_log_std: float = -1.0,
    ) -> Dict[str, float]:
        """Supervised BC/DAgger warm-start for LeaderActor using a dedicated temporary optimizer.

        Strictly supervises:
        - `move` on all step-start `leader_alive` rows (dataset is pre-filtered to alive rows)
        - `waypoints` strictly on step-start `leader_alive & cmd_active` rows (skipped safely if 0 cmd rows)
        - raw (unclamped) `move_log_std` and `wp_log_std` toward crisp-yet-explorable targets
        """
        l_self = dataset["leader_self"].to(self.device)
        M = int(l_self.shape[0])
        if M == 0 or int(num_steps) <= 0:
            return {
                "steps": 0.0,
                "alive_rows": float(M),
                "cmd_rows": 0.0,
                "wp_slots": 0.0,
                "move_mse": 0.0,
                "wp_mse": 0.0,
                "move_std_mean": 0.0,
                "wp_std_mean": 0.0,
                "move_sat_rate": 0.0,
                "wp_sat_rate": 0.0,
                "move_clamp_rate": 0.0,
                "wp_clamp_rate": 0.0,
            }
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be positive for non-empty leader BC training, got {batch_size}")

        l_af = dataset["leader_ally_feats"].to(self.device)
        l_am = dataset["leader_ally_mask"].to(self.device)
        l_asq = dataset["leader_ally_squad_idx"].to(self.device, dtype=torch.long)
        l_ef = dataset["leader_enemy_feats"].to(self.device)
        l_em = dataset["leader_enemy_mask"].to(self.device)
        l_vf = dataset["leader_vantage_feats"].to(self.device)
        l_vm = dataset["leader_vantage_mask"].to(self.device)
        l_sqf = dataset["leader_squad_feats"].to(self.device)
        l_sqm = dataset["leader_squad_mask"].to(self.device, dtype=torch.bool)
        cmd_active = dataset["cmd_active"].to(self.device, dtype=torch.bool)
        target_move = dataset["target_move"].to(self.device)
        target_wp = dataset["target_wp"].to(self.device)  # (M_rows, max_M, 2)

        mb = min(int(batch_size), M)
        # Dedicated temporary Adam so supervised moments NEVER pollute self.leader_opt!
        bc_opt = optim.Adam(self.leader_actor.parameters(), lr=float(lr), weight_decay=float(weight_decay))

        was_training = self.leader_actor.training
        self.leader_actor.train()
        try:
            for _ in range(int(num_steps)):
                if mb < M:
                    idx = torch.randint(0, M, (mb,), device=self.device)
                else:
                    idx = torch.arange(M, device=self.device)

                m_mean, m_log_std_raw, w_mean, w_log_std_raw = self.leader_actor.distribution_params(
                    l_self[idx], l_af[idx], l_am[idx], l_asq[idx],
                    l_ef[idx], l_em[idx], l_vf[idx], l_vm[idx],
                    l_sqf[idx], l_sqm[idx],
                )
                pred_move = torch.tanh(m_mean)
                move_loss = F.mse_loss(pred_move, target_move[idx])

                cmd_sub = cmd_active[idx]
                active_wp = cmd_sub.unsqueeze(-1) & l_sqm[idx]  # (mb, max_M) bool
                reg_std_move = (m_log_std_raw - float(target_move_log_std)).pow(2).mean()
                if active_wp.any():
                    pred_wp = torch.tanh(w_mean[active_wp])
                    wp_loss = F.mse_loss(pred_wp, target_wp[idx][active_wp])
                    reg_logit = m_mean.pow(2).mean() + w_mean[active_wp].pow(2).mean()
                    reg_std_wp = (w_log_std_raw[active_wp] - float(target_wp_log_std)).pow(2).mean()
                else:
                    wp_loss = torch.zeros((), device=self.device)
                    reg_logit = m_mean.pow(2).mean()
                    reg_std_wp = torch.zeros((), device=self.device)

                reg_std = reg_std_move + reg_std_wp
                loss = move_loss + wp_loss + float(logit_reg) * reg_logit + float(std_reg) * reg_std

                bc_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.leader_actor.parameters(), 1.0)
                bc_opt.step()
        finally:
            self.leader_actor.train(was_training)

        # Compute full-dataset diagnostics cleanly in eval + no_grad mode
        self.leader_actor.eval()
        with torch.no_grad():
            m_mse_sum = 0.0
            wp_mse_sum = 0.0
            cmd_total = 0
            wp_slot_total = 0
            m_std_sum = 0.0
            w_std_sum = 0.0
            m_sat_sum = 0.0
            w_sat_sum = 0.0
            m_clamp_sum = 0.0
            w_clamp_sum = 0.0
            for start in range(0, M, 512):
                end = min(M, start + 512)
                mm, mls, wm, wls = self.leader_actor.distribution_params(
                    l_self[start:end], l_af[start:end], l_am[start:end], l_asq[start:end],
                    l_ef[start:end], l_em[start:end], l_vf[start:end], l_vm[start:end],
                    l_sqf[start:end], l_sqm[start:end],
                )
                pm = torch.tanh(mm)
                m_mse_sum += float(((pm - target_move[start:end]) ** 2).mean(dim=-1).sum().item())
                m_std_sum += float(torch.exp(torch.clamp(mls, -4.0, 1.0)).mean(dim=-1).sum().item())
                m_sat_sum += float((pm.abs() > 0.95).to(torch.float32).mean(dim=-1).sum().item())
                m_clamp_sum += float(((mls < -4.0) | (mls > 1.0)).to(torch.float32).mean(dim=-1).sum().item())

                cs = cmd_active[start:end]
                aw = cs.unsqueeze(-1) & l_sqm[start:end]  # (chunk, max_M) bool
                cmd_total += int((cs & l_sqm[start:end].any(dim=-1)).sum().item())
                if aw.any():
                    pw = torch.tanh(wm[aw])  # (S_act, 2)
                    wls_act = wls[aw]
                    s_cnt = int(aw.sum().item())
                    wp_slot_total += s_cnt
                    wp_mse_sum += float(((pw - target_wp[start:end][aw]) ** 2).mean(dim=-1).sum().item())
                    w_std_sum += float(torch.exp(torch.clamp(wls_act, -4.0, 1.0)).mean(dim=-1).sum().item())
                    w_sat_sum += float((pw.abs() > 0.95).to(torch.float32).mean(dim=-1).sum().item())
                    w_clamp_sum += float(((wls_act < -4.0) | (wls_act > 1.0)).to(torch.float32).mean(dim=-1).sum().item())
        self.leader_actor.train(was_training)

        return {
            "steps": float(num_steps),
            "alive_rows": float(M),
            "cmd_rows": float(cmd_total),
            "wp_slots": float(wp_slot_total),
            "move_mse": m_mse_sum / max(1, M),
            "wp_mse": wp_mse_sum / max(1, wp_slot_total) if wp_slot_total > 0 else 0.0,
            "move_std_mean": m_std_sum / max(1, M),
            "wp_std_mean": w_std_sum / max(1, wp_slot_total) if wp_slot_total > 0 else 0.0,
            "move_sat_rate": m_sat_sum / max(1, M),
            "wp_sat_rate": w_sat_sum / max(1, wp_slot_total) if wp_slot_total > 0 else 0.0,
            "move_clamp_rate": m_clamp_sum / max(1, M),
            "wp_clamp_rate": w_clamp_sum / max(1, wp_slot_total) if wp_slot_total > 0 else 0.0,
        }

    def update_follower(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """On-policy Masked Per-Agent MAPPO update for FollowerHybridActor + TeamSetValue.

        All tensors in `batch` have leading shape (T, E, ...).
        """
        rewards = batch["rewards"]          # (T, E)
        old_values = batch["values"]        # (T, E)
        next_values = batch["next_values"]  # (T, E)
        terminated = batch["terminated"]    # (T, E)
        done = batch["done"]                # (T, E)

        advantages, returns = compute_team_gae(
            rewards, old_values, next_values, terminated, done,
            gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda,
        )
        # Normalize team advantage strictly over (T, E) with population std (P1-5)
        adv_mean = advantages.mean()
        adv_std = advantages.std(unbiased=False)
        adv_norm = (advantages - adv_mean) / (adv_std + 1e-8)  # (T, E)

        v_loss = self._update_value(batch, returns, old_values)

        T, E, N = batch["follower_alive"].shape
        alive_mask = batch["follower_alive"]  # (T, E, N) bool — step-start alive_t!
        # Per-team-tick inverse alive count so every team-tick has equal weight regardless of N (P1-5)
        alive_per_tick = alive_mask.to(torch.float32).sum(dim=-1, keepdim=True).clamp(min=1.0)  # (T, E, 1)
        row_weights = (alive_mask.to(torch.float32) / alive_per_tick)  # (T, E, N), sums to 1 per active team-tick
        num_active_ticks = float((alive_mask.any(dim=-1)).to(torch.float32).sum().item())

        if num_active_ticks < 1.0:
            return {
                "value_loss": v_loss,
                "policy_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "max_mb_kl": 0.0,
                "team_sum_kl": 0.0,
                "clip_frac": 0.0,
                "active_rows": 0.0,
                "opt_steps": 0.0,
                "early_stopped": 0.0,
            }

        # Flatten over (T*E) ticks so we shuffle whole team-ticks cleanly
        TE = T * E
        f_self = batch["follower_self"].reshape(TE, N, -1)
        a_ctx = batch["ally_ctx"].reshape(TE, N, K_CTX_ALLIES, -1)
        e_ctx = batch["enemy_ctx"].reshape(TE, N, K_CTX_ENEMIES, -1)
        s_cand = batch["skill_cand_feats"].reshape(TE, N, K_SKILL_CANDS, -1)
        s_mask = batch["skill_mask"].reshape(TE, N, 1 + K_SKILL_CANDS)
        pre_move = batch["pre_move"].reshape(TE, N, 2)
        theta_raw = batch["theta"].reshape(TE, N)
        skill_slot = batch["skill_slot"].reshape(TE, N)
        old_logp = batch["old_logp"].reshape(TE, N)
        alive_flat = alive_mask.reshape(TE, N)
        w_flat = row_weights.reshape(TE, N)
        adv_flat = adv_norm.reshape(TE, 1).expand(TE, N)

        ticks_per_mb = max(1, min(TE, max(16, 1024 // max(1, N))))
        micro_cap = max(1, int(self.cfg.actor_microbatch_rows))

        pi_losses, entropies, team_kls = [], [], []
        clip_weighted_sum = 0.0
        total_kl_rows = 0
        last_epoch_kl = 0.0
        max_mb_kl = 0.0
        opt_steps = 0
        early_stopped = False

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(TE, device=self.device)
            epoch_kl_sum = 0.0
            epoch_rows = 0
            for start in range(0, TE, ticks_per_mb):
                t_idx = perm[start : start + ticks_per_mb]
                mb_alive = alive_flat[t_idx]  # (B_t, N)
                active_coords = mb_alive.nonzero(as_tuple=False)  # (M_act, 2)
                if active_coords.numel() == 0:
                    continue

                mb_tick_denom = float(mb_alive.any(dim=-1).to(torch.float32).sum().item())
                if mb_tick_denom < 1.0:
                    continue

                # Gather strictly active rows BEFORE distribution evaluation (P1-4)
                ti = t_idx[active_coords[:, 0]]
                ni = active_coords[:, 1]
                act_self = f_self[ti, ni]
                act_a = a_ctx[ti, ni]
                act_e = e_ctx[ti, ni]
                act_sc = s_cand[ti, ni]
                act_sm = s_mask[ti, ni]
                act_pm = pre_move[ti, ni]
                act_th = theta_raw[ti, ni]
                act_sk = skill_slot[ti, ni]
                act_old_lp = old_logp[ti, ni]
                act_adv = adv_flat[ti, ni]
                act_w = w_flat[ti, ni] / mb_tick_denom  # sums to 1.0 across the minibatch's active team-ticks

                self.follower_opt.zero_grad(set_to_none=True)
                total_pi = 0.0
                total_ent = 0.0
                mb_k3_sum = 0.0
                total_kl_team = 0.0
                mb_clip_sum = 0.0
                m_act = int(act_self.shape[0])

                for ms in range(0, m_act, micro_cap):
                    me = min(m_act, ms + micro_cap)
                    ev = self.follower_actor.evaluate_actions(
                        act_self[ms:me], act_a[ms:me], act_e[ms:me],
                        act_sc[ms:me], act_sm[ms:me],
                        act_pm[ms:me], act_th[ms:me], act_sk[ms:me],
                        ideal_broadcast=self.cfg.ideal_broadcast,
                    )
                    log_ratio = torch.clamp(ev["logp"] - act_old_lp[ms:me], -20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    # Schulman k3 unbiased non-negative KL
                    k3 = torch.expm1(log_ratio) - log_ratio
                    w_chunk = act_w[ms:me]
                    adv_chunk = act_adv[ms:me]

                    surr1 = ratio * adv_chunk
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_chunk
                    chunk_pi_loss = -(torch.minimum(surr1, surr2) * w_chunk).sum()
                    chunk_ent = (ev["entropy"] * w_chunk).sum()
                    loss = chunk_pi_loss - self.entropy_coef * chunk_ent
                    loss.backward()

                    with torch.no_grad():
                        total_pi += float(chunk_pi_loss.item())
                        total_ent += float(chunk_ent.item())
                        mb_k3_sum += float(k3.sum().item())
                        total_kl_team += float(k3.sum().item()) / mb_tick_denom
                        clipped = ((ratio - 1.0).abs() > self.clip_eps).to(torch.float32)
                        mb_clip_sum += float(clipped.sum().item())

                mb_kl_member = mb_k3_sum / float(m_act)
                epoch_kl_sum += mb_k3_sum
                epoch_rows += m_act
                running_epoch_kl = epoch_kl_sum / float(epoch_rows)
                last_epoch_kl = running_epoch_kl

                clip_weighted_sum += mb_clip_sum
                total_kl_rows += m_act
                max_mb_kl = max(max_mb_kl, mb_kl_member)
                team_kls.append(total_kl_team)

                # Guard against runaway KL using exact row-weighted epoch KL (prevents 1-row tail false stop
                # AND ensures reported approx_kl == running_epoch_kl > 1.5 * target_kl whenever early_stopped!)
                if running_epoch_kl > 1.5 * self.target_kl:
                    self.follower_opt.zero_grad(set_to_none=True)
                    early_stopped = True
                    break

                nn.utils.clip_grad_norm_(self.follower_actor.parameters(), self.max_grad_norm)
                self.follower_opt.step()
                opt_steps += 1

                pi_losses.append(total_pi)
                entropies.append(total_ent)

            if early_stopped:
                break

        return {
            "value_loss": v_loss,
            "policy_loss": float(np.mean(pi_losses)) if pi_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(last_epoch_kl),
            "max_mb_kl": float(max_mb_kl),
            "team_sum_kl": float(np.mean(team_kls)) if team_kls else 0.0,
            "clip_frac": float(clip_weighted_sum / max(1, total_kl_rows)),
            "active_rows": float(alive_mask.sum().item()),
            "opt_steps": float(opt_steps),
            "early_stopped": 1.0 if early_stopped else 0.0,
        }

    def update_leader(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """On-policy Masked MAPPO update for LeaderActor with independent move & waypoint KL guards."""
        rewards = batch["rewards"]
        old_values = batch["values"]
        next_values = batch["next_values"]
        terminated = batch["terminated"]
        done = batch["done"]

        advantages, returns = compute_team_gae(
            rewards, old_values, next_values, terminated, done,
            gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda,
        )
        adv_norm = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        v_loss = self._update_value(batch, returns, old_values)

        T, E = rewards.shape
        TE = T * E
        alive_flat = batch["leader_alive"].reshape(TE)
        cmd_flat = batch["cmd_active"].reshape(TE) & alive_flat
        active_idx = alive_flat.nonzero(as_tuple=False).flatten()
        if active_idx.numel() == 0:
            return {
                "value_loss": v_loss,
                "policy_loss": 0.0,
                "move_kl": 0.0,
                "wp_kl": 0.0,
                "move_entropy": 0.0,
                "wp_entropy": 0.0,
                "cmd_rows": 0.0,
                "opt_steps": 0.0,
                "early_stopped": 0.0,
            }

        l_self = batch["leader_self"].reshape(TE, -1)[active_idx]
        l_af = batch["leader_ally_feats"].reshape(TE, *batch["leader_ally_feats"].shape[2:])[active_idx]
        l_am = batch["leader_ally_mask"].reshape(TE, -1)[active_idx]
        l_asq = batch["leader_ally_squad_idx"].reshape(TE, -1)[active_idx]
        l_ef = batch["leader_enemy_feats"].reshape(TE, *batch["leader_enemy_feats"].shape[2:])[active_idx]
        l_em = batch["leader_enemy_mask"].reshape(TE, -1)[active_idx]
        l_vf = batch["leader_vantage_feats"].reshape(TE, *batch["leader_vantage_feats"].shape[2:])[active_idx]
        l_vm = batch["leader_vantage_mask"].reshape(TE, -1)[active_idx]
        l_sqf = batch["leader_squad_feats"].reshape(TE, *batch["leader_squad_feats"].shape[2:])[active_idx]
        l_sqm = batch["leader_squad_mask"].reshape(TE, -1)[active_idx]
        pre_move = batch["leader_pre_move"].reshape(TE, 2)[active_idx]
        pre_wp = batch["leader_pre_wp"].reshape(TE, *batch["leader_pre_wp"].shape[2:])[active_idx]  # (M_act, M, 2)
        old_lp_move = batch["leader_old_logp_move"].reshape(TE)[active_idx]
        old_lp_wp_sq = batch["leader_old_logp_wp_sq"].reshape(TE, -1)[active_idx]  # (M_act, M)
        act_cmd = cmd_flat[active_idx]
        act_adv = adv_norm.reshape(TE)[active_idx]

        M_act = l_self.shape[0]
        mb_size = min(256, M_act)
        pi_losses, move_kls, wp_kls, move_ents, wp_ents = [], [], [], [], []
        opt_steps = 0
        early_stopped = False

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(M_act, device=self.device)
            for start in range(0, M_act, mb_size):
                idx = perm[start : start + mb_size]
                ev = self.leader_actor.evaluate_actions(
                    l_self[idx], l_af[idx], l_am[idx], l_asq[idx],
                    l_ef[idx], l_em[idx], l_vf[idx], l_vm[idx],
                    l_sqf[idx], l_sqm[idx],
                    pre_move[idx], pre_wp[idx], act_cmd[idx],
                )
                lr_move = torch.clamp(ev["logp_move"] - old_lp_move[idx], -20.0, 20.0)
                k3_move = (torch.expm1(lr_move) - lr_move).mean()

                cmd_sub = act_cmd[idx]
                sqm_sub = l_sqm[idx]
                active_sq = cmd_sub.unsqueeze(-1) & sqm_sub  # (mb, M) bool
                valid_cmd_rows = cmd_sub & sqm_sub.any(dim=-1)
                if active_sq.any():
                    # Slice strictly on active_sq (NaN-safe!) and scale to 2-squad equivalent KL so threshold is M-invariant!
                    lr_sq = torch.clamp(ev["logp_wp_sq"][active_sq] - old_lp_wp_sq[idx][active_sq], -20.0, 20.0)
                    k3_wp = 2.0 * (torch.expm1(lr_sq) - lr_sq).mean()
                    wp_ent_val = 2.0 * ev["ent_wp_per_sq"][valid_cmd_rows].mean()
                else:
                    k3_wp = torch.zeros((), device=self.device)
                    wp_ent_val = torch.zeros((), device=self.device)

                # Independent KL early-stopping guards (P1-6); record triggering KL before breaking!
                if float(k3_move.item()) > 1.5 * self.target_kl or float(k3_wp.item()) > 1.5 * self.leader_wp_target_kl:
                    move_kls.append(float(k3_move.item()))
                    wp_kls.append(float(k3_wp.item()))
                    early_stopped = True
                    break

                # Joint ratio on active heads (torch.where prevents NaN * 0.0 contagion on inactive slots!)
                old_lp_wp_safe = torch.where(
                    active_sq, old_lp_wp_sq[idx], torch.zeros_like(old_lp_wp_sq[idx])
                ).sum(dim=-1)
                old_joint = old_lp_move[idx] + old_lp_wp_safe
                lr_joint = torch.clamp(ev["logp"] - old_joint, -20.0, 20.0)
                ratio = torch.exp(lr_joint)
                adv_sub = act_adv[idx]
                surr1 = ratio * adv_sub
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_sub
                pi_loss = -torch.minimum(surr1, surr2).mean()
                ent_bonus = ev["ent_move"].mean() + (wp_ent_val if active_sq.any() else 0.0)
                loss = pi_loss - self.leader_entropy_coef * ent_bonus

                self.leader_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.leader_actor.parameters(), self.max_grad_norm)
                self.leader_opt.step()
                opt_steps += 1

                pi_losses.append(float(pi_loss.item()))
                move_kls.append(float(k3_move.item()))
                wp_kls.append(float(k3_wp.item()))
                move_ents.append(float(ev["ent_move"].mean().item()))
                wp_ents.append(float(wp_ent_val.item()))

            if early_stopped:
                break

        return {
            "value_loss": v_loss,
            "policy_loss": float(np.mean(pi_losses)) if pi_losses else 0.0,
            "move_kl": float(np.mean(move_kls)) if move_kls else 0.0,
            "wp_kl": float(np.mean(wp_kls)) if wp_kls else 0.0,
            "move_entropy": float(np.mean(move_ents)) if move_ents else 0.0,
            "wp_entropy": float(np.mean(wp_ents)) if wp_ents else 0.0,
            "cmd_rows": float(act_cmd.sum().item()),
            "opt_steps": float(opt_steps),
            "early_stopped": 1.0 if early_stopped else 0.0,
        }
