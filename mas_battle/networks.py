"""Scale-invariant neural architectures for MAS_team_battle.

All three networks are completely decoupled from follower count N:
- FollowerHybridActor: permutation-invariant masked attention over local Top-K
  context + continuous 2D move (Normal+tanh) + Beta comm threshold + Entity-Pointer
  discrete skill head over pre-filtered legal candidates.
- LeaderActor: scale-invariant masked DeepSets over team/visible enemies +
  continuous 2D move head + slow-timescale 2x2 squad waypoint head.
- TeamSetValue: centralized CTDE critic using masked DeepSets pooling over all
  self & enemy entities (including relay cache waypoints/ages) + global scalars
  with explicit alive counts.
"""

from __future__ import annotations

import math
import numbers
import struct
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical, Normal

from .config import (
    BattleConfig,
    CRITIC_ENTITY_DIM,
    CRITIC_GLOBAL_DIM,
    ENTITY_FEAT_DIM,
    FOLLOWER_SELF_DIM,
    K_CTX_ALLIES,
    K_CTX_ENEMIES,
    K_SKILL_CANDS,
    LEADER_ENTITY_FEAT_DIM,
    LEADER_SELF_DIM,
    MAX_VANTAGE_POINTS,
    NUM_SQUADS,
    OBS_VERSION,
    VANTAGE_FEAT_DIM,
)

BETA_EPS = 1e-5
TANH_EPS = 1e-6
TTL_GATE_TAU = 0.08


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _tanh_normal_log_prob(dist: Normal, pre_squash: torch.Tensor) -> torch.Tensor:
    """Exact log-density of tanh(z) summed over last dim, using stable log(1 - tanh^2(z))."""
    logp_z = dist.log_prob(pre_squash)
    # log(1 - tanh(z)^2) = 2 * (log(2) - z - softplus(-2z))
    log_det = 2.0 * (math.log(2.0) - pre_squash - F.softplus(-2.0 * pre_squash))
    return (logp_z - log_det).sum(dim=-1)


def _masked_mean_max(feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute concatenated masked mean and max pooling over dim=-2.

    Args:
        feats: (..., M, D)
        mask:  (..., M) bool
    Returns:
        pooled: (..., 2 * D), strictly zero when all entries are masked out.
    """
    m = mask.unsqueeze(-1)  # (..., M, 1)
    m_f = m.to(feats.dtype)
    count = m_f.sum(dim=-2).clamp(min=1.0)
    mean_p = (feats * m_f).sum(dim=-2) / count
    any_valid = mask.any(dim=-1, keepdim=True)
    neg_inf = torch.full_like(feats, -1e9)
    max_raw = torch.where(m, feats, neg_inf).max(dim=-2).values
    max_p = torch.where(any_valid, max_raw, torch.zeros_like(max_raw))
    return torch.cat([mean_p, max_p], dim=-1)


def _pack_float64_bits(val: float) -> int:
    """Pack a finite Python float as an exact signed int64 IEEE-754 bit pattern (immune to Module.float()/half())."""
    return int(struct.unpack("<q", struct.pack("<d", float(val)))[0])


def _unpack_float64_bits(bits: int) -> float:
    return float(struct.unpack("<d", struct.pack("<q", int(bits)))[0])


def _weighted_masked_mean_max(
    feats: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Differentiable freshness-weighted mean + log-shifted max pooling over dim=-2.

    Preserves exact `_masked_mean_max` when all valid weights == 1.0, smoothly decays to zero
    when all weights -> 0 (approaching empty set), prevents low-weight signed/negative features
    from dominating max pooling, stays autograd-connected on M == 0, and avoids FP16 overflow.

    Args:
        feats:   (..., M, D) bounded (Tanh) entity embeddings
        mask:    (..., M) bool valid slot mask
        weights: (..., M) freshness weights in [0, 1]
    Returns:
        pooled:  (..., 2 * D)
    """
    if feats.shape[-2] == 0:
        z = feats.sum(dim=-2) + (weights.to(feats.dtype).sum(dim=-1, keepdim=True) * 0.0)
        return torch.cat([z, z], dim=-1)
    orig_dtype = feats.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    f_w = feats.to(work_dtype)
    w_eff = torch.where(mask, weights.to(work_dtype).clamp(0.0, 1.0), torch.zeros_like(weights, dtype=work_dtype))
    w_unsq = w_eff.unsqueeze(-1)
    w_sum = w_eff.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean_p = (f_w * w_unsq).sum(dim=-2) / w_sum

    g = w_eff.max(dim=-1, keepdim=True).values  # (..., 1)
    has_pos = g > 1e-8
    active = mask & (w_eff > 1e-12)
    g_safe = torch.where(has_pos, g.clamp(min=1e-12), torch.ones_like(g))
    w_safe = torch.where(active, w_eff.clamp(min=1e-12), g_safe.expand_as(w_eff))
    log_ratio = torch.log(w_safe / g_safe).unsqueeze(-1)  # (..., M, 1), <= 0
    shifted = f_w + log_ratio
    neg_sentinel = float(torch.finfo(work_dtype).min) * 0.5
    neg_inf = torch.full_like(f_w, neg_sentinel)
    max_raw = torch.where(active.unsqueeze(-1), shifted, neg_inf).max(dim=-2).values
    max_raw_safe = torch.where(has_pos, max_raw, torch.zeros_like(max_raw))
    max_p = g * max_raw_safe
    return torch.cat([mean_p, max_p], dim=-1).to(orig_dtype)


class _MaskedCrossEntityAttention(nn.Module):
    """Permutation-invariant cross-attention from query h_self to variable-valid entity tokens."""

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, dropout=0.0, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query:      (B, D)
            tokens:     (B, K, D)
            valid_mask: (B, K) bool
        Returns:
            context: (B, D), strictly zero for rows with no valid tokens.
        """
        B, K, D = tokens.shape
        has_any = valid_mask.any(dim=-1)  # (B,)
        if not has_any.any():
            return torch.zeros(B, D, device=query.device, dtype=query.dtype)

        # Safe key_padding_mask: for all-empty rows, temporarily unmask slot 0 to avoid NaN softmax, then zero output
        safe_valid = valid_mask.clone()
        empty_rows = ~has_any
        if empty_rows.any():
            safe_valid[empty_rows, 0] = True
        key_padding_mask = ~safe_valid  # True means ignore in PyTorch MHA

        q = query.unsqueeze(1)  # (B, 1, D)
        out, _ = self.attn(q, tokens, tokens, key_padding_mask=key_padding_mask, need_weights=False)
        out = self.norm(out.squeeze(1))
        return torch.where(has_any.unsqueeze(-1), out, torch.zeros_like(out))


class FollowerHybridActor(nn.Module):
    """Decentralized scale-invariant Follower policy with hybrid continuous + Entity-Pointer outputs."""

    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, *, init_weights: bool = True):
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0 or (hidden_dim % 2 != 0):
            raise ValueError(f"hidden_dim must be a positive even integer, got {hidden_dim!r}")
        if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads <= 0 or (hidden_dim % num_heads != 0):
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by positive num_heads ({num_heads})")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.register_buffer("_obs_version", torch.tensor(OBS_VERSION, dtype=torch.int64))
        self.register_buffer("_k_skill", torch.tensor(K_SKILL_CANDS, dtype=torch.int64))

        D = self.hidden_dim
        self.self_enc = nn.Sequential(
            nn.Linear(FOLLOWER_SELF_DIM, D),
            nn.LayerNorm(D),
            nn.Tanh(),
            nn.Linear(D, D),
            nn.Tanh(),
        )
        self.ally_enc = nn.Sequential(nn.Linear(ENTITY_FEAT_DIM, D), nn.Tanh())
        self.enemy_enc = nn.Sequential(nn.Linear(ENTITY_FEAT_DIM, D), nn.Tanh())
        self.skill_cand_enc = nn.Sequential(nn.Linear(ENTITY_FEAT_DIM, D), nn.Tanh())

        self.ally_attn = _MaskedCrossEntityAttention(D, num_heads=num_heads)
        self.enemy_attn = _MaskedCrossEntityAttention(D, num_heads=num_heads)

        self.fusion = nn.Sequential(
            nn.Linear(D * 3, D),
            nn.LayerNorm(D),
            nn.Tanh(),
            nn.Linear(D, D),
            nn.Tanh(),
        )

        # Continuous head 1: 2D velocity delta (Normal + tanh)
        self.move_mean = nn.Linear(D, 2)
        self.move_log_std = nn.Linear(D, 2)

        # Continuous head 2: event-triggered comm threshold (Beta in (0, 1))
        self.comm_alpha = nn.Linear(D, 1)
        self.comm_beta = nn.Linear(D, 1)

        # Discrete Entity-Pointer skill head
        self.noop_head = nn.Linear(D, 1)
        self.skill_query = nn.Linear(D, D)
        self.skill_key = nn.Linear(D, D)

        if init_weights:
            self._init_weights()

    def _init_weights(self):
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        for head in (self.move_mean, self.move_log_std, self.comm_alpha, self.comm_beta, self.noop_head):
            _ortho_init(head, gain=0.01)
        nn.init.constant_(self.move_log_std.bias, -0.5)
        # Mild initial bias toward relaying commands (moderate threshold)
        nn.init.constant_(self.comm_alpha.bias, 0.3)
        nn.init.constant_(self.comm_beta.bias, 0.3)

    def _encode_context(
        self,
        self_feat: torch.Tensor,          # (B, 21)
        ally_ctx: torch.Tensor,           # (B, K_a, 10)
        enemy_ctx: torch.Tensor,          # (B, K_e, 10)
    ) -> torch.Tensor:
        h_self = self.self_enc(self_feat)
        h_ally = self.ally_enc(ally_ctx)
        h_enemy = self.enemy_enc(enemy_ctx)

        ally_valid = ally_ctx[..., -1] > 0.5
        enemy_valid = enemy_ctx[..., -1] > 0.5
        ctx_ally = self.ally_attn(h_self, h_ally, ally_valid)
        ctx_enemy = self.enemy_attn(h_self, h_enemy, enemy_valid)
        return self.fusion(torch.cat([h_self, ctx_ally, ctx_enemy], dim=-1))

    def distribution_params(
        self,
        self_feat: torch.Tensor,
        ally_ctx: torch.Tensor,
        enemy_ctx: torch.Tensor,
        skill_cand_feats: torch.Tensor,   # (B, K_s, 10)
        skill_mask: torch.Tensor,         # (B, 1 + K_s) bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (move_mean, raw_move_log_std, comm_alpha, comm_beta, masked_skill_logits)."""
        h_ctx = self._encode_context(self_feat, ally_ctx, enemy_ctx)
        mean = self.move_mean(h_ctx)
        raw_log_std = self.move_log_std(h_ctx)

        alpha = F.softplus(self.comm_alpha(h_ctx)).squeeze(-1) + 1.05
        beta = F.softplus(self.comm_beta(h_ctx)).squeeze(-1) + 1.05

        h_cand = self.skill_cand_enc(skill_cand_feats)  # (B, K_s, D)
        q = self.skill_query(h_ctx).unsqueeze(1)        # (B, 1, D)
        k = self.skill_key(h_cand)                      # (B, K_s, D)
        cand_logits = (q * k).sum(dim=-1) / math.sqrt(float(self.hidden_dim))  # (B, K_s)
        noop_logit = self.noop_head(h_ctx)              # (B, 1)
        logits = torch.cat([noop_logit, cand_logits], dim=-1)  # (B, 1 + K_s)

        safe_mask = skill_mask.clone()
        safe_mask[..., 0] = True
        masked_logits = logits.masked_fill(~safe_mask, -1e9)
        return mean, raw_log_std, alpha, beta, masked_logits

    def _distributions(
        self,
        self_feat: torch.Tensor,
        ally_ctx: torch.Tensor,
        enemy_ctx: torch.Tensor,
        skill_cand_feats: torch.Tensor,   # (B, K_s, 10)
        skill_mask: torch.Tensor,         # (B, 1 + K_s) bool
    ) -> Tuple[Normal, Beta, Categorical]:
        mean, raw_log_std, alpha, beta, masked_logits = self.distribution_params(
            self_feat, ally_ctx, enemy_ctx, skill_cand_feats, skill_mask
        )
        log_std = torch.clamp(raw_log_std, -4.0, 1.0)
        move_dist = Normal(mean, torch.exp(log_std))
        comm_dist = Beta(alpha, beta)
        skill_dist = Categorical(logits=masked_logits)
        return move_dist, comm_dist, skill_dist

    def act(
        self,
        self_feat: torch.Tensor,
        ally_ctx: torch.Tensor,
        enemy_ctx: torch.Tensor,
        skill_cand_feats: torch.Tensor,
        skill_mask: torch.Tensor,
        *,
        deterministic: bool = False,
        ideal_broadcast: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Sample (or take deterministic) hybrid action on arbitrary leading batch dims."""
        orig_shape = self_feat.shape[:-1]
        B = math.prod(orig_shape)
        move_dist, comm_dist, skill_dist = self._distributions(
            self_feat.reshape(B, -1),
            ally_ctx.reshape(B, K_CTX_ALLIES, ENTITY_FEAT_DIM),
            enemy_ctx.reshape(B, K_CTX_ENEMIES, ENTITY_FEAT_DIM),
            skill_cand_feats.reshape(B, K_SKILL_CANDS, ENTITY_FEAT_DIM),
            skill_mask.reshape(B, 1 + K_SKILL_CANDS),
        )

        if deterministic:
            pre_move = move_dist.mean
            theta_raw = comm_dist.mean.clamp(BETA_EPS, 1.0 - BETA_EPS)
            skill_slot = skill_dist.logits.argmax(dim=-1)
        else:
            pre_move = move_dist.sample()
            theta_raw = comm_dist.sample().clamp(BETA_EPS, 1.0 - BETA_EPS)
            skill_slot = skill_dist.sample()

        move = torch.tanh(pre_move)
        logp_move = _tanh_normal_log_prob(move_dist, pre_move)
        logp_theta = torch.zeros_like(logp_move) if ideal_broadcast else comm_dist.log_prob(theta_raw)
        logp_skill = skill_dist.log_prob(skill_slot)
        logp = logp_move + logp_theta + logp_skill

        return {
            "move": move.reshape(*orig_shape, 2),
            "pre_move": pre_move.reshape(*orig_shape, 2),
            "theta": theta_raw.reshape(*orig_shape),
            "skill_slot": skill_slot.reshape(*orig_shape),
            "logp": logp.reshape(*orig_shape),
            "logp_move": logp_move.reshape(*orig_shape),
            "logp_theta": logp_theta.reshape(*orig_shape),
            "logp_skill": logp_skill.reshape(*orig_shape),
        }

    def evaluate_actions(
        self,
        self_feat: torch.Tensor,          # (B, 21)
        ally_ctx: torch.Tensor,           # (B, K_a, 10)
        enemy_ctx: torch.Tensor,          # (B, K_e, 10)
        skill_cand_feats: torch.Tensor,   # (B, K_s, 10)
        skill_mask: torch.Tensor,         # (B, 1 + K_s)
        pre_move: torch.Tensor,           # (B, 2)
        theta_raw: torch.Tensor,          # (B,) already clamped to [BETA_EPS, 1-BETA_EPS] at sampling
        skill_slot: torch.Tensor,         # (B,) int64
        *,
        ideal_broadcast: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate exact log_prob and analytical entropy on active rows ONLY."""
        move_dist, comm_dist, skill_dist = self._distributions(
            self_feat, ally_ctx, enemy_ctx, skill_cand_feats, skill_mask
        )
        logp_move = _tanh_normal_log_prob(move_dist, pre_move)
        ent_move = move_dist.entropy().sum(dim=-1)  # Gaussian analytical entropy

        if ideal_broadcast:
            logp_theta = torch.zeros_like(logp_move)
            ent_theta = torch.zeros_like(ent_move)
        else:
            t_safe = theta_raw.clamp(BETA_EPS, 1.0 - BETA_EPS)
            logp_theta = comm_dist.log_prob(t_safe)
            ent_theta = comm_dist.entropy()

        logp_skill = skill_dist.log_prob(skill_slot)
        ent_skill = skill_dist.entropy()

        return {
            "logp": logp_move + logp_theta + logp_skill,
            "logp_move": logp_move,
            "logp_theta": logp_theta,
            "logp_skill": logp_skill,
            "entropy": ent_move + ent_theta + ent_skill,
            "ent_move": ent_move,
            "ent_theta": ent_theta,
            "ent_skill": ent_skill,
        }


class LeaderActor(nn.Module):
    """Scale-invariant battlefield Commander policy with differentiable adaptive TTL gating.

    Predicts context-conditioned freshness horizons `(eff_ttl_ally, eff_ttl_enemy)` in
    `[min_adaptive_ttl, max_cache_age]` ticks, gates relayed entity slots smoothly while
    locking direct sightings (`is_direct > 0.5`) at weight `1.0`, and outputs continuous 2D
    movement every tick + 2 squad waypoints every `H_L` ticks.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        *,
        max_cache_age: int = BattleConfig.max_cache_age,
        min_adaptive_ttl: float = BattleConfig.min_adaptive_ttl,
        scripted_leader_ttl: Optional[float] = None,
        init_weights: bool = True,
    ):
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0 or (hidden_dim % 2 != 0):
            raise ValueError(f"hidden_dim must be a positive even integer, got {hidden_dim!r}")
        if isinstance(max_cache_age, (bool, np.bool_)) or not isinstance(max_cache_age, numbers.Integral) or int(max_cache_age) < 1 or int(max_cache_age) > 1_000_000:
            raise ValueError(f"max_cache_age must be an int in [1, 1_000_000], got {max_cache_age!r}")
        if (
            isinstance(min_adaptive_ttl, (bool, np.bool_))
            or not isinstance(min_adaptive_ttl, numbers.Real)
            or not math.isfinite(float(min_adaptive_ttl))
            or not (0.0 < float(min_adaptive_ttl) < float(max_cache_age))
        ):
            raise ValueError(
                f"min_adaptive_ttl must satisfy 0 < min_adaptive_ttl ({min_adaptive_ttl!r}) "
                f"< max_cache_age ({max_cache_age!r})"
            )
        eff_sttl = (
            min(float(BattleConfig.scripted_leader_ttl), float(max_cache_age))
            if scripted_leader_ttl is None
            else scripted_leader_ttl
        )
        if (
            isinstance(eff_sttl, (bool, np.bool_))
            or not isinstance(eff_sttl, numbers.Real)
            or not math.isfinite(float(eff_sttl))
            or not (0.0 < float(eff_sttl) <= float(max_cache_age))
        ):
            raise ValueError(
                f"scripted_leader_ttl must satisfy 0 < scripted_leader_ttl ({eff_sttl!r}) "
                f"<= max_cache_age ({max_cache_age!r})"
            )
        self.hidden_dim = int(hidden_dim)
        self.max_cache_age = int(max_cache_age)
        self.min_adaptive_ttl = float(min_adaptive_ttl)
        self.scripted_leader_ttl = float(eff_sttl)
        self.register_buffer("_obs_version", torch.tensor(OBS_VERSION, dtype=torch.int64))
        self.register_buffer("_max_vp", torch.tensor(MAX_VANTAGE_POINTS, dtype=torch.int64))
        self.register_buffer("_leader_entity_dim", torch.tensor(LEADER_ENTITY_FEAT_DIM, dtype=torch.int64))
        self.register_buffer("_max_cache_age", torch.tensor(self.max_cache_age, dtype=torch.int64))
        # Exact IEEE-754 float64 bit patterns in int64 -> immune to .float() / .half() / .bfloat16() casts!
        self.register_buffer(
            "_min_adaptive_ttl_bits",
            torch.tensor(_pack_float64_bits(self.min_adaptive_ttl), dtype=torch.int64),
        )
        self.register_buffer(
            "_scripted_leader_ttl_bits",
            torch.tensor(_pack_float64_bits(self.scripted_leader_ttl), dtype=torch.int64),
        )
        D = self.hidden_dim

        self.self_enc = nn.Sequential(nn.Linear(LEADER_SELF_DIM, D), nn.LayerNorm(D), nn.Tanh())
        self.ally_enc = nn.Sequential(nn.Linear(LEADER_ENTITY_FEAT_DIM, D // 2), nn.Tanh())
        self.enemy_enc = nn.Sequential(nn.Linear(LEADER_ENTITY_FEAT_DIM, D // 2), nn.Tanh())
        self.vantage_enc = nn.Sequential(nn.Linear(VANTAGE_FEAT_DIM, D // 2), nn.Tanh())

        # Context-conditioned adaptive TTL head: (h_self [D], h_v [D]) -> (ttl_ally_logit, ttl_enemy_logit)
        self.ttl_head = nn.Sequential(
            nn.Linear(D * 2, D // 2),
            nn.Tanh(),
            nn.Linear(D // 2, 2),
        )

        # D (self) + D (ally w-mean+max) + D (enemy w-mean+max) + D (vantage mean+max) + 3 (effective counts) = 4*D + 3
        self.trunk = nn.Sequential(
            nn.Linear(D * 4 + 3, D),
            nn.LayerNorm(D),
            nn.Tanh(),
            nn.Linear(D, D),
            nn.Tanh(),
        )
        self.move_mean = nn.Linear(D, 2)
        self.move_log_std = nn.Linear(D, 2)
        self.wp_mean = nn.Linear(D, NUM_SQUADS * 2)
        self.wp_log_std = nn.Linear(D, NUM_SQUADS * 2)
        if init_weights:
            self._init_weights()

    def _init_weights(self):
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        for head in (self.move_mean, self.move_log_std, self.wp_mean, self.wp_log_std):
            _ortho_init(head, gain=0.01)
        _ortho_init(self.ttl_head[-1], gain=0.1)
        # Initialize adaptive TTL around ~35 ticks (or mid-range for compact custom max_cache_age)
        span = float(self.max_cache_age) - float(self.min_adaptive_ttl)
        target_init = min(35.0, float(self.min_adaptive_ttl) + 0.5 * span)
        p0 = max(0.05, min(0.95, (target_init - float(self.min_adaptive_ttl)) / max(1e-6, span)))
        nn.init.constant_(self.ttl_head[-1].bias, math.log(p0 / (1.0 - p0)))
        nn.init.constant_(self.move_log_std.bias, -0.5)
        nn.init.constant_(self.wp_log_std.bias, -0.4)
        with torch.no_grad():
            self.wp_mean.bias.copy_(torch.tensor([0.2, 0.3, 0.2, -0.3]))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if not self._max_cache_age.is_meta and not self._min_adaptive_ttl_bits.is_meta and not self._scripted_leader_ttl_bits.is_meta:
            self.max_cache_age = int(self._max_cache_age.item())
            self.min_adaptive_ttl = _unpack_float64_bits(int(self._min_adaptive_ttl_bits.item()))
            self.scripted_leader_ttl = _unpack_float64_bits(int(self._scripted_leader_ttl_bits.item()))

    def _encode(
        self,
        leader_self: torch.Tensor,            # (B, 15)
        leader_ally_feats: torch.Tensor,      # (B, N, 12)
        leader_ally_mask: torch.Tensor,       # (B, N)
        leader_enemy_feats: torch.Tensor,     # (B, A, 12)
        leader_enemy_mask: torch.Tensor,      # (B, A)
        leader_vantage_feats: torch.Tensor,   # (B, MAX_VP, 5)
        leader_vantage_mask: torch.Tensor,    # (B, MAX_VP)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared forward encoder returning (trunk_feat, eff_ttl_ally, eff_ttl_enemy)."""
        h_self = self.self_enc(leader_self)
        h_v = _masked_mean_max(self.vantage_enc(leader_vantage_feats), leader_vantage_mask)

        # Differentiable adaptive TTL per batch item (in ticks, bounded to [min_adaptive_ttl, max_cache_age])
        ttl_logits = self.ttl_head(torch.cat([h_self, h_v], dim=-1))  # (B, 2)
        ttl_frac = torch.sigmoid(ttl_logits)
        max_ttl = float(self.max_cache_age)
        min_ttl = float(self.min_adaptive_ttl)
        eff_ttl = min_ttl + ttl_frac * (max_ttl - min_ttl)  # (B, 2)
        eff_ttl_ally = eff_ttl[:, 0]
        eff_ttl_enemy = eff_ttl[:, 1]
        ttl_norm_ally = (eff_ttl_ally / max_ttl).unsqueeze(-1)    # (B, 1)
        ttl_norm_enemy = (eff_ttl_enemy / max_ttl).unsqueeze(-1)  # (B, 1)

        # Direct sightings (ch 11 > 0.5) ALWAYS lock weight = 1.0; relayed slots use smooth sigmoid gate
        ally_age_norm = leader_ally_feats[..., 10].clamp(0.0, 1.0)
        ally_is_direct = leader_ally_feats[..., 11] > 0.5
        ally_soft = torch.sigmoid((ttl_norm_ally - ally_age_norm) / TTL_GATE_TAU)
        w_ally = torch.where(
            leader_ally_mask,
            torch.where(ally_is_direct, torch.ones_like(ally_soft), ally_soft),
            torch.zeros_like(ally_soft),
        )

        enemy_age_norm = leader_enemy_feats[..., 10].clamp(0.0, 1.0)
        enemy_is_direct = leader_enemy_feats[..., 11] > 0.5
        enemy_soft = torch.sigmoid((ttl_norm_enemy - enemy_age_norm) / TTL_GATE_TAU)
        w_enemy = torch.where(
            leader_enemy_mask,
            torch.where(enemy_is_direct, torch.ones_like(enemy_soft), enemy_soft),
            torch.zeros_like(enemy_soft),
        )

        h_a = _weighted_masked_mean_max(self.ally_enc(leader_ally_feats), leader_ally_mask, w_ally)
        h_e = _weighted_masked_mean_max(self.enemy_enc(leader_enemy_feats), leader_enemy_mask, w_enemy)

        # Effective freshness-weighted counts (prevents raw stale count leakage into trunk)
        ally_cnt = w_ally.sum(dim=-1, keepdim=True) / 20.0
        enemy_cnt = w_enemy.sum(dim=-1, keepdim=True) / 20.0
        vp_cnt = leader_vantage_mask.to(leader_self.dtype).sum(dim=-1, keepdim=True) / float(MAX_VANTAGE_POINTS)
        h = self.trunk(torch.cat([h_self, h_a, h_e, h_v, ally_cnt, enemy_cnt, vp_cnt], dim=-1))
        return h, eff_ttl_ally, eff_ttl_enemy

    def distribution_params(
        self,
        leader_self: torch.Tensor,            # (B, 15)
        leader_ally_feats: torch.Tensor,      # (B, N, 12)
        leader_ally_mask: torch.Tensor,       # (B, N)
        leader_enemy_feats: torch.Tensor,     # (B, A, 12)
        leader_enemy_mask: torch.Tensor,      # (B, A)
        leader_vantage_feats: torch.Tensor,   # (B, MAX_VP, 5)
        leader_vantage_mask: torch.Tensor,    # (B, MAX_VP)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (move_mean, move_log_std_raw, wp_mean, wp_log_std_raw) before log_std clamping."""
        h, _, _ = self._encode(
            leader_self, leader_ally_feats, leader_ally_mask,
            leader_enemy_feats, leader_enemy_mask,
            leader_vantage_feats, leader_vantage_mask,
        )
        return self.move_mean(h), self.move_log_std(h), self.wp_mean(h), self.wp_log_std(h)

    def _distributions_with_ttl(
        self,
        leader_self: torch.Tensor,
        leader_ally_feats: torch.Tensor,
        leader_ally_mask: torch.Tensor,
        leader_enemy_feats: torch.Tensor,
        leader_enemy_mask: torch.Tensor,
        leader_vantage_feats: torch.Tensor,
        leader_vantage_mask: torch.Tensor,
    ) -> Tuple[Normal, Normal, torch.Tensor, torch.Tensor]:
        h, eff_ttl_ally, eff_ttl_enemy = self._encode(
            leader_self, leader_ally_feats, leader_ally_mask,
            leader_enemy_feats, leader_enemy_mask,
            leader_vantage_feats, leader_vantage_mask,
        )
        m_dist = Normal(self.move_mean(h), torch.exp(torch.clamp(self.move_log_std(h), -4.0, 1.0)))
        w_dist = Normal(self.wp_mean(h), torch.exp(torch.clamp(self.wp_log_std(h), -4.0, 1.0)))
        return m_dist, w_dist, eff_ttl_ally, eff_ttl_enemy

    def _distributions(
        self,
        leader_self: torch.Tensor,
        leader_ally_feats: torch.Tensor,
        leader_ally_mask: torch.Tensor,
        leader_enemy_feats: torch.Tensor,
        leader_enemy_mask: torch.Tensor,
        leader_vantage_feats: torch.Tensor,
        leader_vantage_mask: torch.Tensor,
    ) -> Tuple[Normal, Normal]:
        m_dist, w_dist, _, _ = self._distributions_with_ttl(
            leader_self, leader_ally_feats, leader_ally_mask,
            leader_enemy_feats, leader_enemy_mask,
            leader_vantage_feats, leader_vantage_mask,
        )
        return m_dist, w_dist

    def act(
        self,
        leader_self: torch.Tensor,
        leader_ally_feats: torch.Tensor,
        leader_ally_mask: torch.Tensor,
        leader_enemy_feats: torch.Tensor,
        leader_enemy_mask: torch.Tensor,
        leader_vantage_feats: torch.Tensor,
        leader_vantage_mask: torch.Tensor,
        cmd_active: torch.Tensor,           # (B,) bool
        *,
        deterministic: bool = False,
    ) -> Dict[str, torch.Tensor]:
        m_dist, w_dist, eff_ttl_ally, eff_ttl_enemy = self._distributions_with_ttl(
            leader_self, leader_ally_feats, leader_ally_mask,
            leader_enemy_feats, leader_enemy_mask,
            leader_vantage_feats, leader_vantage_mask,
        )
        if deterministic:
            pre_move = m_dist.mean
            pre_wp = w_dist.mean
        else:
            pre_move = m_dist.sample()
            pre_wp = w_dist.sample()

        move = torch.tanh(pre_move)
        wp = torch.tanh(pre_wp).view(-1, NUM_SQUADS, 2)
        logp_move = _tanh_normal_log_prob(m_dist, pre_move)
        logp_wp_all = _tanh_normal_log_prob(w_dist, pre_wp)
        logp_wp = torch.where(cmd_active, logp_wp_all, torch.zeros_like(logp_wp_all))

        return {
            "move": move,
            "pre_move": pre_move,
            "waypoints": wp,
            "pre_wp": pre_wp,
            "logp_move": logp_move,
            "logp_wp": logp_wp,
            "logp": logp_move + logp_wp,
            "eff_ttl_ally": eff_ttl_ally,
            "eff_ttl_enemy": eff_ttl_enemy,
        }

    def evaluate_actions(
        self,
        leader_self: torch.Tensor,
        leader_ally_feats: torch.Tensor,
        leader_ally_mask: torch.Tensor,
        leader_enemy_feats: torch.Tensor,
        leader_enemy_mask: torch.Tensor,
        leader_vantage_feats: torch.Tensor,
        leader_vantage_mask: torch.Tensor,
        pre_move: torch.Tensor,
        pre_wp: torch.Tensor,
        cmd_active: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        m_dist, w_dist = self._distributions(
            leader_self, leader_ally_feats, leader_ally_mask,
            leader_enemy_feats, leader_enemy_mask,
            leader_vantage_feats, leader_vantage_mask,
        )
        logp_move = _tanh_normal_log_prob(m_dist, pre_move)
        ent_move = m_dist.entropy().sum(dim=-1)

        logp_wp = torch.zeros_like(logp_move)
        ent_wp = torch.zeros_like(ent_move)
        if cmd_active.any():
            sub_dist = Normal(w_dist.loc[cmd_active], w_dist.scale[cmd_active])
            logp_wp[cmd_active] = _tanh_normal_log_prob(sub_dist, pre_wp[cmd_active])
            ent_wp[cmd_active] = sub_dist.entropy().sum(dim=-1)

        return {
            "logp": logp_move + logp_wp,
            "logp_move": logp_move,
            "logp_wp": logp_wp,
            "entropy": ent_move + ent_wp,
            "ent_move": ent_move,
            "ent_wp": ent_wp,
        }


class TeamSetValue(nn.Module):
    """Centralized scale-invariant team Value function V(s) (includes relay caches, counts & vantage set)."""

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim <= 0 or (hidden_dim % 2 != 0):
            raise ValueError(f"hidden_dim must be a positive even integer, got {hidden_dim!r}")
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("_obs_version", torch.tensor(OBS_VERSION, dtype=torch.int64))
        self.register_buffer("_max_vp", torch.tensor(MAX_VANTAGE_POINTS, dtype=torch.int64))
        D = self.hidden_dim

        self.self_ent_enc = nn.Sequential(nn.Linear(CRITIC_ENTITY_DIM, D // 2), nn.Tanh())
        self.opp_ent_enc = nn.Sequential(nn.Linear(CRITIC_ENTITY_DIM, D // 2), nn.Tanh())
        self.vantage_enc = nn.Sequential(nn.Linear(VANTAGE_FEAT_DIM, D // 2), nn.Tanh())
        self.global_enc = nn.Sequential(nn.Linear(CRITIC_GLOBAL_DIM, D), nn.LayerNorm(D), nn.Tanh())

        self.head = nn.Sequential(
            nn.Linear(D * 4, D),
            nn.LayerNorm(D),
            nn.Tanh(),
            nn.Linear(D, D // 2),
            nn.Tanh(),
            nn.Linear(D // 2, 1),
        )
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        _ortho_init(self.head[-1], gain=1.0)

    def forward(
        self,
        self_entities: torch.Tensor,     # (..., A, 15)
        self_mask: torch.Tensor,         # (..., A)
        opp_entities: torch.Tensor,      # (..., A, 15)
        opp_mask: torch.Tensor,          # (..., A)
        global_feat: torch.Tensor,       # (..., 18)
        vantage_feats: torch.Tensor,     # (..., MAX_VP, 5)
        vantage_mask: torch.Tensor,      # (..., MAX_VP)
    ) -> torch.Tensor:
        h_s = _masked_mean_max(self.self_ent_enc(self_entities), self_mask)
        h_o = _masked_mean_max(self.opp_ent_enc(opp_entities), opp_mask)
        h_v = _masked_mean_max(self.vantage_enc(vantage_feats), vantage_mask)
        h_g = self.global_enc(global_feat)
        return self.head(torch.cat([h_s, h_o, h_v, h_g], dim=-1)).squeeze(-1)
