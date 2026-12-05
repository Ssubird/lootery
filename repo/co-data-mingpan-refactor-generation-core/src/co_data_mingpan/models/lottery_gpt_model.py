"""Neural model blocks for LotteryGPT."""

from __future__ import annotations

from typing import Any
import math

from co_data_mingpan.constants import KENO8_MAX_NUMBER
from co_data_mingpan.models.lottery_gpt_tokens import PAD, LotteryGPTConfig, require_torch

_torch_mod, _nn_mod, _, _ = require_torch()


class RMSNorm(_nn_mod.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        torch = _torch_mod
        self.weight = _nn_mod.Parameter(torch.ones(d_model))
        self.eps = float(eps)

    def forward(self, x):
        torch = _torch_mod
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RotaryEmbedding(_nn_mod.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        torch = _torch_mod
        if head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device):
        torch = _torch_mod
        positions = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("t,d->td", positions, self.inv_freq.to(device))
        return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def apply_rope(x, cos, sin):
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = _torch_mod.stack((x_even * cos - x_odd * sin, x_even * sin + x_odd * cos), dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(_nn_mod.Module):
    def __init__(self, config: LotteryGPTConfig) -> None:
        super().__init__()
        nn = _nn_mod
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = int(config.n_heads)
        self.head_dim = int(config.d_model // config.n_heads)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.position_encoding = str(config.position_encoding or "learned").lower()
        self.rope = RotaryEmbedding(self.head_dim) if self.position_encoding == "rope" else None

    def forward(self, x, padding_mask=None):
        torch = _torch_mod
        batch, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.rope is not None:
            cos, sin = self.rope(seq_len, x.device)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.out_proj(out)


class LotteryGPT(_nn_mod.Module):
    def __init__(self, config: LotteryGPTConfig) -> None:
        super().__init__()
        nn = _nn_mod
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.feature_encoder = build_feature_encoder(config)
        self.draw_patch_encoder = build_draw_patch_encoder(config)
        self.number_feature_encoder = build_number_feature_encoder(config)
        self.number_id_embedding = build_number_id_embedding(config)
        self.number_query = build_number_query(config)
        self.uses_builtin_transformer = config.ffn_type == "transformer"
        self.blocks = self._build_blocks(config)
        self.norm = RMSNorm(config.d_model) if config.ffn_type == "dense_modern" else nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.set_head = nn.Linear(config.d_model, KENO8_MAX_NUMBER)
        self._reset_parameters()

    def _build_blocks(self, config: LotteryGPTConfig):
        nn = _nn_mod
        if config.ffn_type == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            return nn.TransformerEncoder(layer, num_layers=config.n_layers)
        if config.ffn_type in {"dense", "dense_modern", "moe"}:
            return nn.ModuleList([LotteryGPTBlock(config) for _ in range(config.n_layers)])
        raise ValueError("ffn_type must be transformer, dense, dense_modern, or moe")

    def _reset_parameters(self) -> None:
        nn = _nn_mod
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.set_head.weight)
        nn.init.zeros_(self.set_head.bias)

    def forward(self, input_ids, *, feature_vectors=None, draw_patch_features=None, return_hidden: bool = False):
        torch = _torch_mod
        batch, seq_len = input_ids.shape
        if seq_len > self.config.block_size:
            raise ValueError(f"sequence length {seq_len} exceeds block_size={self.config.block_size}")
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch, seq_len)
        x = self.token_embedding(input_ids)
        if self.feature_encoder is not None:
            x = self._add_feature_conditioning(x, feature_vectors)
        if self.draw_patch_encoder is not None:
            x = self._add_draw_patch_conditioning(x, draw_patch_features)
        if self.uses_builtin_transformer or str(self.config.position_encoding).lower() == "learned":
            x = x + self.position_embedding(positions)
        causal_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device), diagonal=1)
        padding_mask = input_ids.eq(PAD)
        if self.uses_builtin_transformer:
            x = self.blocks(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        else:
            for block in self.blocks:
                x = block(x, causal_mask, padding_mask)
        hidden = self.norm(x)
        logits = self.lm_head(hidden)
        if return_hidden:
            return logits, hidden
        return logits

    def _add_feature_conditioning(self, x, feature_vectors):
        torch = _torch_mod
        if feature_vectors is None:
            raise ValueError("feature_vectors are required when config.feature_dim > 0")
        features = feature_vectors.to(x.device, dtype=x.dtype)
        if features.ndim != 2 or features.shape[1] != int(self.config.feature_dim):
            raise ValueError(f"expected feature_vectors shape [batch,{self.config.feature_dim}], got {tuple(features.shape)}")
        conditioned = x.clone()
        conditioned[:, 0, :] = conditioned[:, 0, :] + self.feature_encoder(features)
        return conditioned

    def _add_draw_patch_conditioning(self, x, draw_patch_features):
        if draw_patch_features is None:
            raise ValueError("draw_patch_features are required when config.draw_patch_dim > 0")
        patches = draw_patch_features.to(x.device, dtype=x.dtype)
        expected = (x.shape[0], x.shape[1], int(self.config.draw_patch_dim))
        if tuple(patches.shape) != expected:
            raise ValueError(f"expected draw_patch_features shape {expected}, got {tuple(patches.shape)}")
        return x + self.draw_patch_encoder(patches)

    def set_logits_from_hidden(self, hidden, prompt_lengths, number_features=None):
        torch = _torch_mod
        batch_ids = torch.arange(hidden.shape[0], device=hidden.device)
        positions = prompt_lengths.to(hidden.device).long().clamp(min=1, max=hidden.shape[1]) - 1
        state = hidden[batch_ids, positions]
        logits = self.set_head(state)
        if self.number_feature_encoder is None:
            return logits
        return logits + float(self.config.number_feature_weight) * self._number_covariate_logits(state, number_features)

    def _number_covariate_logits(self, state, number_features):
        torch = _torch_mod
        if number_features is None:
            raise ValueError("number_features are required when config.number_feature_dim > 0")
        features = number_features.to(state.device, dtype=state.dtype)
        expected = (state.shape[0], KENO8_MAX_NUMBER, int(self.config.number_feature_dim))
        if tuple(features.shape) != expected:
            raise ValueError(f"expected number_features shape {expected}, got {tuple(features.shape)}")
        ids = torch.arange(KENO8_MAX_NUMBER, device=state.device)
        items = self.number_id_embedding(ids).unsqueeze(0) + self.number_feature_encoder(features)
        query = self.number_query(state).unsqueeze(1)
        return (items * query).sum(dim=-1) / math.sqrt(float(self.config.d_model))

    def auxiliary_loss(self):
        torch = _torch_mod
        losses = []
        if isinstance(self.blocks, _nn_mod.ModuleList):
            for block in self.blocks:
                ffn = getattr(block, "ffn", None)
                value = getattr(ffn, "last_aux_loss", None)
                if value is not None:
                    losses.append(value)
        if not losses:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return sum(losses) / len(losses)

    def moe_diagnostics(self) -> dict[str, Any]:
        diagnostics = []
        if isinstance(self.blocks, _nn_mod.ModuleList):
            for index, block in enumerate(self.blocks):
                ffn = getattr(block, "ffn", None)
                if hasattr(ffn, "diagnostics"):
                    item = ffn.diagnostics()
                    if item:
                        item = dict(item)
                        item["layer"] = index
                        diagnostics.append(item)
        return {"layers": diagnostics}


class LotteryGPTBlock(_nn_mod.Module):
    def __init__(self, config: LotteryGPTConfig) -> None:
        super().__init__()
        nn = _nn_mod
        norm = RMSNorm if config.ffn_type == "dense_modern" else nn.LayerNorm
        self.norm_attn = norm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm_ffn = norm(config.d_model)
        self.ffn = build_ffn(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, causal_mask, padding_mask):
        _ = causal_mask
        attn_out = self.attn(self.norm_attn(x), padding_mask=padding_mask)
        x = x + self.dropout(attn_out)
        return x + self.dropout(self.ffn(self.norm_ffn(x)))


def build_ffn(config: LotteryGPTConfig):
    if config.ffn_type == "dense":
        return DenseFFN(config)
    if config.ffn_type == "dense_modern":
        return SwiGLUFFN(config)
    if config.ffn_type == "moe":
        return SparseMoEFFN(config)
    raise ValueError(f"custom block does not support ffn_type={config.ffn_type}")


def build_feature_encoder(config: LotteryGPTConfig):
    nn = _nn_mod
    if int(config.feature_dim) <= 0:
        return None
    return nn.Sequential(
        nn.LayerNorm(int(config.feature_dim)),
        nn.Linear(int(config.feature_dim), config.d_model),
        nn.GELU(),
        nn.Linear(config.d_model, config.d_model),
    )


def build_draw_patch_encoder(config: LotteryGPTConfig):
    nn = _nn_mod
    if int(config.draw_patch_dim) <= 0:
        return None
    return nn.Sequential(
        nn.LayerNorm(int(config.draw_patch_dim)),
        nn.Linear(int(config.draw_patch_dim), config.d_model),
        nn.GELU(),
        nn.Linear(config.d_model, config.d_model),
    )


def build_number_feature_encoder(config: LotteryGPTConfig):
    nn = _nn_mod
    if int(config.number_feature_dim) <= 0:
        return None
    return nn.Sequential(
        nn.LayerNorm(int(config.number_feature_dim)),
        nn.Linear(int(config.number_feature_dim), config.d_model),
        nn.GELU(),
        nn.Linear(config.d_model, config.d_model),
    )


def build_number_id_embedding(config: LotteryGPTConfig):
    if int(config.number_feature_dim) <= 0:
        return None
    return _nn_mod.Embedding(KENO8_MAX_NUMBER, config.d_model)


def build_number_query(config: LotteryGPTConfig):
    if int(config.number_feature_dim) <= 0:
        return None
    return _nn_mod.Linear(config.d_model, config.d_model, bias=False)


class DenseFFN(_nn_mod.Module):
    def __init__(self, config: LotteryGPTConfig) -> None:
        super().__init__()
        nn = _nn_mod
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.dim_feedforward),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim_feedforward, config.d_model),
        )

    def forward(self, x):
        return self.net(x)


class SwiGLUFFN(_nn_mod.Module):
    def __init__(self, config: LotteryGPTConfig) -> None:
        super().__init__()
        nn = _nn_mod
        hidden = int(config.dim_feedforward)
        self.w_gate = nn.Linear(config.d_model, hidden, bias=False)
        self.w_value = nn.Linear(config.d_model, hidden, bias=False)
        self.w_out = nn.Linear(hidden, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        torch = _torch_mod
        return self.w_out(self.dropout(torch.nn.functional.silu(self.w_gate(x)) * self.w_value(x)))


class SparseMoEFFN(_nn_mod.Module):
    def __init__(self, config: LotteryGPTConfig) -> None:
        super().__init__()
        nn = _nn_mod
        if config.moe_top_k <= 0 or config.moe_top_k > config.moe_num_experts:
            raise ValueError("moe_top_k must be in [1, moe_num_experts]")
        expert_config = LotteryGPTConfig(**{**config.__dict__, "ffn_type": "dense"})
        self.router = nn.Linear(config.d_model, config.moe_num_experts, bias=False)
        self.experts = nn.ModuleList([DenseFFN(expert_config) for _ in range(config.moe_num_experts)])
        self.top_k = int(config.moe_top_k)
        self.num_experts = int(config.moe_num_experts)
        self.last_aux_loss = None
        self.last_router_entropy = None
        self.last_expert_fraction = None
        self.last_expert_importance = None

    def forward(self, x):
        torch = _torch_mod
        original_shape = x.shape
        flat = x.reshape(-1, original_shape[-1])
        route_probs = torch.softmax(self.router(flat), dim=-1)
        weights, expert_ids = torch.topk(route_probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        output = torch.zeros_like(flat)
        selected_any = torch.zeros((flat.shape[0], self.num_experts), dtype=route_probs.dtype, device=flat.device)
        for expert_index, expert in enumerate(self.experts):
            selected = expert_ids.eq(expert_index)
            if bool(selected.any()):
                rows, slots = selected.nonzero(as_tuple=True)
                output.index_add_(0, rows, expert(flat[rows]) * weights[rows, slots].unsqueeze(-1))
                selected_any[:, expert_index] = selected.any(dim=-1).to(route_probs.dtype)
        self._record_diagnostics(route_probs, selected_any)
        return output.reshape(original_shape)

    def _record_diagnostics(self, route_probs, selected_any) -> None:
        importance = route_probs.mean(dim=0)
        fraction = selected_any.mean(dim=0)
        self.last_aux_loss = self.num_experts * _torch_mod.sum(importance * fraction)
        self.last_router_entropy = (-(route_probs * route_probs.clamp_min(1e-9).log()).sum(dim=-1).mean()).detach()
        self.last_expert_fraction = fraction.detach()
        self.last_expert_importance = importance.detach()

    def diagnostics(self) -> dict[str, Any]:
        if self.last_expert_fraction is None:
            return {}
        return {
            "router_entropy": round(float(self.last_router_entropy.detach().cpu()), 6),
            "expert_token_fraction": [round(float(x), 6) for x in self.last_expert_fraction.detach().cpu().tolist()],
            "expert_importance": [round(float(x), 6) for x in self.last_expert_importance.detach().cpu().tolist()],
            "load_balance_loss": round(float(self.last_aux_loss.detach().cpu()), 6) if self.last_aux_loss is not None else 0.0,
        }
