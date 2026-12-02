# Ported from TRI-ML/OctMAE (CC BY-NC 4.0, commit 98bbd21) to run without xformers / CUDA:
# xformers.ops.memory_efficient_attention -> torch scaled_dot_product_attention (same default 1/sqrt(head_dim)
# scale, a block-diagonal attn_bias -> a boolean mask), and the rotary_embedding_torch==0.3.5 pieces it used
# (RotaryEmbedding with freqs_for='pixel', apply_rotary_emb) vendored with the same parameter name `freqs`.
from math import pi

import torch as th
from torch import nn
import torch.nn.functional as F


def rotate_half(x):
    """rotary_embedding_torch 0.3.5: pairs (2i, 2i+1) -> (-x_{2i+1}, x_{2i})."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return th.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_emb(freqs, t, start_index=0, scale=1., seq_dim=-2):
    """rotary_embedding_torch 0.3.5 apply_rotary_emb (freqs[-seq_len:] slices the leading batch dim of 1 here)."""
    rot_dim, seq_len = freqs.shape[-1], t.shape[seq_dim]
    freqs = freqs[-seq_len:].to(t)
    end_index = start_index + rot_dim
    assert rot_dim <= t.shape[-1], f'feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}'
    t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]
    t = (t * freqs.cos() * scale) + (rotate_half(t) * freqs.sin() * scale)
    return th.cat((t_left, t, t_right), dim=-1)


class RotaryEmbedding(nn.Module):
    """rotary_embedding_torch 0.3.5 RotaryEmbedding(dim, freqs_for='pixel', max_freq) forward(t)."""

    def __init__(self, dim, freqs_for='pixel', max_freq=10):
        super().__init__()
        assert freqs_for == 'pixel'
        self.freqs = nn.Parameter(th.linspace(1., max_freq / 2, dim // 2) * pi, requires_grad=False)

    def forward(self, t):
        freqs = t.type(self.freqs.dtype)[..., None] * self.freqs
        return freqs.repeat_interleave(2, dim=-1)


def block_mask(q_lengths, kv_lengths, device):
    """Boolean (S_q, S_kv) mask of xformers BlockDiagonalMask.from_seqlens (True = attend); None for one block."""
    if len(q_lengths) == 1:
        return None
    q_id = th.repeat_interleave(th.arange(len(q_lengths), device=device), th.as_tensor(q_lengths, device=device))
    kv_id = th.repeat_interleave(th.arange(len(kv_lengths), device=device), th.as_tensor(kv_lengths, device=device))
    return q_id[:, None] == kv_id[None]


# Move head forward and fold into batch dim. dimensions become (B, nh, S, hs)
def _split_heads(t: th.Tensor, B: int, S: int, H: int, Hs: int):
    return t.view(B, S, H, Hs)


class MHA(nn.Module):

    def __init__(self, config, attn_type='self') -> None:
        super(MHA, self).__init__()
        self.num_heads = config.num_heads    # 4
        self.dim_mae = config.dim_mae    # 128
        self.head_dim = self.dim_mae // self.num_heads
        self.max_freq = 1 << config.min_lod
        self.attn_type = attn_type
        if attn_type == 'self':
            self.qkv_proj = nn.Linear(self.dim_mae, 3 * self.dim_mae, bias=True)
        else:
            self.q_proj = nn.Linear(self.dim_mae, self.dim_mae, bias=True)
            self.kv_proj = nn.Linear(self.dim_mae, 2 * self.dim_mae, bias=True)
        self.resid_drop = nn.Dropout(config.resid_dropout, inplace=False)
        self.proj = nn.Linear(self.dim_mae, self.dim_mae, bias=True)
        self.rotary_embeddings = RotaryEmbedding(dim=config.pos_emb_dim, freqs_for='pixel', max_freq=self.max_freq)

    def rotary_positional_encode(self, x, voxel_index):
        """
        x: (B, N, Hs, D)
        voxel_index: (B, N, 3)
        """
        freqs_x = self.rotary_embeddings(voxel_index[:, :, 0])
        freqs_y = self.rotary_embeddings(voxel_index[:, :, 1])
        freqs_z = self.rotary_embeddings(voxel_index[:, :, 2])
        freqs = th.cat((freqs_x, freqs_y, freqs_z), dim=-1)
        freqs = freqs.unsqueeze(2).repeat(1, 1, self.num_heads, 1)
        return apply_rotary_emb(freqs, x)

    def forward(self, x, y=None, x_index=None, y_index=None, attn_bias=None):

        B, S_q, _ = x.size()

        if self.attn_type == 'self':
            qkv = self.qkv_proj(x)
            qkv = _split_heads(qkv, B, S_q, self.num_heads, 3 * self.head_dim)
            q, k, v = qkv.chunk(3, dim=-1)
            y_index = x_index
        else:
            S_kv = y.shape[1]
            q = self.q_proj(x)
            kv = self.kv_proj(y)
            q = _split_heads(q, B, S_q, self.num_heads, self.head_dim)
            kv = _split_heads(kv, B, S_kv, self.num_heads, 2 * self.head_dim)
            k, v = kv.chunk(2, dim=-1)

        q = self.rotary_positional_encode(q, x_index)
        k = self.rotary_positional_encode(k, y_index)
        # (B, S, H, Hs) as xformers takes it; SDPA wants (B, H, S, Hs)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=attn_bias).transpose(1, 2)

        y = y.to(q.dtype)
        y = (y.reshape(B, S_q, self.num_heads, self.head_dim).flatten(start_dim=2, end_dim=3))
        y = self.resid_drop(self.proj(y))
        return y
