# Ported from TRI-ML/OctMAE (CC BY-NC 4.0, commit 98bbd21) to run without xformers: the xformers 0.0.24
# components it used (Residual, PreNorm, feedforward MLP) are re-implemented with the same submodule names, so the
# checkpoint keys (wrap_att.layer.norm, wrap_att.layer.sublayer, ...mlp.0 / mlp.3) load unchanged. PreNorm's norm is
# the triton FusedLayerNorm (eps 1e-6) xformers picks on the A100-class GPUs it was trained on.
from typing import Optional

import torch as th
from torch import nn

from octmae.nets.mha import MHA


class Residual(nn.Module):
    """xformers.components.Residual (scale None) around a PreNorm."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, inputs, **kwargs):
        return inputs[0] + self.layer(inputs=inputs, **kwargs)


class PreNorm(nn.Module):
    """xformers.components.PreNorm: every input is normalized (once when they are the same tensor)."""

    def __init__(self, d_norm: int, sublayer: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(d_norm, eps=1e-6)
        self.sublayer = sublayer

    def forward(self, inputs, **kwargs):
        ids = [id(x) for x in inputs]
        if ids.count(ids[0]) == len(ids):
            x_norm = self.norm(inputs[0])
            inputs_normed = [x_norm for _ in inputs]
        else:
            inputs_normed = [self.norm(x_) for x_ in inputs]
        return self.sublayer(*inputs_normed, **kwargs)


class MLP(nn.Module):
    """xformers.components.feedforward.mlp.MLP."""

    def __init__(self, dim_model: int, dropout: float, activation: str, hidden_layer_multiplier: int, bias=True):
        super().__init__()
        assert activation == 'gelu'
        dim_mlp = hidden_layer_multiplier * dim_model
        self.mlp = nn.Sequential(
            nn.Linear(in_features=dim_model, out_features=dim_mlp, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_features=dim_mlp, out_features=dim_model, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: th.Tensor) -> th.Tensor:
        return self.mlp(inputs)


def _get_ln_factory(d_model: int):
    """
    Handle all the supported residual path configurations.

    ..Note: we return the appropriate constructor, not an actual layer
    """

    def ln_factory(sublayer: nn.Module):
        return Residual(layer=PreNorm(d_model, sublayer))

    return ln_factory


class MAEBlock(nn.Module):

    def __init__(self, config, attn_type='self') -> None:
        super(MAEBlock, self).__init__()

        ln_factory = _get_ln_factory(config.dim_mae)
        mha = MHA(config, attn_type)
        feedforward = MLP(config.dim_mae, config.ff_dropout, config.ff_activation, config.ff_hidden_layer_multiplier)
        self.wrap_att = ln_factory(mha)
        self.wrap_ff = ln_factory(feedforward)
        self.attn_type = attn_type

    def forward(self, x: th.Tensor, x_index: th.Tensor, attn_bias: Optional[th.Tensor],
                y: Optional[th.Tensor] = None, y_index: Optional[th.Tensor] = None):
        if self.attn_type == 'self':
            x = self.wrap_att(inputs=[x], x_index=x_index, attn_bias=attn_bias)
        else:
            x = self.wrap_att(inputs=[x, y], x_index=x_index, y_index=y_index, attn_bias=attn_bias)
        x = self.wrap_ff(inputs=[x])
        return x
