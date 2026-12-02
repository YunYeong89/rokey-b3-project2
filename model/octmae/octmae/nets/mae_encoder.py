# Ported from TRI-ML/OctMAE (CC BY-NC 4.0, commit 98bbd21): xformers BlockDiagonalMask -> mha.block_mask.
from typing import Sequence

import torch as th
from torch import nn

from octmae.nets.blocks import MAEBlock
from octmae.nets.mha import block_mask


class MAEEncoder(nn.Module):

    def __init__(self, config) -> None:
        super(MAEEncoder, self).__init__()

        self.num_layers = config.num_enc_layers
        encoders = []
        for _ in range(self.num_layers):
            block = MAEBlock(config, attn_type='self')
            encoders.append(block)
        self.encoders = nn.Sequential(*encoders)

    def forward(self, x: th.Tensor, x_index: th.Tensor, x_length: Sequence[int]):
        x, x_index = x.unsqueeze(0), x_index.unsqueeze(0)
        attn_bias = block_mask(x_length, x_length, x.device)
        for encoder in self.encoders:
            x = encoder(x, x_index, attn_bias)
        return x[0]
