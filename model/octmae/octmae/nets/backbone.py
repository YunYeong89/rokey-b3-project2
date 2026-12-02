# The parts of segmentation_models_pytorch 0.3.3 (MIT License, Copyright (c) 2019 Pavel Iakubovskii) that
# OctMAE's RGB backbone uses: smp.Unet(encoder_name='resnext50_32x4d', classes=32) with its default decoder,
# vendored with the same module names (checkpoint keys backbone.encoder.*, backbone.decoder.blocks.*,
# backbone.segmentation_head.*). smp 0.3.3 itself pins timm==0.9.2, which would clash with this environment, and
# its weights come from the OctMAE checkpoint (no ImageNet download).
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.resnet import Bottleneck, ResNet


class ResNetEncoder(ResNet):
    """smp.encoders.resnet.ResNetEncoder: the stage outputs (identity, stride 2, 4, 8, 16, 32)."""

    def __init__(self, out_channels, depth=5, **kwargs):
        super().__init__(**kwargs)
        self._depth = depth
        self._out_channels = out_channels
        del self.fc
        del self.avgpool

    @property
    def out_channels(self):
        return self._out_channels[: self._depth + 1]

    def get_stages(self):
        return [
            nn.Identity(),
            nn.Sequential(self.conv1, self.bn1, self.relu),
            nn.Sequential(self.maxpool, self.layer1),
            self.layer2,
            self.layer3,
            self.layer4,
        ]

    def forward(self, x):
        stages = self.get_stages()
        features = []
        for i in range(self._depth + 1):
            x = stages[i](x)
            features.append(x)
        return features


class Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, use_batchnorm=True):
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                         bias=not use_batchnorm)
        bn = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        super().__init__(conv, bn, nn.ReLU(inplace=True))


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_batchnorm=True):
        super().__init__()
        self.conv1 = Conv2dReLU(in_channels + skip_channels, out_channels, kernel_size=3, padding=1,
                                use_batchnorm=use_batchnorm)
        self.attention1 = nn.Identity()  # attention_type None
        self.conv2 = Conv2dReLU(out_channels, out_channels, kernel_size=3, padding=1, use_batchnorm=use_batchnorm)
        self.attention2 = nn.Identity()

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
            x = self.attention1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention2(x)
        return x


class UnetDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, use_batchnorm=True):
        super().__init__()
        encoder_channels = encoder_channels[1:][::-1]  # drop the identity skip, start from the encoder head
        head_channels = encoder_channels[0]
        in_channels = [head_channels] + list(decoder_channels[:-1])
        skip_channels = list(encoder_channels[1:]) + [0]
        self.center = nn.Identity()
        self.blocks = nn.ModuleList([DecoderBlock(i, s, o, use_batchnorm)
                                     for i, s, o in zip(in_channels, skip_channels, decoder_channels)])

    def forward(self, *features):
        features = features[1:][::-1]
        head, skips = features[0], features[1:]
        x = self.center(head)
        for i, decoder_block in enumerate(self.blocks):
            x = decoder_block(x, skips[i] if i < len(skips) else None)
        return x


class Unet(nn.Module):
    """smp.Unet(encoder_name='resnext50_32x4d', encoder_depth=5, decoder_channels=(256, 128, 64, 32, 16),
    in_channels=3, classes) without activation or auxiliary head."""

    output_stride = 32

    def __init__(self, classes, decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = ResNetEncoder(out_channels=(3, 64, 256, 512, 1024, 2048), block=Bottleneck,
                                     layers=[3, 4, 6, 3], groups=32, width_per_group=4)
        self.decoder = UnetDecoder(self.encoder.out_channels, decoder_channels)
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], classes, kernel_size=3, padding=1), nn.Identity(), nn.Identity())

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % self.output_stride or w % self.output_stride:
            raise RuntimeError(f'Image height and width must be divisible by {self.output_stride}, got {h}x{w}.')
        return self.segmentation_head(self.decoder(*self.encoder(x)))
