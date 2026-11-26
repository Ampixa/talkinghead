# coding: utf-8

"""
Spade decoder(G) defined in the paper, which input the warped feature to generate the animated image.
"""

import torch
from torch import nn
import torch.nn.functional as F
from .util import SPADEResnetBlock


class SPADEDecoder(nn.Module):
    def __init__(
        self,
        upscale=2,
        max_features=512,
        block_expansion=64,
        out_channels=64,
        num_down_blocks=2,
        n_middle=6,  # distillation students keep fewer middle blocks; 6 = shipped decoder (same state-dict keys)
        spade_low_res=False,  # students: SPADE gamma/beta at 64x64 in up_0/up_1 (see util.SPADE)
        mid_ch=None,  # channel-pruned students (teacher defaults: 512 middle, 256 up_0, 64 = out_channels, 128 hidden)
        up0_ch=None,
        spade_hidden=128,
        spectral=True,  # False for channel-pruned students (see util.SPADEResnetBlock)
    ):
        for i in range(num_down_blocks):
            input_channels = min(max_features, block_expansion * (2 ** (i + 1)))
        self.upscale = upscale
        super().__init__()
        norm_G = "spadespectralinstance"
        label_num_channels = input_channels  # 256

        mid = mid_ch or 2 * input_channels
        u0 = up0_ch or input_channels
        sh = spade_hidden
        self.fc = nn.Conv2d(input_channels, mid, 3, padding=1)
        self.n_middle = n_middle
        for i in range(n_middle):
            setattr(self, f"G_middle_{i}", SPADEResnetBlock(mid, mid, norm_G, label_num_channels, spade_hidden=sh, spectral=spectral))
        self.up_0 = SPADEResnetBlock(
            mid, u0, norm_G, label_num_channels, spade_low_res=spade_low_res, spade_hidden=sh, spectral=spectral
        )
        self.up_1 = SPADEResnetBlock(
            u0, out_channels, norm_G, label_num_channels, spade_low_res=spade_low_res, spade_hidden=sh, spectral=spectral
        )
        self.up = nn.Upsample(scale_factor=2)

        if self.upscale is None or self.upscale <= 1:
            self.conv_img = nn.Conv2d(out_channels, 3, 3, padding=1)
        else:
            self.conv_img = nn.Sequential(
                nn.Conv2d(out_channels, 3 * (2 * 2), kernel_size=3, padding=1),
                nn.PixelShuffle(upscale_factor=2),
            )

    def forward(self, feature):
        seg = feature  # Bx256x64x64
        x = self.fc(feature)  # Bx512x64x64
        for i in range(self.n_middle):
            x = getattr(self, f"G_middle_{i}")(x, seg)

        x = self.up(x)  # Bx512x64x64 -> Bx512x128x128
        x = self.up_0(x, seg)  # Bx512x128x128 -> Bx256x128x128
        x = self.up(x)  # Bx256x128x128 -> Bx256x256x256
        x = self.up_1(x, seg)  # Bx256x256x256 -> Bx64x256x256

        x = self.conv_img(F.leaky_relu(x, 2e-1))  # Bx64x256x256 -> Bx3xHxW
        x = torch.sigmoid(x)  # Bx3xHxW

        return x
    
