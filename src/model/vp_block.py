import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.layers import AttentionBlock1d, ConvFFN, TFAR1d


class VPBlock(nn.Module):
    def __init__(
        self,
        in_channels=512,
        hidden=64,
        num_levels=4,
        kernel_size=3,
        num_heads=8,
        ffn_hidden=128,
        dropout=0.1,
    ):
        super().__init__()

        self.proj_in = nn.Sequential(
            nn.Conv1d(in_channels, hidden, 1), nn.BatchNorm1d(hidden)
        )
        self.downsample = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        hidden,
                        hidden,
                        kernel_size,
                        stride=2,
                        padding=kernel_size // 2,
                        groups=hidden,
                    ),
                    nn.BatchNorm1d(hidden),
                )
                for _ in range(num_levels - 1)
            ]
        )
        self.attn = AttentionBlock1d(hidden, num_heads, ffn_hidden, dropout)
        self.fusion_global = nn.ModuleList(
            [TFAR1d(hidden, kernel_size) for _ in range(num_levels)]
        )
        self.fusion_up = nn.ModuleList(
            [TFAR1d(hidden, kernel_size) for _ in range(num_levels - 1)]
        )
        self.proj_out = nn.Conv1d(hidden, in_channels, 1)

    def forward(self, v):
        # (B, 512, T)
        x = self.proj_in(v)  # (B, 64, 50)

        feats = [x]
        for down in self.downsample:
            feats.append(down(feats[-1]))  # 50 -> 25 -> 13 -> 7

        length = feats[-1].shape[-1]
        g = sum(F.adaptive_avg_pool1d(f, length) for f in feats)  # (B, 64, 7)

        g = self.attn(g)  # (B, 64, 7)
        fused = [tfar(f, g) for tfar, f in zip(self.fusion_global, feats)]

        y = fused[-1]  # (B, 64, 7)
        for i in reversed(range(len(self.fusion_up))):
            y = self.fusion_up[i](fused[i], y) + feats[i]  # upsampling 7 -> ... -> 50
        return v + self.proj_out(y)
