import torch
import torch.nn as nn
import torch.nn.functional as F


class CAFFusion(nn.Module):
    def __init__(self, audio_channels=256, video_channels=512, heads=4):
        super().__init__()
        self.heads = heads

        self.p1 = nn.Sequential(
            nn.Conv2d(
                audio_channels, audio_channels, kernel_size=1, groups=audio_channels
            ),
            nn.GroupNorm(1, audio_channels),
        )
        self.p2 = nn.Sequential(
            nn.Conv2d(
                audio_channels, audio_channels, kernel_size=1, groups=audio_channels
            ),
            nn.GroupNorm(1, audio_channels),
        )
        self.f1 = nn.Sequential(
            nn.Conv1d(
                video_channels,
                audio_channels * heads,
                kernel_size=1,
                groups=audio_channels,
            ),
            nn.GroupNorm(1, audio_channels * heads),
        )
        self.f2 = nn.Sequential(
            nn.Conv1d(
                video_channels, audio_channels, kernel_size=1, groups=audio_channels
            ),
            nn.GroupNorm(1, audio_channels),
        )

    def forward(self, a, v):
        """
        Args:
            a: (B, C_a, T_a, F) audio features
            v: (B, C_v, T_v)    visual features
        Returns:
            (B, C_a, T_a, F)
        """
        batch, channels, length = a.shape[:3]

        a_val = self.p1(a)  # (B, C_a, T_a, F)
        v_h = self.f1(v)
        v_h = v_h.view(batch, channels, self.heads, -1)  # (B, C_a, h, T_v)
        v_m = v_h.mean(dim=2)  # (B, C_a, T_v)

        v_attn = torch.softmax(v_m, dim=1)
        v_attn = F.interpolate(v_attn, size=length, mode="nearest")  # (B, C_a, T_a)
        f1 = v_attn.unsqueeze(-1) * a_val

        a_gate = F.relu(self.p2(a))  # (B, C_a, T_a, F)

        v_key = self.f2(v)  # (B, C_a, T_v)
        v_key = F.interpolate(v_key, size=length, mode="nearest")  # (B, C_a, T_a)
        f2 = a_gate * v_key.unsqueeze(-1)  # (B, C_a, T_a, F)

        return f1 + f2
