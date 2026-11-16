import torch
import torch.nn as nn
import torch.nn.functional as F


def _dw_conv_bn(channels, kernel_size):
    seq = nn.Sequential(
        nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        ),
        nn.BatchNorm1d(channels),
    )
    return seq


class TFAR1d(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()

        self.w1 = _dw_conv_bn(channels=channels, kernel_size=kernel_size)
        self.w2 = _dw_conv_bn(channels=channels, kernel_size=kernel_size)
        self.w3 = _dw_conv_bn(channels=channels, kernel_size=kernel_size)

    def forward(self, m, n):
        length = m.shape[-1]
        gate = F.interpolate(torch.sigmoid(self.w1(n)), size=length, mode="nearest")
        bias = F.interpolate(self.w3(n), size=length, mode="nearest")
        return gate * self.w2(m) + bias


class ConvFFN(nn.Module):
    def __init__(self, channels, hidden=128, kernel_size=3, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.BatchNorm1d(hidden),
            nn.Conv1d(
                hidden,
                hidden,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=hidden,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class AttentionBlock1d(nn.Module):
    def __init__(self, channels, num_heads=8, ffn_hidden=128, dropout=0.1):
        super().__init__()

        self.norm = nn.LayerNorm(channels)
        self.mhsa = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.ffn = ConvFFN(channels, hidden=ffn_hidden, dropout=dropout)

    def forward(self, x):
        y = x.transpose(1, 2)  # (B, D, L) -> (B, L, D)
        y = self.norm(y)
        y, _ = self.mhsa(y, y, y)
        x = x + self.dropout(y).transpose(1, 2)  # res connection -> (B, D, L)
        x = x + self.ffn(x)  # another res connection
        return x


class TFAR2d(nn.Module):
    def __init__(self, channels, kernel_size=4):
        super().__init__()

        def make_net():
            return nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    padding="same",
                    groups=channels,
                ),
                nn.GroupNorm(1, channels),
            )

        self.w1 = make_net()
        self.w2 = make_net()
        self.w3 = make_net()

    def forward(self, m, n):
        size = m.shape[-2:]
        gate = F.interpolate(
            torch.sigmoid(self.w1(n)),
            size=size,
            mode="nearest",
        )
        bias = F.interpolate(
            self.w3(n),
            size=size,
            mode="nearest",
        )
        return gate * self.w2(m) + bias
