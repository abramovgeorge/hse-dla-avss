import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.layers import TFAR2d


class AxisRNN(nn.Module):
    def __init__(
        self,
        num_channels=64,
        hidden_size=32,
        num_layers=4,
        kernel_size=8,
    ):
        super().__init__()

        self.kernel_size = kernel_size

        self.norm = nn.LayerNorm(num_channels * kernel_size)

        self.rnn = nn.LSTM(
            num_channels * kernel_size, hidden_size, num_layers, bidirectional=True
        )

        self.restore = nn.ConvTranspose1d(2 * hidden_size, num_channels, kernel_size)

    def forward(self, x):
        """
        Args:
            x: hidden states, shape (N, D, L)
        Returns:
            processed hidden states, shape (N, D, L)
        """
        res = x
        n, channels, length = x.shape
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left

        x = F.pad(x, (pad_left, pad_right))
        x = x.unfold(-1, self.kernel_size, 1)  # (N, D, L, K)
        x = x.permute(2, 0, 1, 3)  # (L, N, D, K)
        x = x.reshape(length, n, channels * self.kernel_size)  # (L, N, D * K)
        x, _ = self.rnn(self.norm(x))  # (L, N, 2 * hidden_size)

        x = x.permute(1, 2, 0)  # (N, 2 * hidden_size, L)
        x = self.restore(x)  # (N, D, L + K - 1)
        x = x[..., pad_left : pad_left + length]  # (N, D, L)

        return res + x


class DualPathRNN(nn.Module):
    def __init__(
        self,
        num_channels=64,
        hidden_size=32,
        num_layers=4,
        kernel_size=8,
    ):
        super().__init__()

        self.freq_rnn = AxisRNN(num_channels, hidden_size, num_layers, kernel_size)
        self.time_rnn = AxisRNN(num_channels, hidden_size, num_layers, kernel_size)

    def forward(self, x):
        """
        Args:
            x: features, shape (B, C, T, F)
        Returns:
            processed features, shape (B, C, T, F)
        """
        batch_size, channels, time, freqs = x.shape

        x = x.permute(0, 2, 1, 3)  # (B, T, C, F)
        x = x.reshape(batch_size * time, channels, freqs)
        x = self.freq_rnn(x)
        x = x.reshape(batch_size, time, channels, freqs)
        x = x.permute(0, 2, 1, 3)  # (B, C, T, F)

        x = x.permute(0, 3, 1, 2)  # (B, F, C, T)
        x = x.reshape(batch_size * freqs, channels, time)
        x = self.time_rnn(x)
        x = x.reshape(batch_size, freqs, channels, time)  # (B, F, C, T)

        return x.permute(0, 2, 3, 1)


class Transpose(nn.Module):
    def __init__(self, dim0, dim1):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x):
        return x.transpose(self.dim0, self.dim1)


class TFAttention(nn.Module):
    def __init__(self, num_channels, n_freqs, num_heads=4, qk_dim=512):
        super().__init__()

        assert (
            num_channels % num_heads == 0
        ), "Number of channels must be divisible by the number of heads"

        self.num_channels = num_channels
        self.value_channels = num_channels // num_heads

        qk_channels = (qk_dim + n_freqs - 1) // n_freqs

        def make_net(out_channels):
            return nn.Sequential(
                nn.Conv2d(num_channels, out_channels, kernel_size=1),
                nn.PReLU(),
                Transpose(1, 2),  # (B, C, T, F) -> (B, T, C, F)
                nn.LayerNorm((out_channels, n_freqs)),
                Transpose(1, 2),  # (B, T, C, F) -> (B, C, T, F)
            )

        self.queries = nn.ModuleList([make_net(qk_channels) for _ in range(num_heads)])
        self.keys = nn.ModuleList([make_net(qk_channels) for _ in range(num_heads)])
        self.values = nn.ModuleList(
            [make_net(self.value_channels) for _ in range(num_heads)]
        )
        self.output = make_net(num_channels)

    def forward(self, x, lengths):
        """
        Args:
            x: features, shape (B, С, T, F)
            lengths: lengths along time, shape (B)
        Returns:
            processed features, shape (B, С, T, F)
        """
        batch_size, _, time, freqs = x.shape

        valid = torch.arange(time, device=x.device)[None, :] < lengths[:, None]
        attention_mask = valid[:, None, None, :].to(device=x.device)

        def stack_heads(nets):
            projs = torch.stack([net(x) for net in nets], dim=1)  # (B, H, D_head, T, F)
            return projs.permute(0, 1, 3, 2, 4).flatten(3)  # (B, H, T, D_head * F)

        q = stack_heads(self.queries)
        k = stack_heads(self.keys)
        v = stack_heads(self.values)

        atn = F.scaled_dot_product_attention(q, k, v, attention_mask)
        atn = atn.reshape(
            batch_size,
            len(self.values),
            time,
            self.value_channels,
            freqs,
        )  # (B, H, T, D_v, F)
        atn = atn.permute(0, 1, 3, 2, 4)  # (B, H, D_v, T, F)
        atn = atn.reshape(
            batch_size,
            self.num_channels,
            time,
            freqs,
        )

        return x + self.output(atn)


class RTFSBlock(nn.Module):
    def __init__(
        self,
        in_channels=256,
        num_channels=64,
        n_freqs=201,
        num_levels=2,
        rnn_hidden_size=32,
        rnn_num_layers=4,
        rnn_kernel_size=8,
        num_heads=4,
        qk_dim=512,
    ):
        super().__init__()

        self.proj_in = nn.Sequential(
            nn.Conv2d(in_channels, num_channels, kernel_size=1),
            nn.GroupNorm(1, num_channels),
        )

        self.downsamples = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        num_channels,
                        num_channels,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        groups=num_channels,
                    ),
                    nn.GroupNorm(1, num_channels),
                )
                for _ in range(num_levels - 1)
            ]
        )

        self.rnn = DualPathRNN(
            num_channels, rnn_hidden_size, rnn_num_layers, rnn_kernel_size
        )

        compressed_freqs = n_freqs // (2 ** (num_levels - 1))

        self.attn = TFAttention(num_channels, compressed_freqs, num_heads, qk_dim)

        self.global_fusion = nn.ModuleList(
            [TFAR2d(num_channels) for _ in range(num_levels)]
        )
        self.upsample_fusion = nn.ModuleList(
            [TFAR2d(num_channels) for _ in range(num_levels - 1)]
        )

        self.proj_out = nn.Conv2d(
            num_channels,
            in_channels,
            kernel_size=1,
        )

    def forward(self, x, lengths):
        """
        Args:
            x: audio features, shape (B, C, T, F)
            lengths: STFT frame counts, shape (B)
        Returns:
            processed features, shape (B, C, T, F)
        """
        res = x
        lengths = lengths.to(device=x.device, dtype=torch.long)

        y = self.proj_in(x)
        scales = [y]
        down_lengths = lengths

        for downsample in self.downsamples:
            y = downsample(y)
            scales.append(y)
            down_lengths = down_lengths // 2

        down_size = scales[-1].shape[-2:]
        feats = sum(F.adaptive_avg_pool2d(scale, down_size) for scale in scales)
        feats = self.rnn(feats)
        feats = self.attn(feats, down_lengths)

        fused = list(
            block(scale, feats) for block, scale in zip(self.global_fusion, scales)
        )

        y = fused[-1]

        for block, fuse, scale in reversed(
            list(zip(self.upsample_fusion, fused[:-1], scales[:-1]))
        ):
            y = block(fuse, y)
            y += scale

        return res + self.proj_out(y)
