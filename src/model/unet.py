import torch
import torch.nn.functional as F
from torch import nn
from torchaudio.transforms import InverseSpectrogram


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(
        self,
        num_channels,
        n_fft=400,
        win_length=None,
        hop_length=None,
    ):
        super().__init__()

        self.encoders = nn.ModuleList(
            [
                DoubleConv(1, num_channels),
                DoubleConv(num_channels, 2 * num_channels),
                DoubleConv(2 * num_channels, 4 * num_channels),
                DoubleConv(4 * num_channels, 8 * num_channels),
            ]
        )

        self.bottleneck = DoubleConv(8 * num_channels, 16 * num_channels)

        self.upconvs = nn.ModuleList(
            [
                nn.Conv2d(
                    16 * num_channels, 8 * num_channels, kernel_size=3, padding=1
                ),
                nn.Conv2d(8 * num_channels, 4 * num_channels, kernel_size=3, padding=1),
                nn.Conv2d(4 * num_channels, 2 * num_channels, kernel_size=3, padding=1),
                nn.Conv2d(2 * num_channels, num_channels, kernel_size=3, padding=1),
            ]
        )

        self.decoders = nn.ModuleList(
            [
                DoubleConv(16 * num_channels, 8 * num_channels),
                DoubleConv(8 * num_channels, 4 * num_channels),
                DoubleConv(4 * num_channels, 2 * num_channels),
                DoubleConv(2 * num_channels, num_channels),
            ]
        )

        self.head = nn.Conv2d(num_channels, 2, kernel_size=1)
        self.inverse_spectrogram = InverseSpectrogram(
            n_fft=n_fft, win_length=win_length, hop_length=hop_length
        )

    def forward(self, mix_stft, mix, mix_stft_aug=None, **batch):
        """
        Args:
            mix_stft: STFT of mix audio, shape (B, freqs, frames)
            mix: mix audio, shape (B, T)
        Returns:
            preds: separated waveforms, shape (B, 2, T)
        """

        _, n_freqs, n_frames = mix_stft.shape
        features = mix_stft if mix_stft_aug is None else mix_stft_aug
        x = torch.log1p(features.abs()).unsqueeze(1)

        # 2^4 = 16
        x = F.pad(x, (0, (-n_frames) % 16, 0, (-n_freqs % 16)))

        skips = list()
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)

        x = self.bottleneck(x)

        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = F.relu(upconv(x))
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        logits = self.head(x)
        logits = logits[:, :, :n_freqs, :n_frames]

        mask = torch.sigmoid(logits)
        sep_stft = mask * mix_stft.unsqueeze(1)

        preds = self.inverse_spectrogram(sep_stft, length=mix.shape[-1])
        return {"preds": preds}

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
