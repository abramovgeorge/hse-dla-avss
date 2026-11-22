import torch
import torch.nn as nn
from torchaudio.transforms import InverseSpectrogram


class AudioEncoder(nn.Module):
    def __init__(self, num_channels=256, use_magnitude=False):
        super().__init__()
        self.conv = nn.Conv2d(
            3 if use_magnitude else 2,
            num_channels,
            3,
            padding=1,
        )
        self.use_magnitude = use_magnitude

    def forward(self, mix_stft):
        """
        Args:
            mix_stft: complex STFT, shape (B, F, T)
        Returns:
            Audio feats, shape (B, C, T, F)
        """
        x = torch.stack((mix_stft.real, mix_stft.imag), dim=1)  # (B, 2, F, T)
        if self.use_magnitude:
            x = torch.cat((x, mix_stft.abs().unsqueeze(1)), dim=1)  # (B, 3, F, T)
        return self.conv(x.transpose(-1, -2))


class AudioDecoder(nn.Module):
    def __init__(self, num_channels=256, n_fft=400, win_length=None, hop_length=None):
        super().__init__()

        self.conv = nn.ConvTranspose2d(num_channels, 2, 3, padding=1)

        self.inverse_spectrogram = InverseSpectrogram(
            n_fft=n_fft, win_length=win_length, hop_length=hop_length
        )

    def forward(self, feats, length):
        """
        Args:
            feats: model features, shape (B, C, T, F)
            length: output waveform length
        Returns:
            waveform, shape (B, L)
        """
        x = self.conv(feats)  # (B, 2, T, F)
        x = torch.complex(x[:, 0], x[:, 1])  # (B, T, F)
        return self.inverse_spectrogram(x.transpose(-1, -2), length=length)
