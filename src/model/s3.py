import torch
import torch.nn as nn


class S3(nn.Module):
    def __init__(self, num_channels=256):
        super().__init__()

        self.net = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(num_channels, num_channels, 1),
            nn.ReLU(),
        )

    def forward(self, a0, ar):
        """
        Args:
            a0: audio features, shape (B, C, T, F)
            ar: refined audio features, shape (B, C, T, F)
        Returns:
            processed features, shape (B, C, T,F)
        """
        mask = self.net(ar)

        mask_real, mask_imag = mask.chunk(2, dim=1)
        audio_real, audio_imag = a0.chunk(2, dim=1)
        real = mask_real * audio_real - mask_imag * audio_imag
        imag = mask_real * audio_imag + mask_imag * audio_real

        return torch.cat((real, imag), dim=1)
