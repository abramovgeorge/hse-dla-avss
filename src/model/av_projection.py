import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.transforms import Spectrogram


def masked_mean(features, lengths):
    """Pool (batch, channels, time) over valid frames."""
    lengths = lengths.to(features.device).clamp(1, features.size(-1))
    valid = torch.arange(features.size(-1), device=features.device) < lengths[:, None]
    return features.masked_fill(~valid[:, None, :], 0).sum(-1) / lengths[:, None]


class AudioVisualProjection(nn.Module):
    """Project separated audio and video features into a shared space."""

    def __init__(self, video_channels, embedding_dim):
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("contrastive_embedding_dim must be positive.")
        self.spectrogram = Spectrogram(n_fft=400, power=1.0, center=False)
        self.audio_projection = nn.Linear(self.spectrogram.n_fft // 2 + 1, embedding_dim)
        self.video_projection = nn.Linear(video_channels, embedding_dim)

    def forward(self, waveform, video, audio_length, video_length):
        n_fft = self.spectrogram.n_fft
        length = audio_length.to(waveform.device)
        valid = torch.arange(waveform.size(-1), device=waveform.device) < length[:, None]
        audio = waveform.float().masked_fill(~valid, 0)
        audio = F.pad(audio, (0, max(0, n_fft - audio.size(-1))))
        audio = self.spectrogram(audio).log1p()
        frames = (length - n_fft) // self.spectrogram.hop_length + 1

        audio_embedding = self.audio_projection(masked_mean(audio, frames))
        video_embedding = self.video_projection(masked_mean(video, video_length))
        return audio_embedding, video_embedding