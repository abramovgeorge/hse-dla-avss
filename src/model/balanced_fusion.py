import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.fusion import CAFFusion


class BalancedCAFFusion(nn.Module):
    """Refine visual features using time-dependent modality scores"""

    def __init__(self, audio_channels=256, video_channels=512, heads=4, hidden_channels=64, fixed_weight=None):
        super().__init__()
        if fixed_weight is not None and not 0.0 <= fixed_weight <= 1.0:
            raise ValueError("fixed_weight must be in [0, 1]")

        self.caf = CAFFusion(audio_channels, video_channels, heads)
        self.fixed_weight = fixed_weight
        self.audio_proj = nn.Conv1d(audio_channels, hidden_channels, 1)
        self.video_proj = nn.Conv1d(video_channels, hidden_channels, 1)
        self.refine = nn.Sequential(
            nn.Conv1d(3 * hidden_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, video_channels, 1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def _fuse(self, a: Tensor, v: Tensor) -> Tensor:
        initial = self.caf(a, v)
        video_frames = v.shape[-1]
        audio = F.interpolate(
            a.mean(-1), size=video_frames, mode="linear", align_corners=False
        )
        fused = F.interpolate(
            initial.mean(dim=-1),
            size=video_frames,
            mode="linear",
            align_corners=False,
        )
        audio = self.audio_proj(audio)
        fused = self.audio_proj(fused)
        video = self.video_proj(v)

        weight = self.fixed_weight
        if weight is None:
            audio_score = F.cosine_similarity(audio, fused, dim=1, eps=1e-6)
            video_score = F.cosine_similarity(video, fused, dim=1, eps=1e-6)
            scores = torch.stack((audio_score, video_score), dim=1)
            weight = scores.softmax(dim=1)[:, :1]

        delta = self.refine(torch.cat((audio, video, fused), dim=1))
        return self.caf(a, v + weight * delta)

    def forward(self, a: Tensor, v: Tensor, audio_lengths: Tensor | None = None, video_lengths: Tensor | None = None):
        """Fuse audio with video"""
        if audio_lengths is None and video_lengths is None:
            return self._fuse(a, v)
        if audio_lengths is None or video_lengths is None:
            raise ValueError("Pass both audio_lengths and video_lengths")

        outputs = []
        for a_i, v_i, n_a, n_v in zip(
            a, v, audio_lengths.tolist(), video_lengths.tolist(), strict=True
        ):
            if not 0 < n_a <= a_i.shape[-2] or not 0 < n_v <= v_i.shape[-1]:
                raise ValueError("Lengths must count valid feature frames")
            fused = self._fuse(a_i[None, :, :n_a], v_i[None, :, :n_v])
            outputs.append(F.pad(fused, (0, 0, 0, a.shape[-2] - n_a)))

        return torch.cat(outputs, dim=0)