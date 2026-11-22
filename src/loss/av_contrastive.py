import math

import torch
import torch.nn as nn
from torch.nn import functional as F


class AVContrastiveLoss(nn.Module):
    """Add symmetric audio-video matching within each two-speaker mixture."""

    def __init__(self, separation_loss, contrastive_weight=0.1, temperature=0.1):
        super().__init__()
        self.separation_loss = separation_loss

        if not math.isfinite(contrastive_weight) or contrastive_weight < 0:
            raise ValueError("contrastive_weight must be finite and non-negative.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        self.contrastive_weight = contrastive_weight
        self.temperature = temperature
        self.requires_av_embeddings = contrastive_weight > 0

    def forward(self, preds, s1, s2, mix_length, av_embeddings=None, **batch):
        separation_loss = self.separation_loss(preds, s1, s2, mix_length, **batch)[
            "loss"
        ]
        if self.requires_av_embeddings:
            if av_embeddings is None:
                raise ValueError(
                    "Audio-video embeddings are required for contrastive loss."
                )
            audio, video = av_embeddings
            expected = (preds.size(0), 2)
            if (
                audio.ndim != 3
                or audio.shape[:2] != expected
                or audio.shape != video.shape
            ):
                raise ValueError(
                    "Expected matching audio and video embeddings (B, 2, D)."
                )
            audio = F.normalize(audio.float(), dim=-1)
            video = F.normalize(video.float(), dim=-1)
            logits = torch.bmm(audio, video.transpose(1, 2)) / self.temperature
            labels = torch.arange(2, device=logits.device).repeat(logits.shape[0])
            contrastive_loss = (
                F.cross_entropy(logits.reshape(-1, 2), labels)
                + F.cross_entropy(logits.transpose(1, 2).reshape(-1, 2), labels)
            ) / 2
        else:
            contrastive_loss = separation_loss.new_zeros(())

        return {
            "loss": separation_loss + self.contrastive_weight * contrastive_loss,
            "separation_loss": separation_loss,
            "contrastive_loss": contrastive_loss,
        }
