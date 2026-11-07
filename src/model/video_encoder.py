import torch.nn as nn

from src.model.lip_encoder import LipEncoder
from src.model.vp_block import VPBlock


class VideoEncoder(nn.Module):
    """Frozen lip encoder + trainable VP block: (B, T, H, W) -> (B, C_v, T)."""

    def __init__(self, checkpoint_path=None, **vp_kwargs):
        super().__init__()
        self.lip_encoder = LipEncoder(checkpoint_path)
        self.vp_block = VPBlock(in_channels=self.lip_encoder.out_dim, **vp_kwargs)
        self.out_channels = self.lip_encoder.out_dim

    def forward(self, mouth):
        v = self.lip_encoder(mouth).transpose(1, 2)  # (B, T, 512) -> (B, 512, T)
        return self.vp_block(v)  # (B, 512, T)
