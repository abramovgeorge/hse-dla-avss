from pathlib import Path

import torch
import torch.nn as nn

from src.model.lipreading_tcn import BasicBlock, ResNet, Swish
from src.utils.io_utils import ROOT_PATH


def threeD_to_2D_tensor(x):
    n_batch, n_channels, s_time, sx, sy = x.shape
    x = x.transpose(1, 2)
    return x.reshape(n_batch * s_time, n_channels, sx, sy)


class LipEncoder(nn.Module):
    CROP_SIZE = 88
    MEAN = 0.421
    STD = 0.165

    def __init__(self, checkpoint_path=None):
        super().__init__()

        self.frontend3D = nn.Sequential(
            nn.Conv3d(
                1, 64, (5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False
            ),
            nn.BatchNorm3d(64),
            Swish(),
            nn.MaxPool3d((1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        self.trunk = ResNet(BasicBlock, [2, 2, 2, 2], relu_type="swish")
        self.out_dim = 512
        if checkpoint_path is not None:
            self._load_pretrained(checkpoint_path)

        self.requires_grad_(False)
        self.eval()

    def _load_pretrained(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT_PATH / checkpoint_path

        state = torch.load(checkpoint_path, map_location="cpu")["model_state_dict"]

        prefixes = ("frontend3D.", "trunk.")
        filtered_state = {k: v for k, v in state.items() if k.startswith(prefixes)}
        self.load_state_dict(filtered_state, strict=True)

    def train(self, mode=True):
        super().train(False)
        return self

    def preprocess(self, mouth):
        # in_dim : (B, T, 96, 96) [0-255]
        x = mouth.float()
        x = x / 255.0

        # crop
        h, w = x.shape[-2:]
        vert = (h - self.CROP_SIZE) // 2
        hor = (w - self.CROP_SIZE) // 2
        x = x[:, :, vert : vert + self.CROP_SIZE, hor : hor + self.CROP_SIZE]

        x = (x - self.MEAN) / self.STD
        x = x.unsqueeze(1)

        return x

    def forward(self, mouth):
        B, T = mouth.shape[:2]
        x = self.preprocess(mouth)

        with torch.no_grad():
            x = self.frontend3D(x)
            x = threeD_to_2D_tensor(x)
            x = self.trunk(x)
            x = x.view(B, T, -1)
        return x
