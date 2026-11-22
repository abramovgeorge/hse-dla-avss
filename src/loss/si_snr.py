import torch
from torch import Tensor, nn

from .pit_si_snr import si_snr


class SiSNRLoss(nn.Module):
    def forward(self, preds, s1, s2, mix_length, **batch) -> Tensor:
        sources = torch.stack((s1, s2), dim=1)
        scores = []

        for i, len in enumerate(mix_length):
            pred = preds[i, :, : int(len)]
            target = sources[i, :, : int(len)]

            scores.append(si_snr(pred, target).mean())

        return {"loss": -torch.stack(scores).mean()}
