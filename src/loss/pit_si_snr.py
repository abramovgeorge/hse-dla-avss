import torch
from torch import Tensor, nn


def si_snr(pred, target, eps=1e-8):
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)

    proj = (
        (pred * target).sum(dim=-1, keepdim=True)
        / (target**2).sum(dim=-1, keepdim=True).clamp(min=eps)
        * target
    )

    noise = proj - pred
    ratio = (proj**2).sum(dim=-1).clamp(min=eps) / (noise**2).sum(dim=-1).clamp(
        min=eps
    )

    return 10 * torch.log10(ratio)


class PITSiSNRLoss(nn.Module):
    def forward(self, preds, s1, s2, mix_length, **batch) -> Tensor:
        sources = torch.stack((s1, s2), dim=1)
        scores = []

        for i, len in enumerate(mix_length):
            pred = preds[i, :, : int(len)]
            target = sources[i, :, : int(len)]

            scores.append(
                torch.maximum(
                    si_snr(pred, target).mean(),
                    si_snr(pred.flip(0), target).mean(),
                )
            )

        return {"loss": -torch.stack(scores).mean()}
