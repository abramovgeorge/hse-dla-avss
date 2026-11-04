import numpy as np
import torch
from pesq import pesq
from pystoi import stoi
from torchmetrics.functional.audio import signal_distortion_ratio

from src.loss.pit_si_snr import si_snr
from src.metrics.base_metric import BaseMetric


def order_preds(preds, mix, s1, s2, mix_length):
    preds = preds.detach().cpu().float()
    sources = torch.stack([s1, s2], dim=1).detach().cpu().float()
    mixes = mix.detach().cpu().float()

    output = list()

    for i, len in enumerate(mix_length):
        len = int(len)
        pred = preds[i, :, :len]
        source = sources[i, :, :len]
        mix = mixes[i, :len]

        if si_snr(pred, source).mean() < si_snr(pred.flip(0), source).mean():
            pred = pred.flip(0)

        output.append((mix, source, pred))

    return output


class SISNRiMetric(BaseMetric):
    @torch.no_grad()
    def __call__(self, preds, mix, s1, s2, mix_length, **kwargs):
        scores = list()

        for mix_proc, target, pred in order_preds(preds, mix, s1, s2, mix_length):
            scores.append(
                (
                    si_snr(
                        pred,
                        target,
                    )
                    - si_snr(
                        mix_proc.expand_as(target),
                        target,
                    )
                )
                .mean()
                .item()
            )

        return sum(scores) / len(scores)


class SDRiMetric(BaseMetric):
    @torch.no_grad()
    def __call__(self, preds, mix, s1, s2, mix_length, **kwargs):
        scores = list()

        for mix_proc, target, pred in order_preds(preds, mix, s1, s2, mix_length):
            scores.append(
                (
                    signal_distortion_ratio(
                        pred,
                        target,
                    )
                    - signal_distortion_ratio(
                        mix_proc.expand_as(target),
                        target,
                    )
                )
                .mean()
                .item()
            )

        return sum(scores) / len(scores)


class PESQMetric(BaseMetric):
    def __init__(self, sample_rate=16000, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rate = sample_rate
        self.mode = "wb" if sample_rate == 16000 else "nb"

    @torch.no_grad()
    def __call__(self, preds, mix, s1, s2, mix_length, **kwargs):
        scores = list()

        for _, target, pred in order_preds(preds, mix, s1, s2, mix_length):
            for ref, deg in zip(target, pred):
                scores.append(
                    pesq(self.sample_rate, ref.numpy(), deg.numpy(), self.mode)
                )

        return sum(scores) / len(scores)


class STOIMetric(BaseMetric):
    def __init__(self, sample_rate=16000, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rate = sample_rate

    @torch.no_grad()
    def __call__(self, preds, mix, s1, s2, mix_length, **kwargs):
        scores = list()

        for _, target, pred in order_preds(preds, mix, s1, s2, mix_length):
            for ref, deg in zip(target, pred):
                scores.append(stoi(ref.numpy(), deg.numpy(), self.sample_rate, False))

        return sum(scores) / len(scores)
