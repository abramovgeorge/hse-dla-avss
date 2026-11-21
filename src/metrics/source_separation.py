from abc import abstractmethod

import numpy as np
import torch
from pesq import pesq
from pystoi import stoi
from torchmetrics.functional.audio import signal_distortion_ratio

from src.loss.pit_si_snr import si_snr
from src.metrics.base_metric import BaseMetric


@torch.no_grad()
def order_preds(preds, mix, s1, s2, mix_length, s1_length=None, s2_length=None, permute_sources=True):
    """
    Trim padding and align predicted sources with reference sources.

    Returns:
        list[tuple]: (mixture, target, prediction) for each sample.
    """
    if preds.ndim != 3 or preds.shape[1] != 2:
        raise ValueError(f"Expected preds shape (B, 2, T), got {tuple(preds.shape)}.")

    if mix.ndim != 2 or s1.ndim != 2 or s2.ndim != 2:
        raise ValueError("mix, s1 and s2 must have shape (B, T).")

    if mix.shape != s1.shape or mix.shape != s2.shape:
        raise ValueError("mix, s1 and s2 must have identical padded shapes.")

    if preds.shape[0] != mix.shape[0] or preds.shape[-1] != mix.shape[-1]:
        raise ValueError("preds and reference signals must have matching shapes.")

    lengths = mix_length.cpu()

    if lengths.ndim != 1 or lengths.numel() != mix.shape[0]:
        raise ValueError("mix_length must contain one length per sample.")

    for name, source_lengths in (
        ("s1_length", s1_length),
        ("s2_length", s2_length),
    ):
        if source_lengths is None:
            continue

        if not torch.equal(lengths, source_lengths.cpu()):
            raise ValueError(f"{name} must match mix_length.")

    if torch.any(lengths <= 0) or torch.any(lengths > mix.shape[-1]):
        raise ValueError("Invalid audio lengths in the batch.")

    preds = preds.detach().float()
    sources = torch.stack((s1, s2), dim=1).detach().float()
    mixes = mix.detach().float()

    output = []

    for i, length in enumerate(lengths.tolist()):
        pred = preds[i, :, :length]
        target = sources[i, :, :length]
        mixture = mixes[i, :length]

        if permute_sources:
            swapped = pred.flip(0)
            direct_score = si_snr(pred, target).mean()
            swapped_score = si_snr(swapped, target).mean()

            if swapped_score > direct_score:
                pred = swapped
        
        output.append((mixture, target, pred))

    return output


class BaseSeparationMetric(BaseMetric):
    """Base class for source separation metrics."""

    @staticmethod
    @torch.no_grad()
    def prepare_batch(batch, permute_sources=True):
        return order_preds(
            preds=batch["preds"],
            mix=batch["mix"],
            s1=batch["s1"],
            s2=batch["s2"],
            mix_length=batch["mix_length"],
            s1_length=batch.get("s1_length"),
            s2_length=batch.get("s2_length"),
            permute_sources=permute_sources,
        )

    @abstractmethod
    def compute_sample(self, mixture, target, pred):
        """Calculate metric for one sample."""
        raise NotImplementedError()

    @torch.no_grad()
    def __call__(self, prepared_batch=None, **batch):
        if prepared_batch is None:
            prepared_batch = self.prepare_batch(batch)

        if not prepared_batch:
            raise ValueError("Cannot calculate metric for an empty batch.")

        scores = [
            self.compute_sample(mixture, target, pred)
            for mixture, target, pred in prepared_batch
        ]

        return float(sum(scores) / len(scores))


class SISNRiMetric(BaseSeparationMetric):
    def compute_sample(self, mixture, target, pred):
        mixture = mixture.unsqueeze(0).expand_as(target)
        score = si_snr(pred, target) - si_snr(mixture, target)

        return score.mean().item()


class SDRiMetric(BaseSeparationMetric):
    def compute_sample(self, mixture, target, pred):
        mixture = mixture.unsqueeze(0).expand_as(target)

        pred_score = signal_distortion_ratio(pred, target)
        mix_score = signal_distortion_ratio(mixture, target)

        return (pred_score - mix_score).mean().item()


class PESQMetric(BaseSeparationMetric):
    def __init__(self, sample_rate=16000, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if sample_rate not in (8000, 16000):
            raise ValueError("PESQ supports sample rates of 8000 and 16000 Hz.")

        self.sample_rate = sample_rate
        self.mode = "wb" if sample_rate == 16000 else "nb"

    def compute_sample(self, mixture, target, pred):
        scores = [
            pesq(
                self.sample_rate,
                ref.detach().cpu().numpy(),
                deg.detach().cpu().numpy(),
                self.mode,
            )
            for ref, deg in zip(target, pred)
        ]

        return float(np.mean(scores))


class STOIMetric(BaseSeparationMetric):
    def __init__(self, sample_rate=16000, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rate = sample_rate

    def compute_sample(self, mixture, target, pred):
        scores = [
            stoi(
                ref.detach().cpu().numpy(),
                deg.detach().cpu().numpy(),
                self.sample_rate,
                False,
            )
            for ref, deg in zip(target, pred)
        ]

        return float(np.mean(scores))
