import torch
from torch import Tensor, nn


def apply_spectrogram_mask(data: Tensor, transform: nn.Module) -> Tensor:
    """Apply the same mask to the real and imaginary parts of an STFT"""
    if data.is_complex():
        keep = transform(torch.ones_like(data.real))
        return data * keep
    return transform(data)