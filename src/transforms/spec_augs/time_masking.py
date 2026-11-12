import torchaudio
from torch import Tensor, nn

from src.transforms.spec_augs.masking import apply_spectrogram_mask

class TimeMasking(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self._aug = torchaudio.transforms.TimeMasking(*args, **kwargs)

    def forward(self, data: Tensor):
        return apply_spectrogram_mask(data, self._aug)