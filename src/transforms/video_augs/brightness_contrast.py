from torchvision.transforms import v2

from src.transforms.video_augs.base import BaseVideoAugmentation


class RandomBrightnessContrast(BaseVideoAugmentation):
    def __init__(self, *args, p, **kwargs):
        super().__init__()
        self._aug = v2.RandomApply(
            [v2.ColorJitter(*args, **kwargs)],
            p=p,
        )