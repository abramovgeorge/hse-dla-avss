from torchvision.transforms import v2

from src.transforms.video_augs.base import BaseVideoAugmentation


class RandomOcclusion(BaseVideoAugmentation):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self._aug = v2.RandomErasing(*args, **kwargs)