from torch import Tensor, nn


class BaseVideoAugmentation(nn.Module):
    def forward(self, data: Tensor) -> Tensor:
        if data.ndim == 3:
            x = data.unsqueeze(1)
            squeeze = True
        elif data.ndim == 4:
            x = data
            squeeze = False
        else:
            raise ValueError("Invalid video shape")

        x = x.float() / 255.0
        x = self._aug(x)
        x = (x * 255.0).clamp(0, 255).to(data.dtype)

        return x.squeeze(1) if squeeze else x