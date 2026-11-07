# Adapted from https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks
# See LICENSE in this directory.
import torch
import torch.nn as nn


class Swish(nn.Module):
    """Construct an Swish object."""

    def forward(self, x):
        """Return Swich activation function."""
        return x * torch.sigmoid(x)
