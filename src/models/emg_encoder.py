import torch.nn as nn
import torch.nn.functional as F


def separable_conv(channels, kernel, dilation):
    return nn.Sequential(
        nn.Conv1d(channels, channels, kernel, dilation=dilation, padding="same", groups=channels, bias=False),
        nn.Conv1d(channels, channels, 1))


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel, dilation, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            separable_conv(channels, kernel, dilation), nn.BatchNorm1d(channels), nn.Dropout(dropout),
            separable_conv(channels, kernel, dilation), nn.BatchNorm1d(channels), nn.Dropout(dropout))

    def forward(self, x):
        return F.relu(x + self.layers(x))


class EMGEncoder(nn.Module):
    """Temporal convolutional network, with residual blocks of increasing dilation.

    (batch, channels, time) -> (batch, tokens, dim), with one token every 64 samples.
    """

    def __init__(self, n_channels, dim=64, kernel=7, dilations=(1, 2, 4), dropout=0.2):
        super().__init__()
        self.dim = dim
        self.input = nn.Conv1d(n_channels, dim, 1)
        self.blocks = nn.Sequential(*[ResidualBlock(dim, kernel, dilation, dropout) for dilation in dilations])

    def forward(self, x):
        return F.avg_pool1d(self.blocks(self.input(x)), 64).transpose(1, 2)
