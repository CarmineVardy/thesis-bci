import torch
import torch.nn as nn


class SpatialConv(nn.Conv2d):
    """Convolution over the electrodes, with the norm of each filter limited to 1 as in EEGNet."""

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=1.0)
        return super().forward(x)


class EEGEncoder(nn.Module):
    """Compact CNN in the style of EEGNet (Lawhern et al., 2018).

    (batch, channels, time) -> (batch, tokens, dim), with one token every 16 samples.
    """

    def __init__(self, n_channels, filters=16, depth=2, dim=64, dropout=0.3):
        super().__init__()
        self.dim = dim
        maps = filters * depth
        self.layers = nn.Sequential(
            nn.Conv2d(1, filters, (1, 65), padding="same", bias=False), nn.BatchNorm2d(filters),
            SpatialConv(filters, maps, (n_channels, 1), groups=filters, bias=False), nn.BatchNorm2d(maps), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(maps, maps, (1, 17), padding="same", groups=maps, bias=False),
            nn.Conv2d(maps, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout))

    def forward(self, x):
        return self.layers(x.unsqueeze(1)).squeeze(2).transpose(1, 2)
