import torch
import torch.nn as nn


def limit_norm(weight, maximum):
    """Max-norm constraint: rescale in place the filters whose norm is above the maximum."""
    with torch.no_grad():
        weight.copy_(torch.renorm(weight.flatten(1), 2, 0, maximum).view_as(weight))


class EEGEncoder(nn.Module):
    """Compact CNN in the style of EEGNet, for EEG or EOG: (batch, channels, time) -> (batch, time // 16, dim).

    Temporal convolution -> spatial convolution over the electrodes -> separable convolution, with two poolings by 4.
    """

    def __init__(self, n_channels, filters=16, depth=2, kernel=64, dim=64, dropout=0.3):
        super().__init__()
        self.dim = dim
        maps = filters * depth
        self.spatial = nn.Conv2d(filters, maps, (n_channels, 1), groups=filters, bias=False)
        self.net = nn.Sequential(
            nn.Conv2d(1, filters, (1, kernel), padding="same", bias=False), nn.BatchNorm2d(filters),
            self.spatial, nn.BatchNorm2d(maps), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(maps, maps, (1, 16), padding="same", groups=maps, bias=False),
            nn.Conv2d(maps, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ELU(), nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(2).transpose(1, 2)

    def apply_constraints(self):
        limit_norm(self.spatial.weight, 1.0)