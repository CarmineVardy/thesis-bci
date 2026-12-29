import torch.nn as nn
import torch.nn.functional as F


class _SeparableConv(nn.Sequential):
    def __init__(self, channels, kernel, dilation):
        super().__init__(nn.Conv1d(channels, channels, kernel, dilation=dilation, padding="same", groups=channels,
                                   bias=False), nn.Conv1d(channels, channels, 1))


class _ResidualBlock(nn.Module):
    def __init__(self, channels, kernel, dilation, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            _SeparableConv(channels, kernel, dilation), nn.BatchNorm1d(channels), nn.Dropout(dropout),
            _SeparableConv(channels, kernel, dilation), nn.BatchNorm1d(channels), nn.Dropout(dropout))

    def forward(self, x):
        return F.relu(x + self.net(x))


class EMGEncoder(nn.Module):
    """Residual dilated TCN: (batch, channels, time) -> (batch, tokens, dim).

    Convolution to 64 channels, then 3 blocks with dilation 1, 2, 4, then average pooling in time to n_tokens.
    """

    def __init__(self, n_channels, n_tokens=31, dim=64, n_blocks=3, kernel=7):
        super().__init__()
        self.dim, self.n_tokens = dim, n_tokens
        self.input = nn.Conv1d(n_channels, dim, 1)
        self.blocks = nn.Sequential(*[_ResidualBlock(dim, kernel, 2 ** i) for i in range(n_blocks)])

    def forward(self, x):
        return F.adaptive_avg_pool1d(self.blocks(self.input(x)), self.n_tokens).transpose(1, 2)

    def apply_constraints(self):
        pass
