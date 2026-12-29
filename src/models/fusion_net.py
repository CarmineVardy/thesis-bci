"""Networks: one encoder alone (EncoderNet) or two encoders and a fusion module (FusionNet).

An encoder turns a signal (batch, channels, time) into tokens (batch, tokens, dim), one every 64 ms for both signals.
A fusion module turns the tokens of the two signals into the class scores.
To add one, write its class and its name in ENCODERS or FUSIONS: that name can then be used in configs/training.yaml.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.eeg_encoder import EEGEncoder
from src.models.emg_encoder import EMGEncoder

ENCODERS = {"EEGEncoder": EEGEncoder, "EMGEncoder": EMGEncoder}


def classifier(n_inputs, n_classes):
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(n_inputs, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes))


class EncoderNet(nn.Module):
    """One signal alone: the average of its tokens, then the classifier."""

    def __init__(self, encoder, n_classes):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier(encoder.dim, n_classes)

    def forward(self, x):
        return self.classifier(self.encoder(x).mean(1))


# ---------- Early fusion: before the encoder ----------

class EarlyFusion(nn.Module):
    """The amplitude of the EMG, at the sampling rate of the EEG, is added to the EEG channels."""

    def __init__(self, encoder, n_classes):
        super().__init__()
        self.network = EncoderNet(encoder, n_classes)

    def forward(self, eeg, emg):
        return self.network(torch.cat([eeg, F.adaptive_avg_pool1d(emg.abs(), eeg.shape[-1])], 1))


# ---------- Intermediate fusion: features averaged over time ----------

class ConcatFusion(nn.Module):
    """The features of the two signals, side by side."""

    def __init__(self, dim, n_classes):
        super().__init__()
        self.classifier = classifier(2 * dim, n_classes)

    def forward(self, eeg, emg):
        return self.classifier(torch.cat([eeg.mean(1), emg.mean(1)], 1))


class GatedFusion(nn.Module):
    """The features of the EMG plus a correction from the EEG, weighted by a gate. The correction starts from zero."""

    def __init__(self, dim, n_classes):
        super().__init__()
        self.gate, self.correction = nn.Linear(2 * dim, dim), nn.Linear(dim, dim)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.classifier = classifier(dim, n_classes)

    def forward(self, eeg, emg):
        eeg, emg = eeg.mean(1), emg.mean(1)
        gate = torch.sigmoid(self.gate(torch.cat([eeg, emg], 1)))
        return self.classifier(emg + gate * self.correction(eeg))


# ---------- Intermediate fusion: sequences of tokens ----------

class TCNFusion(nn.Module):
    """The tokens of the two signals, side by side at each instant, are mixed by dilated convolutions."""

    def __init__(self, dim, n_classes):
        super().__init__()
        self.input = nn.Conv1d(2 * dim, dim, 1)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Conv1d(dim, dim, 3, dilation=dilation, padding=dilation), nn.BatchNorm1d(dim), nn.ReLU(),
                          nn.Dropout(0.2)) for dilation in (1, 2, 4, 8)])
        self.classifier = classifier(dim, n_classes)

    def forward(self, eeg, emg):
        x = self.input(torch.cat([eeg, emg], 2).transpose(1, 2))
        for layer in self.layers:
            x = x + layer(x)
        return self.classifier(x.mean(2))


class CrossAttentionFusion(nn.Module):
    """Each signal looks at the other one: the EEG queries the EMG and the EMG queries the EEG."""

    def __init__(self, dim, n_classes):
        super().__init__()
        self.eeg_to_emg = nn.MultiheadAttention(dim, 4, dropout=0.1, batch_first=True)
        self.emg_to_eeg = nn.MultiheadAttention(dim, 4, dropout=0.1, batch_first=True)
        self.norm_eeg, self.norm_emg = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.classifier = classifier(2 * dim, n_classes)

    def forward(self, eeg, emg):
        new_eeg = self.norm_eeg(eeg + self.eeg_to_emg(eeg, emg, emg)[0])
        new_emg = self.norm_emg(emg + self.emg_to_eeg(emg, eeg, eeg)[0])
        return self.classifier(torch.cat([new_eeg.mean(1), new_emg.mean(1)], 1))


class BottleneckFusion(nn.Module):
    """One transformer per signal: they exchange information only through 4 shared tokens (Nagrani et al., 2021)."""

    def __init__(self, dim, n_classes, n_shared=4, depth=2, max_tokens=100):
        super().__init__()

        def transformer():
            return nn.ModuleList([nn.TransformerEncoderLayer(dim, 4, 2 * dim, 0.1, "gelu", batch_first=True,
                                                             norm_first=True) for _ in range(depth)])

        self.eeg_layers, self.emg_layers = transformer(), transformer()
        self.shared = nn.Parameter(torch.randn(1, n_shared, dim) * 0.02)
        self.position = nn.Parameter(torch.zeros(1, max_tokens, dim))
        self.classifier = classifier(2 * dim, n_classes)

    def forward(self, eeg, emg):
        n = eeg.shape[1]
        eeg, emg = eeg + self.position[:, :n], emg + self.position[:, :n]
        shared = self.shared.expand(len(eeg), -1, -1)
        for eeg_layer, emg_layer in zip(self.eeg_layers, self.emg_layers):
            eeg, emg = eeg_layer(torch.cat([eeg, shared], 1)), emg_layer(torch.cat([emg, shared], 1))
            shared = (eeg[:, n:] + emg[:, n:]) / 2
            eeg, emg = eeg[:, :n], emg[:, :n]
        return self.classifier(torch.cat([eeg.mean(1), emg.mean(1)], 1))


# ---------- Late fusion: after the decision ----------

class LateFusion(nn.Module):
    """Each signal has its own classifier, and the two decisions are averaged."""

    def __init__(self, dim, n_classes):
        super().__init__()
        self.eeg_classifier, self.emg_classifier = classifier(dim, n_classes), classifier(dim, n_classes)

    def forward(self, eeg, emg):
        return (self.eeg_classifier(eeg.mean(1)) + self.emg_classifier(emg.mean(1))) / 2


FUSIONS = {"concat": ConcatFusion, "gating": GatedFusion, "tcn": TCNFusion, "cross_attention": CrossAttentionFusion,
           "bottleneck": BottleneckFusion, "late": LateFusion}


class FusionNet(nn.Module):
    """Two encoders and a fusion module. With the early fusion the signals skip the encoders."""

    def __init__(self, encoders, fusion, n_channels, n_classes):
        super().__init__()
        if fusion == "early":
            self.fusion = EarlyFusion(type(encoders[0])(sum(n_channels)), n_classes)
            encoders = [nn.Identity(), nn.Identity()]
        else:
            self.fusion = FUSIONS[fusion](encoders[0].dim, n_classes)
        self.encoders = nn.ModuleList(encoders)

    def forward(self, eeg, emg):
        return self.fusion(self.encoders[0](eeg), self.encoders[1](emg))
