"""Complete networks: one encoder alone, or the fusion of EEG and EMG.

A fusion module receives the tokens of the two encoders, (batch, tokens, dim) each, and returns one vector per trial.
To add one: write its class and its name in FUSIONS.
"""
import torch
import torch.nn as nn

from src.models.eeg_encoder import EEGEncoder
from src.models.emg_encoder import EMGEncoder


# ---------- One encoder alone ----------

class ClassifierHead(nn.Module):
    def __init__(self, n_inputs, n_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_inputs, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


class EncoderClassifier(nn.Module):
    """An encoder used alone: mean of its tokens, then a classifier."""

    def __init__(self, encoder, n_classes):
        super().__init__()
        self.encoder, self.head = encoder, ClassifierHead(encoder.dim, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x).mean(1))

    def apply_constraints(self):
        self.encoder.apply_constraints()


# ---------- Fusion modules ----------

class ConcatFusion(nn.Module):
    """Static fusion: the mean of each modality, side by side."""

    def __init__(self, dim, n_tokens):
        super().__init__()
        self.out_dim = 2 * dim

    def forward(self, eeg, emg):
        return torch.cat([eeg.mean(1), emg.mean(1)], 1)


class TCNFusion(nn.Module):
    """The two token sequences are aligned in time and mixed by 4 residual dilated convolutions."""

    def __init__(self, dim, n_tokens, dropout=0.2):
        super().__init__()
        self.out_dim = dim
        self.input = nn.Conv1d(2 * dim, dim, 1)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Conv1d(dim, dim, 3, dilation=d, padding=d), nn.BatchNorm1d(dim), nn.ReLU(),
                          nn.Dropout(dropout)) for d in (1, 2, 4, 8)])

    def forward(self, eeg, emg):
        x = self.input(torch.cat([eeg, emg], 2).transpose(1, 2))
        for layer in self.layers:
            x = x + layer(x)
        return x.mean(2)


class CrossAttentionFusion(nn.Module):
    """Attention in both directions: the EEG queries the EMG and the EMG queries the EEG."""

    def __init__(self, dim, n_tokens, heads=4, dropout=0.1):
        super().__init__()
        self.out_dim = 2 * dim
        self.eeg_to_emg = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.emg_to_eeg = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_eeg, self.norm_emg = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, eeg, emg):
        new_eeg = self.norm_eeg(eeg + self.eeg_to_emg(eeg, emg, emg)[0])
        new_emg = self.norm_emg(emg + self.emg_to_eeg(emg, eeg, eeg)[0])
        return torch.cat([new_eeg.mean(1), new_emg.mean(1)], 1)


class BottleneckFusion(nn.Module):
    """Attention bottlenecks (Nagrani et al., NeurIPS 2021).

    One transformer per modality; they exchange information only through 4 shared tokens.
    """

    def __init__(self, dim, n_tokens, n_shared=4, depth=2, heads=4, dropout=0.1):
        super().__init__()
        self.out_dim, self.n_shared = 2 * dim, n_shared
        self.shared = nn.Parameter(torch.randn(1, n_shared, dim) * 0.02)
        self.position_eeg = nn.Parameter(torch.zeros(1, n_tokens, dim))
        self.position_emg = nn.Parameter(torch.zeros(1, n_tokens, dim))

        def layers():
            return nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, activation="gelu",
                                                             batch_first=True, norm_first=True) for _ in range(depth)])
        self.layers_eeg, self.layers_emg = layers(), layers()

    def forward(self, eeg, emg):
        eeg, emg = eeg + self.position_eeg, emg + self.position_emg
        shared, n = self.shared.expand(len(eeg), -1, -1), self.n_shared
        for layer_eeg, layer_emg in zip(self.layers_eeg, self.layers_emg):
            x, z = layer_eeg(torch.cat([eeg, shared], 1)), layer_emg(torch.cat([emg, shared], 1))
            eeg, emg = x[:, :-n], z[:, :-n]
            shared = (x[:, -n:] + z[:, -n:]) / 2
        return torch.cat([eeg.mean(1), emg.mean(1)], 1)


class GatedFusion(nn.Module):
    """EMG representation plus a gated correction from the EEG.

    The correction starts at zero, so at the beginning the output is the EMG representation. For this reason the
    classifier is the EMG head itself (see `uses_emg_head` in FusionNet).
    """
    uses_emg_head = True

    def __init__(self, dim, n_tokens):
        super().__init__()
        self.out_dim = dim
        self.gate, self.correction = nn.Linear(2 * dim, dim), nn.Linear(dim, dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -4.0)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, eeg, emg):
        eeg, emg = eeg.mean(1), emg.mean(1)
        return emg + torch.sigmoid(self.gate(torch.cat([emg, eeg], 1))) * self.correction(eeg)


# ---------- Fusion network ----------

FUSIONS = {"concat": ConcatFusion, "tcn": TCNFusion, "cross_attention": CrossAttentionFusion,
           "bottleneck": BottleneckFusion, "gating": GatedFusion}


class FusionNet(nn.Module):
    """EEG (or EOG) encoder + EMG encoder + fusion module + classifier.

    The encoders are the same for every fusion module, so the modules can be compared. Each encoder also has its
    own head, used by the staged training.
    """

    def __init__(self, eeg_channels, eeg_samples, emg_channels, n_classes, fusion="tcn"):
        super().__init__()
        n_tokens = eeg_samples // 16
        self.eeg_encoder, self.emg_encoder = EEGEncoder(eeg_channels), EMGEncoder(emg_channels, n_tokens)
        dim = self.eeg_encoder.dim
        self.eeg_head, self.emg_head = ClassifierHead(dim, n_classes), ClassifierHead(dim, n_classes)
        self.fusion = FUSIONS[fusion](dim, n_tokens)
        shared = getattr(self.fusion, "uses_emg_head", False)
        self.head = self.emg_head if shared else ClassifierHead(self.fusion.out_dim, n_classes)

    def forward(self, eeg, emg):
        return self.head(self.fusion(self.eeg_encoder(eeg), self.emg_encoder(emg)))

    def forward_all(self, eeg, emg, drop_eeg, drop_emg):
        """Logits of the fusion and of the two heads. drop_*: trials where a modality is replaced by zeros."""
        z_eeg = self.eeg_encoder(eeg) * (~drop_eeg)[:, None, None]
        z_emg = self.emg_encoder(emg) * (~drop_emg)[:, None, None]
        return self.head(self.fusion(z_eeg, z_emg)), self.eeg_head(z_eeg.mean(1)), self.emg_head(z_emg.mean(1))

    def apply_constraints(self):
        self.eeg_encoder.apply_constraints()


# ---------- Name in the configuration -> model ----------

def build_model(config, shapes, n_classes, fs):
    """The model receives one tensor (batch, channels, time) per input and returns the class logits.

    config: section `model` of the experiment. shapes: [(channels, samples)] and fs: [Hz], one per input.
    """
    options = {k: v for k, v in config.items() if k != "name"}
    if config["name"] == "emg_encoder":
        return EncoderClassifier(EMGEncoder(shapes[0][0], **options), n_classes)
    if config["name"] == "eeg_encoder":                  # also used for the EOG
        return EncoderClassifier(EEGEncoder(shapes[0][0], **options), n_classes)
    if config["name"] == "fusion":
        (eeg_channels, eeg_samples), (emg_channels, _) = shapes
        return FusionNet(eeg_channels, eeg_samples, emg_channels, n_classes, **options)
    raise ValueError(f"unknown model: {config['name']}")