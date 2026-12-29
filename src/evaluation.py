"""Evaluation of the trained models: metrics, statistical tests, EMG faults and the sham-EEG control."""
import hashlib
import math

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


# ---------- Metrics ----------

METRICS = ["accuracy", "macro_f1", "kappa"]


def classification_metrics(y, predictions):
    return dict(accuracy=float(accuracy_score(y, predictions)),
                macro_f1=float(f1_score(y, predictions, average="macro")),
                kappa=float(cohen_kappa_score(y, predictions)))


def per_subject(results, columns=METRICS):
    """Mean over the folds of each session, then over the sessions of each subject."""
    table = pd.DataFrame(results)
    return table.groupby(["subject", "session"])[list(columns)].mean().groupby("subject").mean()


def summary(results):
    table = 100 * per_subject(results)
    return ", ".join(f"{m} {table[m].mean():.1f} ± {table[m].std():.1f}" for m in METRICS) \
        + f" (%, mean ± sd over {len(table)} subjects)"


# ---------- Paired tests between two models evaluated on the same subjects ----------

def paired_wilcoxon(a, b, alternative="two-sided"):
    difference = np.round(np.asarray(a) - np.asarray(b), 9)
    return 1.0 if not difference.any() else float(wilcoxon(difference, alternative=alternative).pvalue)


def non_inferiority(a, b, margin):
    """One-sided test of "a is not worse than b by more than the margin"."""
    return paired_wilcoxon(np.asarray(a) + margin, b, alternative="greater")


def holm(p_values):
    """Holm correction for multiple comparisons."""
    p = np.asarray(p_values, float)
    order, corrected, largest = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        largest = max(largest, min(1.0, (len(p) - rank) * p[i]))
        corrected[i] = largest
    return corrected


# ---------- Faults applied to the EMG at test time, on models already trained ----------

def white_noise(x, fs, rng, snr_db):
    noise = torch.from_numpy(rng.standard_normal(x.shape, dtype=np.float32)).to(x.device)
    return x + noise * 10 ** (-snr_db / 20)


def missing_channels(x, fs, rng, n):
    x = x.clone()
    x[:, rng.choice(x.shape[1], n, replace=False)] = 0
    return x


def delay(x, fs, rng, seconds):
    n = int(round(seconds * fs))
    return torch.cat([torch.zeros_like(x[..., :n]), x[..., :-n]], dim=-1)


def attenuation(x, fs, rng, gain):
    return x * gain


def mains_hum(x, fs, rng, snr_db, frequency=50.0):
    phase = torch.from_numpy(rng.uniform(0, 2 * math.pi, (*x.shape[:2], 1)).astype(np.float32)).to(x.device)
    t = torch.arange(x.shape[-1], device=x.device) / fs
    return x + math.sqrt(2) * 10 ** (-snr_db / 20) * torch.sin(2 * math.pi * frequency * t + phase)


CONDITIONS = {
    "clean": None,
    "noise_10dB": (white_noise, dict(snr_db=10)),
    "noise_0dB": (white_noise, dict(snr_db=0)),
    "noise_-10dB": (white_noise, dict(snr_db=-10)),
    "missing_2ch": (missing_channels, dict(n=2)),
    "missing_4ch": (missing_channels, dict(n=4)),
    "delay_100ms": (delay, dict(seconds=0.1)),
    "delay_200ms": (delay, dict(seconds=0.2)),
    "gain_0.5": (attenuation, dict(gain=0.5)),
    "gain_0.25": (attenuation, dict(gain=0.25)),
    "emg_absent": (attenuation, dict(gain=0.0)),
    "hum_0dB": (mains_hum, dict(snr_db=0)),
}


def apply_condition(x, fs, name, seed):
    """x: z-scored EMG (trials, channels, time). The same seed gives the same fault to every model."""
    if CONDITIONS[name] is None:
        return x
    fault, options = CONDITIONS[name]
    return fault(x, fs, np.random.default_rng(seed), **options)


# ---------- Control: is the gain of the fusion really due to the EEG? ----------

def shuffle_within_parts(rows, seed, name):
    """Sham signal: each trial receives the signal of another trial of the same part (train, val or test).

    The signal keeps the same statistics but says nothing about its trial. If the fusion improves as much with the
    sham EEG as with the real one, the gain comes from the training recipe and not from the EEG.
    """
    offset = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)
    return np.random.default_rng([seed, offset]).permutation(rows)