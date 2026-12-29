"""Signal processing: from one raw recording to its epochs, and the normalization used in training.

mne and torch are imported inside the functions that need them: the training does not load mne, and the
preprocessing does not load torch.
"""
from fractions import Fraction

import numpy as np
from scipy import signal

from src.data.jeong2020 import read_recording


# ---------- Filters ----------
# Every function works on arrays shaped (time, channels).

def _run(sos, x, causal):
    if causal:
        # start in the steady state of the first sample, so there is no jump at the beginning
        state = signal.sosfilt_zi(sos)[:, :, None] * x[0]
        return signal.sosfilt(sos, x, axis=0, zi=state)[0]
    return signal.sosfiltfilt(sos, x, axis=0)


def bandpass(x, fs, band, order=4, causal=False):
    """Butterworth band-pass. Zero-phase by default; causal=True never uses future samples."""
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    return _run(sos, x, causal)


def notch(x, fs, frequencies, q=30.0, causal=False):
    """Remove the mains frequency and its harmonics (60 Hz in Korea)."""
    for frequency in frequencies:
        if frequency < fs / 2:
            sos = signal.tf2sos(*signal.iirnotch(frequency, q, fs=fs))
            x = _run(sos, x, causal)
    return x


def resample(x, fs_in, fs_out):
    """Polyphase resampling, with its own anti-alias filter."""
    ratio = Fraction(int(fs_out), int(round(fs_in)))
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=0)


def common_average_reference(x, channels, exclude=()):
    """Subtract the mean of the channels, leaving out those in `exclude` (e.g. frontal, close to the eyes)."""
    used = [i for i, name in enumerate(channels) if name not in exclude]
    return x - x[:, used].mean(axis=1, keepdims=True)


# ---------- Removal of eye movements from the EEG with ICA ----------

def bipolar_eog(eog, channels):
    """Horizontal (left - right) and vertical (up - down) derivations from the 4 EOG electrodes."""
    names = [name.upper() for name in channels]
    # hEOG_L, hEOG_R, vEOG_U, vEOG_D in this order, both with the original names and with EOG_1..EOG_4
    order = [next((i for i, name in enumerate(names) if name.endswith(suffix)), k)
             for k, suffix in enumerate(("HEOG_L", "HEOG_R", "VEOG_U", "VEOG_D"))]
    left, right, up, down = (eog[:, i] for i in order)
    return np.stack([left - right, up - down], axis=1)


def remove_ocular_components(eeg, eog, fs, eeg_channels, eog_channels, n_components=30, eog_correlation=0.30,
                             max_removed=4, seed=0):
    """Fit an ICA on one recording and remove the components correlated with the EOG.

    eeg, eog: (time, channels) in microvolts. The labels are not used, but the fit sees the whole recording,
    test trials included. Returns the clean EEG and the list of (component, correlation) removed.
    """
    import mne
    from mne.preprocessing import ICA

    info = mne.create_info(list(eeg_channels), fs, "eeg")
    raw = mne.io.RawArray(eeg.T * 1e-6, info, verbose="error")
    for_fit = raw.copy().filter(1.0, None, method="iir", verbose="error")
    ica = ICA(n_components=n_components, method="picard", fit_params=dict(ortho=False, extended=True),
              max_iter="auto", random_state=seed)
    decim = int(np.clip(len(eeg) // 60000, 1, 4))
    ica.fit(for_fit, decim=decim, verbose="error")

    sources = ica.get_sources(raw).get_data()
    eyes = bipolar_eog(eog, eog_channels).T
    band = dict(sfreq=fs, l_freq=1.0, h_freq=10.0, method="iir", verbose="error")
    sources = mne.filter.filter_data(sources.astype(np.float64), **band)
    eyes = mne.filter.filter_data(eyes.astype(np.float64), **band)
    r = np.abs(np.corrcoef(sources, eyes)[:len(sources), len(sources):]).max(axis=1)
    removed = [int(i) for i in np.argsort(-r) if r[i] >= eog_correlation][:max_removed]
    clean = ica.apply(raw, exclude=removed, verbose="error").get_data().T * 1e6
    return clean, [(i, round(float(r[i]), 2)) for i in removed]


# ---------- Epochs ----------

def cut_epochs(x, fs, onsets, window):
    """Cut (time, channels) into (trials, channels, time) around the onsets, given in seconds."""
    length = int(round((window[1] - window[0]) * fs))
    starts = np.round((np.asarray(onsets) + window[0]) * fs).astype(int)
    return np.stack([x[s:s + length].T for s in starts])


def valid_onsets(onsets, duration, window):
    """True for the trials whose window lies inside the recording."""
    onsets = np.asarray(onsets)
    return (onsets + window[0] >= 0) & (onsets + window[1] <= duration)


# ---------- Complete preprocessing of a recording ----------
# The order of the processing steps is defined here.

def _load_and_filter(recording, indices, fs, band, notches, causal):
    """Convert to microvolts, resample and filter, one channel at a time to keep the memory low."""
    columns = []
    for i in indices:
        x = recording.samples[:, i].astype(np.float64)[:, None] * recording.resolution[i]
        x = resample(x - x.mean(), recording.fs, fs)
        x = bandpass(x, fs, band, causal=causal)
        columns.append(notch(x, fs, notches, causal=causal).astype(np.float32))
    return np.concatenate(columns, axis=1)


def _half(x):
    """float16 keeps the files small; clipped to its range because of rare, very large artifacts."""
    return np.clip(x, -65000, 65000).astype(np.float16)


def preprocess_recording(path, classes, config):
    """Returns the arrays to save (eeg, eog, emg shaped (trials, channels, time), and y) and a short report."""
    recording = read_recording(path)
    eeg_cfg, emg_cfg, ica_cfg = config["eeg"], config["emg"], config["ica"]
    causal, window = config["causal"], config["epoch"]
    index = {kind: recording.indices(kind) for kind in ("eeg", "eog", "emg", "emg_ref")}
    names = {kind: [recording.channels[i] for i in ids] for kind, ids in index.items()}

    # 1. resampling, band-pass and notch
    settings = (eeg_cfg["fs"], eeg_cfg["band"], eeg_cfg["notch"], causal)
    eeg = _load_and_filter(recording, index["eeg"], *settings)
    eog = _load_and_filter(recording, index["eog"], *settings)
    settings = (emg_cfg["fs"], emg_cfg["band"], emg_cfg["notch"], causal)
    emg = _load_and_filter(recording, index["emg"], *settings)
    if emg_cfg["subtract_reference"]:
        emg = emg - _load_and_filter(recording, index["emg_ref"], *settings)

    # 2. ocular artifacts, re-referencing, final band
    removed = []
    if ica_cfg["enabled"]:
        options = {k: v for k, v in ica_cfg.items() if k != "enabled"}
        eeg, removed = remove_ocular_components(eeg, eog, eeg_cfg["fs"], names["eeg"], names["eog"], **options)
    if eeg_cfg["car"]:
        eeg = common_average_reference(eeg, names["eeg"], eeg_cfg["car_exclude"])
    if eeg_cfg["final_band"]:
        eeg = bandpass(eeg, eeg_cfg["fs"], eeg_cfg["final_band"], causal=causal)
        eog = bandpass(eog, eeg_cfg["fs"], eeg_cfg["final_band"], causal=causal)

    # 3. epochs around the class markers
    label = {code: i for i, (code, _) in enumerate(classes)}
    trials = [(sample / recording.fs, label[code]) for code, sample in recording.markers if code in label]
    onsets, y = np.array([t for t, _ in trials]), np.array([c for _, c in trials], np.int64)
    keep = valid_onsets(onsets, len(recording.samples) / recording.fs, window)
    onsets, y = onsets[keep], y[keep]
    arrays = dict(
        eeg=_half(cut_epochs(eeg, eeg_cfg["fs"], onsets, window)),
        eog=_half(cut_epochs(eog, eeg_cfg["fs"], onsets, window)),
        emg=_half(cut_epochs(emg, emg_cfg["fs"], onsets, window)),
        y=y, eeg_channels=np.array(names["eeg"]), eog_channels=np.array(names["eog"]),
        emg_channels=np.array(names["emg"]))
    report = dict(n_trials=len(y), n_dropped=int((~keep).sum()), ica_removed=str(removed))
    return arrays, report


# ---------- Normalization, fitted on the training trials of each fold ----------

class ChannelNormalizer:
    """z-score of each channel, with mean and standard deviation of the training trials only."""

    def fit(self, x):
        total = squares = count = 0
        for part in np.array_split(x, max(1, len(x) // 512)):     # in parts: float64 copies are large
            part = part.astype(np.float64)
            total = total + part.sum(axis=(0, 2))
            squares = squares + (part ** 2).sum(axis=(0, 2))
            count += part.shape[0] * part.shape[2]
        mean = total / count
        self.mean = mean[None, :, None].astype(np.float32)
        self.std = np.sqrt(np.maximum(squares / count - mean ** 2, 1e-12))[None, :, None].astype(np.float32)
        return self

    def apply(self, x):
        return (x.astype(np.float32) - self.mean) / self.std


# ---------- Spectrograms, for models that take images ----------

def stacked_spectrogram(x, fs=250, window_s=0.5, hop_s=0.032, band=(4, 35), n_frames=112):
    """EEG (batch, channels, time) -> one image (batch, 1, channels * frequencies, n_frames), in dB.

    1 Hz bins, so the 4-35 Hz band gives 32 rows per channel. The channels are stacked vertically.
    """
    import torch
    import torch.nn.functional as F

    batch, channels, time = x.shape
    window = torch.hann_window(int(round(window_s * fs)), device=x.device)
    spectrum = torch.stft(x.reshape(batch * channels, time), n_fft=fs, hop_length=int(round(hop_s * fs)),
                          win_length=len(window), window=window, center=True, return_complex=True)
    power = 10 * torch.log10(spectrum[:, band[0]:band[1] + 1].abs() ** 2 + 1e-6)
    power = F.interpolate(power, size=n_frames, mode="linear", align_corners=False)
    return power.reshape(batch, 1, -1, n_frames)