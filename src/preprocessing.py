"""From a raw recording to its epochs: filters, removal of the eye movements, cut around the markers."""
import mne
import numpy as np
from mne.preprocessing import ICA
from scipy import signal

from src.jeong2020 import read_recording


def bandpass(x, fs, band):
    """Butterworth filter along time, applied forward and backward so that the signal is not delayed."""
    return signal.sosfiltfilt(signal.butter(4, band, "bandpass", fs=fs, output="sos"), x)


def remove_mains(x, fs, mains):
    """Notch filter at the mains frequency and at its harmonics."""
    for frequency in range(mains, fs // 2, mains):
        x = signal.filtfilt(*signal.iirnotch(frequency, 30, fs=fs), x)
    return x


def cut_epochs(x, fs, onsets, window):
    """(channels, time) -> (trials, channels, time), around the onsets in seconds."""
    length = round((window[1] - window[0]) * fs)
    starts = np.round((onsets + window[0]) * fs).astype(int)
    return np.stack([x[:, start:start + length] for start in starts])


def remove_eye_movements(eeg, eog, fs, channels, onsets, window, n_components, threshold, max_removed):
    """Remove the ICA components of the EEG correlated with the EOG. Returns the EEG and how many were removed.

    The ICA is fitted on the trials only, because some recordings contain long pauses.
    """
    def in_trials(x):
        return np.hstack(cut_epochs(x, fs, onsets, window))

    raw = mne.io.RawArray(eeg * 1e-6, mne.create_info(channels, fs, "eeg"), verbose="error")
    fit_data = in_trials(raw.copy().filter(1.0, None, verbose="error").get_data())
    ica = ICA(n_components, method="picard", fit_params={"ortho": False, "extended": True}, random_state=0)
    ica.fit(mne.io.RawArray(fit_data, raw.info, verbose="error"), decim=2, verbose="error")

    components = ica.get_sources(raw).get_data()
    eyes = np.stack([eog[0] - eog[1], eog[2] - eog[3]])       # horizontal and vertical movements
    slow = in_trials(bandpass(np.vstack([components, eyes]), fs, [1.0, 10.0]))
    correlation = np.abs(np.corrcoef(slow))[:-2, -2:].max(axis=1)
    removed = [i for i in np.argsort(-correlation)[:max_removed] if correlation[i] > threshold]
    return ica.apply(raw, exclude=removed, verbose="error").get_data() * 1e6, len(removed)


def load_signals(recording, config):
    """Raw signals of a recording in microvolts, resampled and filtered: {"eeg", "eog", "emg": (channels, time)}.

    Returns also the names of the EEG channels and the markers [(code, seconds)].
    """
    samples, microvolts, names, raw_fs, markers = read_recording(recording)
    rows = {"eeg": [i for i, name in enumerate(names) if "EOG" not in name and "EMG" not in name],
            "eog": [i for i, name in enumerate(names) if "EOG" in name],
            "emg": [i for i, name in enumerate(names) if "EMG" in name and name != "EMG_ref"]}      # the 6 muscles
    signals = {}
    for name in rows:
        options = config["emg" if name == "emg" else "eeg"]
        channels = []
        for i in rows[name]:                            # one at a time, because the raw signals are large
            x = signal.resample_poly(samples[i] * microvolts[i], options["fs"], raw_fs)
            x = bandpass(x, options["fs"], options["band"])
            channels.append(remove_mains(x, options["fs"], config["mains"]))
        signals[name] = np.stack(channels)
    return signals, [names[i] for i in rows["eeg"]], [(code, sample / raw_fs) for code, sample in markers]


def preprocess_recording(recording, classes, config):
    """Epochs of one recording, and number of eye components removed.

    recording: row of recordings.csv. classes: {marker code: class} of the task.
    config: one of configs/preprocessing_*.yaml.
    The epochs are the signals (trials, channels, time) and the class "y" of each trial.
    """
    signals, eeg_channels, markers = load_signals(recording, config)
    codes = list(classes)
    onsets = np.array([seconds for code, seconds in markers if code in codes])
    y = np.array([codes.index(code) for code, _ in markers if code in codes])

    fs, window, n_removed = config["eeg"]["fs"], config["epoch"], 0
    if config["remove_eye_movements"]:
        signals["eeg"], n_removed = remove_eye_movements(signals["eeg"], signals["eog"], fs, eeg_channels, onsets,
                                                         window, **config["ica"])
    for name in ("eeg", "eog"):
        signals[name] = bandpass(signals[name], fs, config["eeg"]["final_band"])

    epochs = {name: cut_epochs(x, config["emg" if name == "emg" else "eeg"]["fs"], onsets, window).astype(np.float32)
              for name, x in signals.items()}
    return {**epochs, "y": y, "eeg_channels": eeg_channels}, n_removed


def spectrogram(x, fs, window, hop, band, step):
    """Power in dB: (channels, time) -> (channels, frequencies, columns). Window and hop in seconds, step in Hz."""
    length = round(window * fs)
    x = np.pad(x, ((0, 0), (length // 2, length // 2)), "reflect")      # the first column is centered at the start
    frequencies, _, power = signal.spectrogram(x, fs, "hann", length, length - round(hop * fs), round(fs / step))
    inside = (frequencies >= band[0]) & (frequencies <= band[1])
    return 10 * np.log10(power[:, inside] + 1e-12)
