"""The Jeong2020 dataset: raw recordings, list of the usable ones and preprocessed epochs.

A raw recording is made of three files: .vhdr (header), .vmrk (markers) and .eeg (samples of all the signals).
They are not read with MNE because some headers point to file names that do not exist in the published archive.
"""
import re

import numpy as np
import pandas as pd

from src.utils import ROOT, load_config, load_yaml

# Two published names have a typo: "sub2_twist_reaMove" and "sub12twist_realMove".
FILE_NAME = re.compile(r"session(\d)_sub(\d+)_?([a-z]+)_(realMove|reaMove|MI)\.(vhdr|vmrk|eeg)")


def find_recordings(folder):
    """Table with one row per recording and the paths of its three files."""
    files = []
    for path in sorted(folder.rglob("session*")):
        session, subject, paradigm, condition, kind = FILE_NAME.fullmatch(path.name).groups()
        condition = "MI" if condition == "MI" else "realMove"
        files.append({"rec_id": f"sub{int(subject):02d}_ses{session}_{paradigm}_{condition}", "subject": int(subject),
                      "session": int(session), "paradigm": paradigm, "condition": condition,
                      "kind": kind, "path": path.relative_to(ROOT).as_posix()})
    keys = ["rec_id", "subject", "session", "paradigm", "condition"]
    return pd.DataFrame(files).pivot(index=keys, columns="kind", values="path").reset_index()


def usable_recordings(subjects="all"):
    """Rows of recordings.csv accepted by check_dataset.py. subjects: "all" or a list of numbers."""
    table = pd.read_csv(ROOT / load_config("data")["recordings_file"])
    table = table[table.usable]
    return table if subjects == "all" else table[table.subject.isin(subjects)]


def read_recording(recording):
    """Samples (channels, time), microvolts per unit, channel names, sampling rate and markers [(code, sample)]."""
    header = (ROOT / recording.vhdr).read_text(encoding="latin-1")
    channels = re.findall(r"^Ch\d+=([^,]+),[^,]*,([\d.]+),", header, re.MULTILINE)
    names, microvolts = [name for name, _ in channels], [float(value) for _, value in channels]
    fs = 1_000_000 // int(re.search(r"SamplingInterval=(\d+)", header)[1])

    samples = np.fromfile(ROOT / recording.eeg, dtype="<i2").reshape(-1, len(names)).T
    markers = (ROOT / recording.vmrk).read_text(encoding="latin-1")
    markers = re.findall(r"^Mk\d+=Stimulus,([^,]+),(\d+)", markers, re.MULTILINE)
    return samples, microvolts, names, fs, [(code, int(position) - 1) for code, position in markers]


def load_trials(recordings, config):
    """Preprocessed epochs of some recordings, all together. config: one of configs/training_*.yaml.

    Returns the signals {name: (trials, channels, time)}, the class of each trial, and a table with the subject,
    the session and the position in the recording of each trial.
    """
    folder = ROOT / load_config("data")["processed_dir"] / config["processed"]
    processing = load_yaml(folder / "config.yaml")
    (first, last), (start, end) = processing["epoch"], config["window"]
    assert first <= start < end <= last, "the window is outside the saved epochs"

    x, y, trials = {name: [] for name in config["signals"]}, [], []
    for recording in recordings.itertuples():
        with np.load(folder / f"{recording.rec_id}.npz") as epochs:
            for name in x:
                fs = processing["emg" if name == "emg" else "eeg"]["fs"]
                values = epochs[name][:, :, round((start - first) * fs):round((end - first) * fs)]
                if name == "eeg" and config["eeg_channels"] != "all":
                    channels = list(epochs["eeg_channels"])
                    values = values[:, [channels.index(channel) for channel in config["eeg_channels"]]]
                x[name].append(values)
            y.append(epochs["y"])
        trials.append(pd.DataFrame({"subject": recording.subject, "session": recording.session,
                                    "trial": range(len(y[-1]))}))
    return {name: np.concatenate(x[name]) for name in x}, np.concatenate(y), pd.concat(trials, ignore_index=True)
