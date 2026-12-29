"""Jeong2020 data: reading the raw recordings and loading the preprocessed epochs.

Raw files are BrainVision triplets (.vhdr header, .vmrk markers, .eeg samples). They are parsed here instead of
with MNE because the headers still point to the original file names (e.g. GIGA_20190823_shna_twist_MI.eeg), which
do not exist in the published archive.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import ROOT, load_data_config, load_yaml

# Tolerates two typos of the published names: "reaMove" and a missing underscore after the subject.
FILE_NAME = re.compile(r"^session(\d+)_sub(\d+)_?(reaching|multigrasp|twist)_(realMove|reaMove|MI)\.(vhdr|vmrk|eeg)$")
MARKER = re.compile(r"^Mk\d+=Stimulus,([^,]*),(\d+),")


# ---------- Raw recordings ----------

@dataclass
class Recording:
    samples: np.ndarray       # (time, channels), int16, memory-mapped
    fs: float
    channels: list
    resolution: np.ndarray    # microvolts per bit, one value per channel
    markers: list             # [(code, sample index)]

    def indices(self, kind):
        """Channel positions of a modality: "eeg", "eog", "emg" or "emg_ref"."""
        def kind_of(name):
            name = name.upper()
            if "EMG" in name:
                return "emg_ref" if "REF" in name else "emg"
            return "eog" if "EOG" in name else "eeg"
        return [i for i, name in enumerate(self.channels) if kind_of(name) == kind]


def parse_name(file_name):
    """(subject, session, paradigm, condition) of a published file, or None if it is not a recording."""
    match = FILE_NAME.match(file_name)
    if not match:
        return None
    session, subject, paradigm, condition, _ = match.groups()
    return int(subject), int(session), paradigm, "MI" if condition == "MI" else "realMove"


def companion_file(vhdr, extension):
    """The .vmrk or .eeg file of the same recording.

    The two names can differ: session2_sub12_twist_realMove.vhdr goes with session2_sub12twist_realMove.vmrk.
    """
    vhdr = Path(vhdr)
    path = vhdr.with_suffix(extension)
    if not path.exists():
        for other in vhdr.parent.glob(f"*{extension}"):
            if parse_name(other.name) == parse_name(vhdr.name):
                return other
    return path


def find_recordings(raw_dir):
    """One row per recording found anywhere under raw_dir."""
    rows = []
    for path in sorted(Path(raw_dir).rglob("*.vhdr")):
        recording = parse_name(path.name)
        if recording is None:
            continue
        subject, session, paradigm, condition = recording
        rows.append(dict(rec_id=f"sub{subject:02d}_ses{session}_{paradigm}_{condition}", subject=subject,
                         session=session, paradigm=paradigm, condition=condition, path=str(path)))
    columns = ["rec_id", "subject", "session", "paradigm", "condition", "path"]
    return pd.DataFrame(rows, columns=columns).sort_values("rec_id", ignore_index=True)


def read_header(vhdr):
    info, channels, resolution, section = {}, [], [], None
    for line in Path(vhdr).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line.strip("[]")
        elif "=" in line and not line.startswith(";"):
            key, value = line.split("=", 1)
            if section == "Channel Infos":
                name, _, step = value.split(",")[:3]
                channels.append(name.strip())
                resolution.append(float(step or 1))
            elif section in ("Common Infos", "Binary Infos"):
                info[key] = value
    if info["BinaryFormat"] != "INT_16" or info["DataOrientation"] != "MULTIPLEXED":
        raise ValueError(f"unexpected data format in {vhdr}")
    return 1e6 / float(info["SamplingInterval"]), channels, np.array(resolution, np.float32)


def read_markers(vmrk):
    """[(code, 0-based sample)], with codes written as in configs/data.yaml ("S 11", "S101")."""
    markers = []
    for line in Path(vmrk).read_text(encoding="utf-8", errors="replace").splitlines():
        match = MARKER.match(line.strip())
        if match:
            number = re.sub(r"\D", "", match.group(1))
            if number:
                markers.append((f"S{int(number):>3}", int(match.group(2)) - 1))
    return markers


def read_recording(vhdr):
    vhdr = Path(vhdr)
    fs, channels, resolution = read_header(vhdr)
    samples = np.memmap(companion_file(vhdr, ".eeg"), dtype="<i2", mode="r")
    n = len(samples) // len(channels)
    samples = samples[:n * len(channels)].reshape(n, len(channels))
    return Recording(samples, fs, channels, resolution, read_markers(companion_file(vhdr, ".vmrk")))


# ---------- Preprocessed epochs ----------

@dataclass
class Trials:
    signals: dict            # modality -> (trials, channels, time), float16
    y: np.ndarray            # class of each trial
    meta: pd.DataFrame       # subject, session, condition of each trial, same order
    fs: dict                 # modality -> sampling rate
    class_names: list


def load_trials(processed, paradigm, conditions, modalities, window, eeg_channels=None, subjects=None):
    """Load every trial of a paradigm.

    processed: name of the preprocessing (e.g. "ica"). window: seconds from the movement onset.
    eeg_channels: name of a group in configs/data.yaml, or None for all the channels.
    """
    data = load_data_config()
    folder = ROOT / data["processed_dir"] / processed
    if not (folder / "config.yaml").exists():
        raise SystemExit(f"{folder} not found: run scripts.preprocess with configs/preprocessing/{processed}.yaml")
    config = load_yaml(folder / "config.yaml")
    fs = {"eeg": config["eeg"]["fs"], "eog": config["eeg"]["fs"], "emg": config["emg"]["fs"]}
    start = config["epoch"][0]
    if window[0] < start or window[1] > config["epoch"][1]:
        raise ValueError(f"window {window} is outside the saved epochs {config['epoch']}")

    signals, labels, meta = {m: [] for m in modalities}, [], []
    for path in sorted(Path(folder).glob(f"sub*_{paradigm}_*.npz")):
        if path.name.endswith(".partial.npz"):
            continue
        subject, session, _, condition = path.stem.split("_")
        subject, session = int(subject[3:]), int(session[3:])
        if (condition not in conditions or subject in data["exclude_subjects"]
                or (subjects and subject not in subjects)):
            continue
        with np.load(path) as f:
            for m in modalities:
                a, b = (int(round((t - start) * fs[m])) for t in window)
                x = f[m][:, :, a:b]
                if m == "eeg" and eeg_channels:
                    names = list(f["eeg_channels"])
                    x = x[:, [names.index(c) for c in data["channel_groups"][eeg_channels]]]
                signals[m].append(x)
            y = f["y"]
        labels.append(y)
        meta.append(pd.DataFrame(dict(subject=subject, session=session, condition=condition), index=range(len(y))))
    if not labels:
        raise SystemExit(f"No trials for {paradigm} {conditions} in {folder}")
    return Trials({m: np.concatenate(x) for m, x in signals.items()}, np.concatenate(labels),
                  pd.concat(meta, ignore_index=True), {m: fs[m] for m in modalities},
                  [name for _, name in data["paradigms"][paradigm]])