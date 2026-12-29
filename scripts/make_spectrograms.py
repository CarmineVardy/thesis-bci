"""Save the preprocessed trials as spectrogram images, as described in configs/spectrograms.yaml.

There is one image per trial and signal, with all the channels stacked from top to bottom:
dataset/Jeong2020/spectrograms/<name>/<signal>/<recording>/<trial>_<class>.png

python -m scripts.make_spectrograms --subjects 2    # quick trial
python -m scripts.make_spectrograms --jobs 8        # all the recordings, 8 at a time
"""
import argparse

import numpy as np
from joblib import Parallel, delayed
from PIL import Image

from src.jeong2020 import usable_recordings
from src.preprocessing import spectrogram
from src.utils import ROOT, load_config, load_yaml, save_config


def process(rec_id, classes, source, output, config):
    processing = load_yaml(source / "config.yaml")
    epochs = np.load(source / f"{rec_id}.npz")
    for name, options in config["signals"].items():
        folder = output / name / rec_id
        folder.mkdir(parents=True, exist_ok=True)
        fs, (low, high) = processing["emg" if name == "emg" else "eeg"]["fs"], options["range"]
        for trial, (x, y) in enumerate(zip(epochs[name], epochs["y"])):
            power = spectrogram(x, fs, options["window"], options["hop"], options["band"], options["step"])
            image = np.vstack(power[:, ::-1])                  # low frequencies at the bottom of each channel
            image = 255 * np.clip((image - low) / (high - low), 0, 1)
            Image.fromarray(image.astype(np.uint8)).save(folder / f"{trial:03d}_{classes[y]}.png")
    return rec_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4, help="recordings processed at the same time")
    parser.add_argument("--subjects", type=int, nargs="+", help="only these subjects")
    args = parser.parse_args()

    data, config = load_config("data"), load_config("spectrograms")
    source = ROOT / data["processed_dir"] / config["processed"]
    output = ROOT / data["spectrograms_dir"] / config["name"]
    save_config(config, output)

    recordings = usable_recordings(args.subjects or "all")
    results = Parallel(args.jobs, return_as="generator_unordered")(
        delayed(process)(row.rec_id, list(data["paradigms"][row.paradigm].values()), source, output, config)
        for _, row in recordings.iterrows())
    for number, result in enumerate(results, 1):
        print(f"[{number}/{len(recordings)}] {result}", flush=True)


if __name__ == "__main__":
    main()
