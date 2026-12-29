"""Filter the usable recordings and save their epochs, as described in configs/preprocessing.yaml.

python -m scripts.preprocess --subjects 2           # quick trial
python -m scripts.preprocess --jobs 8               # all the recordings, 8 at a time (about 3 GB of memory each)
python -m scripts.preprocess --jobs 8 --resume      # only the recordings not saved yet
"""
import argparse

import numpy as np
from joblib import Parallel, delayed

from src.jeong2020 import usable_recordings
from src.preprocessing import preprocess_recording
from src.utils import ROOT, load_config, save_config


def process(recording, classes, config, folder):
    try:
        epochs, n_removed = preprocess_recording(recording, classes, config)
    except Exception as error:
        raise RuntimeError(f"{recording.rec_id} failed") from error        # the message says which recording
    temporary = folder / f"{recording.rec_id}.tmp.npz"         # an interrupted file never looks complete
    np.savez(temporary, **epochs)
    temporary.rename(folder / f"{recording.rec_id}.npz")
    return f"{recording.rec_id}: {len(epochs['y'])} trials, {n_removed} eye components removed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4, help="recordings processed at the same time")
    parser.add_argument("--subjects", type=int, nargs="+", help="only these subjects")
    parser.add_argument("--resume", action="store_true", help="skip the recordings already saved")
    args = parser.parse_args()

    data, config = load_config("data"), load_config("preprocessing")
    folder = ROOT / data["processed_dir"] / config["name"]
    save_config(config, folder)

    recordings = [row for _, row in usable_recordings(args.subjects or "all").iterrows()]
    if args.resume:
        recordings = [row for row in recordings if not (folder / f"{row.rec_id}.npz").exists()]
    print(f"{len(recordings)} recordings to process in {folder}", flush=True)

    results = Parallel(args.jobs, return_as="generator_unordered")(
        delayed(process)(row, data["paradigms"][row.paradigm], config, folder) for row in recordings)
    for number, result in enumerate(results, 1):
        print(f"[{number}/{len(recordings)}] {result}", flush=True)


if __name__ == "__main__":
    main()
