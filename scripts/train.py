"""Train and test the networks described in configs/training.yaml."""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.training import run_training
from src.utils import ROOT, load_config, load_yaml, save_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1, help="subjects trained at the same time on the GPU")
    parser.add_argument("--subjects", type=int, nargs="+", help="only these subjects")
    parser.add_argument("--resume", type=Path, help="folder of the interrupted training")
    args = parser.parse_args()

    if args.resume:
        folder, config = args.resume, load_yaml(args.resume / "config.yaml")
    else:
        config = load_config("training")
        config["subjects"] = args.subjects or config["subjects"]
        folder = ROOT / "results" / f"{datetime.now():%Y-%m-%d_%H-%M}_{config['name']}"
        save_config(config, folder)
        shutil.copy(ROOT / load_config("data")["processed_dir"] / config["processed"] / "config.yaml",
                    folder / "preprocessing.yaml")

    print(f"Results in {folder}", flush=True)
    run_training(config, folder, args.jobs)
    summary = pd.read_csv(folder / "summary.csv")
    print("\n" + summary[["paradigm", "condition", "network", "accuracy_mean", "accuracy_std", "macro_f1_mean",
                          "kappa_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
