"""Train and test the networks described in configs/training.yaml.

python -m scripts.train --subjects 2                  # quick trial
python -m scripts.train
python -m scripts.train --resume results/<folder>     # continue an interrupted training
"""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.training import run_training
from src.utils import ROOT, load_config, load_yaml, save_config


def main():
    parser = argparse.ArgumentParser()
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

    run_training(config, folder)
    summary = pd.read_csv(folder / "summary.csv")
    print("\n" + summary[["paradigm", "condition", "network", "accuracy_mean", "accuracy_std", "macro_f1_mean",
                          "kappa_mean"]].to_string(index=False))
    print(f"\nResults in {folder}")


if __name__ == "__main__":
    main()
