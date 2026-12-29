"""Train and test one experiment on every fold. Run it again to continue an interrupted run.

python -m scripts.train --config configs/experiments/emg_encoder.yaml
python -m scripts.train --config configs/experiments/fusion_tcn.yaml --paradigm reaching --validation cross_session
python -m scripts.train --config configs/experiments/emg_encoder.yaml --set name=emg_lr5e-4 training.fit.lr=0.0005
"""
import argparse

from src.evaluation.metrics import summary
from src.training.experiment import run_experiment
from src.utils.config import CONFIGS, apply_overrides, load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--validation", default="within_session", help="a file of configs/validation")
    parser.add_argument("--paradigm", choices=["reaching", "multigrasp", "twist"])
    parser.add_argument("--subjects", type=int, nargs="+", help="only these subjects (quick tests)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="+", metavar="KEY=VALUE", help="change values of the configuration")
    args = parser.parse_args()

    config = load_yaml(args.config)
    config["validation"] = load_yaml(CONFIGS / "validation" / f"{args.validation}.yaml")
    config["seed"] = args.seed
    if args.paradigm:
        config["data"]["paradigm"] = args.paradigm
    if args.subjects:
        config["subjects"] = args.subjects
        config["name"] += "_test"                 # kept apart from the complete runs
    folder, results = run_experiment(apply_overrides(config, args.set))
    print(f"\n{summary(results)}\n{folder}")


if __name__ == "__main__":
    main()
