"""Accuracy of trained models when the EMG is degraded (noise, missing channels, delay, lower gain, no EMG).

python -m scripts.evaluate --run results/fusion_tcn/within_session/multigrasp_realMove/seed0
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from src.evaluation.metrics import classification_metrics, per_subject
from src.evaluation.robustness import CONDITIONS, apply_condition
from src.training.experiment import load_experiment_data, make_model, prepare_fold
from src.training.trainer import predict
from src.utils.config import load_yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()

    config = load_yaml(args.run / "config.yaml")
    names = config["data"]["inputs"]
    if "emg" not in names:
        raise SystemExit("This model does not use the EMG: there is nothing to degrade.")
    position = names.index("emg")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trials, folds = load_experiment_data(config)
    model, rows = make_model(trials, config).to(device), []
    for i, fold in enumerate(folds):
        weights = args.run / "weights" / f"{fold.name}.pt"
        if not weights.exists():
            raise SystemExit(f"{weights} not found: complete the training, with save_weights: true")
        model.load_state_dict(torch.load(weights, map_location=device))
        signals, _ = prepare_fold(trials, fold, config, device)
        inputs = [signals["test"][m] for m in names]
        for condition in CONDITIONS:
            x = list(inputs)
            x[position] = apply_condition(x[position], trials.fs["emg"], condition, seed=i)
            predictions = predict(model, x).argmax(1).cpu().numpy()
            rows.append(dict(condition=condition, fold=fold.name, subject=fold.subject, session=fold.session,
                             **classification_metrics(trials.y[fold.test], predictions)))
    table = pd.DataFrame(rows)
    table.to_csv(args.run / "robustness.csv", index=False)
    summary = {c: 100 * per_subject(table[table.condition == c]).mean() for c in CONDITIONS}
    print(pd.DataFrame(summary).T.round(1).to_string())
    print(f"\n{args.run / 'robustness.csv'}")


if __name__ == "__main__":
    main()
