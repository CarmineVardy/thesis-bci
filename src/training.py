"""Training and test of the networks on every fold."""
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed, parallel_config

from src.evaluation import classification_metrics, save_report
from src.jeong2020 import load_trials, usable_recordings
from src.models.fusion_net import ENCODERS, EncoderNet, FusionNet
from src.utils import load_config
from src.validation import make_folds


def shuffle_trials(trials, seed):
    """For each trial, the row of another trial of the same recording."""
    random, other = np.random.default_rng(seed), np.arange(len(trials))
    for rows in trials.groupby(["subject", "session"]).indices.values():
        order = random.permutation(rows)
        other[order] = np.roll(order, 1)
    return other


def normalize_recordings(x, trials):
    """Each channel z-scored on its own recording. It needs no classes, so it can be done on a new day too."""
    for rows in trials.groupby(["subject", "session"]).indices.values():
        x[rows] = (x[rows] - x[rows].mean((0, 2), keepdims=True)) / x[rows].std((0, 2), keepdims=True)
    return x


def normalize(x, fold, device):
    """Training, validation and test trials, with each channel z-scored on the training trials."""
    train = x[fold["train"]]
    mean, std = train.mean((0, 2), keepdims=True), train.std((0, 2), keepdims=True)
    return {part: torch.from_numpy((x[rows] - mean) / std).to(device) for part, rows in fold.items()}


@torch.no_grad()
def predict(network, x, batch_size=256):
    """Class scores of all the trials. x: list of signals."""
    network.eval()
    return torch.cat([network(*batch) for batch in zip(*[signal.split(batch_size) for signal in x])])


def evaluate(network, x, y):
    """Loss and accuracy."""
    scores = predict(network, x)
    return F.cross_entropy(scores, y).item(), (scores.argmax(1) == y).float().mean().item()


def fit(network, x, y, encoder_lr, config):
    """Train a network and restore the weights of the epoch with the lowest validation loss.

    x: {"train", "val": list of signals}. y: {"train", "val": classes}.
    Returns the losses and accuracies of every epoch, and those of the best one.
    """
    encoder = [p for name, p in network.named_parameters() if name.startswith("encoder")]
    others = [p for name, p in network.named_parameters() if not name.startswith("encoder")]
    optimizer = torch.optim.Adam([{"params": encoder, "lr": encoder_lr}, {"params": others}], lr=config["lr"])

    history, best = [], None
    for epoch in range(1, config["epochs"] + 1):
        network.train()
        for batch in torch.randperm(len(y["train"]), device=y["train"].device).split(config["batch_size"]):
            loss = F.cross_entropy(network(*[signal[batch] for signal in x["train"]]), y["train"][batch])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()

        train_loss, train_accuracy = evaluate(network, x["train"], y["train"])
        val_loss, val_accuracy = evaluate(network, x["val"], y["val"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_accuracy": train_accuracy, "val_accuracy": val_accuracy})
        if best is None or val_loss < best["val_loss"]:
            best, weights = history[-1], copy.deepcopy(network.state_dict())
        elif epoch - best["epoch"] >= config["patience"]:
            break
    network.load_state_dict(weights)
    return history, best


def run_fold(x, y, fold, n_classes, config):
    """Train and test the networks on one fold: each signal alone, then the fusions of the encoders just trained.

    Every network starts from the same seed. Every fusion starts from a copy of the same encoders, except the early
    one: it joins the signals before the encoder, so it has its own.
    Returns {network: (history, best epoch, class scores of the test trials)}.
    """
    device = config["device"]
    inputs = {name: normalize(signal, fold, device) for name, signal in x.items()}
    classes = {part: torch.from_numpy(y[rows]).to(device) for part, rows in fold.items()}

    def train_and_test(network, signals, encoder_lr):
        parts = {part: [inputs[signal][part] for signal in signals] for part in fold}
        history, best = fit(network.to(device), parts, classes, encoder_lr, config)
        return history, best, predict(network, parts["test"]).cpu().numpy()

    encoders, results = [], {}
    for name, signal in x.items():
        torch.manual_seed(config["seed"])
        encoders.append(ENCODERS[config["signals"][name]](signal.shape[1]))
        if len(x) == 1 or config["pretrain"]:
            results[name] = train_and_test(EncoderNet(encoders[-1], n_classes), [name], config["lr"])
    for fusion in config["fusions"] if len(x) > 1 else []:
        torch.manual_seed(config["seed"])
        n_channels = [signal.shape[1] for signal in x.values()]
        network = FusionNet(copy.deepcopy(encoders), fusion, n_channels, n_classes)
        results[fusion] = train_and_test(network, list(x), config["encoder_lr"] if config["pretrain"] else config["lr"])
    return results


def run_subject(subject, recordings, paradigm, condition, config):
    """All the folds of a subject on one task.

    Returns the subject, the new rows of history.csv, predictions.csv and folds.csv, and the seconds needed.
    """
    torch.backends.cudnn.deterministic = True                   # the same configuration gives the same results
    start, history, predictions, folds = time.time(), [], [], []
    classes = list(load_config("data")["paradigms"][paradigm].values())
    if config["protocol"] != "cross_subject":
        recordings = recordings[recordings.subject == subject]
    x, y, trials = load_trials(recordings, config)
    for name in config["shuffled"]:                             # a control: this signal says nothing about the class
        x[name] = x[name][shuffle_trials(trials, config["seed"])]
    if config["normalization"] == "recording":
        x = {name: normalize_recordings(signal, trials) for name, signal in x.items()}

    for number, (session, fold) in enumerate(make_folds(trials, y, subject, config), 1):
        true = y[fold["test"]]
        for network, (epochs, best, scores) in run_fold(x, y, fold, len(classes), config).items():
            predicted = scores.argmax(1)
            row = {"paradigm": paradigm, "condition": condition, "network": network, "subject": subject,
                   "session": session, "fold": number}
            history += [{**row, **epoch} for epoch in epochs]
            predictions += [{**row, "trial": trial, "true": classes[a], "predicted": classes[b],
                             "scores": " ".join(f"{score:.2f}" for score in values)}    # classes as in data.yaml
                            for trial, a, b, values in zip(trials.trial[fold["test"]], true, predicted, scores)]
            folds.append({**row, **classification_metrics(true, predicted), "train_accuracy": best["train_accuracy"],
                          "val_accuracy": best["val_accuracy"], "best_epoch": best["epoch"]})
    tables = {"history": pd.DataFrame(history), "predictions": pd.DataFrame(predictions), "folds": pd.DataFrame(folds)}
    return subject, tables, time.time() - start


def run_task(paradigm, condition, recordings, config, folder, jobs):
    """All the subjects on one task. Each subject is saved as soon as it is ready."""
    subjects = list(recordings.subject.unique())
    print(f"\n{paradigm} {condition}: {len(subjects)} subjects, {len(recordings)} recordings", flush=True)
    if (folder / "folds.csv").exists():                         # subjects of a resumed training
        folds = pd.read_csv(folder / "folds.csv")
        done = set(folds.subject[(folds.paradigm == paradigm) & (folds.condition == condition)])
        subjects = [subject for subject in subjects if subject not in done]
        if done:
            print(f"{len(done)} subjects already done", flush=True)

    with parallel_config("loky", inner_max_num_threads=1):                 # each subject uses one core
        results = Parallel(jobs, return_as="generator_unordered")(
            delayed(run_subject)(subject, recordings, paradigm, condition, config) for subject in subjects)
    for subject, tables, seconds in results:
        for name, table in tables.items():
            path = folder / f"{name}.csv"
            table.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.4f")
        accuracy = tables["folds"].groupby("network", sort=False).accuracy.mean()
        print(f"subject {subject:2d}: " + "  ".join(f"{name} {value:.1%}" for name, value in accuracy.items())
              + f"  ({seconds:.0f} s)", flush=True)


def run_training(config, folder, jobs):
    """Train and test on every task. The tables and figures are updated after each one."""
    recordings = usable_recordings(config["subjects"])
    recordings = recordings[~recordings.rec_id.isin(config["exclude"])]
    for condition in config["conditions"]:
        for paradigm in config["paradigms"]:
            selected = recordings[(recordings.paradigm == paradigm) & (recordings.condition == condition)]
            run_task(paradigm, condition, selected, config, folder, jobs)
            save_report(folder)
