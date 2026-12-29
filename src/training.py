"""Training and test of the networks on every fold."""
import copy
import time

import pandas as pd
import torch
import torch.nn.functional as F

from src.evaluation import classification_metrics, save_report
from src.jeong2020 import load_trials, usable_recordings
from src.models.fusion_net import ENCODERS, EncoderNet, FusionNet
from src.utils import load_config
from src.validation import make_folds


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
    """Train and test the networks on one fold: each signal alone, then the fusion of the encoders just trained.

    Returns {network: (history, best epoch, predicted classes)}.
    """
    torch.manual_seed(config["seed"])
    device, n_channels = config["device"], [signal.shape[1] for signal in x.values()]
    inputs = {name: normalize(signal, fold, device) for name, signal in x.items()}
    classes = {part: torch.from_numpy(y[rows]).to(device) for part, rows in fold.items()}

    encoders = [ENCODERS[encoder](n) for encoder, n in zip(config["signals"].values(), n_channels)]
    networks = {}
    if len(x) == 1 or config["pretrain"]:
        networks = {name: EncoderNet(encoder, n_classes) for name, encoder in zip(x, encoders)}
    if len(x) > 1:
        networks["fusion"] = FusionNet(encoders, config["fusion"], n_channels, n_classes)

    results = {}
    for name, network in networks.items():
        signals = list(x) if name == "fusion" else [name]
        parts = {part: [inputs[signal][part] for signal in signals] for part in fold}
        encoder_lr = config["encoder_lr"] if name == "fusion" and config["pretrain"] else config["lr"]
        history, best = fit(network.to(device), parts, classes, encoder_lr, config)
        results[name] = history, best, predict(network, parts["test"]).argmax(1).cpu().numpy()
    return results


def run_subject(x, y, trials, subject, task, classes, config):
    """All the folds of a subject. Returns the new rows of history.csv, predictions.csv and folds.csv."""
    history, predictions, folds = [], [], []
    for number, (session, fold) in enumerate(make_folds(trials, y, subject, config), 1):
        true = y[fold["test"]]
        for network, (epochs, best, predicted) in run_fold(x, y, fold, len(classes), config).items():
            row = {**task, "network": network, "subject": subject, "session": session, "fold": number}
            history += [{**row, **epoch} for epoch in epochs]
            predictions += [{**row, "trial": trial, "true": classes[a], "predicted": classes[b]}
                            for trial, a, b in zip(trials.trial[fold["test"]], true, predicted)]
            folds.append({**row, **classification_metrics(true, predicted), "train_accuracy": best["train_accuracy"],
                          "val_accuracy": best["val_accuracy"], "best_epoch": best["epoch"]})
    return {"history": pd.DataFrame(history), "predictions": pd.DataFrame(predictions), "folds": pd.DataFrame(folds)}


def run_task(paradigm, condition, recordings, config, folder):
    """All the subjects on one task and condition. Each subject is saved as soon as it is ready."""
    classes = list(load_config("data")["paradigms"][paradigm].values())
    x, y, trials = load_trials(recordings, config)
    print(f"\n{paradigm} {condition}: {len(y)} trials, {trials.subject.nunique()} subjects", flush=True)

    done = []                                                   # subjects of a resumed training
    if (folder / "folds.csv").exists():
        folds = pd.read_csv(folder / "folds.csv")
        done = folds.subject[(folds.paradigm == paradigm) & (folds.condition == condition)].unique()

    for subject in trials.subject.unique():
        if subject in done:
            print(f"subject {subject:2d}: already done", flush=True)
            continue
        start = time.time()
        tables = run_subject(x, y, trials, subject, {"paradigm": paradigm, "condition": condition}, classes, config)
        for name, table in tables.items():
            path = folder / f"{name}.csv"
            table.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.4f")
        accuracy = tables["folds"].groupby("network").accuracy.mean()
        print(f"subject {subject:2d}: " + "  ".join(f"{name} {value:.1%}" for name, value in accuracy.items())
              + f"  ({time.time() - start:.0f} s)", flush=True)


def run_training(config, folder):
    """Train and test on every task and condition. The tables and figures are updated after each one."""
    torch.backends.cudnn.deterministic = True              # the same configuration gives the same results
    recordings = usable_recordings(config["subjects"])
    recordings = recordings[~recordings.rec_id.isin(config["exclude"])]
    for paradigm in config["paradigms"]:
        for condition in config["conditions"]:
            selected = recordings[(recordings.paradigm == paradigm) & (recordings.condition == condition)]
            run_task(paradigm, condition, selected, config, folder)
            save_report(folder)
