"""Results of a training: metrics, tables and figures."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from src.utils import load_config


def classification_metrics(true, predicted):
    return {"accuracy": accuracy_score(true, predicted), "macro_f1": f1_score(true, predicted, average="macro"),
            "kappa": cohen_kappa_score(true, predicted)}


def save_tables(folder):
    """subjects.csv: averages of each subject, from the worst to the best. summary.csv: averages of the subjects."""
    task = ["paradigm", "condition", "network"]
    folds = pd.read_csv(folder / "folds.csv").drop(columns=["session", "fold"])
    subjects = folds.groupby([*task, "subject"], sort=False).mean().reset_index()
    subjects.sort_values([*task, "accuracy"]).to_csv(folder / "subjects.csv", index=False, float_format="%.4f")

    summary = subjects.drop(columns="subject").groupby(task, sort=False).agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(folder / "summary.csv", float_format="%.4f")


def plot_confusion(predictions, classes, title, path):
    """Confusion matrix of each network, as a percentage of the trials of each class."""
    networks = predictions.network.unique()
    n_columns = min(3, len(networks))
    n_rows = -(-len(networks) // n_columns)
    figure = Figure(figsize=(4.2 * n_columns, 4.4 * n_rows), layout="constrained")
    axes = figure.subplots(n_rows, n_columns, squeeze=False).flat
    for axis in axes[len(networks):]:
        axis.remove()
    for axis, network in zip(axes, networks):
        rows = predictions[predictions.network == network]
        matrix = confusion_matrix(rows.true, rows.predicted, labels=classes, normalize="true")
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > 0.5 else "black")
        axis.set_xticks(range(len(classes)), classes, rotation=45)
        axis.set_yticks(range(len(classes)), classes)
        axis.set(title=network, xlabel="predicted", ylabel="true")
    figure.suptitle(title)
    figure.savefig(path, dpi=150)


def plot_curves(history, title, path):
    """Loss and accuracy of each network on the training and validation trials, averaged over the folds.

    A fold that has already stopped keeps its last value, so that every point is the average of all the folds.
    """
    networks = history.network.unique()
    history = history.set_index(["network", "subject", "session", "fold", "epoch"]).sort_index()
    figure = Figure(figsize=(8.4, 2.6 * len(networks)), layout="constrained")
    axes = figure.subplots(len(networks), 2, squeeze=False)
    for (left, right), network in zip(axes, networks):
        for axis, value in ((left, "loss"), (right, "accuracy")):
            for part, label, color in (("train", "training", "#257de0"), ("val", "validation", "#f47230")):
                folds = history.loc[network, f"{part}_{value}"].unstack("epoch").ffill(axis=1)
                axis.plot(folds.mean(), color=color, linewidth=2, label=label)
            axis.set(title=network, xlabel="epoch", ylabel=value)
            axis.grid(color="#e7e7e7", linewidth=0.8)
            axis.spines[["top", "right"]].set_visible(False)
        right.set_ylim(0, 1)
    axes[0, 0].legend(frameon=False)
    figure.suptitle(title)
    figure.savefig(path, dpi=150)


def save_report(folder):
    """Tables and figures of a training, from the files written after each subject."""
    save_tables(folder)
    predictions, history = pd.read_csv(folder / "predictions.csv"), pd.read_csv(folder / "history.csv")
    for (paradigm, condition), rows in predictions.groupby(["paradigm", "condition"]):
        classes = list(load_config("data")["paradigms"][paradigm].values())
        plot_confusion(rows, classes, f"{paradigm}, {condition}", folder / f"confusion_{paradigm}_{condition}.png")
    for (paradigm, condition), rows in history.groupby(["paradigm", "condition"]):
        plot_curves(rows, f"{paradigm}, {condition}", folder / f"curves_{paradigm}_{condition}.png")
