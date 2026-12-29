"""Training: EMG augmentation, losses, training loop and the complete experiment over the folds."""
import copy
import json
import math
import time
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.jeong2020 import load_trials
from src.data.normalization import ChannelNormalizer
from src.evaluation import classification_metrics, shuffle_within_parts
from src.models.layers import EncoderClassifier
from src.models.registry import build_model
from src.utils import ROOT, save_or_check, set_seed
from src.validation import make_folds


# ---------- Augmentation ----------

def degrade_emg(x, probability=0.5, snr_db=(-10.0, 20.0), n_missing=(1, 4), gain=(0.0, 1.0)):
    """Training augmentation: some trials get one random fault of the EMG.

    The fault is white noise, some missing channels, or a lower gain (0 = no EMG). x is z-scored, so the signal
    power is about 1 per channel.
    """
    n, channels, _ = x.shape
    active = torch.rand(n, device=x.device) < probability
    fault = torch.randint(0, 3, (n,), device=x.device)

    snr = torch.empty(n, device=x.device).uniform_(*snr_db)
    noise = (active & (fault == 0)) * 10 ** (-snr / 20)
    missing = torch.randint(n_missing[0], n_missing[1] + 1, (n,), device=x.device) * (active & (fault == 1))
    order = torch.rand(n, channels, device=x.device).argsort(1).argsort(1)
    factor = torch.where(active & (fault == 2), torch.empty(n, device=x.device).uniform_(*gain), 1.0)

    kept = (order >= missing[:, None]).float()
    return x * kept[:, :, None] * factor[:, None, None] + torch.randn_like(x) * noise[:, None, None]


# ---------- Losses ----------
# Each one is a function (model, inputs, y) -> scalar.
# inputs: tensors given to the model, in the order of `inputs` in the configuration.

def classification(model, inputs, y, label_smoothing=0.0):
    return F.cross_entropy(model(*inputs), y, label_smoothing=label_smoothing)


def fusion_with_auxiliary_heads(model, inputs, y, aux_weight=0.3, modality_dropout=0.25):
    """Loss of the fusion plus the losses of the two unimodal heads; sometimes one modality is switched off."""
    draw = torch.rand(len(y), device=y.device)
    drop_eeg, drop_emg = draw < modality_dropout / 2, (draw >= modality_dropout / 2) & (draw < modality_dropout)
    fused, eeg, emg = model.forward_all(*inputs, drop_eeg, drop_emg)
    return F.cross_entropy(fused, y) + aux_weight * (F.cross_entropy(eeg, y) + F.cross_entropy(emg, y))


LOSSES = {"classification": classification, "fusion": fusion_with_auxiliary_heads}


# ---------- Training loop ----------

@torch.no_grad()
def predict(model, inputs, batch_size=256):
    """Logits for all the trials."""
    model.eval()
    return torch.cat([model(*[x[i:i + batch_size] for x in inputs]) for i in range(0, len(inputs[0]), batch_size)])


def fit(model, loss, train, val, lr=1e-3, batch_size=32, max_epochs=150, patience=30, weight_decay=0.0,
        encoder_lr=None, augment=None):
    """Train with early stopping on the validation loss and keep the weights of the best epoch.

    train, val: (inputs, y). The test set is never passed to this function.
    encoder_lr: lower learning rate for the pre-trained encoders. augment: function applied to the training inputs.
    """
    inputs, y = train
    encoder = [p for name, p in model.named_parameters() if "_encoder." in name] if encoder_lr else []
    ids = {id(p) for p in encoder}
    groups = [dict(params=[p for p in model.parameters() if id(p) not in ids])]
    if encoder:
        groups.append(dict(params=encoder, lr=encoder_lr))
    optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)

    best_loss, best_epoch, best_state, history = math.inf, 0, None, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in torch.randperm(len(y), device=y.device).split(batch_size):
            if len(batch) < 2:                       # batch normalization needs at least two trials
                continue
            x = [signal[batch] for signal in inputs]
            value = loss(model, augment(x) if augment else x, y[batch])
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if hasattr(model, "apply_constraints"):
                model.apply_constraints()

        logits = predict(model, val[0], batch_size=max(batch_size, 32))
        val_loss = F.cross_entropy(logits, val[1]).item()
        val_accuracy = (logits.argmax(1) == val[1]).float().mean().item()
        history.append((val_loss, val_accuracy))
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError("the validation loss was never finite")
    model.load_state_dict(best_state)
    return dict(best_epoch=best_epoch, epochs=len(history), val_accuracy=history[best_epoch - 1][1])


# ---------- First stage of the fusion training: each encoder learns alone, on the same trials of the fold ----------

def pretrain_encoders(model, train, val, options, augment=None):
    """Train the EEG and EMG encoders of a FusionNet as unimodal models (the weights are updated in place)."""
    (eeg, emg), y = train
    for encoder, head, i in ((model.eeg_encoder, model.eeg_head, 0), (model.emg_encoder, model.emg_head, 1)):
        single = EncoderClassifier(encoder, 2)
        single.head = head
        # only the EMG is degraded, and `augment` works on the pair (EEG, EMG)
        one_side = (lambda x: [augment([None, x[0]])[1]]) if augment and i == 1 else None
        fit(single, classification, ([(eeg, emg)[i]], y), ([val[0][i]], val[1]), augment=one_side, **options)


# ---------- Experiment: a model trained and tested on every fold of a validation protocol ----------

def run_dir(config):
    data = config["data"]
    group = "_".join([data["paradigm"], *data["conditions"]])
    return ROOT / "results" / config["name"] / config["validation"]["name"] / group / f"seed{config['seed']}"


def load_experiment_data(config):
    data = config["data"]
    trials = load_trials(data["processed"], data["paradigm"], data["conditions"], data["inputs"], data["window"],
                         data.get("eeg_channels"), config.get("subjects"))
    return trials, make_folds(trials.meta, trials.y, config["validation"])


def prepare_fold(trials, fold, config, device):
    """Normalized tensors of the three parts: {"train" | "val" | "test": {modality: tensor}} and their labels."""
    sham = config["data"].get("sham", [])
    signals = {part: {} for part in ("train", "val", "test")}
    for modality, x in trials.signals.items():
        normalizer = ChannelNormalizer().fit(x[fold.train])
        for part in signals:
            rows = getattr(fold, part)
            if modality in sham:
                rows = shuffle_within_parts(rows, config["seed"], f"{fold.name}_{part}")
            signals[part][modality] = torch.from_numpy(normalizer.apply(x[rows])).to(device)
    labels = {part: torch.from_numpy(trials.y[getattr(fold, part)]).to(device) for part in signals}
    return signals, labels


def make_model(trials, config):
    names = config["data"]["inputs"]
    return build_model(config["model"], [trials.signals[m].shape[1:] for m in names], len(trials.class_names),
                       [trials.fs[m] for m in names])


def make_augmentation(config):
    """The EMG degradation, applied to the position of the EMG among the inputs."""
    names, options = config["data"]["inputs"], config["training"].get("emg_augmentation")
    if not options or "emg" not in names:
        return None
    position = names.index("emg")
    options = {} if options is True else options

    def augment(x):
        x = list(x)
        x[position] = degrade_emg(x[position], **options)
        return x
    return augment


def run_fold(trials, fold, config, device):
    start, training = time.time(), config["training"]
    names = config["data"]["inputs"]
    set_seed(config["seed"], fold.name)
    signals, labels = prepare_fold(trials, fold, config, device)
    inputs = {part: [signals[part][m] for m in names] for part in signals}

    model, augment = make_model(trials, config).to(device), make_augmentation(config)
    train, val = (inputs["train"], labels["train"]), (inputs["val"], labels["val"])
    if training.get("pretrain"):
        pretrain_encoders(model, train, val, training["pretrain"], augment)
    loss = partial(LOSSES[training["loss"]["name"]], **{k: v for k, v in training["loss"].items() if k != "name"})
    info = fit(model, loss, train, val, augment=augment, **training["fit"])

    predictions = predict(model, inputs["test"]).argmax(1).cpu().numpy()
    result = dict(fold=fold.name, subject=int(fold.subject), session=int(fold.session),
                  **classification_metrics(trials.y[fold.test], predictions), **info,
                  seconds=round(time.time() - start, 1), test=fold.test.tolist(), predictions=predictions.tolist())
    return model, result


def read_results(path):
    if not path.exists():
        return []
    results = []
    for line in path.read_text().splitlines():
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:         # line cut by an interruption: that fold is trained again
            pass
    return results


def run_experiment(config):
    """Train every fold. Finished folds are saved at once, so a stopped run continues from the next one."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = run_dir(config)
    trials, folds = load_experiment_data(config)
    save_or_check(config, folder / "config.yaml")
    results = read_results(folder / "folds.jsonl")
    done = {r["fold"] for r in results}
    print(f"{config['name']} | {len(trials.y)} trials, {trials.meta.subject.nunique()} subjects | {len(folds)} folds, "
          f"{len(done)} already done | {device}\n{folder}", flush=True)

    with open(folder / "folds.jsonl", "w") as f:             # rewritten without cut lines, then continued
        f.writelines(json.dumps(r) + "\n" for r in results)
        f.flush()
        for n, fold in enumerate(folds, 1):
            if fold.name in done:
                continue
            model, result = run_fold(trials, fold, config, device)
            if config["save_weights"]:
                (folder / "weights").mkdir(exist_ok=True)
                torch.save(model.state_dict(), folder / "weights" / f"{fold.name}.pt")
            f.write(json.dumps(result) + "\n")
            f.flush()
            results.append(result)
            print(f"[{n}/{len(folds)}] {fold.name}: accuracy {100 * result['accuracy']:.1f}% "
                  f"(val {100 * result['val_accuracy']:.1f}%), epoch {result['best_epoch']}/{result['epochs']}, "
                  f"{result['seconds']:.0f} s", flush=True)
    return folder, results