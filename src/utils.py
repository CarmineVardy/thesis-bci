"""Configuration files and random seeds, shared by every script."""
import hashlib
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


# ---------- Configuration files ----------

def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def load_data_config():
    return load_yaml(CONFIGS / "data.yaml")


def apply_overrides(config, overrides):
    """Apply command-line overrides such as "training.lr=0.0005"."""
    for item in overrides or []:
        key, _, value = item.partition("=")
        *parents, last = key.split(".")
        node = config
        for name in parents:
            node = node.setdefault(name, {})
        node[last] = yaml.safe_load(value)
    return config


def save_or_check(config, path):
    """Save the configuration next to the outputs, or stop if they were made with a different one."""
    path = Path(path)
    if path.exists():
        if load_yaml(path) != config:
            raise SystemExit(f"{path} was written with a different configuration. "
                             "Change the name of the configuration, or delete that folder.")
    else:
        save_yaml(config, path)


# ---------- Random seeds ----------

def set_seed(seed, name=""):
    """Seed every generator. `name` gives each fold its own, reproducible, sequence."""
    import torch  # imported here so that the preprocessing, which never sets a seed, does not load it

    offset = int(hashlib.sha1(name.encode()).hexdigest()[:6], 16)
    value = (seed * 100003 + offset) % 2**31
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    return value