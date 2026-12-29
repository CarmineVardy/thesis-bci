"""Project folder and configuration files."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(name):
    """Read configs/<name>.yaml."""
    return load_yaml(ROOT / "configs" / f"{name}.yaml")


def save_config(config, folder):
    """Create an output folder with a copy of the values used. Stops if it was made with other values."""
    path = folder / "config.yaml"
    if path.exists() and load_yaml(path) != config:
        raise SystemExit(f"{folder} was made with other values: change the name in the configuration.")
    folder.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=None)
