"""List the raw recordings and mark the usable ones.

python -m scripts.check_dataset
"""
import hashlib

from src.jeong2020 import find_recordings
from src.utils import ROOT, load_config


def fingerprint(path):
    """Size and hash of the first MB: enough to recognize two identical files."""
    with open(ROOT / path, "rb") as f:
        return f"{(ROOT / path).stat().st_size} {hashlib.sha1(f.read(1 << 20)).hexdigest()}"


def main():
    config = load_config("data")
    print(f"Reading {config['raw_dir']}")
    table = find_recordings(ROOT / config["raw_dir"])

    # The same samples published under two names: at least one label is wrong, so neither recording is used.
    content = table.eeg.map(fingerprint)
    table["usable"] = ~content.duplicated(keep=False)
    table.to_csv(ROOT / config["recordings_file"], index=False)

    print(f"{len(table)} recordings, {table.usable.sum()} usable\n")
    print(table.pivot_table(index="paradigm", columns="condition", values="usable", aggfunc="sum").to_string())
    print("\nNot usable, same file under two names:")
    for _, names in table.rec_id[~table.usable].groupby(content, sort=False):
        print("  " + " = ".join(names))
    print(f"\nWritten to {config['recordings_file']}")


if __name__ == "__main__":
    main()
