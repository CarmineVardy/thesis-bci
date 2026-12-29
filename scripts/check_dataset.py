"""Check the raw recordings of Jeong2020 and write the list of the usable ones."""
import hashlib
import re
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "dataset" / "Jeong2020" / "RawData"
OUTPUT_FILE = ROOT / "dataset" / "Jeong2020" / "recordings.csv"

# Marker code -> class, for each task.
PARADIGMS = {
    "reaching": {
        "S 11": "Forward",
        "S 21": "Backward",
        "S 31": "Left",
        "S 41": "Right",
        "S 51": "Up",
        "S 61": "Down",
    },
    "multigrasp": {
        "S 11": "Cup",
        "S 21": "Ball",
        "S 61": "Card",
    },
    "twist": {
        "S 91": "Pronation",
        "S101": "Supination",
    },
}

MIN_TRIALS = 25             # per class
EXPECTED_RECORDINGS = 450   # 25 subjects x 3 sessions x 3 paradigms x 2 conditions

# Tolerates two typos of the published names: "reaMove" and a missing underscore after the subject.
FILE_NAME = re.compile(r"^session(\d+)_sub(\d+)_?(reaching|multigrasp|twist)_(realMove|reaMove|MI)\.(vhdr|vmrk|eeg)$")
MARKER = re.compile(r"^Mk\d+=Stimulus,([^,]*),(\d+),")


def parse_name(file_name):
    """(subject, session, paradigm, condition) of a published file, or None if it is not a recording."""
    match = FILE_NAME.match(file_name)
    if not match:
        return None
    session, subject, paradigm, condition, _ = match.groups()
    return int(subject), int(session), paradigm, "MI" if condition == "MI" else "realMove"


def find_recordings(raw_dir):
    """One row per recording found anywhere under raw_dir."""
    rows = []
    for path in sorted(raw_dir.rglob("*.vhdr")):
        recording = parse_name(path.name)
        if recording is None:
            continue
        subject, session, paradigm, condition = recording
        rows.append(dict(rec_id=f"sub{subject:02d}_ses{session}_{paradigm}_{condition}", subject=subject,
                         session=session, paradigm=paradigm, condition=condition, path=str(path)))
    columns = ["rec_id", "subject", "session", "paradigm", "condition", "path"]
    return pd.DataFrame(rows, columns=columns).sort_values("rec_id", ignore_index=True)


def companion_file(vhdr, extension):
    """The .vmrk or .eeg file of the same recording.

    The two names can differ: session2_sub12_twist_realMove.vhdr goes with session2_sub12twist_realMove.vmrk.
    """
    path = vhdr.with_suffix(extension)
    if not path.exists():
        for other in vhdr.parent.glob(f"*{extension}"):
            if parse_name(other.name) == parse_name(vhdr.name):
                return other
    return path


def has_expected_format(vhdr):
    """True if the samples are 16-bit integers stored one time point after the other."""
    lines = {line.strip() for line in vhdr.read_text(encoding="utf-8", errors="replace").splitlines()}
    return {"BinaryFormat=INT_16", "DataOrientation=MULTIPLEXED"} <= lines


def count_markers(vmrk):
    """How many times each marker code appears, with codes written as in PARADIGMS ("S 11", "S101")."""
    counts = Counter()
    for line in vmrk.read_text(encoding="utf-8", errors="replace").splitlines():
        match = MARKER.match(line.strip())
        number = re.sub(r"\D", "", match.group(1)) if match else ""
        if number:
            counts[f"S{int(number):>3}"] += 1
    return counts


def fingerprint(path):
    """Size and hash of the first MB: enough to find the same recording published under two names."""
    with open(path, "rb") as f:
        return f"{path.stat().st_size}_{hashlib.sha1(f.read(1 << 20)).hexdigest()}"


def check_recording(vhdr, paradigm):
    """(number of trials, reason why the recording cannot be used, or "" if it can)."""
    missing = [extension for extension in (".vmrk", ".eeg") if not companion_file(vhdr, extension).exists()]
    if missing:
        return 0, f"missing {' '.join(missing)}"

    counts = count_markers(companion_file(vhdr, ".vmrk"))
    trials = [counts[code] for code in PARADIGMS[paradigm]]

    # Reaching and multigrasp share some codes, so only twist can be told apart from the other two.
    # "S 11" and "S 41" are not counted as foreign in a twist recording.
    twist_codes = set(PARADIGMS["twist"])
    other_codes = set(PARADIGMS["reaching"]) | set(PARADIGMS["multigrasp"])
    foreign_codes = other_codes - {"S 11", "S 41"} if paradigm == "twist" else twist_codes
    foreign = sum(counts[code] for code in foreign_codes)

    if not has_expected_format(vhdr):
        reason = "unexpected data format"
    elif foreign >= max(3, 0.2 * sum(trials)):
        reason = "markers of another task"
    elif min(trials) < MIN_TRIALS:
        reason = f"too few trials in a class: {trials}"
    else:
        reason = ""
    return sum(trials), reason


def reject_duplicates(table):
    """Same samples under two names: at least one label is wrong and we cannot know which, so none is used."""
    valid = table[table.reason == ""]
    prints = valid.path.map(lambda path: fingerprint(companion_file(Path(path), ".eeg")))
    for _, group in valid.groupby(prints):
        if len(group) > 1:
            for index in group.index:
                others = ", ".join(group.rec_id.drop(index))
                table.loc[index, "reason"] = f"same content as {others}"


def main():
    table = find_recordings(RAW_DIR)
    if table.empty:
        raise SystemExit(f"No recording found in {RAW_DIR}. Is the download complete?")

    results = [check_recording(Path(row.path), row.paradigm) for row in table.itertuples()]
    table["n_trials"] = [n_trials for n_trials, _ in results]
    table["reason"] = [reason for _, reason in results]
    reject_duplicates(table)
    table["usable"] = table.reason == ""

    print(f"{len(table)} recordings found ({EXPECTED_RECORDINGS} expected), {table.usable.sum()} usable\n")
    print(table.pivot_table(index="paradigm", columns="condition", values="usable", aggfunc="sum").to_string())
    problems = table[~table.usable]
    if len(problems):
        print("\nNot used:")
        print(problems[["rec_id", "reason"]].to_string(index=False))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_FILE, index=False)
    print(f"\nWritten to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()