"""Validation protocols: how the trials are divided into training, validation and test."""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass
class Fold:
    name: str               # unique, used in the results files
    subject: int            # subject tested
    session: int            # session tested, 0 when all the sessions are tested together
    train: np.ndarray       # trial indices
    val: np.ndarray         # used only for early stopping
    test: np.ndarray


def strata(meta, y):
    """What must be balanced between the parts: the class and, when both are used, realMove / MI."""
    return (meta.condition + "_" + y.astype(str)).to_numpy()


def split_validation(indices, groups, fraction, seed):
    """Take a stratified validation set out of the training trials."""
    train, val = train_test_split(indices, test_size=fraction, random_state=seed, stratify=groups[indices])
    return np.sort(train), np.sort(val)


# ---------- Protocols ----------

def within_session(meta, y, n_folds=5, val_fraction=0.2, seed=42):
    """Stratified k-fold inside each session of each subject: every class is equally present in every fold."""
    groups, folds = strata(meta, y), []
    for (subject, session), rows in meta.groupby(["subject", "session"]).groups.items():
        rows = np.asarray(rows)
        splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        for k, (rest, test) in enumerate(splitter.split(rows, groups[rows])):
            train, val = split_validation(rows[rest], groups, val_fraction, seed)
            folds.append(Fold(f"s{subject:02d}_ses{session}_fold{k}", subject, session, train, val, rows[test]))
    return folds


def cross_session(meta, y, val_fraction=0.2, seed=42):
    """Same subject, another day: test on one session, train on the other sessions of the subject."""
    groups, folds = strata(meta, y), []
    for subject, rows in meta.groupby("subject").groups.items():
        rows = np.asarray(rows)
        sessions = meta.session.to_numpy()[rows]
        for session in np.unique(sessions):
            rest, test = rows[sessions != session], rows[sessions == session]
            if len(rest):
                train, val = split_validation(rest, groups, val_fraction, seed)
                folds.append(Fold(f"s{subject:02d}_ses{session}", subject, int(session), train, val, test))
    return folds


def cross_subject(meta, y, n_val_subjects=3, seed=42):
    """Leave-one-subject-out: test on a new subject, with other whole subjects as validation set."""
    subject_of, folds = meta.subject.to_numpy(), []
    subjects = np.unique(subject_of)
    for subject in subjects:
        others = subjects[subjects != subject]
        val_subjects = np.random.default_rng(seed + int(subject)).choice(others, n_val_subjects, replace=False)
        is_val, is_test = np.isin(subject_of, val_subjects), subject_of == subject
        folds.append(Fold(f"s{subject:02d}", int(subject), 0, np.flatnonzero(~is_val & ~is_test),
                          np.flatnonzero(is_val), np.flatnonzero(is_test)))
    return folds


# ---------- Choice of the protocol ----------

# Name in the configuration -> protocol. A new protocol is a function added here.
PROTOCOLS = {"within_session": within_session, "cross_session": cross_session, "cross_subject": cross_subject}


def check_folds(folds):
    if len({f.name for f in folds}) != len(folds):
        raise AssertionError("two folds have the same name")
    for f in folds:
        parts = [set(f.train), set(f.val), set(f.test)]
        if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
            raise AssertionError(f"fold {f.name}: a trial is in two parts")
        if not all(parts):
            raise AssertionError(f"fold {f.name}: empty part")
    return folds


def make_folds(meta, y, config):
    options = {k: v for k, v in config.items() if k != "name"}
    return check_folds(PROTOCOLS[config["name"]](meta, y, **options))