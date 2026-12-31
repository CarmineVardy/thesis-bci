"""How the trials are divided into training, validation and test."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

# A protocol gives, for each fold that tests a subject: the session tested, the training trials and the test trials.


def within_session(trials, y, subject, config):
    """k-fold inside each session: training and test come from the same subject and the same session."""
    own = trials.subject == subject
    for session in trials.session[own].unique():
        rows = np.flatnonzero(own & (trials.session == session))
        folds = StratifiedKFold(config["n_folds"], shuffle=True, random_state=config["seed"])
        for train, test in folds.split(rows, y[rows]):
            yield session, rows[train], rows[test]


def cross_session(trials, y, subject, config):
    """Test on one session, training on the other sessions of the same subject."""
    own = trials.subject == subject
    for session in trials.session[own].unique():
        tested = trials.session == session
        yield session, np.flatnonzero(own & ~tested), np.flatnonzero(own & tested)


def cross_subject(trials, y, subject, config):
    """Test on one subject, training on all the others."""
    own = trials.subject == subject
    yield "all", np.flatnonzero(~own), np.flatnonzero(own)


PROTOCOLS = {"within_session": within_session, "cross_session": cross_session, "cross_subject": cross_subject}


def make_folds(trials, y, subject, config):
    """Session tested and rows of the training, validation and test trials, for each fold that tests a subject."""
    options = {"test_size": config["val_fraction"], "random_state": config["seed"]}
    for session, train, test in PROTOCOLS[config["protocol"]](trials, y, subject, config):
        if config["protocol"] == "cross_subject":               # the validation is on new subjects too, as the test
            subjects = trials.subject[train]
            held_out = subjects.isin(train_test_split(subjects.unique(), **options)[1])
            train, val = train[~held_out], train[held_out]
        else:
            train, val = train_test_split(train, stratify=y[train], **options)
        yield session, {"train": train, "val": val, "test": test}
