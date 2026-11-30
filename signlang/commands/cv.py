"""Stratified k-fold cross-validation on all collected data.

Each fold trains a fresh model on the other folds (with a validation split and early stopping,
like training) and is scored on the fold it left out. The result is saved to runs/cv-<timestamp>/
as cv.json, with per-fold accuracy, a pooled per-sign report and confusion matrix, and a log.

Run from the project root:  signlang cv
"""

import json
import logging
import os

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from signlang.config import (
    ARCHITECTURE,
    BATCH_SIZE,
    CV_FOLDS,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    NUM_FEATURES,
    RANDOM_STATE,
    VALIDATION_SPLIT,
    no_sequences,
    sequence_length,
    signs,
)
from signlang.data_utils import augment, create_label_map, load_sequences
from signlang.model_meta import current_settings
from signlang.model_utils import build_model, compile_model
from signlang.run_utils import new_run_dir, setup_logging

log = logging.getLogger("cv")


def check_fold_sizes(labels, names, folds):
    """StratifiedKFold needs at least `folds` sequences of every sign; say which sign is short."""
    counts = np.bincount(labels, minlength=len(names))
    short = [f"{names[i]} ({counts[i]})" for i in range(len(names)) if counts[i] < folds]
    if short:
        raise SystemExit(
            f"Cross-validation with {folds} folds needs at least {folds} sequences per sign. "
            f"Too few: {', '.join(short)}. Collect more, or lower cv_folds in the settings."
        )


def train_fold(X_fold_train, y_fold_train, n_classes):
    """Train one fresh model on a fold: augmented training data, early stopping on a validation split."""
    K.clear_session()
    y_idx = np.argmax(y_fold_train, axis=1)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_fold_train, y_fold_train, test_size=VALIDATION_SPLIT, random_state=RANDOM_STATE, stratify=y_idx
    )
    X_tr, y_tr = augment(X_tr, y_tr)
    model = compile_model(build_model(sequence_length, NUM_FEATURES, n_classes, ARCHITECTURE))
    model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
        callbacks=[EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)],
    )
    return model


def main():
    run_dir = new_run_dir(prefix="cv-")
    setup_logging("cross_validate", log_file=os.path.join(run_dir, "cv.log"))
    log.info("Run folder: %s", run_dir)

    names = [str(s) for s in signs]
    label_map = create_label_map(signs)
    X, labels = load_sequences(signs, no_sequences, sequence_length, label_map)
    check_fold_sizes(labels, names, CV_FOLDS)
    log.info("Running %d-fold cross-validation on %d sequences (%s)", CV_FOLDS, len(X), ARCHITECTURE)

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_accuracy = []
    out_true, out_pred = [], []  # out-of-fold predictions, pooled over all folds
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, labels), start=1):
        y_train = to_categorical(labels[train_idx], num_classes=len(names))
        model = train_fold(X[train_idx], y_train, len(names))
        preds = np.argmax(model.predict(X[test_idx], verbose=0), axis=1)
        acc = accuracy_score(labels[test_idx], preds)
        fold_accuracy.append(float(acc))
        out_true.extend(labels[test_idx].tolist())
        out_pred.extend(preds.tolist())
        log.info("Fold %d/%d: accuracy %.4f (%d test sequences)", fold, CV_FOLDS, acc, len(test_idx))

    mean, std = float(np.mean(fold_accuracy)), float(np.std(fold_accuracy))
    report = classification_report(
        out_true, out_pred, labels=range(len(names)), target_names=names, zero_division=0, output_dict=True
    )
    matrix = confusion_matrix(out_true, out_pred, labels=range(len(names))).tolist()

    result = {
        "run": os.path.basename(run_dir),
        "architecture": ARCHITECTURE,
        "folds": CV_FOLDS,
        "fold_accuracy": fold_accuracy,
        "mean_accuracy": mean,
        "std_accuracy": std,
        "per_sign": report,
        "confusion_matrix": matrix,
        "sequences_per_sign": {n: int(np.sum(labels == i)) for i, n in enumerate(names)},
        "settings": {**current_settings(), "architecture": ARCHITECTURE},
    }
    with open(os.path.join(run_dir, "cv.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    log.info("Mean accuracy: %.4f +/- %.4f over %d folds", mean, std, CV_FOLDS)
    for name in names:
        log.info("  %-12s precision %.3f  recall %.3f", name, report[name]["precision"], report[name]["recall"])
    log.info("Results saved to %s", os.path.join(run_dir, "cv.json"))


if __name__ == "__main__":
    main()
