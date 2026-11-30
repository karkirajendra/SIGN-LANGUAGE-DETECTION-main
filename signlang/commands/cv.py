"""Stratified k-fold cross-validation on all collected data.

More reliable than the single test split when you have few sequences per sign.
Run from the project root:  signlang cv
"""

import logging

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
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
    no_sequences,
    sequence_length,
    signs,
)
from signlang.data_utils import augment, create_label_map, load_sequences
from signlang.model_utils import build_model, compile_model
from signlang.run_utils import setup_logging

log = logging.getLogger("cv")


def main():
    setup_logging("cross_validate")
    label_map = create_label_map(signs)
    X, labels = load_sequences(signs, no_sequences, sequence_length, label_map)
    n_classes = len(signs)
    log.info("Running %d-fold cross-validation on %d sequences", CV_FOLDS, len(X))

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    accs = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, labels), start=1):
        K.clear_session()  # free memory from the previous fold
        X_tr, y_tr = augment(X[train_idx], to_categorical(labels[train_idx], num_classes=n_classes))

        model = compile_model(build_model(sequence_length, NUM_FEATURES, n_classes, ARCHITECTURE))
        model.fit(
            X_tr,
            y_tr,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0,
            callbacks=[EarlyStopping(monitor="loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)],
        )

        preds = np.argmax(model.predict(X[test_idx], verbose=0), axis=1)
        acc = accuracy_score(labels[test_idx], preds)
        accs.append(acc)
        log.info("Fold %d/%d accuracy: %.4f", fold, CV_FOLDS, acc)

    log.info("Mean accuracy: %.4f +/- %.4f", np.mean(accs), np.std(accs))


if __name__ == "__main__":
    main()
