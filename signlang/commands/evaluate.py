"""Evaluate the saved model on the held-out test split (same split as training).

Run from the project root:  signlang evaluate
"""

import logging

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from signlang.config import MODEL_NAME, NUM_FEATURES, TEST_SIZE, no_sequences, sequence_length, signs
from signlang.data_utils import create_label_map, load_sequences, prepare_data
from signlang.model_meta import check_meta, require_model
from signlang.model_utils import check_model_input
from signlang.run_utils import setup_logging

log = logging.getLogger("evaluate")


def main():
    setup_logging("evaluate")
    try:
        require_model(MODEL_NAME)  # check the model first: it's the first thing a user needs
    except ValueError as err:
        raise SystemExit(str(err)) from err
    label_map = create_label_map(signs)
    sequences, labels = load_sequences(signs, no_sequences, sequence_length, label_map)
    _, X_test, _, y_test = prepare_data(sequences, labels, test_size=TEST_SIZE)

    try:
        require_model(MODEL_NAME)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    model = load_model(MODEL_NAME)
    try:
        check_model_input(model, sequence_length, NUM_FEATURES)
        check_meta(MODEL_NAME)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    probs = model.predict(X_test, verbose=0)

    ytrue = np.argmax(y_test, axis=1)
    ypred = np.argmax(probs, axis=1)
    names = [str(s) for s in signs]
    log.info("Test samples: %d", len(ytrue))
    log.info("Accuracy: %.4f", accuracy_score(ytrue, ypred))
    log.info("\n%s", classification_report(ytrue, ypred, labels=range(len(names)), target_names=names, zero_division=0))
    log.info(
        "Confusion matrix (rows = actual, columns = predicted):\n%s",
        confusion_matrix(ytrue, ypred, labels=range(len(names))),
    )


if __name__ == "__main__":
    main()
