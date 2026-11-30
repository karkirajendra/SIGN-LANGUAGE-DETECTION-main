"""Train the LSTM on the collected sequences and save the best model.

Run from the project root:  python -m scripts.train_model
"""
import logging
import os

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard

from src.config import (
    signs, no_sequences, sequence_length, NUM_FEATURES, LOG_DIR, EPOCHS, BATCH_SIZE,
    EARLY_STOPPING_PATIENCE, VALIDATION_SPLIT, TEST_SIZE, RANDOM_STATE, MODEL_NAME,
)
from src.data_utils import create_label_map, load_sequences, prepare_data, augment
from src.model_utils import build_model, compile_model
from src.storage import record_model_run

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("train")


def main():
    label_map = create_label_map(signs)
    sequences, labels = load_sequences(signs, no_sequences, sequence_length, label_map)
    log.info("sequences: %s, labels: %s", sequences.shape, labels.shape)

    X_train, X_test, y_train, y_test = prepare_data(sequences, labels, test_size=TEST_SIZE)

    # Validation split comes from the training data BEFORE augmentation, so augmented copies
    # of one sequence never end up in both training and validation.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_SPLIT, random_state=RANDOM_STATE,
        stratify=np.argmax(y_train, axis=1))
    X_tr, y_tr = augment(X_tr, y_tr)
    log.info("train: %s (after augmentation), val: %s, test: %s",
             X_tr.shape, X_val.shape, X_test.shape)

    model = compile_model(build_model(sequence_length, NUM_FEATURES, len(signs)))
    model.summary(print_fn=log.info)

    os.makedirs(LOG_DIR, exist_ok=True)
    callbacks = [
        TensorBoard(log_dir=LOG_DIR),
        EarlyStopping(monitor='val_loss', patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        ModelCheckpoint(MODEL_NAME, monitor='val_loss', save_best_only=True),
    ]
    history = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=EPOCHS,
                        batch_size=BATCH_SIZE, callbacks=callbacks, verbose=2)
    epochs_run = len(history.history['loss'])

    _, test_acc = model.evaluate(X_test, y_test, verbose=0)
    log.info("Test accuracy: %.4f (after %d epochs)", test_acc, epochs_run)

    model.save(MODEL_NAME)
    record_model_run(os.path.basename(MODEL_NAME), MODEL_NAME, epochs_run, float(test_acc))
    log.info("Model saved as %s", MODEL_NAME)


if __name__ == "__main__":
    main()
