"""Train the LSTM on the collected sequences.

Each run is saved to runs/<timestamp>/ with the model, its settings, metrics and a log.
The model is also copied to MODEL_NAME, which the real-time and evaluation scripts use.

Run from the project root:  signlang train
"""

import json
import logging
import os
import shutil

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard

from signlang.config import (
    ARCHITECTURE,
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    LOG_DIR,
    MODEL_NAME,
    NUM_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
    VALIDATION_SPLIT,
    no_sequences,
    sequence_length,
    signs,
)
from signlang.data_utils import augment, create_label_map, load_sequences, prepare_data
from signlang.model_meta import current_settings, write_meta
from signlang.model_utils import build_model, compile_model
from signlang.run_utils import new_run_dir, setup_logging
from signlang.storage import record_model_run
from signlang.webapp.data import training_status

log = logging.getLogger("train")


def main():
    # Check the data before creating a run folder, so a failed check leaves nothing behind.
    label_map = create_label_map(signs)
    sequences, labels = load_sequences(signs, no_sequences, sequence_length, label_map)

    # Stop before a run folder is created if the splits can't work (see signlang/webapp/data.py).
    counts = {str(s): int(c) for s, c in zip(signs, np.bincount(labels, minlength=len(signs)), strict=True)}
    status = training_status(counts, [str(s) for s in signs])
    if not status["ready"]:
        short = ", ".join(f"{s} ({status['have'][s]})" for s in status["short"])
        raise SystemExit(
            f"Not enough videos to train. Each sign needs at least {status['needed']}. Short: {short}. "
            "Record more on the Collect page."
        )

    run_dir = new_run_dir()
    setup_logging("train", log_file=os.path.join(run_dir, "train.log"))
    log.info("Run folder: %s (architecture: %s)", run_dir, ARCHITECTURE)
    if tf.config.list_physical_devices("GPU"):
        # Faster on GPUs; the output layer stays float32 so probabilities are unchanged in form.
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        log.info("GPU found: mixed precision enabled")

    log.info("sequences: %s, labels: %s", sequences.shape, labels.shape)

    X_train, X_test, y_train, y_test = prepare_data(sequences, labels, test_size=TEST_SIZE)

    # Validation split comes from the training data BEFORE augmentation, so augmented copies
    # of one sequence never end up in both training and validation.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=VALIDATION_SPLIT, random_state=RANDOM_STATE, stratify=np.argmax(y_train, axis=1)
    )
    X_tr, y_tr = augment(X_tr, y_tr)
    log.info("train: %s (after augmentation), val: %s, test: %s", X_tr.shape, X_val.shape, X_test.shape)

    model = compile_model(build_model(sequence_length, NUM_FEATURES, len(signs), ARCHITECTURE))
    model.summary(print_fn=log.info)

    model_path = os.path.join(run_dir, "model.keras")
    os.makedirs(LOG_DIR, exist_ok=True)
    callbacks = [
        TensorBoard(log_dir=os.path.join(LOG_DIR, os.path.basename(run_dir))),
        EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
    ]
    # tf.data pipeline: shuffle each epoch, batch, and prepare the next batch while the GPU/CPU trains
    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
        .shuffle(len(X_tr), seed=RANDOM_STATE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=2)
    epochs_run = len(history.history["loss"])

    # Test metrics on the held-out split
    _, test_acc = model.evaluate(X_test, y_test, verbose=0)
    ytrue = np.argmax(y_test, axis=1)
    ypred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    names = [str(s) for s in signs]
    report = classification_report(
        ytrue, ypred, labels=range(len(names)), target_names=names, zero_division=0, output_dict=True
    )
    matrix = confusion_matrix(ytrue, ypred, labels=range(len(names))).tolist()
    log.info("Test accuracy: %.4f (after %d epochs)", test_acc, epochs_run)

    # Save the final model (best weights are restored by EarlyStopping) and its metadata
    model.save(model_path)
    write_meta(model_path)
    metrics = {
        "run": os.path.basename(run_dir),
        "test_accuracy": float(test_acc),
        "epochs_run": epochs_run,
        "per_sign": report,
        "confusion_matrix": matrix,
        "sequences_per_sign": {n: int(np.sum(labels == i)) for i, n in enumerate(names)},
        "settings": {**current_settings(), "architecture": ARCHITECTURE},
    }
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Make this the active model for real-time and evaluation
    shutil.copy2(model_path, MODEL_NAME)
    shutil.copy2(model_path + ".json", MODEL_NAME + ".json")
    record_model_run(os.path.basename(run_dir), model_path, epochs_run, float(test_acc))
    log.info("Run saved to %s; active model: %s", run_dir, MODEL_NAME)


if __name__ == "__main__":
    main()
