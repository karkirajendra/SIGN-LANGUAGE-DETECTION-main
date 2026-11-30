import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # project root, so `src` imports work
import os
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint

from src.config import (
    signs,
    no_sequences,
    sequence_length,
    NUM_FEATURES,
    LOG_DIR,
    EPOCHS,
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    VALIDATION_SPLIT,
    TEST_SIZE,
    MODEL_NAME,
)
from src.data_utils import create_label_map, load_sequences, prepare_data
from src.model_utils import build_model, compile_model
from src.storage import record_model_run


def main():
    label_map = create_label_map(signs)
    sequences, labels = load_sequences(signs, no_sequences, sequence_length, label_map)
    print("sequences shape:", sequences.shape)
    print("labels shape:", labels.shape)

    X_train, X_test, y_train, y_test = prepare_data(sequences, labels, test_size=TEST_SIZE)
    print("x_train shape:", X_train.shape, "| x_test shape:", X_test.shape)

    model = compile_model(build_model(sequence_length, NUM_FEATURES, len(signs)))
    model.summary()

    os.makedirs(LOG_DIR, exist_ok=True)
    callbacks = [
        TensorBoard(log_dir=LOG_DIR),
        EarlyStopping(monitor='val_loss', patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        ModelCheckpoint(MODEL_NAME, monitor='val_loss', save_best_only=True),
    ]
    history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                        validation_split=VALIDATION_SPLIT, callbacks=callbacks)
    epochs_run = len(history.history['loss'])

    _, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f} (after {epochs_run} epochs)")

    model.save(MODEL_NAME)
    record_model_run(os.path.basename(MODEL_NAME), MODEL_NAME, epochs_run, float(test_acc))
    print(f"Model saved as {MODEL_NAME}")


if __name__ == "__main__":
    main()
