from tensorflow.keras.layers import GRU, LSTM, Conv1D, Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

ARCHITECTURES = ("lstm", "conv_gru")


def build_model(sequence_length, num_features, num_classes, architecture="lstm"):
    """Sequence classifier. Output is float32 so mixed precision (GPU) doesn't change the probabilities."""
    if architecture == "lstm":
        body = [
            LSTM(64, return_sequences=True, activation="relu"),
            LSTM(128, return_sequences=True, activation="relu"),
            LSTM(64, return_sequences=False, activation="relu"),
        ]
    elif architecture == "conv_gru":
        body = [
            Conv1D(64, 3, padding="same", activation="relu"),
            Conv1D(128, 3, padding="same", activation="relu"),
            GRU(64, return_sequences=False),
        ]
    else:
        raise ValueError(f"Unknown architecture {architecture!r}; choose one of {ARCHITECTURES}.")
    head = [
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(num_classes, activation="softmax", dtype="float32"),
    ]
    return Sequential([Input(shape=(sequence_length, num_features)), *body, *head])


def check_model_input(model, sequence_length, num_features):
    """Raise a clear error if a loaded model doesn't match the current feature settings."""
    expected = (sequence_length, num_features)
    actual = tuple(model.input_shape[1:])
    if actual != expected:
        raise ValueError(
            f"The saved model expects input {actual} but the current config is {expected}. "
            "This usually means USE_FACE_LANDMARKS differs from when the model was trained. "
            "Set USE_FACE_LANDMARKS to match the model, or retrain with the current settings."
        )


def compile_model(model):
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model
