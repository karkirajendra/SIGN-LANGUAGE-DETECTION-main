from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.optimizers import Adam


def build_model(sequence_length, num_features, num_classes):
    model = Sequential([
        Input(shape=(sequence_length, num_features)),
        LSTM(64, return_sequences=True, activation='relu'),
        LSTM(128, return_sequences=True, activation='relu'),
        LSTM(64, return_sequences=False, activation='relu'),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax'),
    ])
    return model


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
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='categorical_crossentropy',
                  metrics=['categorical_accuracy'])
    return model
