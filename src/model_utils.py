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


def compile_model(model):
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='categorical_crossentropy',
                  metrics=['categorical_accuracy'])
    return model
