import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # project root, so `src` imports work
import numpy as np
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import load_model

from src.config import signs, no_sequences, sequence_length, MODEL_NAME, TEST_SIZE
from src.data_utils import create_label_map, load_sequences, prepare_data


def main():
    label_map = create_label_map(signs)
    sequences, labels = load_sequences(signs, no_sequences, sequence_length, label_map)

    # Same stratified split as training (fixed RANDOM_STATE), so the test set matches.
    _, X_test, _, y_test = prepare_data(sequences, labels, test_size=TEST_SIZE)

    model = load_model(MODEL_NAME)
    probs = model.predict(X_test, verbose=0)

    ytrue = np.argmax(y_test, axis=1).tolist()
    ypred = np.argmax(probs, axis=1).tolist()
    accuracy = accuracy_score(ytrue, ypred)
    print(f"Test samples: {len(ytrue)}")
    print(f"Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
