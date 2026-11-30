import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from src.config import RANDOM_STATE
from src.storage import fetch_sequences


def create_label_map(signs):
    return {label: num for num, label in enumerate(signs)}


def load_sequences(signs, no_sequences, sequence_length, label_map):
    """Return (X, y): X is (N, sequence_length, NUM_FEATURES) float32, y holds label indices."""
    by_label = fetch_sequences(signs, no_sequences, sequence_length)
    sequences, labels = [], []
    for action in signs:
        seqs = by_label.get(str(action), [])
        if len(seqs) < no_sequences:
            print(f"Warning: '{action}' has {len(seqs)} sequences (expected {no_sequences})")
        for seq in seqs[:no_sequences]:
            sequences.append(seq)
            labels.append(label_map[action])
    if not sequences:
        raise RuntimeError("No training data found. Run scripts/collect_data.py first.")
    return np.array(sequences, dtype=np.float32), np.array(labels)


def prepare_data(sequences, labels, test_size=0.15):
    X = np.asarray(sequences, dtype=np.float32)
    y = to_categorical(labels).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=labels)
    return X_train, X_test, y_train, y_test
