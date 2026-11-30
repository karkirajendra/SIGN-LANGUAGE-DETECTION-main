import logging

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from signlang.config import AUGMENT_COPIES, AUGMENT_NOISE, AUGMENT_SCALE, RANDOM_STATE
from signlang.storage import fetch_sequences

log = logging.getLogger(__name__)


def create_label_map(signs):
    return {label: num for num, label in enumerate(signs)}


def load_sequences(signs, no_sequences, sequence_length, label_map):
    """Return (X, y): X is (N, sequence_length, NUM_FEATURES) float32, y holds label indices."""
    by_label = fetch_sequences(signs, no_sequences, sequence_length)
    sequences, labels = [], []
    for action in signs:
        seqs = by_label.get(str(action), [])
        if len(seqs) < no_sequences:
            log.warning("'%s' has %d sequences (expected %d)", action, len(seqs), no_sequences)
        for seq in seqs[:no_sequences]:
            sequences.append(seq)
            labels.append(label_map[action])
    if not sequences:
        raise RuntimeError("No training data found. Run `signlang collect` first.")
    too_few = [str(a) for a in signs if sum(1 for _ in by_label.get(str(a), [])[:no_sequences]) < 2]
    if too_few:
        raise RuntimeError(
            f"Need at least 2 sequences per sign to train; too few for: {', '.join(too_few)}. "
            "Collect more with `signlang collect`."
        )
    return np.array(sequences, dtype=np.float32), np.array(labels)


def prepare_data(sequences, labels, test_size=0.15):
    """Stratified train/test split. The test set is fixed by RANDOM_STATE."""
    X = np.asarray(sequences, dtype=np.float32)
    y = to_categorical(labels, num_classes=int(np.max(labels)) + 1).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=labels
    )
    return X_train, X_test, y_train, y_test


def _resample(seq, n):
    """Linearly resample a (frames, features) sequence to n frames."""
    T = seq.shape[0]
    pos = np.linspace(0.0, T - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None].astype(np.float32)
    return seq[lo] * (1 - w) + seq[hi] * w


def _time_warp(seq, rng, max_change=0.1):
    """Speed the sequence up or slow it down by up to max_change, keeping its length."""
    T = seq.shape[0]
    factor = rng.uniform(1 - max_change, 1 + max_change)
    return _resample(_resample(seq, max(2, int(round(T * factor)))), T)


def augment(X, y, copies=AUGMENT_COPIES, noise=AUGMENT_NOISE, scale=AUGMENT_SCALE, seed=RANDOM_STATE):
    """Return X, y plus `copies` augmented versions of each sequence.

    Each copy gets a random time warp (signing a little faster or slower, half the time), a random
    global scale (1 ± scale) and Gaussian jitter on non-zero values, so missing landmarks stay missing.
    """
    if copies <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xc = np.stack([_time_warp(seq, rng) if rng.random() < 0.5 else seq for seq in X]).astype(np.float32)
        s = rng.uniform(1 - scale, 1 + scale, size=(Xc.shape[0], 1, 1)).astype(np.float32)
        jitter = rng.normal(0.0, noise, size=Xc.shape).astype(np.float32)
        Xs.append((Xc * s + jitter * (Xc != 0)).astype(np.float32))
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)
