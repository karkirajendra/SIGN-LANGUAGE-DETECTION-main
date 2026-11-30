"""Time-warp augmentation and float16 storage. Run from the project root: python -m pytest -q tests"""

import numpy as np

from signlang import storage
from signlang.config import NUM_FEATURES
from signlang.data_utils import _resample, _time_warp, augment


def test_resample_hits_endpoints_and_length():
    seq = np.linspace(0, 1, 30, dtype=np.float32)[:, None] * np.ones((1, 4), np.float32)
    up = _resample(seq, 60)
    assert up.shape == (60, 4)
    assert np.allclose(up[0], seq[0]) and np.allclose(up[-1], seq[-1])


def test_time_warp_keeps_shape_and_missing_values():
    rng = np.random.default_rng(0)
    seq = rng.random((30, 12)).astype(np.float32)
    seq[:, 6:] = 0  # missing landmarks
    warped = _time_warp(seq, rng)
    assert warped.shape == seq.shape
    assert not warped[:, 6:].any()  # zeros stay zeros under interpolation


def test_augment_adds_copies_with_time_warp_and_keeps_labels():
    X = np.random.default_rng(1).random((4, 30, NUM_FEATURES)).astype(np.float32)
    y = np.eye(4)
    Xa, ya = augment(X, y, copies=2)
    assert Xa.shape == (12, 30, NUM_FEATURES)
    assert np.array_equal(ya, np.concatenate([y, y, y]))
    assert not np.allclose(Xa[4:8], X)  # augmented copies differ from the originals


def test_float16_storage_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_URL", "")
    monkeypatch.setattr(storage, "DATA_PATH", str(tmp_path))
    monkeypatch.setattr(storage, "STORAGE_DTYPE", "float16")
    seq = np.random.default_rng(2).random((3, NUM_FEATURES)).astype(np.float32)
    storage.save_sequence("yes", 0, seq)
    got = storage.fetch_sequences(["yes"], no_sequences=1, sequence_length=3)["yes"][0]
    assert got.dtype == np.float32
    assert np.allclose(got, seq, atol=1e-3)  # float16 precision
