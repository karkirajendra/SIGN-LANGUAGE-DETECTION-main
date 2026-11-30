"""Unit tests for features, storage and augmentation. No webcam or model download needed.

Run from the project root:  python -m pytest -q
"""

import numpy as np
import pytest

from signlang import storage
from signlang.config import NUM_FEATURES
from signlang.data_utils import augment, prepare_data
from signlang.mediapipe_utils import FrameResult, extractk
from signlang.visualization import prob_viz


def _fake_frame():
    rng = np.random.default_rng(1)
    return FrameResult(
        pose=rng.random((33, 4)).astype(np.float32),
        right_hand=rng.random((21, 3)).astype(np.float32),
        left_hand=rng.random((21, 3)).astype(np.float32),
    )


def test_extractk_length_and_order(monkeypatch):
    from signlang import mediapipe_utils

    monkeypatch.setattr(mediapipe_utils, "NORMALIZE_LANDMARKS", False)  # checks the raw layout
    frame = _fake_frame()
    vec = extractk(frame)
    assert vec.shape == (NUM_FEATURES,)
    assert vec.dtype == np.float32
    # layout: pose (132), right hand (63), [face], left hand (63)
    assert np.allclose(vec[:132], frame.pose.flatten())
    assert np.allclose(vec[132:195], frame.right_hand.flatten())
    assert np.allclose(vec[-63:], frame.left_hand.flatten())


def test_extractk_zeros_when_missing():
    vec = extractk(FrameResult())
    assert vec.shape == (NUM_FEATURES,)
    assert not vec.any()


def test_file_storage_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_URL", "")
    monkeypatch.setattr(storage, "DATA_PATH", str(tmp_path))
    seqs = np.random.default_rng(0).random((2, 3, NUM_FEATURES)).astype(np.float32)
    for i in range(2):
        storage.save_sequence("yes", i, seqs[i])
    got = storage.fetch_sequences(["yes"], no_sequences=2, sequence_length=3)["yes"]
    assert np.allclose(np.stack(got), seqs, atol=1e-3)  # stored as float16


def test_database_storage_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setattr(storage, "_engine", None)
    seq = np.random.default_rng(0).random((30, NUM_FEATURES)).astype(np.float32)
    storage.save_sequence("please", 0, seq)
    storage.save_sequence("please", 1, seq)
    got = storage.fetch_sequences(["please"], no_sequences=2, sequence_length=30)["please"]
    assert len(got) == 2 and np.allclose(got[0], seq, atol=1e-3)  # stored as float16

    storage.clear_label("please")
    assert storage.fetch_sequences(["please"], 2, 30).get("please", []) == []

    storage.record_model_run("m.keras", "m.keras", 5, 0.9)  # must not raise


def test_database_rejects_wrong_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_URL", f"sqlite:///{tmp_path / 'bad.db'}")
    monkeypatch.setattr(storage, "_engine", None)
    with pytest.raises(ValueError):
        storage.save_sequence("x", 0, np.zeros((30, NUM_FEATURES + 1)))


def test_augment_shapes_and_keeps_zeros():
    X = np.zeros((4, 5, 6), dtype=np.float32)
    X[:, :, :3] = 0.5  # last three features stay zero ("missing")
    y = np.eye(4)
    Xa, ya = augment(X, y, copies=2)
    assert Xa.shape == (12, 5, 6) and ya.shape == (12, 4)
    assert not Xa[:, :, 3:].any()


def test_prepare_data_is_stratified():
    labels = np.array([0] * 10 + [1] * 10)
    X = np.zeros((20, 2, 3), dtype=np.float32)
    Xtr, Xte, ytr, yte = prepare_data(X, labels, test_size=0.2)
    assert Xte.shape[0] == 4 and Xtr.shape[0] == 16
    assert np.bincount(np.argmax(yte, axis=1)).tolist() == [2, 2]


def test_prob_viz_keeps_frame_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = prob_viz(np.array([0.2, 0.8]), ["a", "b"], frame, [(255, 0, 0), (0, 255, 0)])
    assert out.shape == frame.shape
