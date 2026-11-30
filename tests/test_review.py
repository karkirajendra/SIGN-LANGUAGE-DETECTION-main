"""Tests for reviewing recordings: list, load, delete (with renumbering) and drawing. Uses a temporary
data folder, so the real recordings are never touched.

Run from the project root:  python -m pytest -q tests/test_review.py
"""

import numpy as np
import pytest

from signlang import storage
from signlang.config import NUM_FEATURES
from signlang.review import render_frame, sequence_bounds


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_PATH", str(tmp_path))
    monkeypatch.setattr(storage, "DATABASE_URL", "")  # file mode
    return tmp_path


def _sequence(seed):
    rng = np.random.default_rng(seed)
    return rng.random((4, NUM_FEATURES)).astype(np.float32)


def test_delete_renumbers_so_training_sees_all_recordings(data_dir):
    sequences = [_sequence(i) for i in range(4)]
    for n, seq in enumerate(sequences):
        storage.save_sequence("yes", n, seq)

    storage.delete_sequence("yes", 1)

    assert storage.list_sequences("yes") == [0, 1, 2]
    # The old recording 2 is now recording 1, and the old recording 3 is now 2.
    np.testing.assert_allclose(storage.load_sequence("yes", 1), sequences[2].astype(np.float16), atol=1e-2)
    np.testing.assert_allclose(storage.load_sequence("yes", 2), sequences[3].astype(np.float16), atol=1e-2)


def test_load_missing_recording_raises(data_dir):
    storage.save_sequence("yes", 0, _sequence(0))
    with pytest.raises(KeyError):
        storage.load_sequence("yes", 5)
    with pytest.raises(KeyError):
        storage.delete_sequence("yes", 5)


def test_render_frame_draws_detected_points_only():
    frame = np.zeros(NUM_FEATURES, dtype=np.float32)
    frame[0:4] = [0.2, 0.3, 0.0, 1.0]  # one pose point
    bounds = sequence_bounds(np.stack([frame, frame]))
    picture = render_frame(frame, bounds, size=120)
    assert picture.shape == (120, 120, 3)
    assert picture.any()


def test_empty_frame_draws_nothing():
    frame = np.zeros(NUM_FEATURES, dtype=np.float32)
    picture = render_frame(frame, (0.0, 1.0, 0.0, 1.0), size=64)
    assert not picture.any()
