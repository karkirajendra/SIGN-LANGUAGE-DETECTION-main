"""Body-relative normalization and model metadata checks. Run from the project root: python -m pytest -q tests"""

import json

import numpy as np
import pytest

from signlang import mediapipe_utils as mu
from signlang import model_meta
from signlang.mediapipe_utils import FrameResult, extractk, normalize_body


def _pose(rng):
    pose = rng.random((33, 4)).astype(np.float32)
    pose[11, :2] = [0.40, 0.45]  # left shoulder
    pose[12, :2] = [0.60, 0.45]  # right shoulder
    return pose


def test_features_are_invariant_to_position_and_distance(monkeypatch):
    monkeypatch.setattr(mu, "NORMALIZE_LANDMARKS", True)
    rng = np.random.default_rng(3)
    pose = _pose(rng)
    lh = rng.random((21, 3)).astype(np.float32)
    rh = rng.random((21, 3)).astype(np.float32)
    base = extractk(FrameResult(pose=pose, left_hand=lh, right_hand=rh))

    # Same signing, moved and scaled in the frame (x, y, z all shifted and scaled).
    def move(arr):
        out = arr.copy()
        out[:, :3] = out[:, :3] * 0.5 + np.array([0.2, -0.1, 0.0], np.float32)
        return out

    moved = extractk(FrameResult(pose=move(pose), left_hand=move(lh), right_hand=move(rh)))
    assert np.allclose(base, moved, atol=1e-4)


def test_normalization_keeps_visibility_and_missing_data(monkeypatch):
    pose = _pose(np.random.default_rng(1))
    out = normalize_body(FrameResult(pose=pose.copy()))
    assert np.allclose(out.pose[:, 3], pose[:, 3])  # visibility untouched
    assert out.left_hand is None and out.right_hand is None
    # Without visible shoulders nothing changes.
    no_shoulders = FrameResult(pose=np.zeros((33, 4), np.float32))
    assert normalize_body(no_shoulders) is no_shoulders


def test_model_meta_round_trip_and_mismatch(tmp_path):
    model = tmp_path / "m.keras"
    model.write_bytes(b"")
    model_meta.write_meta(str(model))
    model_meta.check_meta(str(model))  # matches current settings

    data = json.loads((tmp_path / "m.keras.json").read_text())
    data["normalize_landmarks"] = not data["normalize_landmarks"]
    (tmp_path / "m.keras.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="normalize_landmarks"):
        model_meta.check_meta(str(model))


def test_missing_meta_asks_for_retraining(tmp_path):
    with pytest.raises(ValueError, match="retrain"):
        model_meta.check_meta(str(tmp_path / "old.keras"))
