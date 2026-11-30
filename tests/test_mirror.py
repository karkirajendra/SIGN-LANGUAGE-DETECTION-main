"""Mirror helper behaviour. Run from the project root:  python -m pytest -q tests"""

import numpy as np

from signlang import mediapipe_utils as mu


def test_mirror_flips_horizontally_when_enabled(monkeypatch):
    monkeypatch.setattr(mu, "MIRROR_CAMERA", True)
    frame = np.zeros((4, 6, 3), np.uint8)
    frame[:, 0] = 255  # bright left edge
    out = mu.mirror_frame(frame)
    assert out[:, -1].min() == 255 and out[:, 0].max() == 0


def test_mirror_is_identity_when_disabled(monkeypatch):
    monkeypatch.setattr(mu, "MIRROR_CAMERA", False)
    frame = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    assert mu.mirror_frame(frame) is frame
