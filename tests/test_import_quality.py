"""Quality scores, clip splitting and video import. Run from the project root: python -m pytest -q tests"""

import numpy as np

from signlang import storage
from signlang.commands import import_video
from signlang.config import NUM_FEATURES
from signlang.quality import sequence_quality


def _clip(hands):
    """A 30-frame clip: pose always visible; hands visible in every frame if `hands` is True."""
    clip = np.zeros((30, NUM_FEATURES), np.float32)
    clip[:, :132] = 0.5
    if hands:
        clip[:, 132:195] = 0.3
    return clip


def test_quality_counts_pose_and_hand_frames():
    frames = np.vstack([_clip(True)[:15], _clip(False)[:15]])
    q = sequence_quality(frames)
    assert q["frames"] == 30
    assert abs(q["pose_rate"] - 1.0) < 1e-9
    assert abs(q["hand_rate"] - 0.5) < 1e-9


def test_split_windows_drops_the_remainder():
    windows = import_video.split_windows(np.zeros((100, NUM_FEATURES), np.float32), 30)
    assert len(windows) == 3 and all(w.shape == (30, NUM_FEATURES) for w in windows)


def test_import_saves_only_clips_with_enough_hands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(storage, "DATABASE_URL", "")
    monkeypatch.setattr(storage, "DATA_PATH", str(tmp_path))
    # Three clips: with hands, without hands, with hands.
    features = np.vstack([_clip(True), _clip(False), _clip(True)])
    monkeypatch.setattr(import_video, "video_features", lambda path: features)
    monkeypatch.setattr(import_video, "setup_logging", lambda *a, **k: None)
    monkeypatch.setattr(import_video.sys, "argv", ["signlang import", "--sign", "please", "clip.mp4"])

    import_video.main()

    saved = sorted(p.name for p in (tmp_path / "please").iterdir())
    assert saved == ["0", "1"]  # the two clips with hands, numbered from 0
    assert storage.count_sequences() == {"please": 2}
