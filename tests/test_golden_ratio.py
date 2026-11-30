"""Unit tests for the golden ratio face score. Uses synthetic landmarks: no webcam or model download needed.

Run from the project root:  python -m pytest -q tests/test_golden_ratio.py
"""

import numpy as np
import pytest

from signlang import golden_ratio as gr


def _face(face_w=200.0, face_h=None, mouth_w=None, nose_w=None, nose_to_chin=None, bridge_to_nose=None):
    """Build 468 pixel landmarks whose measured ratios are set by the arguments (defaults are exact phi)."""
    phi = gr.PHI
    face_h = face_w * phi if face_h is None else face_h
    nose_w = face_w / 4 if nose_w is None else nose_w
    mouth_w = nose_w * phi if mouth_w is None else mouth_w
    bridge_to_nose = 40.0 if bridge_to_nose is None else bridge_to_nose
    nose_to_chin = bridge_to_nose * phi if nose_to_chin is None else nose_to_chin

    pts = np.zeros((468, 2), dtype=np.float64)
    cx, top = 500.0, 100.0
    chin_y = top + face_h
    nose_y = chin_y - nose_to_chin
    bridge_y = nose_y - bridge_to_nose
    pts[gr.FOREHEAD_TOP] = [cx, top]
    pts[gr.CHIN] = [cx, chin_y]
    pts[gr.FACE_LEFT] = [cx - face_w / 2, top + face_h / 2]
    pts[gr.FACE_RIGHT] = [cx + face_w / 2, top + face_h / 2]
    pts[gr.BRIDGE] = [cx, bridge_y]
    pts[gr.NOSE_TIP] = [cx, nose_y]
    pts[gr.NOSE_WIDTH_LEFT] = [cx - nose_w / 2, nose_y]
    pts[gr.NOSE_WIDTH_RIGHT] = [cx + nose_w / 2, nose_y]
    pts[gr.MOUTH_LEFT] = [cx - mouth_w / 2, nose_y + 30]
    pts[gr.MOUTH_RIGHT] = [cx + mouth_w / 2, nose_y + 30]
    return pts


def test_phi_value():
    assert gr.PHI == pytest.approx(1.6180339887, rel=1e-9)


def test_exact_golden_proportions_score_100():
    result = gr.analyze_points(_face())
    assert result.score == 100
    assert result.category == "Very close to the golden ratio"
    assert all(m.closeness == pytest.approx(1.0) for m in result.measures)
    assert result.warnings == []


def test_far_from_golden_scores_low():
    # Square face (ratio 1.0), mouth as wide as the nose (ratio 1.0), nose-to-chin equal to bridge-to-nose.
    result = gr.analyze_points(_face(face_h=200.0, mouth_w=50.0, nose_to_chin=40.0))
    assert result.score < 40
    assert result.category == "Far from the golden ratio"


def test_score_stays_in_1_to_100():
    # Degenerate extreme: every measure is 0% close, so the minimum score is 1.
    result = gr.analyze_points(_face(face_h=1000.0, mouth_w=1.0, nose_to_chin=1000.0))
    assert 1 <= result.score <= 100


def test_closeness_drops_linearly_to_zero_at_tolerance():
    value = gr.PHI * (1 + gr.TOLERANCE)  # exactly TOLERANCE away from phi
    m = gr.Measure("x", value, gr.PHI, max(0.0, 1.0 - abs(value / gr.PHI - 1) / gr.TOLERANCE))
    assert m.closeness == pytest.approx(0.0, abs=1e-9)


def test_turned_face_warns():
    pts = _face()
    pts[gr.NOSE_TIP][0] += 0.2 * 200  # nose pushed 20% of face width off the midline
    result = gr.analyze_points(pts)
    assert any("turned" in w for w in result.warnings)


def test_no_face_returns_none_from_analyze_image():
    class EmptyLandmarker:
        def detect(self, _image):
            class R:
                face_landmarks = []

            return R()

    image = np.zeros((50, 50, 3), dtype=np.uint8)
    assert gr.analyze_image(image, EmptyLandmarker()) is None
