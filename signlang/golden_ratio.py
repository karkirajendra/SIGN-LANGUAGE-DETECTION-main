"""Golden ratio face analysis: how close a face's proportions are to the golden ratio (phi ~ 1.618).

This is a fixed geometric formula, not a learned model, so it needs no training data. The only
machine-learning part is MediaPipe's face landmark detector, which is already used by the project.

The score measures proportion only. It is NOT a measure of attractiveness: the golden ratio has
little scientific support as a predictor of how attractive a face is.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

PHI = (1 + 5**0.5) / 2

# MediaPipe face mesh indices (468-point model).
NOSE_TIP = 1
BRIDGE = 168  # between the eyebrows, at the top of the nose
CHIN = 152
FOREHEAD_TOP = 10
FACE_LEFT, FACE_RIGHT = 234, 454
NOSE_WIDTH_LEFT, NOSE_WIDTH_RIGHT = 98, 327
MOUTH_LEFT, MOUTH_RIGHT = 61, 291

# A ratio this far (relative) from phi scores 0. Exact phi scores 100.
TOLERANCE = 0.5

# Head turned more than this (as a fraction of face width) makes the ratios unreliable.
MAX_YAW_OFFSET = 0.08

CATEGORIES = [
    (90, "Very close to the golden ratio"),
    (70, "Close to the golden ratio"),
    (40, "Moderately close"),
    (0, "Far from the golden ratio"),
]


@dataclass
class Measure:
    name: str
    value: float
    target: float
    closeness: float  # 0..1, 1 means exactly the golden ratio

    @property
    def relative_error(self):
        return abs(self.value / self.target - 1)


@dataclass
class GoldenResult:
    score: int  # 1..100
    category: str
    measures: list
    warnings: list = field(default_factory=list)


def _dist(points, a, b):
    return float(np.linalg.norm(points[a] - points[b]))


def compute_measures(points):
    """Return the golden ratio measures for face landmarks given in pixel coordinates, shape (468, 2)."""
    points = np.asarray(points, dtype=np.float64)
    specs = [
        (
            "Face height : face width",
            _dist(points, FOREHEAD_TOP, CHIN) / _dist(points, FACE_LEFT, FACE_RIGHT),
        ),
        (
            "Mouth width : nose width",
            _dist(points, MOUTH_LEFT, MOUTH_RIGHT) / _dist(points, NOSE_WIDTH_LEFT, NOSE_WIDTH_RIGHT),
        ),
        (
            "Nose-to-chin : bridge-to-nose",
            _dist(points, NOSE_TIP, CHIN) / _dist(points, BRIDGE, NOSE_TIP),
        ),
    ]
    measures = []
    for name, value in specs:
        closeness = max(0.0, 1.0 - abs(value / PHI - 1) / TOLERANCE)
        measures.append(Measure(name, value, PHI, closeness))
    return measures


def score_from_measures(measures):
    """Map measures to a 1..100 score: the average closeness, scaled so the minimum is 1."""
    mean_closeness = sum(m.closeness for m in measures) / len(measures)
    return int(min(100, max(1, round(1 + 99 * mean_closeness))))


def category_for(score):
    for threshold, label in CATEGORIES:
        if score >= threshold:
            return label
    return CATEGORIES[-1][1]


def create_face_landmarker():
    """A MediaPipe FaceLandmarker for single photos (IMAGE mode). Create it once and reuse it."""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

    from signlang.mediapipe_utils import ensure_model

    return FaceLandmarker.create_from_options(
        FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model("face_landmarker.task")),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
        )
    )


def analyze_points(points):
    """Build the full result from pixel-coordinate landmarks of one face."""
    points = np.asarray(points, dtype=np.float64)
    measures = compute_measures(points)
    score = score_from_measures(measures)
    warnings = []
    face_width = _dist(points, FACE_LEFT, FACE_RIGHT)
    if face_width > 0:
        midline = (points[FACE_LEFT] + points[FACE_RIGHT]) / 2
        yaw = abs(points[NOSE_TIP][0] - midline[0]) / face_width
        if yaw > MAX_YAW_OFFSET:
            warnings.append("The face is turned away from the camera. Use a straight-on photo for reliable results.")
    return GoldenResult(score=score, category=category_for(score), measures=measures, warnings=warnings)


def analyze_image(image_bgr, landmarker):
    """Analyze the first face in a BGR image. `landmarker` is a MediaPipe FaceLandmarker in IMAGE mode.

    Returns a GoldenResult, or None if no face is found.
    """
    import mediapipe as mp

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None
    h, w = image_bgr.shape[:2]
    lm = result.face_landmarks[0]
    points = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float64)
    return analyze_points(points)
