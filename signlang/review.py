"""Draw stored recordings as skeleton pictures, so a recording can be checked by eye.

The stored features are landmark coordinates, not video. Each frame is drawn as dots for the pose
(magenta) and the two hands (blue and green). Points that were not detected are stored as zeros and
are not drawn.
"""

import cv2
import numpy as np

from signlang.quality import HAND_SIZE, POSE_SIZE

POSE_COLOR = (245, 66, 230)
RIGHT_HAND_COLOR = (121, 44, 250)
LEFT_HAND_COLOR = (80, 256, 121)


def split_frame(frame):
    """Return (pose, right_hand, left_hand) as (n, 2) x-y arrays, with missing points as all-zero rows."""
    frame = np.asarray(frame, dtype=np.float32)
    pose = frame[:POSE_SIZE].reshape(-1, 4)[:, :2]
    right = frame[POSE_SIZE : POSE_SIZE + HAND_SIZE].reshape(-1, 3)[:, :2]
    left = frame[-HAND_SIZE:].reshape(-1, 3)[:, :2]
    return pose, right, left


def sequence_bounds(sequence, margin=0.05):
    """Box (min_x, max_x, min_y, max_y) that covers every detected point in the sequence, with a margin."""
    points = []
    for frame in np.asarray(sequence, dtype=np.float32):
        for part in split_frame(frame):
            points.append(part[np.any(part != 0, axis=1)])
    points = np.concatenate(points) if points else np.zeros((0, 2), np.float32)
    if len(points) == 0:
        return 0.0, 1.0, 0.0, 1.0
    min_x, min_y = points.min(axis=0)
    max_x, max_y = points.max(axis=0)
    pad_x = max(max_x - min_x, 1e-6) * margin
    pad_y = max(max_y - min_y, 1e-6) * margin
    return float(min_x - pad_x), float(max_x + pad_x), float(min_y - pad_y), float(max_y + pad_y)


def render_frame(frame, bounds, size=480):
    """A BGR picture of one frame, scaled into a square of `size` pixels using `bounds`."""
    min_x, max_x, min_y, max_y = bounds
    canvas = np.zeros((size, size, 3), np.uint8)
    span = max(max_x - min_x, max_y - min_y, 1e-6)
    offset_x = (span - (max_x - min_x)) / 2
    offset_y = (span - (max_y - min_y)) / 2

    def to_px(point):
        x = (point[0] - min_x + offset_x) / span * (size - 1)
        y = (point[1] - min_y + offset_y) / span * (size - 1)
        return int(round(x)), int(round(y))

    for part, color in zip(split_frame(frame), (POSE_COLOR, RIGHT_HAND_COLOR, LEFT_HAND_COLOR), strict=True):
        for point in part:
            if np.any(point != 0):
                cv2.circle(canvas, to_px(point), 4, color, -1)
    return canvas
