"""Landmark extraction with the MediaPipe Tasks API (the legacy `mp.solutions` API is removed in newer releases).

A Tracker runs pose and hand landmarkers (plus face, if USE_FACE_LANDMARKS is set) on each frame.
Its output is a FrameResult with the same layout that extractk() has always used, so the stored
data and trained models keep the same feature order.
"""

import hashlib
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    HandLandmarker,
    HandLandmarkerOptions,
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarksConnections

from signlang.config import (
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
    MIRROR_CAMERA,
    MODEL_SHA256,
    MODEL_URLS,
    MODELS_DIR,
    NORMALIZE_LANDMARKS,
    SWAP_HAND_LABELS,
    USE_FACE_LANDMARKS,
)

POSE_N, HAND_N, FACE_N = 33, 21, 468
POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER = 11, 12


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(name):
    """Return the local path of a model file, downloading and verifying it if missing."""
    path = os.path.join(MODELS_DIR, name)
    if os.path.exists(path) and _sha256(path) == MODEL_SHA256[name]:
        return path
    os.makedirs(MODELS_DIR, exist_ok=True)
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URLS[name], tmp)
    if _sha256(tmp) != MODEL_SHA256[name]:
        os.remove(tmp)
        raise RuntimeError(f"Checksum mismatch for {name}; the download was discarded. Try again.")
    os.replace(tmp, path)
    return path


@dataclass
class FrameResult:
    """Per-frame landmarks as NumPy arrays, or None when not detected.

    pose: (33, 4) x, y, z, visibility. left_hand / right_hand: (21, 3). face: (468, 3).
    """

    pose: Optional[np.ndarray] = None
    left_hand: Optional[np.ndarray] = None
    right_hand: Optional[np.ndarray] = None
    face: Optional[np.ndarray] = None


def _to_array(landmarks, dims):
    rows = []
    for p in landmarks:
        vals = [p.x, p.y, p.z, p.visibility] if dims == 4 else [p.x, p.y, p.z]
        rows.append(vals)
    return np.array(rows, dtype=np.float32)


class Tracker:
    """Runs the MediaPipe landmarkers on video frames. Use as a context manager."""

    def __init__(self):
        conf = MIN_DETECTION_CONFIDENCE
        track = MIN_TRACKING_CONFIDENCE
        self._pose = PoseLandmarker.create_from_options(
            PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model("pose_landmarker_lite.task")),
                running_mode=RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=conf,
                min_pose_presence_confidence=conf,
                min_tracking_confidence=track,
            )
        )
        self._hands = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model("hand_landmarker.task")),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=conf,
                min_hand_presence_confidence=conf,
                min_tracking_confidence=track,
            )
        )
        self._face = None
        if USE_FACE_LANDMARKS:
            self._face = FaceLandmarker.create_from_options(
                FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=ensure_model("face_landmarker.task")),
                    running_mode=RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=conf,
                    min_face_presence_confidence=conf,
                    min_tracking_confidence=track,
                )
            )
        self._last_ts = 0

    def _timestamp(self):
        # VIDEO mode requires strictly increasing timestamps in milliseconds.
        self._last_ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        return self._last_ts

    def process(self, image_bgr):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        ts = self._timestamp()

        result = FrameResult()
        pose_res = self._pose.detect_for_video(mp_image, ts)
        if pose_res.pose_landmarks:
            result.pose = _to_array(pose_res.pose_landmarks[0], 4)

        hand_res = self._hands.detect_for_video(mp_image, ts)
        for landmarks, handedness in zip(hand_res.hand_landmarks, hand_res.handedness, strict=False):
            arr = _to_array(landmarks, 3)
            is_left = handedness[0].category_name == "Left"
            if is_left != SWAP_HAND_LABELS:
                result.left_hand = arr
            else:
                result.right_hand = arr

        if self._face is not None:
            face_res = self._face.detect_for_video(mp_image, ts)
            if face_res.face_landmarks:
                result.face = _to_array(face_res.face_landmarks[0], 3)
        return result

    def close(self):
        for landmarker in (self._pose, self._hands, self._face):
            if landmarker is not None:
                landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def create_tracker():
    return Tracker()


def mirror_frame(frame):
    """Flip the frame horizontally when MIRROR_CAMERA is on (applied before detection and display)."""
    return cv2.flip(frame, 1) if MIRROR_CAMERA else frame


def mediapipe_detection(image, tracker):
    """Return (image, results). The image is not modified."""
    return image, tracker.process(image)


def _draw_set(image, arr, connections, line_color, point_color, thickness, radius):
    if arr is None:
        return
    h, w = image.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in arr[:, :2]]
    for conn in connections:
        a, b = conn.start, conn.end
        if a < len(pts) and b < len(pts):
            cv2.line(image, pts[a], pts[b], line_color, thickness)
    for pt in pts:
        cv2.circle(image, pt, radius, point_color, -1)


def draw_styled_landmarks(image, results):
    _draw_set(
        image, results.face, FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS, (245, 66, 230), (245, 117, 66), 1, 1
    )
    _draw_set(image, results.pose, PoseLandmarksConnections.POSE_LANDMARKS, (245, 66, 230), (245, 117, 66), 2, 4)
    _draw_set(image, results.left_hand, HandLandmarksConnections.HAND_CONNECTIONS, (80, 256, 121), (80, 110, 10), 2, 4)
    _draw_set(image, results.right_hand, HandLandmarksConnections.HAND_CONNECTIONS, (121, 44, 250), (121, 22, 76), 2, 4)


def _flatten(arr, count, dims):
    """Flatten landmarks to a fixed-size vector: zeros if not detected, trimmed or zero-padded to `count` points.

    The face model returns 478 points (with iris); the feature layout uses the first 468.
    """
    out = np.zeros((count, dims), dtype=np.float32)
    if arr is not None:
        n = min(count, arr.shape[0])
        out[:n] = arr[:n]
    return out.flatten()


def normalize_body(results):
    """Return a copy of `results` with x, y, z made relative to the shoulder centre and scaled by shoulder width.

    Visibility is left unchanged. If the shoulders aren't visible, the results are returned as they are.
    """
    if results.pose is None:
        return results
    left = results.pose[POSE_LEFT_SHOULDER, :3]
    right = results.pose[POSE_RIGHT_SHOULDER, :3]
    scale = float(np.linalg.norm(left[:2] - right[:2]))
    if scale < 1e-4:
        return results
    center = (left + right) / 2.0

    def fix(arr):
        if arr is None:
            return None
        out = arr.copy()
        out[:, :3] = (out[:, :3] - center) / scale
        return out

    return FrameResult(
        pose=fix(results.pose),
        left_hand=fix(results.left_hand),
        right_hand=fix(results.right_hand),
        face=fix(results.face),
    )


def extractk(results):
    """Feature vector for one frame: pose, right hand, [face], left hand (NUM_FEATURES long)."""
    if NORMALIZE_LANDMARKS:
        results = normalize_body(results)
    parts = [
        _flatten(results.pose, POSE_N, 4),  # x, y, z, visibility
        _flatten(results.right_hand, HAND_N, 3),
    ]
    if USE_FACE_LANDMARKS:
        parts.append(_flatten(results.face, FACE_N, 3))
    parts.append(_flatten(results.left_hand, HAND_N, 3))
    return np.concatenate(parts).astype(np.float32)
