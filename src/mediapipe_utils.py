import numpy as np
import cv2
import mediapipe as mp

from src.config import USE_FACE_LANDMARKS, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE, MODEL_COMPLEXITY

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def create_holistic():
    return mp_holistic.Holistic(model_complexity=MODEL_COMPLEXITY,
                                min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                                min_tracking_confidence=MIN_TRACKING_CONFIDENCE)

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS)
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
                              mp_drawing.DrawingSpec(color=(245,117,66),thickness=1,circle_radius=1),
                              mp_drawing.DrawingSpec(color=(245,66,230),thickness=1,circle_radius=1))
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(245,117,66),thickness=2,circle_radius=4),
                              mp_drawing.DrawingSpec(color=(245,66,230),thickness=2,circle_radius=2))
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(80,110,10),thickness=2,circle_radius=4),
                             mp_drawing.DrawingSpec(color=(80,256,121),thickness=2,circle_radius=2))
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                              mp_drawing.DrawingSpec(color=(121,22,76),thickness=2,circle_radius=4),
                              mp_drawing.DrawingSpec(color=(121,44,250),thickness=2,circle_radius=2))

def _flatten(landmark_list, count, dims):
    """Flatten a MediaPipe landmark list to a vector, or zeros if nothing was detected."""
    if landmark_list is None:
        return np.zeros(count * dims, dtype=np.float32)
    coords = [[p.x, p.y, p.z, p.visibility][:dims] for p in landmark_list.landmark]
    return np.array(coords, dtype=np.float32).flatten()


def extractk(results):
    parts = [
        _flatten(results.pose_landmarks, 33, 4),          # pose: x, y, z, visibility
        _flatten(results.right_hand_landmarks, 21, 3),
    ]
    if USE_FACE_LANDMARKS:
        parts.append(_flatten(results.face_landmarks, 468, 3))
    parts.append(_flatten(results.left_hand_landmarks, 21, 3))
    return np.concatenate(parts).astype(np.float32)