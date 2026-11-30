"""Live sign recognition from the webcam.

Run from the project root:  python -m scripts.realtime_detection
Press Q to quit.
"""
import logging
import time
from collections import deque

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from src.config import signs, sequence_length, threshold, MODEL_NAME, SMOOTHING_WINDOW, NUM_FEATURES
from src.mediapipe_utils import (create_tracker, mediapipe_detection, draw_styled_landmarks,
                                 extractk, mirror_frame)
from src.model_utils import check_model_input
from src.visualization import prob_viz, draw_sentence, draw_status, draw_fps, draw_hint_bar

WINDOW = "Sign Language Detection"
COLORS = [(245, 117, 16), (117, 245, 16), (16, 117, 245), (245, 16, 117), (16, 245, 245), (200, 200, 40)]
MAX_SENTENCE = 5
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("realtime")


def main():
    model = load_model(MODEL_NAME)
    try:
        check_model_input(model, sequence_length, NUM_FEATURES)  # fail fast, before the webcam opens
    except ValueError as err:
        raise SystemExit(str(err))
    log.info("Loaded model %s", MODEL_NAME)

    frames = deque(maxlen=sequence_length)  # rolling window of per-frame features
    recent = deque(maxlen=SMOOTHING_WINDOW)  # recent predictions, averaged to reduce flicker
    sentence = []
    fps, last = 0.0, time.monotonic()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam (device 0).")

    with create_tracker() as tracker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = mirror_frame(frame)
            image, results = mediapipe_detection(frame, tracker)
            draw_styled_landmarks(image, results)
            frames.append(extractk(results))
            hands_ok = results.left_hand is not None or results.right_hand is not None

            if len(frames) == sequence_length:
                x = np.expand_dims(np.array(frames, dtype=np.float32), axis=0)
                probs = model(x, training=False).numpy()[0]  # direct call is cheaper than predict()
                recent.append(probs)
                avg = np.mean(recent, axis=0)
                best = int(np.argmax(avg))

                if avg[best] > threshold and (not sentence or str(signs[best]) != sentence[-1]):
                    sentence.append(str(signs[best]))
                sentence = sentence[-MAX_SENTENCE:]
                image = prob_viz(avg, signs, image, COLORS)

            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now

            draw_sentence(image, sentence)
            draw_status(image, "Hands detected" if hands_ok else "No hands", hands_ok)
            draw_fps(image, fps)
            draw_hint_bar(image, "Q: quit")
            cv2.imshow(WINDOW, image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
