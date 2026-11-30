"""Live sign recognition from the webcam.

Run from the project root:  signlang live
Press Q to quit.
"""

import logging
import time

import cv2
from tensorflow.keras.models import load_model

from signlang.config import MODEL_NAME, NUM_FEATURES, sequence_length, signs, threshold
from signlang.live import CaptureThread, Recognizer
from signlang.mediapipe_utils import create_tracker, mirror_frame
from signlang.model_meta import check_meta, require_model
from signlang.model_utils import check_model_input
from signlang.run_utils import setup_logging
from signlang.visualization import draw_fps, draw_hint_bar, draw_sentence, draw_status, prob_viz

WINDOW = "Sign Language Detection"
COLORS = [(245, 117, 16), (117, 245, 16), (16, 117, 245), (245, 16, 117), (16, 245, 245), (200, 200, 40)]
log = logging.getLogger("realtime")


def main():
    setup_logging("realtime")
    try:
        require_model(MODEL_NAME)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    model = load_model(MODEL_NAME)
    try:
        check_model_input(model, sequence_length, NUM_FEATURES)  # fail fast, before the webcam opens
        check_meta(MODEL_NAME)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    log.info("Loaded model %s", MODEL_NAME)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam (device 0).")
    camera = CaptureThread(cap)
    camera.start()

    seq, fps, last = 0, 0.0, time.monotonic()
    try:
        with create_tracker() as tracker:
            recognizer = Recognizer(model, tracker, signs, threshold)
            while True:
                frame, seq = camera.latest(seq)
                if frame is None:
                    if camera.failed:
                        break
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue

                image = recognizer.process(mirror_frame(frame))
                if recognizer.avg is not None:
                    image = prob_viz(recognizer.avg, signs, image, COLORS)

                now = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now

                draw_sentence(image, recognizer.sentence)
                draw_status(image, "Hands detected" if recognizer.hands_ok else "No hands", recognizer.hands_ok)
                draw_fps(image, fps)
                draw_hint_bar(image, "Q: quit")
                cv2.imshow(WINDOW, image)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
