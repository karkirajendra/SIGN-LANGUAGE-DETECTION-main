"""Check the hand labels the detector reports (run once before collecting data).

Run from the project root:  signlang check-hands

Raise your RIGHT hand. The label next to it should say "Right hand".
Raise your LEFT hand. The label should say "Left hand".
If they are reversed, run the app again with SWAP_HAND_LABELS=1. Press Q to quit.
"""

import logging

import cv2

from signlang.config import MIRROR_CAMERA, SWAP_HAND_LABELS
from signlang.mediapipe_utils import create_tracker, draw_styled_landmarks, mediapipe_detection, mirror_frame
from signlang.visualization import draw_hint_bar, draw_panel, draw_text

WINDOW = "Hand label check"
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("check_hands")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam (device 0).")

    log.info("Mirror: %s | Hand label swap: %s", MIRROR_CAMERA, SWAP_HAND_LABELS)
    try:
        with create_tracker() as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = mirror_frame(frame)
                image, results = mediapipe_detection(frame, tracker)
                draw_styled_landmarks(image, results)

                h, w = image.shape[:2]
                for label, landmarks in (("Left", results.left_hand), ("Right", results.right_hand)):
                    if landmarks is not None:
                        wrist_x, wrist_y = int(landmarks[0, 0] * w), int(landmarks[0, 1] * h)
                        draw_text(image, f"{label} hand", (wrist_x + 12, wrist_y), 0.8, (0, 255, 255), 2)

                draw_panel(image, 0, 0, w, 44)
                draw_text(
                    image, "Raise your RIGHT hand: it should read 'Right hand'", (12, 30), 0.6, (255, 255, 255), 1
                )
                draw_hint_bar(image, "Q: quit")
                cv2.imshow(WINDOW, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
