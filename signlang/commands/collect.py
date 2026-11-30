"""Record landmark sequences from the webcam for each sign.

Run from the project root:  signlang collect
Press Q at any time to stop. Only complete sequences are saved.
"""

import logging
import time
from functools import partial

import cv2
import numpy as np

from signlang.config import COUNTDOWN_SECONDS, MIN_HAND_RATE, no_sequences, sequence_length, signs
from signlang.mediapipe_utils import create_tracker, draw_styled_landmarks, extractk, mediapipe_detection, mirror_frame
from signlang.quality import describe, sequence_quality
from signlang.run_utils import setup_logging
from signlang.storage import clear_label, save_sequence, using_database
from signlang.visualization import draw_hint_bar, draw_panel, draw_progress, draw_status, draw_text

WINDOW = "Sign Data Collection"
log = logging.getLogger("collect")


def draw_chrome(image, action, sign_idx, seq, progress, hands_ok, big_text=None):
    h, w = image.shape[:2]
    draw_panel(image, 0, 0, w, 44)
    draw_text(
        image,
        f"Sign: {action}  ({sign_idx + 1}/{len(signs)})   Video {seq + 1}/{no_sequences}",
        (12, 30),
        0.7,
        (255, 255, 255),
        2,
    )
    draw_progress(image, 0, 44, w, 6, progress)
    draw_status(image, "Hands detected" if hands_ok else "No hands", hands_ok)
    if big_text:
        cv2.putText(image, big_text, (w // 2 - 40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 3, (80, 220, 120), 6, cv2.LINE_AA)
    draw_hint_bar(image, "Q: stop collecting")


def _db_call(description, fn):
    """Run a database write; retry once after a short pause, then exit with a readable message."""
    try:
        return fn()
    except Exception as first:
        log.warning("%s failed (%s). Retrying in 2 seconds...", description, first)
        time.sleep(2)
        try:
            return fn()
        except Exception as second:
            raise SystemExit(
                f"{description} failed twice: {second}\n"
                "Sequences already saved are kept. Fix the database connection and run again; "
                "the sign being recorded will be re-collected from the start."
            ) from second


def main():
    setup_logging("collect")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam (device 0).")
    try:
        _collect(cap)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _collect(cap):
    total = len(signs) * no_sequences
    saved = 0
    stop = False
    with create_tracker() as tracker:
        for sign_idx, action in enumerate(signs):
            if stop:
                break
            if using_database():
                _db_call(f"Clearing old '{action}' samples", partial(clear_label, str(action)))
            for seq in range(no_sequences):
                done_frac = (sign_idx * no_sequences + seq) / total

                # Countdown before each sequence (frames are shown but not recorded)
                end = time.monotonic() + COUNTDOWN_SECONDS
                while time.monotonic() < end:
                    ret, frame = cap.read()
                    if not ret:
                        raise RuntimeError("Webcam read failed.")
                    frame = mirror_frame(frame)
                    image = frame.copy()
                    remaining = int(np.ceil(end - time.monotonic()))
                    draw_chrome(image, action, sign_idx, seq, done_frac, False, big_text=str(remaining))
                    cv2.imshow(WINDOW, image)
                    if cv2.waitKey(10) & 0xFF == ord("q"):
                        stop = True
                        break
                if stop:
                    break

                frames = []
                for frame_num in range(sequence_length):
                    ret, frame = cap.read()
                    if not ret:
                        raise RuntimeError("Webcam read failed.")
                    frame = mirror_frame(frame)
                    image, results = mediapipe_detection(frame, tracker)
                    draw_styled_landmarks(image, results)
                    frames.append(extractk(results))
                    hands_ok = results.left_hand is not None or results.right_hand is not None
                    in_seq = (frame_num + 1) / sequence_length
                    progress = (sign_idx * no_sequences + seq + in_seq) / total
                    draw_chrome(image, action, sign_idx, seq, progress, hands_ok)
                    cv2.imshow(WINDOW, image)
                    if cv2.waitKey(10) & 0xFF == ord("q"):
                        stop = True
                        break

                # A sequence interrupted by Q is discarded.
                if len(frames) == sequence_length:
                    data = np.stack(frames)
                    _db_call(f"Saving '{action}' video {seq + 1}", partial(save_sequence, str(action), seq, data))
                    q = sequence_quality(data)
                    log.info("  '%s' video %d: %s", action, seq + 1, describe(q, MIN_HAND_RATE))
                    saved += 1
                if stop:
                    break

    status = "Stopped by user" if stop else "Finished"
    log.info("%s: saved %d of %d sequences.", status, saved, total)


if __name__ == "__main__":
    main()
