import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # project root, so `src` imports work
import cv2
import numpy as np

from src.config import signs, no_sequences, sequence_length
from src.mediapipe_utils import create_holistic, mediapipe_detection, draw_styled_landmarks, extractk
from src.storage import clear_label, save_sequence, using_database

FONT = cv2.FONT_HERSHEY_SIMPLEX


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam (device 0).")

    stop = False  # set by 'q' so the break reaches every loop
    with create_holistic() as holistic:
        for action in signs:
            if stop:
                break
            if using_database():
                clear_label(action)  # replace this sign's old samples
            for sequence in range(no_sequences):
                if stop:
                    break
                frames = []
                for frame_num in range(sequence_length):
                    ret, frame = cap.read()
                    if not ret:
                        raise RuntimeError("Webcam read failed.")
                    image, results = mediapipe_detection(frame, holistic)
                    draw_styled_landmarks(image, results)
                    frames.append(extractk(results))

                    cv2.putText(image, f'Collecting frames for {action} Video Number {sequence}', (15, 12),
                                FONT, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    if frame_num == 0:
                        cv2.putText(image, 'STARTING COLLECTION', (120, 200), FONT, 1, (0, 255, 0), 4, cv2.LINE_AA)
                        cv2.imshow('OpenCV Feed', image)
                        cv2.waitKey(100)
                    else:
                        cv2.imshow('OpenCV Feed', image)

                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        stop = True
                        break

                # Save only complete sequences; a sequence interrupted by 'q' is discarded.
                if len(frames) == sequence_length:
                    save_sequence(action, sequence, np.stack(frames))

    cap.release()
    cv2.destroyAllWindows()
    print("Stopped by user." if stop else "Data collection finished.")


if __name__ == "__main__":
    main()
