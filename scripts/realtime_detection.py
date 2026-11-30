import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # project root, so `src` imports work
import cv2
import numpy as np
from tensorflow.keras.models import load_model

from src.config import signs, sequence_length, threshold, MODEL_NAME
from src.mediapipe_utils import create_holistic, mediapipe_detection, draw_styled_landmarks, extractk
from src.visualization import prob_viz

COLORS = [(245, 117, 16), (117, 245, 16), (16, 117, 245)]


def main():
    model = load_model(MODEL_NAME)
    sequence, sentence = [], []

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam (device 0).")

    with create_holistic() as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            image, results = mediapipe_detection(frame, holistic)
            draw_styled_landmarks(image, results)

            sequence.append(extractk(results))
            sequence = sequence[-sequence_length:]

            if len(sequence) == sequence_length:
                x = np.expand_dims(np.array(sequence, dtype=np.float32), axis=0)
                res = model(x, training=False).numpy()[0]  # direct call is faster than predict() per frame
                best = int(np.argmax(res))

                if res[best] > threshold and (not sentence or signs[best] != sentence[-1]):
                    sentence.append(str(signs[best]))
                sentence = sentence[-5:]

                image = prob_viz(res, signs, image, COLORS)

            cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
            cv2.putText(image, ' '.join(sentence), (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow('OpenCV Feed', image)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
