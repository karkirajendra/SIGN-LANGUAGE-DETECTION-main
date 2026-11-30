"""Measure real-time throughput: single-thread loop versus the threaded pipeline.

Uses a freshly initialised model (speed does not depend on the weights) and the webcam.
Run from the project root:  signlang benchmark [seconds]
"""

import logging
import sys

import cv2
import numpy as np

from signlang.config import NUM_FEATURES, sequence_length, signs, threshold
from signlang.live import Recognizer, run_benchmark
from signlang.mediapipe_utils import create_tracker
from signlang.model_utils import build_model
from signlang.run_utils import setup_logging

log = logging.getLogger("benchmark")


def main():
    setup_logging("benchmark")
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 15
    model = build_model(sequence_length, NUM_FEATURES, len(signs))
    model(np.zeros((1, sequence_length, NUM_FEATURES), "float32"), training=False)  # warm-up

    for label, sync in (("single-thread", True), ("threaded", False)):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise SystemExit("Cannot open webcam (device 0).")
        with create_tracker() as tracker:
            recognizer = Recognizer(model, tracker, signs, threshold, sync=sync)
            cam_fps, proc_fps, predictions = run_benchmark(cap, recognizer, seconds)
        cap.release()
        log.info("%-14s camera %5.1f fps | processed %5.1f fps | predictions %d", label, cam_fps, proc_fps, predictions)


if __name__ == "__main__":
    main()
