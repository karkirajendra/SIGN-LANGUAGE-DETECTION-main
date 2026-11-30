"""Import recorded videos as training data for one sign.

Run from the project root:
    signlang import --sign hello clip1.mp4 clip2.mp4

Each video is cut into consecutive clips of sequence_length frames. A clip is saved as one training
video when hands are visible in enough of its frames (min_hand_rate); the others are skipped and logged.
Frames are mirrored when mirror_camera is on, so record with the same setup you use for live recognition.
"""

import argparse
import logging
import sys

import cv2
import numpy as np

from signlang.config import MIN_HAND_RATE, NUM_FEATURES, sequence_length, signs
from signlang.mediapipe_utils import create_tracker, extractk, mediapipe_detection, mirror_frame
from signlang.quality import describe, sequence_quality
from signlang.run_utils import setup_logging
from signlang.storage import count_sequences, save_sequence

log = logging.getLogger("import")


def split_windows(features, length):
    """Cut a (frames, features) array into consecutive, non-overlapping windows of `length` frames."""
    count = len(features) // length
    return [features[i * length : (i + 1) * length] for i in range(count)]


def video_features(path):
    """Run the tracker over every frame of a video and return the (frames, features) array."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    rows = []
    try:
        with create_tracker() as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                _, results = mediapipe_detection(mirror_frame(frame), tracker)
                rows.append(extractk(results))
    finally:
        cap.release()
    if not rows:
        return np.zeros((0, NUM_FEATURES), dtype=np.float32)
    return np.array(rows, dtype=np.float32)


def main():
    setup_logging("import")
    parser = argparse.ArgumentParser(prog="signlang import", description="Import recorded videos as training data.")
    parser.add_argument("--sign", required=True, choices=[str(s) for s in signs], help="the sign shown in the videos")
    parser.add_argument("videos", nargs="+", help="video files (any format OpenCV can read)")
    parser.add_argument("--min-hand-rate", type=float, default=MIN_HAND_RATE, help="skip clips with fewer hand frames")
    args = parser.parse_args(sys.argv[1:])

    next_no = count_sequences().get(args.sign, 0)
    saved = skipped = 0
    for path in args.videos:
        log.info("Reading %s", path)
        features = video_features(path)
        windows = split_windows(features, sequence_length)
        log.info("  %d frames -> %d clip(s) of %d frames", len(features), len(windows), sequence_length)
        for window in windows:
            quality = sequence_quality(window)
            if quality["hand_rate"] < args.min_hand_rate:
                skipped += 1
                log.info("  skipped clip: %s", describe(quality, args.min_hand_rate))
                continue
            save_sequence(args.sign, next_no, window)
            next_no += 1
            saved += 1
            log.info("  saved video %d for '%s': %s", next_no, args.sign, describe(quality, args.min_hand_rate))
    log.info("Imported %d video(s) for '%s'; skipped %d low-quality clip(s).", saved, args.sign, skipped)


if __name__ == "__main__":
    main()
