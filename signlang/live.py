"""Real-time recognition pipeline.

Three stages run concurrently:
  * camera thread   - keeps reading the newest frame, so the camera never waits for processing
  * main thread     - MediaPipe tracking (must run in frame order) and drawing
  * predictor thread- runs the LSTM on the newest 30-frame window; stale windows are dropped

Use sync=True for the simple single-thread loop (used as the benchmark baseline).
"""

import threading
import time
from collections import deque

import numpy as np
import tensorflow as tf

from signlang.config import SMOOTHING_WINDOW, sequence_length
from signlang.mediapipe_utils import draw_styled_landmarks, extractk, mediapipe_detection, mirror_frame


def compile_predictor(model):
    """Wrap the model in tf.function. Plain eager calls are about 40x slower for this LSTM (193 ms vs 5 ms)."""
    return tf.function(lambda batch: model(batch, training=False), reduce_retracing=True)


class CaptureThread(threading.Thread):
    """Reads frames as fast as the camera delivers them and keeps only the newest."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self._cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()
        self.failed = False

    def run(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                self.failed = True
                break
            with self._lock:
                self._frame = frame
                self._seq += 1

    def latest(self, after_seq):
        """Return (frame, seq) if a frame newer than after_seq exists, else (None, after_seq)."""
        with self._lock:
            if self._seq > after_seq:
                return self._frame, self._seq
        return None, after_seq

    def stop(self):
        self._stop.set()


class PredictorThread(threading.Thread):
    """Runs the model on the most recent submitted window."""

    def __init__(self, model):
        super().__init__(daemon=True)
        self._model = compile_predictor(model)
        self._cond = threading.Condition()
        self._window = None
        self._stop = False
        self.probs = None
        self.count = 0

    def submit(self, window):
        with self._cond:
            self._window = window  # replaces any unprocessed window
            self._cond.notify()

    def run(self):
        while True:
            with self._cond:
                while self._window is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                window, self._window = self._window, None
            probs = self._model(window).numpy()[0]
            with self._cond:
                self.probs = probs
                self.count += 1

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify()


class Recognizer:
    """Turns frames into annotated images, a sentence and prediction probabilities."""

    def __init__(self, model, tracker, signs, threshold, max_sentence=5, sync=True):
        # sync=True runs the (compiled, ~5 ms) prediction inline. On a 4-core CPU this measured
        # faster than sync=False, where the predictor thread competes with MediaPipe for cores.
        self.model = compile_predictor(model)
        self.tracker = tracker
        self.signs = signs
        self.threshold = threshold
        self.max_sentence = max_sentence
        self.sync = sync
        self.window = deque(maxlen=sequence_length)
        self.recent = deque(maxlen=SMOOTHING_WINDOW)
        self.sentence = []
        self.avg = None
        self._predictor = None if sync else PredictorThread(model)  # compiles its own copy
        self._seen_probs = 0
        self.hands_ok = False
        self.processed = 0
        self.predictions = 0

    def start(self):
        if self._predictor is not None:
            self._predictor.start()

    def stop(self):
        if self._predictor is not None:
            self._predictor.stop()

    def process(self, frame):
        """Process one frame. Returns the annotated image."""
        image, results = mediapipe_detection(frame, self.tracker)
        draw_styled_landmarks(image, results)
        self.hands_ok = results.left_hand is not None or results.right_hand is not None
        self.window.append(extractk(results))
        self.processed += 1

        if len(self.window) == sequence_length:
            x = np.expand_dims(np.array(self.window, dtype=np.float32), axis=0)
            if self.sync:
                probs = self.model(x).numpy()[0]
                self._add_probs(probs)
            else:
                self._predictor.submit(x)
                if self._predictor.count != self._seen_probs and self._predictor.probs is not None:
                    self._seen_probs = self._predictor.count
                    self._add_probs(self._predictor.probs)
        return image

    def _add_probs(self, probs):
        self.predictions += 1
        self.recent.append(probs)
        self.avg = np.mean(self.recent, axis=0)
        best = int(np.argmax(self.avg))
        name = str(self.signs[best])
        if self.avg[best] > self.threshold and (not self.sentence or self.sentence[-1] != name):
            self.sentence.append(name)
        self.sentence = self.sentence[-self.max_sentence :]


def run_benchmark(cap, recognizer, seconds):
    """Run the pipeline for a fixed time and return (camera fps, processed fps, predictions)."""
    capture = CaptureThread(cap)
    capture.start()
    recognizer.start()
    seq, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < seconds:
        frame, seq = capture.latest(seq)
        if frame is None:
            time.sleep(0.001)
            continue
        recognizer.process(mirror_frame(frame))
    elapsed = time.monotonic() - t0
    capture.stop()
    recognizer.stop()
    return seq / elapsed, recognizer.processed / elapsed, recognizer.predictions
