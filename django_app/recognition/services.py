"""Bridge between the Django views and the signlang package.

Everything the Streamlit app does (data, runs, recording, live recognition, jobs) goes through here,
so the views stay thin and the logic can be tested without a browser.
"""

import base64
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings as django_settings
from django.db import connection
from django.utils import timezone

from signlang import storage
from signlang.config import (
    ARCHITECTURE,
    CV_FOLDS,
    DATA_PATH,
    MIN_HAND_RATE,
    MIRROR_CAMERA,
    MODEL_NAME,
    NORMALIZE_LANDMARKS,
    NUM_FEATURES,
    PROJECT_ROOT,
    SWAP_HAND_LABELS,
    USE_FACE_LANDMARKS,
    load_signs,
    no_sequences,
    sequence_length,
    threshold,
)
from signlang.data_utils import _resample
from signlang.model_meta import check_meta, require_model
from signlang.model_utils import check_model_input
from signlang.quality import describe, sequence_quality
from signlang.webapp.data import (
    active_model_info,
    delete_sign_samples,
    list_cv_results,
    list_runs,
    min_sequences_per_sign,
    training_status,
)
from signlang.webapp.data import add_sign as add_sign_to_config

JOBS_DIR = Path(django_settings.BASE_DIR) / "jobs"


def sign_names():
    """The current sign list, read from the config file on each call (so new signs appear at once)."""
    return load_signs()


MAX_PHOTO_BYTES = 10 * 1024 * 1024

# One face model shared by all requests. MediaPipe's landmarker is not safe to call from several threads at once.
_face_lock = threading.Lock()
_face_cache = {}


def training_readiness():
    """Per-sign video counts and whether training can run now."""
    status = training_status(storage.count_sequences(), sign_names())
    status["rows"] = [
        {"sign": s, "videos": status["have"][s], "short": max(0, status["needed"] - status["have"][s])}
        for s in sign_names()
    ]
    return status


def min_videos_after_adding_sign():
    """Videos per sign needed once one more sign has been added."""
    return min_sequences_per_sign(len(sign_names()) + 1)


def add_sign(name):
    """Add a sign to the config file. The sign is usable at once: the web apps read the config again."""
    return add_sign_to_config(name, sign_names())


def golden_ratio_for_photo(blob):
    """Analyze an uploaded photo. Returns template data, or raises ValueError with a message for the user."""
    from signlang.golden_ratio import PHI, analyze_image, create_face_landmarker

    if len(blob) > MAX_PHOTO_BYTES:
        raise ValueError("The photo is larger than 10 MB. Try a smaller image.")
    image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this image. Try a JPG or PNG file.")
    with _face_lock:
        if "model" not in _face_cache:
            _face_cache["model"] = create_face_landmarker()
        result = analyze_image(image, _face_cache["model"])
    if result is None:
        raise ValueError("No face found. Try a clearer, well-lit photo with the face looking at the camera.")

    ok, jpeg = cv2.imencode(".jpg", image)
    level = "ok" if result.score >= 70 else "warn" if result.score >= 40 else "bad"
    return {
        "score": result.score,
        "category": result.category,
        "level": level,
        "warnings": result.warnings,
        "phi": round(PHI, 2),
        "measures": [
            {"name": m.name, "value": round(m.value, 2), "closeness": round(m.closeness * 100)} for m in result.measures
        ],
        "photo": "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("ascii") if ok else None,
    }


# ---------------------------------------------------------------- data and results


def sign_counts():
    counts = storage.count_sequences()
    return [{"sign": s, "count": counts.get(s, 0), "target": no_sequences} for s in sign_names()]


def total_sequences():
    return sum(storage.count_sequences().values())


def model_status():
    info = active_model_info()
    return {"ready": info["exists"] and info["has_meta"], "path": os.path.relpath(MODEL_NAME, PROJECT_ROOT)}


def training_runs():
    return list_runs()


def cv_runs():
    return list_cv_results()


def delete_sign(sign):
    if sign not in sign_names():
        raise ValueError(f"Unknown sign: {sign}")
    delete_sign_samples(sign)


def config_rows():
    return [
        ("Signs", ", ".join(sign_names())),
        ("Videos per sign", no_sequences),
        ("Frames per video", sequence_length),
        ("Features per frame", NUM_FEATURES),
        ("Architecture", ARCHITECTURE),
        ("Face landmarks", "on" if USE_FACE_LANDMARKS else "off"),
        ("Normalised coordinates", "on" if NORMALIZE_LANDMARKS else "off"),
        ("Mirror camera", "on" if MIRROR_CAMERA else "off"),
        ("Swap hand labels", "on" if SWAP_HAND_LABELS else "off"),
        ("Minimum hand visibility", f"{MIN_HAND_RATE:.0%}"),
        ("Prediction threshold", f"{threshold:.2f}"),
        ("Cross-validation folds", CV_FOLDS),
        ("Data folder", os.path.relpath(DATA_PATH, PROJECT_ROOT)),
        ("Active model", os.path.relpath(MODEL_NAME, PROJECT_ROOT)),
        ("Storage", "database" if storage.using_database() else "files"),
    ]


# ---------------------------------------------------------------- recording from the browser


def _tracker():
    from signlang.mediapipe_utils import create_tracker

    return create_tracker()


def features_from_jpegs(blobs):
    """Turn a list of JPEG frames (bytes) into a (frames, features) array, as the webcam path does."""
    from signlang.mediapipe_utils import extractk, mediapipe_detection, mirror_frame

    rows = []
    with _tracker() as tracker:
        for blob in blobs:
            frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            _, results = mediapipe_detection(mirror_frame(frame), tracker)
            rows.append(extractk(results))
    if not rows:
        return np.zeros((0, NUM_FEATURES), dtype=np.float32)
    return np.array(rows, dtype=np.float32)


def save_recording(sign, features):
    """Save one recorded sign. The recording is stretched to sequence_length frames and checked for hands.

    Returns a dict with 'saved', 'message' and the quality numbers. Low-quality recordings are not saved.
    """
    if sign not in sign_names():
        raise ValueError(f"Unknown sign: {sign}")
    features = np.asarray(features, dtype=np.float32)
    if len(features) < 2:
        return {"saved": False, "message": "The recording was too short. Try again and sign for longer."}
    if len(features) != sequence_length:
        features = _resample(features, sequence_length)
    quality = sequence_quality(features)
    if quality["hand_rate"] < MIN_HAND_RATE:
        return {
            "saved": False,
            "message": "Not saved: " + describe(quality, MIN_HAND_RATE),
            "quality": quality,
        }
    number = storage.count_sequences().get(sign, 0)
    storage.save_sequence(sign, number, features)
    return {
        "saved": True,
        "message": f"Saved video {number + 1} for '{sign}'. " + describe(quality, MIN_HAND_RATE),
        "quality": quality,
        "total": number + 1,
    }


# ---------------------------------------------------------------- live recognition


_model_cache = {"key": None, "model": None}
_model_lock = threading.Lock()


def load_active_model():
    """Load the active model once; reload it if the file changes."""
    from tensorflow.keras.models import load_model

    require_model(MODEL_NAME)
    key = os.path.getmtime(MODEL_NAME)
    with _model_lock:
        if _model_cache["key"] != key:
            model = load_model(MODEL_NAME)
            check_model_input(model, sequence_length, NUM_FEATURES)
            check_meta(MODEL_NAME)
            _model_cache.update(key=key, model=model)
        return _model_cache["model"]


class LiveSession:
    """One browser's live recognition: its own tracker and recent-frame window."""

    def __init__(self, model):
        from signlang.live import Recognizer

        self.tracker = _tracker()
        self.recognizer = Recognizer(model, self.tracker, sign_names(), threshold)
        self.lock = threading.Lock()
        self.last_used = time.monotonic()

    def process(self, blob):
        from signlang.mediapipe_utils import mirror_frame

        frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return self.state()
        with self.lock:
            self.last_used = time.monotonic()
            self.recognizer.process(mirror_frame(frame))
            return self.state()

    def state(self):
        rec = self.recognizer
        return {
            "sentence": list(rec.sentence),
            "signs": sign_names(),
            "probabilities": None if rec.avg is None else [float(p) for p in rec.avg],
            "hands": bool(rec.hands_ok),
        }

    def close(self):
        self.tracker.close()


_sessions = {}
_sessions_lock = threading.Lock()
SESSION_IDLE_SECONDS = 120


def live_session(key):
    """Return the live session for this browser, creating it on first use and dropping idle ones."""
    model = load_active_model()
    with _sessions_lock:
        now = time.monotonic()
        for other_key, session in list(_sessions.items()):
            if now - session.last_used > SESSION_IDLE_SECONDS:
                session.close()
                del _sessions[other_key]
        if key not in _sessions:
            _sessions[key] = LiveSession(model)
        return _sessions[key]


def end_live_session(key):
    with _sessions_lock:
        session = _sessions.pop(key, None)
    if session is not None:
        session.close()


# ---------------------------------------------------------------- background jobs


def running_job():
    from recognition.models import Job

    return Job.objects.filter(status="running").first()


def start_job(kind, args, user=None):
    """Start a signlang command in the background. Only one job runs at a time."""
    from recognition.models import Job

    if running_job() is not None:
        raise RuntimeError("Another job is still running. Wait for it to finish, then start this one.")
    JOBS_DIR.mkdir(exist_ok=True)
    job = Job.objects.create(kind=kind, command="signlang " + " ".join(args), requested_by=user)
    job.log_path = str(JOBS_DIR / f"job-{job.pk}.log")
    job.save(update_fields=["log_path"])
    threading.Thread(target=_run_job, args=(job.pk, args), daemon=True).start()
    return job


def _run_job(job_id, args):
    from recognition.models import Job

    job = Job.objects.get(pk=job_id)
    try:
        with open(job.log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "signlang", *args],
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
            )
            code = proc.wait()
        job.status = "finished" if code == 0 else "failed"
        job.exit_code = code
    except Exception as err:  # keep the job record honest if something goes wrong before the command runs
        with open(job.log_path, "a", encoding="utf-8") as log:
            log.write(f"\nCould not run the command: {err}\n")
        job.status = "failed"
        job.exit_code = -1
    job.finished_at = timezone.now()
    job.save()
    connection.close()


def read_log(job, lines=200):
    try:
        with open(job.log_path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except FileNotFoundError:
        return ""


# ---------------------------------------------------------------- recording review


def _checked_sign(sign):
    if sign not in sign_names():
        raise ValueError(f"Unknown sign: {sign}")
    return sign


def sign_recordings(sign):
    """One row per stored recording of a sign, with how well the hands and pose were seen."""
    from signlang.quality import sequence_quality

    rows = []
    for number in storage.list_sequences(_checked_sign(sign)):
        quality = sequence_quality(storage.load_sequence(sign, number))
        rows.append(
            {
                "number": number,
                "frames": quality["frames"],
                "hands": round(quality["hand_rate"] * 100),
                "pose": round(quality["pose_rate"] * 100),
                "low_hands": quality["hand_rate"] < MIN_HAND_RATE,
            }
        )
    return rows


def recording_frame_png(sign, number, frame_no):
    """PNG picture of one frame of one recording. frame_no is 0-based. Raises IndexError if out of range."""
    from signlang.review import render_frame, sequence_bounds

    data = storage.load_sequence(_checked_sign(sign), number)
    if not 0 <= frame_no < len(data):
        raise IndexError("Frame number out of range.")
    picture = render_frame(data[frame_no], sequence_bounds(data))
    ok, buf = cv2.imencode(".png", picture)
    if not ok:
        raise ValueError("Could not draw this frame.")
    return buf.tobytes()


def delete_recording(sign, number):
    """Delete one recording. Other recordings of the sign are renumbered so training still sees them."""
    storage.delete_sequence(_checked_sign(sign), number)
