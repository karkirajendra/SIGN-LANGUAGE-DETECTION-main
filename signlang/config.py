"""Settings, loaded from configs/default.yaml (or the file named by SIGNLANG_CONFIG).

Each setting can be overridden with an environment variable of the same name in upper case.
The module exposes the same upper/lower-case constant names the rest of the package uses.
"""

import os

import numpy as np
import yaml

# Project root: the folder that contains the `signlang` package and `configs/`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_FILE = os.path.join(PROJECT_ROOT, "configs", "default.yaml")
# SIGNLANG_CONFIG may point to a partial file; anything it doesn't set comes from the defaults.
CONFIG_FILE = os.getenv("SIGNLANG_CONFIG", DEFAULT_CONFIG_FILE)


def _load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_file = _load_yaml(DEFAULT_CONFIG_FILE)
if os.path.abspath(CONFIG_FILE) != os.path.abspath(DEFAULT_CONFIG_FILE):
    _file.update(_load_yaml(CONFIG_FILE))


def _bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _setting(key, cast=lambda v: v):
    """Environment variable (upper case) wins over the YAML file."""
    env = os.getenv(key.upper())
    raw = env if env is not None else _file.get(key)
    if raw is None:
        raise ValueError(f"Setting '{key}' is missing. Add it to {DEFAULT_CONFIG_FILE} (see that file for the list).")
    return cast(raw)


# Storage: DATABASE_URL is read from the environment only (it contains credentials).
#   export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/signs"
DATABASE_URL = os.getenv("DATABASE_URL", "")

# Data and output paths


def _project_path(value):
    """Relative paths are taken from the project root; absolute paths are used as they are."""
    return value if os.path.isabs(value) else os.path.join(PROJECT_ROOT, value)


# One folder of recorded data and one model file per language or sign set (see configs/).
DATA_PATH = _project_path(_setting("data_path", str))
MODEL_NAME = _project_path(_setting("model_path", str))  # active model used by live and evaluate
LOG_DIR = os.path.join(PROJECT_ROOT, "Logs")  # TensorBoard logs
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")  # text logs, one file per command
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")  # one folder per training run

# MediaPipe Tasks model files (downloaded automatically on first run)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_URLS = {
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
# SHA-256 of the files above, checked after every download.
MODEL_SHA256 = {
    "pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}

# Signs and data collection
_sign_names = _setting("signs", list)
if not all(isinstance(s, str) for s in _sign_names):
    raise ValueError(
        f"Sign names must be text, but the settings file gave {_sign_names!r}. "
        'Quote them in YAML, e.g. signs: ["please", "yes"]. Unquoted yes/no/on/off become booleans.'
    )
signs = np.array(_sign_names)


def load_signs():
    """The sign list as the config file says it is now, read fresh on each call.

    The web apps use this so a sign added to the config shows up without a restart. The SIGNS
    environment variable, if set, still wins, and then the list is the one loaded at startup.
    """
    if os.getenv("SIGNS") is not None:
        return [str(s) for s in signs]
    data = _load_yaml(DEFAULT_CONFIG_FILE)
    if os.path.abspath(CONFIG_FILE) != os.path.abspath(DEFAULT_CONFIG_FILE):
        data.update(_load_yaml(CONFIG_FILE))
    names = data.get("signs")
    if not isinstance(names, list) or not all(isinstance(s, str) for s in names):
        raise ValueError(
            f"The 'signs' setting must be a list of text names, but the settings file gave {names!r}. "
            'Quote them in YAML, e.g. signs: ["please", "yes"].'
        )
    return list(names)


no_sequences = _setting("no_sequences", int)
sequence_length = _setting("sequence_length", int)
COUNTDOWN_SECONDS = _setting("countdown_seconds", float)
MIN_HAND_RATE = _setting("min_hand_rate", float)
# Precision for stored sequences: float16 halves the storage; training uses float32 either way.
STORAGE_DTYPE = _setting("storage_dtype", str)

# Features
USE_FACE_LANDMARKS = _setting("use_face_landmarks", _bool)
NORMALIZE_LANDMARKS = _setting("normalize_landmarks", _bool)
NUM_FEATURES = 33 * 4 + 2 * 21 * 3 + (468 * 3 if USE_FACE_LANDMARKS else 0)

# Training
ARCHITECTURE = _setting("architecture", str)
EPOCHS = _setting("epochs", int)
BATCH_SIZE = _setting("batch_size", int)
EARLY_STOPPING_PATIENCE = _setting("early_stopping_patience", int)
VALIDATION_SPLIT = _setting("validation_split", float)
TEST_SIZE = _setting("test_size", float)
RANDOM_STATE = _setting("random_state", int)
CV_FOLDS = _setting("cv_folds", int)

# Augmentation
AUGMENT_COPIES = _setting("augment_copies", int)
AUGMENT_NOISE = _setting("augment_noise", float)
AUGMENT_SCALE = _setting("augment_scale", float)

# MediaPipe
MIN_DETECTION_CONFIDENCE = _setting("min_detection_confidence", float)
MIN_TRACKING_CONFIDENCE = _setting("min_tracking_confidence", float)

# Camera and hand labels
MIRROR_CAMERA = _setting("mirror_camera", _bool)
# With the mirrored view the detector reports left and right the opposite way, so the default
# (null in the file) swaps labels whenever mirroring is on.
_swap = _file.get("swap_hand_labels")
SWAP_HAND_LABELS = _bool(os.getenv("SWAP_HAND_LABELS", _swap if _swap is not None else MIRROR_CAMERA))

# Real-time prediction
threshold = _setting("threshold", float)
SMOOTHING_WINDOW = _setting("smoothing_window", int)
