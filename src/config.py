import os
import numpy as np

# Project root (absolute paths below work no matter which folder you run from)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Storage: set DATABASE_URL to store sequences in PostgreSQL/MySQL.
# Leave it empty to use .npy files under DATA_PATH.
#   export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/signs"
DATABASE_URL = os.getenv("DATABASE_URL", "")

# Data and output paths
DATA_PATH = os.path.join(PROJECT_ROOT, "MP_Data")
MODEL_NAME = os.path.join(PROJECT_ROOT, "sign1.keras")
LOG_DIR = os.path.join(PROJECT_ROOT, "Logs")

# MediaPipe Tasks model files (downloaded automatically on first run)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_URLS = {
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
# SHA-256 of the files above, checked after every download. Update only when you intentionally change a model.
MODEL_SHA256 = {
    "pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}

# Signs to detect (sample only; replace with your own sign names)
signs = np.array(["please", "yes"])

# Data collection parameters
no_sequences = 30
sequence_length = 30
COUNTDOWN_SECONDS = 3         # pause before each recorded sequence

# Features per frame. Pose (33x4) + two hands (21x3 each) = 258.
# Face mesh (468x3 = 1404) is most of the feature vector; enable only if it helps accuracy.
USE_FACE_LANDMARKS = os.getenv("USE_FACE_LANDMARKS", "0") == "1"
NUM_FEATURES = 33 * 4 + 2 * 21 * 3 + (468 * 3 if USE_FACE_LANDMARKS else 0)

# Model training parameters
EPOCHS = 800                  # upper bound; EarlyStopping usually ends sooner
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 40
VALIDATION_SPLIT = 0.1        # fraction of the training data used for validation
TEST_SIZE = 0.15
RANDOM_STATE = 42
CV_FOLDS = 5                  # used by scripts/cross_validate.py

# Data augmentation (applied to the training split only)
AUGMENT_COPIES = 2            # extra augmented copies per training sequence
AUGMENT_NOISE = 0.01          # std of Gaussian jitter on non-zero landmark values
AUGMENT_SCALE = 0.05          # random scale factor in [1 - x, 1 + x]

# MediaPipe settings
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Camera view and hand labels
# Mirror the webcam image so the signer sees themselves like a mirror (default on).
MIRROR_CAMERA = os.getenv("MIRROR_CAMERA", "1") == "1"
# Set to 1 if scripts/check_hands shows the detector's Left/Right labels are reversed.
SWAP_HAND_LABELS = os.getenv("SWAP_HAND_LABELS", "0") == "1"

# Real-time detection settings
threshold = 0.8               # minimum smoothed confidence to accept a sign
SMOOTHING_WINDOW = 5          # average the last N predictions to reduce flicker
