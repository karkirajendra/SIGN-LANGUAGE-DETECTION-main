import os
import numpy as np

# Storage: set DATABASE_URL to store sequences in PostgreSQL/MySQL.
# Leave it empty to use .npy files under DATA_PATH.
#   export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/signs"
DATABASE_URL = os.getenv("DATABASE_URL", "")

# Data paths
DATA_PATH = os.path.join('MP_Data')
MODEL_NAME = 'sign1.keras'
LOG_DIR = os.path.join('Logs')

# Signs to detect (sample only; replace with your own sign names)
signs = np.array(["please", "yes"])

# Data collection parameters
no_sequences = 30
sequence_length = 30

# Features per frame. Pose (33x4) + two hands (21x3 each) = 258.
# Face mesh (468x3 = 1404) is 84% of the old feature vector; enable only if it helps accuracy.
USE_FACE_LANDMARKS = os.getenv("USE_FACE_LANDMARKS", "0") == "1"
NUM_FEATURES = 33 * 4 + 2 * 21 * 3 + (468 * 3 if USE_FACE_LANDMARKS else 0)

# Model training parameters
EPOCHS = 800                  # upper bound; EarlyStopping usually ends sooner
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 40
VALIDATION_SPLIT = 0.1        # taken from the training split
TEST_SIZE = 0.15
RANDOM_STATE = 42

# MediaPipe settings
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
MODEL_COMPLEXITY = 0          # 0 = fastest holistic model

# Real-time detection settings
threshold = 0.8
