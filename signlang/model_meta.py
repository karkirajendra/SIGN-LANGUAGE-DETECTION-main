"""Metadata saved next to each trained model, so a model is never used with the wrong settings.

Stored as <model>.json: sign order, sequence length, feature size, and the landmark settings
used for training. Loading checks these against the current config and fails with a clear message.
"""

import json
import os

from signlang.config import (
    NORMALIZE_LANDMARKS,
    NUM_FEATURES,
    USE_FACE_LANDMARKS,
    load_signs,
    sequence_length,
)

FORMAT_VERSION = 1


def meta_path(model_path):
    return model_path + ".json"


def current_settings():
    return {
        "format_version": FORMAT_VERSION,
        "signs": load_signs(),
        "sequence_length": int(sequence_length),
        "num_features": int(NUM_FEATURES),
        "use_face_landmarks": bool(USE_FACE_LANDMARKS),
        "normalize_landmarks": bool(NORMALIZE_LANDMARKS),
    }


def write_meta(model_path):
    with open(meta_path(model_path), "w", encoding="utf-8") as f:
        json.dump(current_settings(), f, indent=2)


def check_meta(model_path):
    """Raise ValueError if the saved model was trained with different settings."""
    path = meta_path(model_path)
    if not os.path.exists(path):
        raise ValueError(
            f"No settings file found for {model_path}. Models trained before the normalization update "
            "must be retrained: run `signlang collect` (or re-collect), then `signlang train`."
        )
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    now = current_settings()
    problems = [f"{key}: model={saved.get(key)!r}, config={now[key]!r}" for key in now if saved.get(key) != now[key]]
    if problems:
        raise ValueError(
            "The saved model does not match the current settings (" + "; ".join(problems) + "). "
            "Change the settings to match the model, or retrain with the current ones."
        )


def require_model(model_path):
    """Raise a clear error if there is no trained model yet, before TensorFlow tries to open it."""
    if not os.path.exists(model_path):
        raise ValueError(
            f"No trained model found at {model_path}. Train one first: run `signlang train` "
            "(it needs collected data: run `signlang collect` first)."
        )
