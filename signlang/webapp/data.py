"""Data access for the web app (no Streamlit imports here, so it is easy to test)."""

import glob
import json
import os
import shutil

from signlang import storage
from signlang.config import DATA_PATH, MODEL_NAME, RUNS_DIR


def _load_json_files(pattern):
    items = []
    for path in glob.glob(os.path.join(RUNS_DIR, pattern)):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data["folder"] = os.path.dirname(path)
        items.append(data)
    return sorted(items, key=lambda d: d["run"], reverse=True)


def list_runs():
    """Training runs, newest first (runs/<timestamp>/metrics.json)."""
    return _load_json_files(os.path.join("*", "metrics.json"))


def list_cv_results():
    """Cross-validation results, newest first (runs/cv-<timestamp>/cv.json)."""
    return _load_json_files(os.path.join("cv-*", "cv.json"))


def active_model_info():
    """Whether an active model exists, and whether its settings file accompanies it."""
    return {
        "path": MODEL_NAME,
        "exists": os.path.exists(MODEL_NAME),
        "has_meta": os.path.exists(MODEL_NAME + ".json"),
    }


def delete_sign_samples(label):
    """Delete all stored samples for one sign. Database rows, or files under DATA_PATH only."""
    if storage.using_database():
        storage.clear_label(label)
        return
    target = os.path.abspath(os.path.join(DATA_PATH, label))
    root = os.path.abspath(DATA_PATH)
    if os.path.commonpath([target, root]) != root:
        raise ValueError("Refusing to delete outside the data folder.")
    if os.path.isdir(target):
        shutil.rmtree(target)


def confusion_rows(matrix, names):
    """Flatten a confusion matrix into rows for a heatmap: actual, predicted, count."""
    rows = []
    for i, actual in enumerate(names):
        for j, predicted in enumerate(names):
            rows.append({"actual": actual, "predicted": predicted, "count": int(matrix[i][j])})
    return rows
