"""Data access for the web app (no Streamlit imports here, so it is easy to test)."""

import glob
import json
import os
import shutil

from signlang import storage
from signlang.config import DATA_PATH, MODEL_NAME, RUNS_DIR


def list_runs():
    """Training runs, newest first, read from runs/*/metrics.json."""
    runs = []
    for path in glob.glob(os.path.join(RUNS_DIR, "*", "metrics.json")):
        with open(path, encoding="utf-8") as f:
            metrics = json.load(f)
        metrics["folder"] = os.path.dirname(path)
        runs.append(metrics)
    return sorted(runs, key=lambda m: m["run"], reverse=True)


def active_model_info():
    """Whether an active model exists, and whether a metadata file accompanies it."""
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
