"""Data access for the web app (no Streamlit imports here, so it is easy to test)."""

import glob
import json
import math
import os
import re
import shutil

import yaml

from signlang import storage
from signlang.config import CONFIG_FILE, DATA_PATH, MODEL_NAME, RUNS_DIR, TEST_SIZE, VALIDATION_SPLIT

# A sign name becomes a folder name and a database label, so keep it to letters, digits, "_" and "-".
SIGN_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
_SIGNS_LINE = re.compile(r"^(signs:\s*)\[.*?\]", re.MULTILINE)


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


def validate_sign_name(name, existing):
    """Return the cleaned sign name, or raise ValueError with a message for the user."""
    name = (name or "").strip()
    if not SIGN_NAME_PATTERN.match(name):
        raise ValueError("Use 1 to 40 letters, digits, '_' or '-', starting with a letter (no spaces).")
    if name in existing:
        raise ValueError(f"'{name}' is already a sign.")
    return name


def add_sign_to_text(text, name):
    """Return the config text with `name` appended to the single-line `signs: [...]` list.

    Only the list is rewritten, so comments and the rest of the file are kept as they are.
    """
    match = _SIGNS_LINE.search(text)
    if not match:
        raise ValueError("The config file needs a single-line 'signs: [...]' entry to add a sign to.")
    current = yaml.safe_load(match.group(0).split(":", 1)[1].strip())
    updated = [*current, name]
    items = ", ".join(f'"{s}"' for s in updated)
    replacement = f"{match.group(1)}[{items}]"
    return text[: match.start()] + replacement + text[match.end() :]


def add_sign(name, existing):
    """Add a sign to the active config file. The app must be restarted before it takes effect."""
    if os.getenv("SIGNS") is not None:
        raise ValueError("The SIGNS environment variable overrides the config file, so it cannot be changed here.")
    name = validate_sign_name(name, existing)
    with open(CONFIG_FILE, encoding="utf-8") as f:
        text = f.read()
    new_text = add_sign_to_text(text, name)
    tmp = f"{CONFIG_FILE}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(new_text)
    os.replace(tmp, CONFIG_FILE)
    return name


def min_sequences_per_sign(num_signs):
    """Fewest videos per sign that let training's two stratified splits work.

    Mirrors train.py: the test split takes TEST_SIZE of everything, then the validation split takes
    VALIDATION_SPLIT of the rest. Each split must hold at least one video per sign.
    """
    for per_sign in range(1, 500):
        total = num_signs * per_sign
        test = math.ceil(TEST_SIZE * total)
        validation = math.ceil(VALIDATION_SPLIT * (total - test))
        if test >= num_signs and validation >= num_signs:
            return per_sign
    raise ValueError("No workable split for these settings. Check test_size and validation_split.")


def training_status(counts, signs):
    """Per-sign progress toward training, and whether training can run now."""
    needed = min_sequences_per_sign(len(signs))
    have = {s: counts.get(s, 0) for s in signs}
    short = [s for s in signs if have[s] < needed]
    return {"needed": needed, "have": have, "short": short, "ready": not short}


def configured_signs():
    """The sign list in the config file right now (it may differ from the list the app started with)."""
    with open(CONFIG_FILE, encoding="utf-8") as f:
        match = _SIGNS_LINE.search(f.read())
    if not match:
        return None
    return yaml.safe_load(match.group(0).split(":", 1)[1].strip())


def restart_needed(running_signs):
    """True when the config file lists different signs from the ones this server loaded."""
    try:
        configured = configured_signs()
    except OSError:
        return False
    return configured is not None and list(configured) != list(running_signs)


def matrix_matches(matrix, names):
    """True when a saved confusion matrix covers exactly the current signs.

    A run trained before a sign was added has a smaller matrix, which can't be drawn with the current names.
    """
    return len(matrix) == len(names) and all(len(row) == len(names) for row in matrix)


def confusion_rows(matrix, names):
    """Flatten a confusion matrix into rows for a heatmap: actual, predicted, count."""
    rows = []
    for i, actual in enumerate(names):
        for j, predicted in enumerate(names):
            rows.append({"actual": actual, "predicted": predicted, "count": int(matrix[i][j])})
    return rows
