"""Run folders and file logging shared by the scripts."""

import logging
import os
from datetime import datetime

from signlang.config import LOGS_DIR, RUNS_DIR

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(name, log_file=None):
    """Log to the console and to a file (logs/<name>.log, or log_file if given)."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    path = log_file or os.path.join(LOGS_DIR, f"{name}.log")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):  # avoid duplicate handlers when called twice
        root.removeHandler(handler)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(message)s"))
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)
    root.addHandler(file_handler)
    return path


def new_run_dir(prefix=""):
    """Create and return runs/<prefix><YYYYMMDD-HHMMSS>/ for one run (training, or prefix='cv-')."""
    run_id = prefix + datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(RUNS_DIR, run_id)
    os.makedirs(path, exist_ok=True)
    return path
