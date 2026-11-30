"""Tests for the fixes: model/feature check, checksum verification, retry on database errors,
clear messages for too little data, and the unique sign/sequence constraint.

Run from the project root:  python -m pytest -q tests
"""

import os

import numpy as np
import pytest
from sqlalchemy.exc import IntegrityError

from signlang import mediapipe_utils as mu
from signlang import storage
from signlang.commands import collect as collect_data
from signlang.config import NUM_FEATURES
from signlang.data_utils import create_label_map, load_sequences
from signlang.model_utils import build_model, check_model_input


def test_check_model_input_accepts_match_and_explains_mismatch():
    model = build_model(30, 258, 2)
    check_model_input(model, 30, 258)  # no error
    with pytest.raises(ValueError, match="USE_FACE_LANDMARKS"):
        check_model_input(model, 30, 1662)


def test_tampered_model_download_is_rejected(tmp_path, monkeypatch):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"not a model")
    monkeypatch.setattr(mu, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setitem(mu.MODEL_URLS, "hand_landmarker.task", "file://" + str(bad))
    with pytest.raises(RuntimeError, match="Checksum"):
        mu.ensure_model("hand_landmarker.task")
    assert not os.path.exists(tmp_path / "models" / "hand_landmarker.task")
    assert not os.path.exists(tmp_path / "models" / "hand_landmarker.task.part")


def test_db_call_retries_once_then_succeeds(monkeypatch):
    monkeypatch.setattr(collect_data.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("temporary blip")
        return "ok"

    assert collect_data._db_call("save", flaky) == "ok"
    assert calls["n"] == 2


def test_db_call_exits_with_message_after_second_failure(monkeypatch):
    monkeypatch.setattr(collect_data.time, "sleep", lambda s: None)

    def always_down():
        raise OSError("server down")

    with pytest.raises(SystemExit, match="failed twice"):
        collect_data._db_call("save", always_down)


def test_too_few_sequences_gives_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_URL", "")
    monkeypatch.setattr(storage, "DATA_PATH", str(tmp_path))
    frames = np.zeros((3, NUM_FEATURES), np.float32)
    storage.save_sequence("yes", 0, frames)
    storage.save_sequence("yes", 1, frames)
    signs = np.array(["please", "yes"])
    with pytest.raises(RuntimeError, match="too few for: please"):
        load_sequences(signs, no_sequences=2, sequence_length=3, label_map=create_label_map(signs))


def test_unique_sign_sequence_constraint(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATABASE_URL", f"sqlite:///{tmp_path / 'u.db'}")
    monkeypatch.setattr(storage, "_engine", None)
    seq = np.zeros((30, NUM_FEATURES), np.float32)
    storage.save_sequence("a", 0, seq)
    with pytest.raises(IntegrityError):
        storage.save_sequence("a", 0, seq)
