"""Tests for adding a sign from the web app. Works on a temporary config file: the real config is not changed.

Run from the project root:  python -m pytest -q tests/test_add_sign.py
"""

import pytest
import yaml

from signlang.webapp import data

CONFIG_TEXT = """# Default settings.
signs: ["please", "yes"]   # quote names: unquoted yes/no/on/off become booleans
no_sequences: 30
"""


def test_add_sign_to_text_appends_and_keeps_comments():
    new = data.add_sign_to_text(CONFIG_TEXT, "thanks")
    assert yaml.safe_load(new)["signs"] == ["please", "yes", "thanks"]
    assert "# quote names" in new
    assert "no_sequences: 30" in new


def test_add_sign_to_text_needs_signs_line():
    with pytest.raises(ValueError, match="signs"):
        data.add_sign_to_text("no_sequences: 30\n", "thanks")


@pytest.mark.parametrize("name", ["", "   ", "two words", "9lives", "bad!name", "x" * 41])
def test_invalid_names_rejected(name):
    with pytest.raises(ValueError):
        data.validate_sign_name(name, ["please", "yes"])


def test_duplicate_name_rejected():
    with pytest.raises(ValueError, match="already"):
        data.validate_sign_name("yes", ["please", "yes"])


def test_valid_name_is_stripped_and_accepted():
    assert data.validate_sign_name("  thank_you-2 ", ["please"]) == "thank_you-2"


def test_add_sign_writes_file(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG_TEXT, encoding="utf-8")
    monkeypatch.setattr(data, "CONFIG_FILE", str(config))
    monkeypatch.delenv("SIGNS", raising=False)

    added = data.add_sign("  hello ", ["please", "yes"])

    assert added == "hello"
    assert yaml.safe_load(config.read_text(encoding="utf-8"))["signs"] == ["please", "yes", "hello"]


def test_add_sign_refuses_when_env_overrides(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG_TEXT, encoding="utf-8")
    monkeypatch.setattr(data, "CONFIG_FILE", str(config))
    monkeypatch.setenv("SIGNS", '["a"]')

    with pytest.raises(ValueError, match="SIGNS"):
        data.add_sign("hello", ["please", "yes"])
    assert config.read_text(encoding="utf-8") == CONFIG_TEXT


def test_matrix_matches_only_current_signs():
    assert data.matrix_matches([[1, 0], [0, 1]], ["please", "yes"])
    assert not data.matrix_matches([[1, 0], [0, 1]], ["please", "yes", "thanks"])
    assert not data.matrix_matches([[1, 0, 0], [0, 1, 0]], ["please", "yes"])


def test_min_sequences_per_sign_matches_split_rules():
    # 3 signs need 9 videos each: 27 total -> test 5, validation 3 (both >= 3).
    assert data.min_sequences_per_sign(3) == 9
    assert data.min_sequences_per_sign(2) == 7
    # One video fewer per sign (8 each, 24 total) leaves only 2 validation videos for 3 signs.
    assert data.training_status({"a": 8, "b": 8, "c": 8}, ["a", "b", "c"])["ready"] is False


def test_training_status_lists_short_signs():
    status = data.training_status({"please": 11, "yes": 5, "thanks": 5}, ["please", "yes", "thanks"])
    assert status["needed"] == 9
    assert status["ready"] is False
    assert status["short"] == ["yes", "thanks"]
    ready = data.training_status({"please": 9, "yes": 9, "thanks": 9}, ["please", "yes", "thanks"])
    assert ready["ready"] is True


def test_load_signs_sees_a_new_sign_without_restart(tmp_path, monkeypatch):
    import signlang.config as config

    path = tmp_path / "config.yaml"
    path.write_text(CONFIG_TEXT, encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_FILE", str(path))
    monkeypatch.setattr(data, "CONFIG_FILE", str(path))  # add_sign uses its own copy of this name
    monkeypatch.delenv("SIGNS", raising=False)
    assert config.load_signs() == ["please", "yes"]
    data.add_sign("thanks", ["please", "yes"])  # writes to the same file
    assert config.load_signs() == ["please", "yes", "thanks"]


def test_small_test_set_is_flagged():
    small = {"sequences_per_sign": {"please": 11, "yes": 5}}  # 16 videos -> about 3 in the test set
    assert "rough guide" in data.small_test_warning(small)
    large = {"sequences_per_sign": {"please": 100, "yes": 100}}  # 30 test videos
    assert data.small_test_warning(large) is None
    assert data.small_test_warning(None) is None
