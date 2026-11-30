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
