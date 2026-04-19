import json
import pytest
from pathlib import Path
from agent.config_store import ConfigStore


@pytest.fixture
def store(tmp_path):
    return ConfigStore(
        key_path=tmp_path / "config.key",
        data_path=tmp_path / "config.enc.json",
    )


def test_save_and_load_api_key(store):
    store.save("openai", {"api_key": "sk-test-key"})
    result = store.load("openai")
    assert result["api_key"] == "sk-test-key"


def test_load_missing_provider_returns_empty(store):
    result = store.load("nonexistent")
    assert result == {}


def test_load_all_returns_all_providers(store):
    store.save("openai", {"api_key": "sk-openai"})
    store.save("anthropic", {"api_key": "sk-anthropic"})
    all_configs = store.load_all()
    assert all_configs["openai"]["api_key"] == "sk-openai"
    assert all_configs["anthropic"]["api_key"] == "sk-anthropic"


def test_values_are_encrypted_on_disk(store, tmp_path):
    store.save("openai", {"api_key": "sk-plaintext"})
    raw = json.loads((tmp_path / "config.enc.json").read_text())
    assert raw["openai"]["api_key"] != "sk-plaintext"


def test_key_file_created_automatically(store, tmp_path):
    assert not (tmp_path / "config.key").exists()
    store.save("openai", {"api_key": "sk-test"})
    assert (tmp_path / "config.key").exists()


def test_overwrite_existing_key(store):
    store.save("openai", {"api_key": "old-key"})
    store.save("openai", {"api_key": "new-key"})
    assert store.load("openai")["api_key"] == "new-key"
