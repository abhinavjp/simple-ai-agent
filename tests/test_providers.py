import pytest
from providers import PROVIDER_REGISTRY, ProviderMeta

REQUIRED_PROVIDERS = [
    "openai", "anthropic", "google-genai", "groq",
    "cerebras", "sambanova", "ollama", "custom",
]
VALID_STRATEGIES = {"cloud", "openai_compat", "ollama", "custom"}


def test_all_required_providers_present():
    for key in REQUIRED_PROVIDERS:
        assert key in PROVIDER_REGISTRY, f"Missing provider: {key}"


def test_provider_meta_fields():
    for key, meta in PROVIDER_REGISTRY.items():
        assert isinstance(meta, ProviderMeta), f"{key} is not ProviderMeta"
        assert meta.label, f"{key} has empty label"
        assert meta.strategy in VALID_STRATEGIES, f"{key} has invalid strategy: {meta.strategy}"
        assert isinstance(meta.models, list), f"{key} models must be a list"
        assert isinstance(meta.needs_api_key, bool)
        assert isinstance(meta.needs_base_url, bool)


def test_cloud_providers_need_api_key():
    cloud_providers = ["openai", "anthropic", "google-genai", "groq"]
    for key in cloud_providers:
        assert PROVIDER_REGISTRY[key].needs_api_key, f"{key} should need API key"


def test_ollama_does_not_need_api_key():
    assert not PROVIDER_REGISTRY["ollama"].needs_api_key
    assert PROVIDER_REGISTRY["ollama"].needs_base_url


def test_openai_compat_providers_have_default_base_url():
    for key in ["cerebras", "sambanova"]:
        meta = PROVIDER_REGISTRY[key]
        assert meta.strategy == "openai_compat"
        assert meta.base_url_default.startswith("https://")
