from unittest.mock import patch, MagicMock
import pytest
from agent.config import LLMConfig
from agent.llm_factory import LLMFactory


@pytest.fixture
def factory():
    return LLMFactory()


@patch("agent.llm_factory.init_chat_model")
def test_cloud_provider_calls_init_chat_model(mock_init, factory):
    config = LLMConfig(provider="openai", model="gpt-4.1", api_key="sk-test")
    factory.create(config)
    mock_init.assert_called_once_with("gpt-4.1", model_provider="openai", api_key="sk-test")


@patch("agent.llm_factory.ChatOpenAI")
def test_openai_compat_uses_chat_openai_with_base_url(mock_cls, factory):
    config = LLMConfig(provider="cerebras", model="llama3.1-8b", api_key="cb-key")
    factory.create(config)
    mock_cls.assert_called_once_with(
        model="llama3.1-8b",
        base_url="https://api.cerebras.ai/v1",
        api_key="cb-key",
    )


@patch("agent.llm_factory.ChatOpenAI")
def test_custom_uses_chat_openai_with_user_base_url(mock_cls, factory):
    config = LLMConfig(provider="custom", model="my-model", api_key="key", base_url="http://localhost:8000")
    factory.create(config)
    mock_cls.assert_called_once_with(
        model="my-model",
        base_url="http://localhost:8000",
        api_key="key",
    )


@patch("agent.llm_factory.ChatOllama")
def test_ollama_uses_chat_ollama(mock_cls, factory):
    config = LLMConfig(provider="ollama", model="gemma3", base_url="http://localhost:11434")
    factory.create(config)
    mock_cls.assert_called_once_with(model="gemma3", base_url="http://localhost:11434")


def test_unknown_provider_raises_key_error(factory):
    config = LLMConfig(provider="does-not-exist", model="x")
    with pytest.raises(KeyError):
        factory.create(config)
