from agent.config import LLMConfig


def test_llmconfig_defaults():
    config = LLMConfig(provider="openai", model="gpt-4.1")
    assert config.provider == "openai"
    assert config.model == "gpt-4.1"
    assert config.api_key == ""
    assert config.base_url == ""


def test_llmconfig_full():
    config = LLMConfig(
        provider="custom",
        model="my-model",
        api_key="sk-test",
        base_url="http://localhost:8000",
    )
    assert config.api_key == "sk-test"
    assert config.base_url == "http://localhost:8000"
