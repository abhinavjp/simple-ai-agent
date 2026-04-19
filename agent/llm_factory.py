from typing import Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model

from agent.config import LLMConfig
from providers import PROVIDER_REGISTRY


@runtime_checkable
class LLMStrategy(Protocol):
    def create(self, config: LLMConfig) -> BaseChatModel: ...


class CloudStrategy:
    def create(self, config: LLMConfig) -> BaseChatModel:
        return init_chat_model(config.model, model_provider=config.provider, api_key=config.api_key)


class OpenAICompatStrategy:
    def create(self, config: LLMConfig) -> BaseChatModel:
        meta = PROVIDER_REGISTRY[config.provider]
        return ChatOpenAI(
            model=config.model,
            base_url=meta.base_url_default,
            api_key=config.api_key,
        )


class OllamaStrategy:
    def create(self, config: LLMConfig) -> BaseChatModel:
        return ChatOllama(model=config.model, base_url=config.base_url)


class CustomStrategy:
    def create(self, config: LLMConfig) -> BaseChatModel:
        return ChatOpenAI(
            model=config.model,
            base_url=config.base_url,
            api_key=config.api_key,
        )


class LLMFactory:
    _strategies: dict[str, LLMStrategy] = {
        "cloud": CloudStrategy(),
        "openai_compat": OpenAICompatStrategy(),
        "ollama": OllamaStrategy(),
        "custom": CustomStrategy(),
    }

    def create(self, config: LLMConfig) -> BaseChatModel:
        strategy_key = PROVIDER_REGISTRY[config.provider].strategy
        return self._strategies[strategy_key].create(config)
