from langchain_core.language_models import BaseChatModel

from agent.config import LLMConfig
from agent.llm_factory import LLMFactory

_factory = LLMFactory()


def get_llm(config: LLMConfig) -> BaseChatModel:
    return _factory.create(config)
