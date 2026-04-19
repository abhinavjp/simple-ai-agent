"""Provides a configured ChatOllama instance for gemma4:e4b."""
from langchain_ollama import ChatOllama


def get_llm() -> ChatOllama:
    """Return a ChatOllama instance pointing at the local Ollama server."""
    return ChatOllama(
        model="gemma4:e4b",
        base_url="http://localhost:11434",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
    )
