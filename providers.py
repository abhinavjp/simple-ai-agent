from dataclasses import dataclass


@dataclass
class ProviderMeta:
    label: str
    models: list[str]
    needs_api_key: bool
    needs_base_url: bool
    strategy: str  # "cloud" | "openai_compat" | "ollama" | "custom"
    base_url_default: str = ""
    base_url_label: str = "Base URL"


PROVIDER_REGISTRY: dict[str, ProviderMeta] = {
    "openai": ProviderMeta(
        label="OpenAI",
        models=["gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o", "gpt-4o-mini", "o3", "o4-mini"],
        needs_api_key=True,
        needs_base_url=False,
        strategy="cloud",
    ),
    "anthropic": ProviderMeta(
        label="Anthropic",
        models=["claude-opus-4-5", "claude-sonnet-4-5", "claude-haiku-3-5"],
        needs_api_key=True,
        needs_base_url=False,
        strategy="cloud",
    ),
    "google-genai": ProviderMeta(
        label="Google Gemini",
        models=["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-lite"],
        needs_api_key=True,
        needs_base_url=False,
        strategy="cloud",
    ),
    "groq": ProviderMeta(
        label="Groq",
        models=["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "deepseek-r1-distill-llama-70b", "qwen-qwq-32b"],
        needs_api_key=True,
        needs_base_url=False,
        strategy="cloud",
    ),
    "cerebras": ProviderMeta(
        label="Cerebras",
        models=["llama3.1-8b", "llama3.1-70b"],
        needs_api_key=True,
        needs_base_url=False,
        strategy="openai_compat",
        base_url_default="https://api.cerebras.ai/v1",
    ),
    "sambanova": ProviderMeta(
        label="SambaNova",
        models=["Meta-Llama-3.3-70B-Instruct", "Meta-Llama-3.1-405B-Instruct"],
        needs_api_key=True,
        needs_base_url=False,
        strategy="openai_compat",
        base_url_default="https://api.sambanova.ai/v1",
    ),
    "ollama": ProviderMeta(
        label="Ollama (local)",
        models=[],
        needs_api_key=False,
        needs_base_url=True,
        strategy="ollama",
        base_url_default="http://localhost:11434",
        base_url_label="Ollama server URL",
    ),
    "custom": ProviderMeta(
        label="Custom endpoint",
        models=[],
        needs_api_key=True,
        needs_base_url=True,
        strategy="custom",
        base_url_label="Base URL (OpenAI-compatible)",
    ),
}
