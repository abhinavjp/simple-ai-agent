# LLM Configuration UI — Design Spec
**Date:** 2026-04-20

## Goal
Replace the hardcoded `gemma4:e4b` Ollama model with a runtime-configurable LLM selector supporting cloud providers (OpenAI, Anthropic, Google, Groq, Cerebras, SambaNova), local Ollama, and custom OpenAI-compatible endpoints.

---

## Architecture

```
my-ai-agent/
├── providers.py              # PROVIDER_REGISTRY — single source of truth
├── agent/
│   ├── config.py             # LLMConfig dataclass
│   ├── config_store.py       # ConfigStore: encrypted persistence (Repository)
│   ├── llm_factory.py        # LLMFactory + strategies (Factory + Strategy)
│   └── llm.py                # get_llm(config) shim — keeps agent.py unchanged
├── ui/
│   ├── header.py             # render_llm_selector() — header bar component
│   └── settings.py           # render_settings_page() — settings page component
├── config.key                # Fernet key (gitignored)
└── config.enc.json           # Encrypted provider configs (gitignored)
```

---

## Providers

### PROVIDER_REGISTRY (`providers.py`)

Single dict — adding a provider requires only one new entry here.

```python
@dataclass
class ProviderMeta:
    label: str
    models: list[str]       # curated dropdown; empty = free-text only
    needs_api_key: bool
    needs_base_url: bool
    strategy: str           # "cloud" | "ollama" | "custom"
    base_url_default: str = ""
    base_url_label: str = "Base URL"
```

| Provider key | Label | Strategy | API Key | Base URL |
|---|---|---|---|---|
| `openai` | OpenAI | cloud | yes | no |
| `anthropic` | Anthropic | cloud | yes | no |
| `google-genai` | Google Gemini | cloud | yes | no |
| `groq` | Groq | cloud | yes | no |
| `cerebras` | Cerebras | cloud | yes | no |
| `sambanova` | SambaNova | cloud | yes | no |
| `ollama` | Ollama (local) | ollama | no | yes (`http://localhost:11434`) |
| `cerebras` | Cerebras | cloud | yes | no (uses `https://api.cerebras.ai/v1`) |
| `sambanova` | SambaNova | cloud | yes | no (uses `https://api.sambanova.ai/v1`) |
| `custom` | Custom endpoint | custom | yes | yes |

### Curated model lists

| Provider | Models |
|---|---|
| OpenAI | gpt-4.1, gpt-4.1-mini, gpt-4.1-nano, gpt-4o, gpt-4o-mini, o3, o4-mini |
| Anthropic | claude-opus-4-5, claude-sonnet-4-5, claude-haiku-3-5 |
| Google | gemini-2.5-pro, gemini-2.5-flash, gemini-2.0-flash, gemini-2.0-flash-lite |
| Groq | llama-3.3-70b-versatile, llama-3.1-8b-instant, deepseek-r1-distill-llama-70b, qwen-qwq-32b |
| Cerebras | llama3.1-8b, llama3.1-70b |
| SambaNova | Meta-Llama-3.3-70B-Instruct, Meta-Llama-3.1-405B-Instruct |
| Ollama | free-text (any `ollama pull`-ed model) |
| Custom | free-text |

All dropdowns include a **"Custom…"** option that reveals a text input.

---

## Data Model

### `LLMConfig` (`agent/config.py`)

```python
@dataclass
class LLMConfig:
    provider: str       # key from PROVIDER_REGISTRY
    model: str
    api_key: str = ""
    base_url: str = ""
```

Provider+model selection lives in `st.session_state` only (not persisted — user picks on each load). API keys and base URLs persist encrypted.

---

## Storage — `ConfigStore` (`agent/config_store.py`)

**Encryption:** Fernet symmetric encryption via `cryptography` library.

```
config.key          # 32-byte Fernet key, generated once on first run
config.enc.json     # {"openai": {"api_key": "<enc>"}, "ollama": {"base_url": "..."}, ...}
```

Both files are gitignored.

**Interface:**
```python
class ConfigStore:
    def load(self, provider: str) -> dict[str, str]
    def save(self, provider: str, data: dict[str, str]) -> None
    def load_all(self) -> dict[str, dict[str, str]]
```

- `config.key` is created automatically on first `save()` if missing.
- Values encrypted individually; keys (provider names) stored plaintext.

---

## LLM Factory (`agent/llm_factory.py`)

**Strategy pattern** — one strategy per execution path:

```python
class LLMStrategy(Protocol):
    def create(self, config: LLMConfig) -> BaseChatModel: ...

class CloudStrategy:      # handles all cloud providers via init_chat_model
class OllamaStrategy:     # ChatOllama(model, base_url)
class CustomStrategy:     # ChatOpenAI(model, base_url, api_key)

class LLMFactory:
    _strategies: dict[str, LLMStrategy] = {
        "cloud": CloudStrategy(),
        "ollama": OllamaStrategy(),
        "custom": CustomStrategy(),
    }

    def create(self, config: LLMConfig) -> BaseChatModel:
        strategy_key = PROVIDER_REGISTRY[config.provider].strategy
        return self._strategies[strategy_key].create(config)
```

**Open/Closed:** new provider → new `ProviderMeta` entry with existing strategy key (or a new strategy class if genuinely different). `LLMFactory.create()` unchanged.

### `get_llm` shim (`agent/llm.py`)

```python
_factory = LLMFactory()

def get_llm(config: LLMConfig) -> BaseChatModel:
    return _factory.create(config)
```

`agent/agent.py` calls `get_llm(st.session_state.llm_config)` — zero changes to agent logic.

---

## UI

### Header bar (`ui/header.py`)

`render_llm_selector()` renders inside `st.columns`:

```
[Provider ▼]  [Model ▼ / text input]  [⚙ Settings]
```

- Provider dropdown populated from `PROVIDER_REGISTRY` keys.
- Model dropdown shows curated list + "Custom…" option; selecting "Custom…" reveals a text input.
- Selecting "⚙ Settings" navigates to the settings page via `st.switch_page`.
- On change, writes `LLMConfig` to `st.session_state.llm_config`.

### Settings page (`ui/settings.py`)

`render_settings_page()` loops over `PROVIDER_REGISTRY` — DRY, no repeated card code:

```python
for key, meta in PROVIDER_REGISTRY.items():
    with st.expander(meta.label):
        if meta.needs_api_key:
            api_key = st.text_input("API Key", type="password", ...)
        if meta.needs_base_url:
            base_url = st.text_input(meta.base_url_label, value=meta.base_url_default)
        if st.button("Save", key=f"save_{key}"):
            store.save(key, {"api_key": api_key, "base_url": base_url})
```

---

## App entry point changes (`app.py`)

1. Import and call `render_llm_selector()` at top of main area (header row).
2. Register a settings page via `st.navigation` / `st.Page`.
3. Load saved configs into `st.session_state` on startup via `ConfigStore.load_all()`.
4. Update `build_agent(registry)` signature to `build_agent(registry, config: LLMConfig)` and pass `st.session_state.llm_config`.

---

## Requirements

- Streamlit ≥ 1.36 (required for `st.navigation` / `st.Page` multi-page API)

## Dependencies to add (`requirements.txt`)

```
cryptography          # Fernet encryption
langchain-openai      # OpenAI + custom endpoint
langchain-anthropic   # Anthropic
langchain-google-genai # Google Gemini
langchain-groq        # Groq
```

Cerebras and SambaNova use `langchain-openai` via custom `base_url` — no extra package.

---

## Error handling

- Missing API key: show `st.warning` in header, disable Run button.
- Invalid key / auth error: catch `AuthenticationError`, surface as `st.error` inline.
- Ollama unreachable: catch `ConnectionError`, suggest checking `base_url`.

---

## Security

- `config.key` and `config.enc.json` added to `.gitignore`.
- API keys never stored in plaintext; never written to `st.session_state` after initial load from store.
- `type="password"` on all API key inputs.

---

## Out of scope

- Multi-user / per-user key isolation
- Model capability validation (context length, tool support)
- Streaming toggle per model
