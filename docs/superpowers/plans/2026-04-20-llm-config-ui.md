# LLM Configuration UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hardcoded `gemma4:e4b` Ollama model with a runtime-configurable LLM selector supporting OpenAI, Anthropic, Google, Groq, Cerebras, SambaNova, local Ollama, and custom OpenAI-compatible endpoints.

**Architecture:** A `PROVIDER_REGISTRY` dict is the single source of truth for provider metadata. An `LLMFactory` uses the Strategy pattern to create the right LangChain model. A Streamlit header lets users pick provider + model; a separate settings page manages encrypted API keys stored via `ConfigStore` (Fernet encryption).

**Tech Stack:** Python 3.10, Streamlit ≥ 1.36, LangChain (`langchain-core`, `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`, `langchain-groq`, `langchain-ollama`), `cryptography` (Fernet), `pytest`

---

## File Map

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `providers.py` | `ProviderMeta` dataclass + `PROVIDER_REGISTRY` dict |
| Create | `agent/config.py` | `LLMConfig` dataclass |
| Create | `agent/config_store.py` | `ConfigStore` — Fernet encrypt/decrypt to `config.enc.json` |
| Create | `agent/llm_factory.py` | `LLMStrategy` protocol + 4 strategies + `LLMFactory` |
| Modify | `agent/llm.py` | Replace hardcoded `ChatOllama` with `get_llm(config)` shim |
| Modify | `agent/agent.py` | `build_agent(registry, config)` — accept `LLMConfig` |
| Create | `ui/__init__.py` | Empty package marker |
| Create | `ui/header.py` | `render_llm_selector()` — provider+model dropdowns + settings link |
| Create | `ui/settings.py` | `render_settings_page()` — loops PROVIDER_REGISTRY, saves keys |
| Create | `pages/settings.py` | Streamlit page shell — calls `render_settings_page()` |
| Modify | `app.py` | Add header, multi-page nav, startup config load |
| Modify | `requirements.txt` | Add `cryptography`, `langchain-openai`, etc. |
| Modify | `.gitignore` | Add `config.key`, `config.enc.json` |
| Create | `tests/test_providers.py` | Registry structure tests |
| Create | `tests/test_config.py` | `LLMConfig` dataclass tests |
| Create | `tests/test_config_store.py` | Encrypt/decrypt round-trip tests |
| Create | `tests/test_llm_factory.py` | Factory returns correct model type (mocked) |

> **Note on Cerebras/SambaNova:** The spec labels their strategy as "cloud" but `init_chat_model` does not support them natively. This plan uses a dedicated `"openai_compat"` strategy that creates `ChatOpenAI` with the provider's fixed `base_url`. This is cleaner and more explicit.

---

## Task 1: Dependencies and .gitignore

**Files:**
- Modify: `requirements.txt`
- Modify: `.gitignore`

- [ ] **Step 1: Update `requirements.txt`**

Replace the full file contents with:

```
langchain-ollama>=0.2.0
langchain-core>=0.3.0
langchain-openai>=0.2.0
langchain-anthropic>=0.3.0
langchain-google-genai>=2.0.0
langchain-groq>=0.2.0
langgraph>=0.2.0
streamlit>=1.36.0
pydantic>=2.0.0
cryptography>=42.0.0
```

- [ ] **Step 2: Add secrets to `.gitignore`**

Open `.gitignore` and append:

```
# LLM config secrets
config.key
config.enc.json
```

- [ ] **Step 3: Install new dependencies**

```bash
pip install -r requirements.txt
```

Expected: All packages install without error.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt .gitignore
git commit -m "chore: add LLM config dependencies and gitignore secrets"
```

---

## Task 2: `providers.py` — Provider Registry

**Files:**
- Create: `providers.py`
- Create: `tests/test_providers.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_providers.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_providers.py -v
```

Expected: `ModuleNotFoundError: No module named 'providers'`

- [ ] **Step 3: Create `providers.py`**

```python
from dataclasses import dataclass, field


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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_providers.py -v
```

Expected: 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add providers.py tests/test_providers.py
git commit -m "feat: add PROVIDER_REGISTRY with ProviderMeta"
```

---

## Task 3: `agent/config.py` — LLMConfig dataclass

**Files:**
- Create: `agent/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'agent.config'`

- [ ] **Step 3: Create `agent/config.py`**

```python
from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_config.py -v
```

Expected: 2 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agent/config.py tests/test_config.py
git commit -m "feat: add LLMConfig dataclass"
```

---

## Task 4: `agent/config_store.py` — Encrypted persistence

**Files:**
- Create: `agent/config_store.py`
- Create: `tests/test_config_store.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_config_store.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_config_store.py -v
```

Expected: `ModuleNotFoundError: No module named 'agent.config_store'`

- [ ] **Step 3: Create `agent/config_store.py`**

```python
import json
from pathlib import Path

from cryptography.fernet import Fernet


class ConfigStore:
    def __init__(
        self,
        key_path: Path = Path("config.key"),
        data_path: Path = Path("config.enc.json"),
    ):
        self._key_path = key_path
        self._data_path = data_path

    def _get_fernet(self) -> Fernet:
        if not self._key_path.exists():
            key = Fernet.generate_key()
            self._key_path.write_bytes(key)
        return Fernet(self._key_path.read_bytes())

    def _read_raw(self) -> dict:
        if not self._data_path.exists():
            return {}
        return json.loads(self._data_path.read_text())

    def _write_raw(self, data: dict) -> None:
        self._data_path.write_text(json.dumps(data, indent=2))

    def save(self, provider: str, data: dict[str, str]) -> None:
        fernet = self._get_fernet()
        raw = self._read_raw()
        raw[provider] = {
            k: fernet.encrypt(v.encode()).decode()
            for k, v in data.items()
            if v  # skip empty strings
        }
        self._write_raw(raw)

    def load(self, provider: str) -> dict[str, str]:
        raw = self._read_raw()
        if provider not in raw:
            return {}
        if not self._key_path.exists():
            return {}
        fernet = self._get_fernet()
        return {
            k: fernet.decrypt(v.encode()).decode()
            for k, v in raw[provider].items()
        }

    def load_all(self) -> dict[str, dict[str, str]]:
        raw = self._read_raw()
        return {provider: self.load(provider) for provider in raw}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_config_store.py -v
```

Expected: 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agent/config_store.py tests/test_config_store.py
git commit -m "feat: add ConfigStore with Fernet encryption"
```

---

## Task 5: `agent/llm_factory.py` — Factory + Strategy

**Files:**
- Create: `agent/llm_factory.py`
- Create: `tests/test_llm_factory.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_llm_factory.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_llm_factory.py -v
```

Expected: `ModuleNotFoundError: No module named 'agent.llm_factory'`

- [ ] **Step 3: Create `agent/llm_factory.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_llm_factory.py -v
```

Expected: 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add agent/llm_factory.py tests/test_llm_factory.py
git commit -m "feat: add LLMFactory with Strategy pattern"
```

---

## Task 6: Refactor `agent/llm.py` and `agent/agent.py`

**Files:**
- Modify: `agent/llm.py`
- Modify: `agent/agent.py`

- [ ] **Step 1: Replace `agent/llm.py`**

Full file replacement:

```python
from langchain_core.language_models import BaseChatModel

from agent.config import LLMConfig
from agent.llm_factory import LLMFactory

_factory = LLMFactory()


def get_llm(config: LLMConfig) -> BaseChatModel:
    return _factory.create(config)
```

- [ ] **Step 2: Update `agent/agent.py`**

Change the `build_agent` signature to accept `LLMConfig` and call `get_llm(config)`:

```python
"""
Builds the LangGraph ReAct agent.

create_react_agent wires the LLM to the skill registry tools and runs
the Thought → Action → Observation → Answer loop automatically.
The <|think|> token in the system prompt activates Gemma 4's internal
chain-of-thought, which surfaces as <think>...</think> blocks in the stream.
"""
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from agent.config import LLMConfig
from agent.llm import get_llm
from skills.registry import SkillRegistry

SYSTEM_PROMPT = """\
<|think|>
You are an email classification agent with access to a set of skills.

When the user gives you an email, ALWAYS invoke the classify_email skill to \
classify it into one of: Timesheet, Employee Import, Employee Bulk Update, or Other.

If the user asks you to create a new skill, invoke the skill_creator skill.

After receiving the skill result, give a short final answer stating the classification \
and the reasoning. Do not repeat the full email content.
"""


def build_agent(registry: SkillRegistry, config: LLMConfig):
    """Return a compiled LangGraph ReAct agent loaded with all registered skills."""
    llm = get_llm(config)
    tools = registry.get_tools()
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
    )
```

- [ ] **Step 3: Run existing tests to check nothing regressed**

```bash
pytest tests/ -v
```

Expected: All previously passing tests still PASS.

- [ ] **Step 4: Commit**

```bash
git add agent/llm.py agent/agent.py
git commit -m "refactor: wire LLMConfig through get_llm and build_agent"
```

---

## Task 7: `ui/header.py` — LLM Selector component

**Files:**
- Create: `ui/__init__.py`
- Create: `ui/header.py`

- [ ] **Step 1: Create `ui/__init__.py`**

```python
```

(Empty file — package marker only.)

- [ ] **Step 2: Create `ui/header.py`**

```python
import streamlit as st

from agent.config import LLMConfig
from agent.config_store import ConfigStore
from providers import PROVIDER_REGISTRY

_CUSTOM_OPTION = "Custom…"


def render_llm_selector(store: ConfigStore) -> None:
    """Render provider + model selectors and a link to Settings in the page header."""
    provider_keys = list(PROVIDER_REGISTRY.keys())
    provider_labels = [PROVIDER_REGISTRY[k].label for k in provider_keys]

    col_provider, col_model, col_settings = st.columns([2, 3, 1])

    with col_provider:
        selected_label = st.selectbox(
            "Provider",
            options=provider_labels,
            key="header_provider_label",
            label_visibility="collapsed",
        )
        provider_key = provider_keys[provider_labels.index(selected_label)]

    meta = PROVIDER_REGISTRY[provider_key]

    with col_model:
        if meta.models:
            model_options = meta.models + [_CUSTOM_OPTION]
            chosen = st.selectbox(
                "Model",
                options=model_options,
                key=f"header_model_select_{provider_key}",
                label_visibility="collapsed",
            )
            if chosen == _CUSTOM_OPTION:
                model = st.text_input(
                    "Custom model name",
                    key=f"header_model_custom_{provider_key}",
                    label_visibility="collapsed",
                    placeholder="Enter model name…",
                )
            else:
                model = chosen
        else:
            model = st.text_input(
                "Model name",
                key=f"header_model_text_{provider_key}",
                label_visibility="collapsed",
                placeholder="e.g. llama3.2 or gemma3",
            )

    with col_settings:
        st.page_link("pages/settings.py", label="⚙ Settings")

    saved = store.load(provider_key)
    api_key = saved.get("api_key", "")
    base_url = saved.get("base_url", meta.base_url_default)

    if meta.needs_api_key and not api_key:
        st.warning(f"No API key saved for {meta.label}. Go to ⚙ Settings to add one.", icon="⚠️")

    st.session_state.llm_config = LLMConfig(
        provider=provider_key,
        model=model or "",
        api_key=api_key,
        base_url=base_url,
    )
```

- [ ] **Step 3: Run all tests to check nothing broke**

```bash
pytest tests/ -v
```

Expected: All tests PASS (header.py has no unit tests — Streamlit rendering is validated manually).

- [ ] **Step 4: Commit**

```bash
git add ui/__init__.py ui/header.py
git commit -m "feat: add render_llm_selector header component"
```

---

## Task 8: `ui/settings.py` — Settings page component

**Files:**
- Create: `ui/settings.py`

- [ ] **Step 1: Create `ui/settings.py`**

```python
import streamlit as st

from agent.config_store import ConfigStore
from providers import PROVIDER_REGISTRY


def render_settings_page(store: ConfigStore) -> None:
    """Render the API key / base URL configuration form for every provider."""
    st.title("⚙ LLM Settings")
    st.caption("API keys are encrypted and stored locally in `config.enc.json`.")
    st.divider()

    for provider_key, meta in PROVIDER_REGISTRY.items():
        saved = store.load(provider_key)

        with st.expander(f"**{meta.label}**", expanded=False):
            api_key = ""
            base_url = ""

            if meta.needs_api_key:
                api_key = st.text_input(
                    "API Key",
                    value=saved.get("api_key", ""),
                    type="password",
                    key=f"settings_api_key_{provider_key}",
                )

            if meta.needs_base_url:
                base_url = st.text_input(
                    meta.base_url_label,
                    value=saved.get("base_url", meta.base_url_default),
                    key=f"settings_base_url_{provider_key}",
                )

            if st.button("Save", key=f"settings_save_{provider_key}"):
                data: dict[str, str] = {}
                if meta.needs_api_key and api_key:
                    data["api_key"] = api_key
                if meta.needs_base_url and base_url:
                    data["base_url"] = base_url
                store.save(provider_key, data)
                st.success(f"{meta.label} settings saved.")
```

- [ ] **Step 2: Commit**

```bash
git add ui/settings.py
git commit -m "feat: add render_settings_page component"
```

---

## Task 9: `pages/settings.py` — Streamlit settings page shell

**Files:**
- Create: `pages/settings.py`

- [ ] **Step 1: Create `pages/` directory and `pages/settings.py`**

```python
from agent.config_store import ConfigStore
from ui.settings import render_settings_page

_store = ConfigStore()
render_settings_page(_store)
```

- [ ] **Step 2: Commit**

```bash
git add pages/settings.py
git commit -m "feat: add Streamlit settings page"
```

---

## Task 10: Update `app.py` — Wire everything together

**Files:**
- Modify: `app.py`

- [ ] **Step 1: Replace `app.py`**

Full file replacement:

```python
"""
Streamlit UI for the Email Classifier Agent.

Layout:
  Header row  — LLM provider + model selector + Settings link
  Left sidebar — lists all registered skills + create skill form
  Main area   — email input, Run Agent button, ReAct trace, classification badge
"""
import html
import json

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.agent import build_agent
from agent.config import LLMConfig
from agent.config_store import ConfigStore
from skills.registry import REGISTRY
from ui.header import render_llm_selector

# ── One-time startup ──────────────────────────────────────────────────────────
REGISTRY.load_all()
_store = ConfigStore()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Email Classifier Agent",
    page_icon="📧",
    layout="wide",
)

# ── Header: LLM selector ──────────────────────────────────────────────────────
render_llm_selector(_store)

# ── Sidebar: Skills Panel ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔧 Available Skills")
    st.caption("Skills are auto-loaded from the `skills/` folder.")
    st.divider()
    for skill in REGISTRY.list_skills():
        with st.expander(f"`{skill['name']}`"):
            st.caption(skill["description"])
    st.divider()

    st.subheader("➕ Create New Skill")
    with st.form("create_skill_form"):
        new_name = st.text_input("Skill name (snake_case)", placeholder="summarize_email")
        new_desc = st.text_input("Description", placeholder="Summarizes an email in one sentence.")
        new_logic = st.text_area("Logic description", placeholder="Return the first sentence of the email.")
        submitted = st.form_submit_button("Create Skill")

    if submitted and new_name.strip():
        tools = {t.name: t for t in REGISTRY.get_tools()}
        if "skill_creator" in tools:
            with st.spinner("Creating skill..."):
                msg = tools["skill_creator"].invoke({
                    "skill_name": new_name,
                    "description": new_desc,
                    "logic_description": new_logic,
                })
            st.success(msg)
            st.rerun()
        else:
            st.error("skill_creator not found in registry.")

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("📧 Email Classifier Agent")

llm_config: LLMConfig = st.session_state.get("llm_config")
provider_ready = llm_config and llm_config.model

email_text = st.text_area(
    "Paste email content",
    height=220,
    placeholder="Dear HR, please find attached the timesheet for week 17...",
)

run_clicked = st.button(
    "▶ Run Agent",
    type="primary",
    disabled=not (email_text.strip() and provider_ready),
)

BADGE_COLORS = {
    "Timesheet": ("🟦", "#1E88E5"),
    "Employee Import": ("🟩", "#43A047"),
    "Employee Bulk Update": ("🟨", "#F9A825"),
    "Other": ("🟥", "#E53935"),
}

if run_clicked and email_text.strip() and provider_ready:
    st.divider()
    st.subheader("🔄 ReAct Trace")

    agent = build_agent(REGISTRY, llm_config)
    final_category = None

    for event in agent.stream(
        {"messages": [HumanMessage(content=email_text)]},
        stream_mode="updates",
    ):
        if "agent" in event:
            for msg in event["agent"].get("messages", []):
                if not isinstance(msg, AIMessage):
                    continue

                raw = msg.content or ""

                if "<think>" in raw:
                    t_start = raw.index("<think>") + len("<think>")
                    t_end = raw.index("</think>") if "</think>" in raw else len(raw)
                    thought = raw[t_start:t_end].strip()
                    after_think = raw[t_end + len("</think>"):].strip() if "</think>" in raw else ""
                    with st.expander("💭 Thought", expanded=True):
                        st.markdown(thought)
                    raw = after_think

                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        with st.expander(f"⚡ Action — `{tc['name']}`", expanded=True):
                            st.json(tc["args"])
                elif raw:
                    with st.expander("✅ Final Answer", expanded=True):
                        st.markdown(raw)

        if "tools" in event:
            for msg in event["tools"].get("messages", []):
                if not isinstance(msg, ToolMessage):
                    continue
                with st.expander(f"🔍 Observation — `{msg.name}`", expanded=True):
                    try:
                        obs = json.loads(msg.content)
                        st.json(obs)
                        if "category" in obs:
                            final_category = obs["category"]
                    except (json.JSONDecodeError, TypeError):
                        st.text(msg.content)

    if final_category:
        st.divider()
        icon, color = BADGE_COLORS.get(final_category, ("⬜", "#757575"))
        st.markdown(
            f"<div style='padding:16px;border-radius:8px;background:{color}22;"
            f"border-left:6px solid {color};'>"
            f"<span style='font-size:1.4rem;font-weight:700;color:{color}'>"
            f"{icon} {html.escape(final_category)}</span></div>",
            unsafe_allow_html=True,
        )
```

- [ ] **Step 2: Smoke-test the app manually**

```bash
streamlit run app.py
```

Verify:
1. Header shows Provider + Model dropdowns and ⚙ Settings link.
2. Selecting OpenAI shows a warning about missing API key.
3. Clicking ⚙ Settings opens the settings page with one expander per provider.
4. Saving an API key for a provider and returning to main shows no warning.
5. With Ollama selected and running locally, Run Agent works end-to-end.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: wire LLM config UI into app — header selector and settings page"
```

---

## Task 11: Final test run and cleanup

- [ ] **Step 1: Run full test suite**

```bash
pytest tests/ -v
```

Expected: All tests PASS.

- [ ] **Step 2: Verify `.gitignore` is working**

```bash
git status
```

Confirm `config.key` and `config.enc.json` do NOT appear in untracked files (even if they exist locally after running the app).

- [ ] **Step 3: Final commit**

```bash
git add .
git commit -m "chore: final cleanup — verify secrets gitignored, all tests green"
```

---

## Self-Review Notes

**Spec coverage check:**
- ✅ PROVIDER_REGISTRY with all 8 providers → Task 2
- ✅ LLMConfig dataclass → Task 3
- ✅ ConfigStore encrypted persistence → Task 4
- ✅ LLMFactory + strategies → Task 5
- ✅ `get_llm(config)` shim → Task 6
- ✅ `build_agent(registry, config)` → Task 6
- ✅ Header selector with provider + model + Custom option → Task 7
- ✅ Settings page loops PROVIDER_REGISTRY (DRY) → Task 8
- ✅ Multi-page Streamlit navigation → Task 9
- ✅ `app.py` wired end-to-end → Task 10
- ✅ Missing API key warning + Run button disabled → Task 7 + Task 10
- ✅ `config.key` / `config.enc.json` gitignored → Task 1
- ✅ Streamlit ≥ 1.36 in requirements → Task 1
- ✅ Cerebras/SambaNova openai_compat strategy → Task 5

**Type consistency check:**
- `LLMConfig` defined in Task 3, used identically in Tasks 5, 6, 7, 10. ✅
- `ConfigStore` instantiated with default paths in Tasks 7, 8, 10; with `tmp_path` fixture in tests. ✅
- `build_agent(registry, config)` defined in Task 6, called in Task 10. ✅
- `render_llm_selector(store)` defined in Task 7, called in Task 10. ✅
- `render_settings_page(store)` defined in Task 8, called in Task 9. ✅
