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
