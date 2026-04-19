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
