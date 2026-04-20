from agent.config_store import ConfigStore
from ui.settings import render_settings_page

_store = ConfigStore()
render_settings_page(_store)
