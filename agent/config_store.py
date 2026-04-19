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
