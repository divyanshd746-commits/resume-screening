from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any


CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / ".cache"


def ensure_cache_dir() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def stable_hash(value: str | bytes | dict[str, Any] | list[Any]) -> str:
    if isinstance(value, bytes):
        payload = value
    elif isinstance(value, str):
        payload = value.encode("utf-8")
    else:
        payload = json.dumps(value, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class DiskCache:
    """Tiny disk-backed cache for parsed files and embeddings."""

    def __init__(self, namespace: str) -> None:
        self.base_dir = ensure_cache_dir() / namespace
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.base_dir / f"{key}.pkl"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        with path.open("rb") as file_obj:
            return pickle.load(file_obj)

    def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        with path.open("wb") as file_obj:
            pickle.dump(value, file_obj)
