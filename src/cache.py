"""LLM response and tool output caching.

Implements a two-tier cache: in-memory LRU for hot path,
disk-based for persistence across runs. Cache keys are deterministic
hashes of the input parameters.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()


class LRUCache:
    """In-memory LRU cache with TTL."""

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Any | None:
        if key in self._cache:
            ts, value = self._cache[key]
            if time.time() - ts < self._ttl:
                self._cache.move_to_end(key)
                self._hits += 1
                return value
            else:
                del self._cache[key]
        self._misses += 1
        return None

    def put(self, key: str, value: Any) -> None:
        if key in self._cache:
            del self._cache[key]
        elif len(self._cache) >= self._max_size:
            self._cache.popitem(last=False)
        self._cache[key] = (time.time(), value)

    def invalidate(self, key: str) -> None:
        self._cache.pop(key, None)

    def clear(self) -> None:
        self._cache.clear()

    @property
    def stats(self) -> dict[str, int]:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total > 0 else 0,
            "size": len(self._cache),
        }


class DiskCache:
    """JSON-file backed cache for persistence."""

    def __init__(self, cache_dir: Path, ttl_seconds: int = 86400):
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl = ttl_seconds

    def _path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            if time.time() - data["timestamp"] < self._ttl:
                return data["value"]
            path.unlink()
        except (json.JSONDecodeError, KeyError):
            pass
        return None

    def put(self, key: str, value: Any) -> None:
        data = {"timestamp": time.time(), "value": value}
        self._path(key).write_text(json.dumps(data))

    def clear(self) -> None:
        for f in self._cache_dir.glob("*.json"):
            f.unlink()


class ResponseCache:
    """Two-tier cache: in-memory LRU + disk persistence."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        memory_max: int = 500,
        memory_ttl: int = 3600,
        disk_ttl: int = 86400,
        enabled: bool = True,
    ):
        self._enabled = enabled
        self._memory = LRUCache(memory_max, memory_ttl)
        self._disk = DiskCache(
            cache_dir or Path.home() / ".cache" / "portfolio-risk-agent",
            disk_ttl,
        ) if enabled else None

    @staticmethod
    def make_key(**kwargs) -> str:
        """Deterministic cache key from parameters."""
        normalized = json.dumps(kwargs, sort_keys=True, default=str)
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def get(self, key: str) -> Any | None:
        if not self._enabled:
            return None
        result = self._memory.get(key)
        if result is not None:
            return result
        if self._disk:
            result = self._disk.get(key)
            if result is not None:
                self._memory.put(key, result)
                return result
        return None

    def put(self, key: str, value: Any) -> None:
        if not self._enabled:
            return
        self._memory.put(key, value)
        if self._disk:
            try:
                self._disk.put(key, value)
            except (OSError, TypeError):
                pass

    @property
    def stats(self) -> dict[str, Any]:
        return self._memory.stats
