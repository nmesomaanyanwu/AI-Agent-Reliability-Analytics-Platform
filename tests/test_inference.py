"""Tests for caching, parallel execution, and model comparison."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest

from src.cache import LRUCache, DiskCache, ResponseCache
from src.parallel import execute_tools_parallel


class TestLRUCache:
    def test_put_and_get(self):
        cache = LRUCache(max_size=10)
        cache.put("k1", {"answer": 42})
        assert cache.get("k1") == {"answer": 42}

    def test_miss_returns_none(self):
        cache = LRUCache()
        assert cache.get("nonexistent") is None

    def test_eviction(self):
        cache = LRUCache(max_size=2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        assert cache.get("a") is None  # evicted
        assert cache.get("b") == 2
        assert cache.get("c") == 3

    def test_ttl_expiry(self):
        cache = LRUCache(ttl_seconds=0)
        cache.put("k", "val")
        time.sleep(0.01)
        assert cache.get("k") is None

    def test_stats(self):
        cache = LRUCache()
        cache.put("a", 1)
        cache.get("a")
        cache.get("b")
        assert cache.stats["hits"] == 1
        assert cache.stats["misses"] == 1

    def test_clear(self):
        cache = LRUCache()
        cache.put("a", 1)
        cache.clear()
        assert cache.get("a") is None


class TestDiskCache:
    def test_put_and_get(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = DiskCache(Path(tmpdir))
            cache.put("k1", {"data": [1, 2, 3]})
            assert cache.get("k1") == {"data": [1, 2, 3]}

    def test_miss(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = DiskCache(Path(tmpdir))
            assert cache.get("missing") is None

    def test_clear(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = DiskCache(Path(tmpdir))
            cache.put("k1", "v1")
            cache.clear()
            assert cache.get("k1") is None


class TestResponseCache:
    def test_make_key_deterministic(self):
        k1 = ResponseCache.make_key(question="hello", model="claude")
        k2 = ResponseCache.make_key(question="hello", model="claude")
        assert k1 == k2

    def test_make_key_different(self):
        k1 = ResponseCache.make_key(question="hello")
        k2 = ResponseCache.make_key(question="world")
        assert k1 != k2

    def test_two_tier(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = ResponseCache(cache_dir=Path(tmpdir))
            key = cache.make_key(q="test")
            cache.put(key, {"result": 42})
            assert cache.get(key) == {"result": 42}

    def test_disabled(self):
        cache = ResponseCache(enabled=False)
        cache.put("k", "v")
        assert cache.get("k") is None


class TestParallelExecution:
    def test_parallel_basic(self):
        def add(a: int, b: int) -> dict:
            return {"sum": a + b}

        def multiply(a: int, b: int) -> dict:
            return {"product": a * b}

        calls = [
            {"name": "add", "arguments": {"a": 2, "b": 3}},
            {"name": "multiply", "arguments": {"a": 4, "b": 5}},
        ]
        executors = {"add": add, "multiply": multiply}
        results = execute_tools_parallel(calls, executors)

        assert len(results) == 2
        assert results[0]["result"] == {"sum": 5}
        assert results[1]["result"] == {"product": 20}

    def test_unknown_tool(self):
        calls = [{"name": "nonexistent", "arguments": {}}]
        results = execute_tools_parallel(calls, {})
        assert results[0]["error"] == "Unknown tool: nonexistent"

    def test_error_handling(self):
        def failing(**kw):
            raise ValueError("intentional error")

        calls = [{"name": "fail", "arguments": {}}]
        results = execute_tools_parallel(calls, {"fail": failing})
        assert results[0]["error"] == "intentional error"

    def test_preserves_order(self):
        def slow(**kw):
            time.sleep(0.1)
            return {"name": "slow"}

        def fast(**kw):
            return {"name": "fast"}

        calls = [
            {"name": "slow", "arguments": {}},
            {"name": "fast", "arguments": {}},
        ]
        results = execute_tools_parallel(calls, {"slow": slow, "fast": fast})
        assert results[0]["result"] == {"name": "slow"}
        assert results[1]["result"] == {"name": "fast"}

    def test_latency_measured(self):
        def work(**kw):
            time.sleep(0.05)
            return {}

        calls = [{"name": "work", "arguments": {}}]
        results = execute_tools_parallel(calls, {"work": work})
        assert results[0]["latency"] >= 0.04
