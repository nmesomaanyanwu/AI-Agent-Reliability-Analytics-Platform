"""MongoDB client wrapper with graceful fallback if unavailable."""
from __future__ import annotations

from typing import Any

import structlog

from src.config import settings

logger = structlog.get_logger()

_client = None
_available: bool | None = None


def get_db():
    global _client, _available
    if _available is False:
        return None
    try:
        from pymongo import MongoClient
        if _client is None:
            _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=2000)
            _client.admin.command("ping")
            _available = True
        return _client[settings.mongodb_db]
    except Exception as e:
        _available = False
        logger.warning("mongodb_unavailable", error=str(e))
        return None


def insert_one(collection: str, document: dict[str, Any]) -> str | None:
    db = get_db()
    if db is None:
        return None
    result = db[collection].insert_one(document)
    return str(result.inserted_id)


def find(collection: str, query: dict | None = None, limit: int = 100) -> list[dict]:
    db = get_db()
    if db is None:
        return []
    cursor = db[collection].find(query or {}).sort("_id", -1).limit(limit)
    results = []
    for doc in cursor:
        doc["_id"] = str(doc["_id"])
        results.append(doc)
    return results
