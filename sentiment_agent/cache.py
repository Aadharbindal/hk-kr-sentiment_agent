"""Tiny on-disk JSON cache so re-runs never re-spend Apify, Exa or LLM credits."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any


def cache_key(*parts: Any) -> str:
    """Stable short hash of any JSON-serialisable inputs."""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def cached_json(path: Path, produce: Callable[[], Any], refresh: bool = False) -> Any:
    """Return the JSON stored at `path`, or call `produce()` and store its result."""
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    result = produce()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return result
