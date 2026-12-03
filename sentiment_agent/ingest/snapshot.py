"""Save and replay the data of a live run, so anyone can reproduce it without API credits.

A live run writes data/snapshot/ (committed by the Live run workflow):
    <EXCHANGE>_posts.parquet   scraped posts after normalisation, author IDs replaced by a hash
    <EXCHANGE>_news.parquet    Exa articles
    <EXCHANGE>_prices.parquet  price bars
    model_scores.jsonl         sentiment-model scores, so a replay needs no model download
    meta.json                  when it was taken and which scorer was used

    python -m sentiment_agent.run_pipeline --replay    # or: make replay
reruns everything after ingestion (sentiment, alignment, features, model, report) on that data.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime

import pandas as pd

from sentiment_agent.config import DATA_DIR, RAW_DIR

SNAPSHOT_DIR = DATA_DIR / "snapshot"
MODEL_CACHE = "nli_cache.jsonl"  # file name the sentiment models cache to, under RAW_DIR


def _hash_author(author) -> str | None:
    if author is None or (isinstance(author, float) and pd.isna(author)):
        return None
    return hashlib.sha256(str(author).encode("utf-8")).hexdigest()[:12]


def save(code: str, posts: pd.DataFrame, news: pd.DataFrame, bars: pd.DataFrame) -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    posts = posts.copy()
    posts["author_id"] = posts["author_id"].map(_hash_author)  # keeps "same author" without names
    posts.to_parquet(SNAPSHOT_DIR / f"{code}_posts.parquet", index=False)
    news.to_parquet(SNAPSHOT_DIR / f"{code}_news.parquet", index=False)
    bars.to_parquet(SNAPSHOT_DIR / f"{code}_prices.parquet", index=False)


def save_meta(scorer_name: str) -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    if (RAW_DIR / MODEL_CACHE).exists():
        shutil.copy(RAW_DIR / MODEL_CACHE, SNAPSHOT_DIR / "model_scores.jsonl")
    meta = {"taken_at_utc": datetime.now(UTC).isoformat(timespec="seconds"), "scorer": scorer_name}
    (SNAPSHOT_DIR / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def load(code: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path = SNAPSHOT_DIR / f"{code}_posts.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No snapshot at {SNAPSHOT_DIR}. Run the Live run workflow first.")
    return (
        pd.read_parquet(path),
        pd.read_parquet(SNAPSHOT_DIR / f"{code}_news.parquet"),
        pd.read_parquet(SNAPSHOT_DIR / f"{code}_prices.parquet"),
    )


def prepare_replay() -> str:
    """Put the saved model scores where the scorers look for them; return the saved scorer name."""
    saved = SNAPSHOT_DIR / "model_scores.jsonl"
    if saved.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        target = RAW_DIR / MODEL_CACHE
        existing = target.read_text(encoding="utf-8") if target.exists() else ""
        target.write_text(existing + saved.read_text(encoding="utf-8"), encoding="utf-8")
    meta = SNAPSHOT_DIR / "meta.json"
    return json.loads(meta.read_text(encoding="utf-8"))["scorer"] if meta.exists() else "lexicon"
