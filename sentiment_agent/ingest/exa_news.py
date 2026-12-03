"""Recent news per asset from Exa (https://docs.exa.ai), cached on disk."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime, timedelta

import pandas as pd

from sentiment_agent.cache import cache_key, cached_json
from sentiment_agent.config import LOOKBACK_DAYS, NEWS_PER_ASSET, RAW_DIR, Asset, Exchange
from sentiment_agent.schemas import NEWS_COLUMNS

log = logging.getLogger(__name__)


def search_news(asset: Asset, since: datetime) -> list[dict]:
    """Top recent articles about one asset."""
    query = f"{asset.name} ({asset.yahoo_symbol}) stock news"

    def _call() -> list[dict]:
        from exa_py import Exa  # lazy import: demo mode needs no key

        key = os.getenv("EXA_API_KEY")
        if not key:
            raise RuntimeError("EXA_API_KEY is not set. Copy .env.example to .env and fill it in.")
        response = Exa(key).search_and_contents(
            query,
            num_results=NEWS_PER_ASSET,
            category="news",
            start_published_date=since.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            text={"max_characters": 2000},
        )
        return [
            {
                "title": r.title,
                "url": r.url,
                "published": r.published_date,
                "text": r.text,
            }
            for r in response.results
        ]

    path = RAW_DIR / "exa" / f"{asset.ticker}_{cache_key(query, since.date())}.json"
    return cached_json(path, _call)


def fetch_exchange_news(exchange: Exchange, now: datetime | None = None) -> pd.DataFrame:
    now = now or datetime.now(UTC)
    since = now - timedelta(days=LOOKBACK_DAYS)
    rows = []
    for asset in exchange.assets:
        try:
            articles = search_news(asset, since)
        except Exception as exc:  # news is a complement: a failure must not stop the run
            log.error("Exa news failed for %s: %s", asset.ticker, exc)
            continue
        for article in articles:
            rows.append(
                {
                    "exchange": exchange.code,
                    "ticker": asset.ticker,
                    "ts_utc": pd.to_datetime(article["published"], utc=True, errors="coerce"),
                    "title": article.get("title") or "",
                    "text": article.get("text") or "",
                    "url": article.get("url"),
                }
            )
    df = pd.DataFrame(rows, columns=NEWS_COLUMNS).dropna(subset=["ts_utc"])
    log.info("%s: %d news articles", exchange.code, len(df))
    return df
