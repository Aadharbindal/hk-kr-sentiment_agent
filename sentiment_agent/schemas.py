"""Column contracts for every table that passes between pipeline stages.

Each stage validates its output with `require_columns`, so a broken scraper or
a renamed field fails loudly at the stage that caused it.
"""

from __future__ import annotations

import pandas as pd

# One social post, after normalisation. Timestamps are timezone-aware UTC.
POST_COLUMNS = [
    "source",  # "lihkg", "naver", ...
    "exchange",  # "HKEX" | "KRX"
    "ticker",
    "post_id",
    "ts_utc",
    "text",
    "likes",
    "dislikes",
    "reposts",
    "views",
    "author_id",
    "author_followers",
    "holder_verified",  # Naver-verified shareholder (False where the platform has no such flag)
    "url",
]

# One news article from Exa.
NEWS_COLUMNS = ["exchange", "ticker", "ts_utc", "title", "text", "url"]

# One OHLCV price bar. `bar_end_utc` is when the bar's close became known.
PRICE_COLUMNS = [
    "exchange",
    "ticker",
    "bar_start_utc",
    "bar_end_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
]

# Columns added by the sentiment scorer.
SENTIMENT_COLUMNS = ["sentiment", "direction", "confidence", "is_relevant", "author_position"]


def require_columns(df: pd.DataFrame, columns: list[str], table: str) -> None:
    """Raise a clear error if `df` is missing any of `columns`."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{table} table is missing columns: {missing}")
