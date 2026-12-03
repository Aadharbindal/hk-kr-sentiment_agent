"""Scrape social posts with Apify and normalise them into the common Post schema.

One input builder and one normaliser per source. Field names below come from
each actor's published dataset schema (see docs/ACTORS.md):

    lihkg     claude_code_reviewer/lihkg-scraper-en      title search + replies of the busiest HK-stock threads
    telegram  lofomachines/telegram-keyword-search-scraper  keyword search over public channels
    naver     hgservices/naver-stock-discussion-scraper  Naver Finance 종목토론실 boards
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pandas as pd

from sentiment_agent.config import (
    LIHKG_MARKET_KEYWORDS,
    LIHKG_MAX_REPLIES,
    LIHKG_MAX_THREADS,
    LIHKG_TOP_THREADS,
    LOOKBACK_DAYS,
    NAVER_MAX_POSTS,
    TELEGRAM_MAX_PER_KEYWORD,
    Asset,
    Exchange,
    SocialSource,
)
from sentiment_agent.ingest.apify_runner import run_actor
from sentiment_agent.schemas import POST_COLUMNS, require_columns

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Actor inputs
# ---------------------------------------------------------------------------
def local_names(asset: Asset, limit: int = 3) -> list[str]:
    """Non-Latin names of an asset (騰訊, 腾讯, 삼성전자, ...), in config order."""
    return [k for k in asset.keywords if not k.isascii()][:limit] or [asset.name]


def lihkg_search_input(exchange: Exchange) -> dict:
    """One search run: market-wide keywords plus one local name per asset."""
    keywords = list(LIHKG_MARKET_KEYWORDS) + [local_names(a, 1)[0] for a in exchange.assets]
    return {
        "mode": "search",
        "keywords": keywords,
        "order": "desc_reply_time",
        "dateFrom": f"{LOOKBACK_DAYS}d",
        "maxItems": LIHKG_MAX_THREADS,
    }


def lihkg_thread_input(thread_ids: list[str]) -> dict:
    return {
        "mode": "thread",
        "threadIds": thread_ids,
        "maxItems": len(thread_ids),
        "maxReplies": LIHKG_MAX_REPLIES,
    }


def pick_busiest_market_threads(search_items: list[dict], since: datetime, n: int) -> list[str]:
    """IDs of the `n` most-replied threads found by the market keywords and created in the window."""
    candidates = {}
    for it in search_items:
        created = pd.to_datetime(it.get("created_at"), utc=True, errors="coerce")
        if it.get("source_query") in LIHKG_MARKET_KEYWORDS and pd.notna(created) and created >= since:
            candidates[str(it["thread_id"])] = _num(it.get("reply_count"))
    return sorted(candidates, key=candidates.get, reverse=True)[:n]


def match_tickers(text: str, exchange: Exchange) -> list[str]:
    """Tickers whose local names or codes appear in `text` (used to tag forum replies)."""
    hits = []
    for asset in exchange.assets:
        names = [k for k in asset.keywords if not k.isascii() or (k.isdigit() and len(k) == 5)]
        if any(name in text for name in names):
            hits.append(asset.ticker)
    return hits


def telegram_input(asset: Asset, source: SocialSource, since: datetime) -> dict:
    # Local names only: English names returned nothing in the first live run, and
    # Chinese channels mostly write Simplified (腾讯) while HK forums write Traditional (騰訊).
    return {
        "mode": "keyword",
        "keywords": local_names(asset, 2),
        "afterDate": since.date().isoformat(),
        "maxResultsPerKeyword": TELEGRAM_MAX_PER_KEYWORD,
        "countryCode": source.country,
        "languageCode": source.language,
    }


def naver_input(exchange: Exchange, since: datetime) -> dict:
    return {
        "stocks": [a.ticker for a in exchange.assets],
        "dateFrom": since.date().isoformat(),
        "maxResults": NAVER_MAX_POSTS,
    }


# ---------------------------------------------------------------------------
# Normalisers: raw actor items -> rows of the Post schema
# ---------------------------------------------------------------------------
def _num(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def normalise_lihkg(items: list[dict], exchange: Exchange) -> list[dict]:
    """Threads and replies -> one row per (post, ticker it mentions). Untagged posts are dropped."""
    rows = []
    for it in items:
        is_reply = it.get("reply_id") is not None
        own = it.get("own_text") if it.get("own_text") is not None else it.get("content")
        text = own if is_reply else " ".join(filter(None, [it.get("title"), own]))
        text = (text or "").strip()
        post_id = f"lihkg-{it.get('thread_id')}" + (f"-{it.get('reply_id')}" if is_reply else "")
        for ticker in match_tickers(text, exchange):
            rows.append(
                {
                    "ticker": ticker,
                    "post_id": post_id,
                    "ts_utc": it.get("created_at"),
                    "text": text,
                    "likes": _num(it.get("like_count")),
                    "dislikes": _num(it.get("dislike_count")),
                    "reposts": 0 if is_reply else _num(it.get("reply_count")),  # replies a thread drew
                    "views": 0,  # LIHKG does not expose views
                    "author_id": it.get("author"),
                    "author_followers": 0,  # LIHKG has no follower counts
                    "holder_verified": False,
                    "url": it.get("thread_url") or f"https://lihkg.com/thread/{it.get('thread_id')}",
                }
            )
    return rows


def normalise_telegram(items: list[dict], ticker: str) -> list[dict]:
    rows = []
    for it in items:
        reactions = it.get("reactions") or {}
        channel = it.get("channel_info") or {}
        rows.append(
            {
                "ticker": ticker,
                "post_id": f"tg-{it.get('source_id')}-{it.get('id')}",
                "ts_utc": it.get("date"),
                "text": it.get("text") or "",
                "likes": sum(_num(v) for v in reactions.values()) if isinstance(reactions, dict) else 0,
                "dislikes": 0,
                "reposts": 0,  # forwards are not in this actor's output
                "views": _num(it.get("view_count")),
                "author_id": it.get("source_name"),
                "author_followers": _num(channel.get("subscribers")),
                "holder_verified": False,
                "url": it.get("source_url"),
            }
        )
    return rows


def normalise_naver(items: list[dict]) -> list[dict]:
    rows = []
    for it in items:
        if it.get("type") != "post":  # notice rows explain empty results; skip them
            continue
        rows.append(
            {
                "ticker": it.get("stockCode"),
                "post_id": f"naver-{it.get('postId')}",
                "ts_utc": it.get("writtenAt"),  # ISO with +09:00
                "text": " ".join(filter(None, [it.get("title"), it.get("text")])),
                "likes": _num(it.get("likes")),
                "dislikes": _num(it.get("dislikes")),
                "reposts": 0,
                "views": _num(it.get("views")),
                "author_id": it.get("authorProfileId") or it.get("author"),
                "author_followers": 0,  # Naver boards have no followers
                "holder_verified": bool(it.get("isHolderVerified")),  # Naver-verified shareholder
                "url": it.get("url"),
            }
        )
    return rows


def to_post_frame(rows: list[dict], source: str, exchange: Exchange) -> pd.DataFrame:
    """Rows -> validated DataFrame with UTC timestamps and clean types."""
    if not rows:
        return pd.DataFrame(columns=POST_COLUMNS)
    df = pd.DataFrame(rows)
    df["source"] = source
    df["exchange"] = exchange.code
    ts = pd.to_datetime(df["ts_utc"], errors="coerce", utc=False, format="mixed")
    if ts.dt.tz is None:  # naive timestamps are in the exchange's local time
        ts = ts.dt.tz_localize(exchange.timezone, ambiguous="NaT", nonexistent="NaT")
    df["ts_utc"] = ts.dt.tz_convert("UTC")
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df.dropna(subset=["ts_utc"])
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["post_id", "ticker"]).reindex(columns=POST_COLUMNS)
    require_columns(df, POST_COLUMNS, "posts")
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def scrape_lihkg(source: SocialSource, exchange: Exchange, since: datetime) -> pd.DataFrame:
    """Step 1: search titles. Step 2: read replies of the busiest HK-stock threads."""
    search_items = run_actor(source.actor_id, lihkg_search_input(exchange))
    rows = normalise_lihkg(search_items, exchange)
    thread_ids = pick_busiest_market_threads(search_items, since, LIHKG_TOP_THREADS)
    log.info("LIHKG: %d threads found, reading replies of %s", len(search_items), thread_ids)
    if thread_ids:
        rows += normalise_lihkg(run_actor(source.actor_id, lihkg_thread_input(thread_ids)), exchange)
    return to_post_frame(rows, source.name, exchange)


def scrape_source(source: SocialSource, exchange: Exchange, since: datetime) -> pd.DataFrame:
    if source.name == "naver":  # one run covers all five stocks
        rows = normalise_naver(run_actor(source.actor_id, naver_input(exchange, since)))
        return to_post_frame(rows, source.name, exchange)
    if source.name == "lihkg":
        return scrape_lihkg(source, exchange, since)
    if source.name != "telegram":
        raise ValueError(f"No scraper for source {source.name!r}")

    frames = []
    for asset in exchange.assets:  # one run per asset, so every post is tagged with its ticker
        try:
            items = run_actor(source.actor_id, telegram_input(asset, source, since))
        except Exception as exc:  # one failed asset must not drop the others
            log.error("Telegram %s failed: %s", asset.ticker, exc)
            continue
        frames.append(to_post_frame(normalise_telegram(items, asset.ticker), source.name, exchange))
    frames = [f for f in frames if not f.empty]  # empty frames would turn ts_utc into object dtype
    if not frames:
        return pd.DataFrame(columns=POST_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
    return out


def scrape_exchange(exchange: Exchange, now: datetime | None = None) -> pd.DataFrame:
    """Scrape both social sources for every asset of `exchange` over the lookback window."""
    now = now or datetime.now(UTC)
    since = now - timedelta(days=LOOKBACK_DAYS)
    frames = []
    for source in exchange.sources:
        try:
            df = scrape_source(source, exchange, since)
        except Exception as exc:  # one broken source must not kill the whole run
            log.error("%s %s failed: %s", exchange.code, source.name, exc)
            continue
        df = df[df["ts_utc"] >= pd.Timestamp(since)]
        log.info(
            "%s %s: %d posts\n%s",
            exchange.code,
            source.name,
            len(df),
            df.groupby("ticker").size().to_string() if len(df) else "",
        )
        frames.append(df)
    frames = [f for f in frames if not f.empty]  # empty frames would turn ts_utc into object dtype
    if not frames:
        return pd.DataFrame(columns=POST_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
    return out
