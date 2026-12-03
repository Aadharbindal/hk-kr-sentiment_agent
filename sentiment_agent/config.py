"""Project configuration: which exchanges, assets and sources the pipeline covers.

Everything that a reviewer might want to change lives here, so the rest of the
code never hard-codes a ticker, a time zone or an actor ID.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # untouched API responses (cache)
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned tables
SAMPLE_DIR = DATA_DIR / "sample"  # committed demo data, no keys needed
REPORTS_DIR = ROOT / "reports"


# ---------------------------------------------------------------------------
# Assets and exchanges
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Asset:
    """One tradable asset and the words people use when they talk about it."""

    ticker: str  # exchange code, e.g. "0700"
    name: str  # human-readable name
    yahoo_symbol: str  # symbol for the price source, e.g. "0700.HK"
    keywords: tuple[str, ...]  # search terms: cashtags, local names, nicknames


@dataclass(frozen=True)
class SocialSource:
    """A social platform scraped through one Apify actor.

    The actor ID defaults to the one we tested (see docs/ACTORS.md) and can be
    overridden with an environment variable, so a reviewer can swap actors
    without touching code. Each source has its own input builder and
    normaliser in ingest/social.py, keyed by `name`.
    """

    name: str  # "lihkg" | "telegram" | "naver"
    actor_env_var: str
    default_actor: str
    language: str = "en"  # used by the Telegram keyword search
    country: str = "us"

    @property
    def actor_id(self) -> str:
        return os.getenv(self.actor_env_var) or self.default_actor


@dataclass(frozen=True)
class Exchange:
    code: str  # "HKEX" or "KRX"
    timezone: str  # IANA zone name, used with zoneinfo
    sources: tuple[SocialSource, SocialSource]  # the brief requires two
    assets: tuple[Asset, ...]


LIHKG_ACTOR = "claude_code_reviewer/lihkg-scraper-en"
TELEGRAM_ACTOR = "lofomachines/telegram-keyword-search-scraper"
NAVER_ACTOR = "hgservices/naver-stock-discussion-scraper"

HKEX = Exchange(
    code="HKEX",
    timezone="Asia/Hong_Kong",
    sources=(
        SocialSource("lihkg", "APIFY_ACTOR_LIHKG", LIHKG_ACTOR),
        SocialSource("telegram", "APIFY_ACTOR_TELEGRAM", TELEGRAM_ACTOR, language="zh", country="hk"),
    ),
    assets=(
        Asset("0700", "Tencent Holdings", "0700.HK", ("0700", "騰訊", "腾讯", "鵝廠", "Tencent", "00700")),
        Asset("9988", "Alibaba Group", "9988.HK", ("9988", "阿里巴巴", "阿里", "Alibaba", "09988")),
        Asset("3690", "Meituan", "3690.HK", ("3690", "美團", "美团", "Meituan", "03690")),
        Asset("1810", "Xiaomi", "1810.HK", ("1810", "小米", "Xiaomi", "01810")),
        Asset("0005", "HSBC Holdings", "0005.HK", ("0005", "滙豐", "汇丰", "匯豐", "5號仔", "HSBC")),
    ),
)

KRX = Exchange(
    code="KRX",
    timezone="Asia/Seoul",
    sources=(
        SocialSource("naver", "APIFY_ACTOR_NAVER", NAVER_ACTOR),
        SocialSource("telegram", "APIFY_ACTOR_TELEGRAM", TELEGRAM_ACTOR, language="ko", country="kr"),
    ),
    assets=(
        Asset("005930", "Samsung Electronics", "005930.KS", ("005930", "삼성전자", "삼전", "Samsung")),
        Asset("000660", "SK Hynix", "000660.KS", ("000660", "SK하이닉스", "하이닉스", "Hynix")),
        Asset("005380", "Hyundai Motor", "005380.KS", ("005380", "현대차", "현대자동차", "Hyundai")),
        Asset("035420", "NAVER", "035420.KS", ("035420", "네이버", "NAVER")),
        Asset("035720", "Kakao", "035720.KS", ("035720", "카카오", "Kakao")),
    ),
)

EXCHANGES: tuple[Exchange, ...] = (HKEX, KRX)


# ---------------------------------------------------------------------------
# Pipeline settings
# ---------------------------------------------------------------------------
LOOKBACK_DAYS = 10  # the brief asks for the last 10 days
# Sources that return a recent snapshot rather than the whole window (Naver: newest N posts,
# which for busy stocks is only a few hours). Used for the ranking, not for time-series features.
SNAPSHOT_SOURCES = {"naver"}
BAR_INTERVAL = "1h"  # hourly bars give ~6x more samples than daily
# Apify cost caps (free plan = 5 USD/month). Defaults cost about 2-3 USD per full run
# (and less on re-runs, which reuse earlier Apify runs with the same input):
#   Naver    5 stocks x 150 posts x 0.0025                         ~ 1.9 USD
#   Telegram 10 assets x 2 keywords x 15 posts x 0.0025             ~ 0.75 USD
#   LIHKG    search (<= 7 keywords x 20 threads x 0.002)             ~ 0.1-0.3 USD
#            + 3 busiest HK-stock threads x 100 replies x 0.003      ~ 0.9 USD
NAVER_MAX_POSTS = int(os.getenv("NAVER_MAX_POSTS", "150"))
TELEGRAM_MAX_PER_KEYWORD = int(os.getenv("TELEGRAM_MAX_PER_KEYWORD", "15"))
LIHKG_MAX_THREADS = int(os.getenv("LIHKG_MAX_THREADS", "20"))  # per search keyword
LIHKG_TOP_THREADS = int(os.getenv("LIHKG_TOP_THREADS", "3"))  # busiest threads whose replies we read
LIHKG_MAX_REPLIES = int(os.getenv("LIHKG_MAX_REPLIES", "100"))  # per thread
# On LIHKG, HK stocks are mostly discussed in the replies of long-running market
# threads, not in thread titles (checked 2 Dec 2026: no thread with 騰訊 in its title
# had activity in the previous 10 days). These keywords find those threads.
LIHKG_MARKET_KEYWORDS = ("港股", "恒指")
NEWS_PER_ASSET = 10

# Sentiment thresholds used to label a ticker's direction.
BULLISH_ABOVE = 0.15
BEARISH_BELOW = -0.15

# LLM used for sentiment extraction (live mode only).
SENTIMENT_MODEL = os.getenv("SENTIMENT_MODEL", "claude-haiku-5-5")

RANDOM_SEED = 42
