"""A live run saves a snapshot; --replay must reproduce its results exactly, with no network."""

from datetime import UTC, datetime

import pandas as pd

from sentiment_agent import run_pipeline
from sentiment_agent.config import HKEX
from sentiment_agent.ingest import demo_data, exa_news, prices, snapshot, social
from sentiment_agent.nlp.sentiment import LexiconScorer


def test_replay_reproduces_a_live_run(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "SNAPSHOT_DIR", tmp_path / "snapshot")
    monkeypatch.setattr(snapshot, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(run_pipeline, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(run_pipeline, "REPORTS_DIR", tmp_path)
    posts, news, bars = demo_data.make_demo_exchange(HKEX, end=datetime(2026, 12, 1, tzinfo=UTC))
    posts = posts.assign(author_id="real_name_123")
    # Stand-ins for the network calls of a live run.
    monkeypatch.setattr(social, "scrape_exchange", lambda ex: posts)
    monkeypatch.setattr(exa_news, "fetch_exchange_news", lambda ex: news)
    monkeypatch.setattr(prices, "fetch_prices", lambda ex: bars)

    live = run_pipeline.run_exchange(HKEX, demo=False, scorer=LexiconScorer())
    saved_posts, _, _ = snapshot.load("HKEX")
    assert "real_name_123" not in set(saved_posts["author_id"])  # author names are hashed

    replayed = run_pipeline.run_exchange(HKEX, demo=False, scorer=LexiconScorer(), replay=True)
    pd.testing.assert_frame_equal(live["summary"], replayed["summary"])
    pd.testing.assert_frame_equal(live["metrics"], replayed["metrics"])
