"""The most important tests in the repo: no feature or training label may come from the future."""

from datetime import UTC, datetime

import pandas as pd

from sentiment_agent.config import HKEX
from sentiment_agent.features.align import align_to_bars
from sentiment_agent.features.build import build_feature_table
from sentiment_agent.ingest.demo_data import make_demo_exchange
from sentiment_agent.model.walk_forward import walk_forward
from sentiment_agent.nlp.sentiment import LexiconScorer, score_frame


def _bars() -> pd.DataFrame:
    starts = pd.to_datetime(["2026-12-01 01:30", "2026-12-01 02:30", "2026-12-01 03:30"], utc=True)
    return pd.DataFrame({"ticker": "0700", "bar_start_utc": starts, "bar_end_utc": starts + pd.Timedelta("1h")})


def test_post_goes_to_bar_that_closes_after_it():
    posts = pd.DataFrame({"ticker": "0700", "ts_utc": pd.to_datetime(["2026-12-01 02:10"], utc=True)})
    aligned = align_to_bars(posts, _bars())
    assert aligned["bar_end_utc"].iloc[0] == pd.Timestamp("2026-12-01 02:30", tz="UTC")


def test_post_exactly_at_close_goes_to_next_bar():
    posts = pd.DataFrame({"ticker": "0700", "ts_utc": pd.to_datetime(["2026-12-01 02:30"], utc=True)})
    aligned = align_to_bars(posts, _bars())
    assert aligned["bar_end_utc"].iloc[0] == pd.Timestamp("2026-12-01 03:30", tz="UTC")


def test_overnight_post_rolls_into_next_session():
    posts = pd.DataFrame({"ticker": "0700", "ts_utc": pd.to_datetime(["2026-11-30 14:00"], utc=True)})
    aligned = align_to_bars(posts, _bars())
    assert aligned["bar_end_utc"].iloc[0] == pd.Timestamp("2026-12-01 02:30", tz="UTC")


def test_every_aligned_post_predates_its_bar_close():
    posts, _, bars = make_demo_exchange(HKEX, end=datetime(2026, 12, 1, tzinfo=UTC))
    aligned = align_to_bars(posts, bars).dropna(subset=["bar_end_utc"])
    assert (aligned["ts_utc"] < aligned["bar_end_utc"]).all()


def test_target_is_strictly_after_features():
    posts, news, bars = make_demo_exchange(HKEX, end=datetime(2026, 12, 1, tzinfo=UTC))
    scorer = LexiconScorer()
    table = build_feature_table(
        bars,
        align_to_bars(score_frame(posts, scorer), bars),
        align_to_bars(score_frame(news.assign(text=news["title"]), scorer), bars),
    )
    labelled = table.dropna(subset=["target_known_at"])
    assert (labelled["target_known_at"] > labelled["bar_end_utc"]).all()


def test_walk_forward_never_trains_on_unknown_labels():
    """Corrupt every label that is NOT yet known at the first test time; a leak-free
    walk-forward must give identical predictions for that first test time."""
    posts, news, bars = make_demo_exchange(HKEX, end=datetime(2026, 12, 1, tzinfo=UTC))
    scorer = LexiconScorer()
    table = build_feature_table(
        bars,
        align_to_bars(score_frame(posts, scorer), bars),
        align_to_bars(score_frame(news.assign(text=news["title"]), scorer), bars),
    )
    clean = walk_forward(table).predictions
    first_t = clean["bar_end_utc"].min()

    poisoned = table.copy()
    future = poisoned["target_known_at"] > first_t
    poisoned.loc[future, "target_return"] = 1.0  # absurd label: would shift any leaky model
    leaked = walk_forward(poisoned).predictions

    a = clean[clean["bar_end_utc"] == first_t]["pred_return_price_sent"].to_numpy()
    b = leaked[leaked["bar_end_utc"] == first_t]["pred_return_price_sent"].to_numpy()
    assert len(a) > 0 and (abs(a - b) < 1e-12).all()


def test_planted_demo_signal_reaches_sentiment_features():
    """The demo plants sentiment(t) -> return(t+1). If alignment were shifted or broken,
    this correlation would vanish. It is a plumbing check, not a result."""
    posts, news, bars = make_demo_exchange(HKEX, end=datetime(2026, 12, 1, tzinfo=UTC))
    scorer = LexiconScorer()
    table = build_feature_table(
        bars,
        align_to_bars(score_frame(posts, scorer), bars),
        align_to_bars(score_frame(news.assign(text=news["title"]), scorer), bars),
    )
    assert table["sentiment_weighted"].corr(table["target_return"]) > 0.15


def test_alignment_survives_object_dtype_timestamps():
    """Regression for live run #4: an empty frame concatenated with real posts left ts_utc as
    object dtype and merge_asof raised MergeError."""
    from sentiment_agent.schemas import POST_COLUMNS

    real = pd.DataFrame({"ticker": ["0700"], "ts_utc": pd.to_datetime(["2026-12-01 02:10"], utc=True)})
    mixed = pd.concat([pd.DataFrame(columns=POST_COLUMNS), real.reindex(columns=POST_COLUMNS)], ignore_index=True)
    assert mixed["ts_utc"].dtype == object
    aligned = align_to_bars(mixed, _bars())
    assert aligned["bar_end_utc"].iloc[0] == pd.Timestamp("2026-12-01 02:30", tz="UTC")
