"""Unit tests for sentiment, levels, normalisation, metrics and the full demo run."""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from sentiment_agent.config import HKEX, KRX
from sentiment_agent.features.levels import pivot_points, support_resistance
from sentiment_agent.ingest.social import (
    lihkg_search_input,
    naver_input,
    normalise_lihkg,
    normalise_naver,
    normalise_telegram,
    pick_busiest_market_threads,
    telegram_input,
    to_post_frame,
)
from sentiment_agent.model.walk_forward import wilson_interval
from sentiment_agent.nlp.sentiment import LexiconScorer, label_direction


def test_lexicon_multilingual():
    s = LexiconScorer().score(["騰訊 升定 加倉", "삼성전자 매도 하락", "anyone watching today?"])
    assert s[0]["direction"] == "bullish" and s[0]["author_position"] == "long"
    assert s[1]["direction"] == "bearish" and s[1]["author_position"] == "short"
    assert s[2]["direction"] == "neutral"


def test_direction_thresholds():
    assert label_direction(0.5) == "bullish"
    assert label_direction(-0.5) == "bearish"
    assert label_direction(0.0) == "neutral"


def test_pivot_points_are_ordered():
    p = pivot_points(high=110, low=90, close=100)
    assert p["S2"] < p["S1"] < p["P"] < p["R1"] < p["R2"]


def test_support_below_and_resistance_above_price():
    times = pd.date_range("2026-11-24 01:30", periods=40, freq="6h", tz="UTC")
    close = pd.Series([100 + (i % 8) - 4 for i in range(40)], dtype=float)
    bars = pd.DataFrame({"bar_end_utc": times, "close": close, "high": close + 1, "low": close - 1})
    lv = support_resistance(bars, "Asia/Hong_Kong")
    assert lv["support"] < lv["current_price"] < lv["resistance"]


FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> list[dict]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_normalise_naver_skips_notices_and_keeps_holder_flag():
    df = to_post_frame(normalise_naver(_load("naver_items.json")), "naver", KRX)
    assert len(df) == 1  # the notice row is dropped
    row = df.iloc[0]
    assert row["ticker"] == "005930" and row["holder_verified"]
    assert row["likes"] == 7 and row["dislikes"] == 1 and row["views"] == 152
    assert row["ts_utc"] == pd.Timestamp("2026-12-01 01:15", tz="UTC")  # KST is UTC+9


def test_normalise_lihkg_tags_threads_and_replies_by_ticker():
    df = to_post_frame(normalise_lihkg(_load("lihkg_items.json"), HKEX), "lihkg", HKEX)
    # The market thread itself names no stock and the "食飯未" reply is chatter: both dropped.
    # The 騰訊 thread -> 0700; the reply naming 小米 and 阿里 -> one row each for 1810 and 9988.
    assert sorted(df["ticker"]) == ["0700", "1810", "9988"]
    tencent = df[df["ticker"] == "0700"].iloc[0]
    assert tencent["reposts"] == 54 and tencent["ts_utc"] == pd.Timestamp("2026-12-01 03:20", tz="UTC")
    reply = df[df["ticker"] == "1810"].iloc[0]
    assert reply["text"] == "小米同阿里都升" and reply["likes"] == 4  # own words only, no quoted text


def test_busiest_market_threads_skip_old_and_title_hits():
    items = _load("lihkg_items.json")
    picked = pick_busiest_market_threads(items, pd.Timestamp("2026-11-22", tz="UTC"), n=3)
    assert picked == ["4187001"]  # old thread excluded, 騰訊 title hit is not a market thread


def test_normalise_telegram_sums_reactions_and_uses_subscribers():
    df = to_post_frame(normalise_telegram(_load("telegram_items.json"), "000660"), "telegram", KRX)
    row = df.iloc[0]
    assert row["likes"] == 52 and row["views"] == 5400 and row["author_followers"] == 25000


def test_naive_local_timestamps_are_treated_as_exchange_time():
    rows = [{"ticker": "0700", "post_id": "x", "ts_utc": "2026-12-01 10:00:00", "text": "騰訊 升"}]
    df = to_post_frame(rows, "lihkg", HKEX)
    assert df.iloc[0]["ts_utc"] == pd.Timestamp("2026-12-01 02:00", tz="UTC")  # HKT is UTC+8


def test_actor_inputs_respect_cost_caps():
    from sentiment_agent.config import LIHKG_MAX_THREADS, NAVER_MAX_POSTS, TELEGRAM_MAX_PER_KEYWORD

    search = lihkg_search_input(HKEX)
    assert search["maxItems"] == LIHKG_MAX_THREADS and "港股" in search["keywords"]
    assert naver_input(KRX, datetime(2026, 11, 21))["maxResults"] == NAVER_MAX_POSTS
    tg = telegram_input(HKEX.assets[0], HKEX.sources[1], datetime(2026, 11, 21))
    assert tg["keywords"] == ["騰訊", "腾讯"] and tg["maxResultsPerKeyword"] == TELEGRAM_MAX_PER_KEYWORD


def test_wilson_interval_contains_rate():
    lo, hi = wilson_interval(55, 100)
    assert lo < 0.55 < hi


def test_demo_pipeline_end_to_end(tmp_path, monkeypatch):
    from sentiment_agent import run_pipeline
    from sentiment_agent.nlp.sentiment import LexiconScorer

    monkeypatch.setattr(run_pipeline, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(run_pipeline, "REPORTS_DIR", tmp_path)
    section = run_pipeline.run_exchange(HKEX, demo=True, scorer=LexiconScorer())
    summary = section["summary"]
    assert len(summary) == 5
    assert summary["mentions"].is_monotonic_decreasing
    for col in (
        "ticker",
        "name",
        "current_price",
        "sentiment_score",
        "direction",
        "suggested_position",
        "verified_holder_posts",
        "crowd_vs_news_divergence",
        "support",
        "resistance",
        "pred_price_next",
    ):
        assert col in summary.columns
    assert set(section["metrics"]["model"]) == {"naive", "momentum", "price_only", "price_sent"}


def test_nli_scorer_maps_probabilities_and_caches(tmp_path):
    from sentiment_agent.nlp.sentiment import NLIScorer

    calls = []

    def fake_pipe(texts, candidate_labels, hypothesis_template, batch_size):
        calls.append(list(texts))
        return [{"labels": ["bullish", "neutral", "bearish"], "scores": [0.7, 0.2, 0.1]} for _ in texts]

    scorer = NLIScorer(pipe=fake_pipe, cache_file=tmp_path / "nli.jsonl")
    out = scorer.score(["삼성전자 풀매수", "삼성전자 풀매수", "騰訊 升"])
    assert out[0]["direction"] == "bullish" and abs(out[0]["sentiment"] - 0.6) < 1e-9
    assert out[0]["author_position"] == "long"  # position from the keyword rules
    assert len(calls[0]) == 2  # duplicate text scored once
    again = NLIScorer(pipe=fake_pipe, cache_file=tmp_path / "nli.jsonl").score(["騰訊 升"])
    assert again[0]["sentiment"] == out[2]["sentiment"] and len(calls) == 1  # served from disk cache


def test_model_that_cannot_load_falls_back_to_lexicon(tmp_path, monkeypatch):
    from sentiment_agent.nlp import sentiment

    def broken(self):
        raise OSError("no model")

    monkeypatch.setattr(sentiment.ModelScorer, "pipe", property(broken))
    scorer = sentiment.ModelScorer(cache_file=tmp_path / "c.jsonl")
    out = scorer.score(["삼성전자 매도 하락"])
    assert out[0]["direction"] == "bearish" and scorer.fallback_count == 1


def test_classifier_sentiment_reads_any_label_scheme():
    from sentiment_agent.nlp.sentiment import classifier_sentiment

    five = [{"label": "Very Positive", "score": 0.5}, {"label": "Positive", "score": 0.2},
            {"label": "Neutral", "score": 0.1}, {"label": "Negative", "score": 0.1},
            {"label": "Very Negative", "score": 0.1}]  # fmt: skip
    assert abs(classifier_sentiment(five) - 0.5) < 1e-9
    three = [{"label": "LABEL_0", "score": 0.7}, {"label": "LABEL_2", "score": 0.3}]
    assert abs(classifier_sentiment(three) + 0.4) < 1e-9


def test_classifier_scorer_with_fake_pipe(tmp_path):
    from sentiment_agent.nlp.sentiment import CANDIDATES, ModelScorer

    spec = next(c for c in CANDIDATES if c.kind == "classifier")

    def fake_pipe(texts, batch_size, truncation):
        return [[{"label": "positive", "score": 0.8}, {"label": "negative", "score": 0.2}] for _ in texts]

    out = ModelScorer(spec, pipe=fake_pipe, cache_file=tmp_path / "c.jsonl").score(["좋아요"])
    assert abs(out[0]["sentiment"] - 0.6) < 1e-9 and out[0]["direction"] == "bullish"


def test_nli_time_budget_falls_back_to_lexicon(tmp_path):
    from sentiment_agent.nlp.sentiment import NLIScorer

    def never_called(*args, **kwargs):
        raise AssertionError("model should not run once the budget is spent")

    scorer = NLIScorer(pipe=never_called, cache_file=tmp_path / "nli.jsonl", time_budget_s=-1)
    out = scorer.score(["삼성전자 매도 하락"])
    assert out[0]["direction"] == "bearish" and scorer.fallback_count == 1
    assert not (tmp_path / "nli.jsonl").exists()  # lexicon fallbacks are not cached as model results


def test_relevance_filter_drops_spam_and_keeps_stock_talk():
    from sentiment_agent.nlp.relevance import is_relevant

    assert not is_relevant("名称：诛仙 第四季 阿里：https://www.alipan.com/s/x", "telegram")
    assert not is_relevant("美团αpp搜：汉堡节 羊毛活动", "telegram")
    assert is_relevant("美國將阿里巴巴新加坡子公司列入黑名單", "telegram")
    assert is_relevant("최수연 땜에 짜증나네 좀 가자 네이버", "naver")  # board posts are on-topic by design


def test_hybrid_scorer_averages_lexicon_and_model(tmp_path):
    from sentiment_agent.nlp.sentiment import HybridScorer, NLIScorer

    def fake_pipe(texts, candidate_labels, hypothesis_template, batch_size):
        return [{"labels": ["bearish", "neutral", "bullish"], "scores": [0.6, 0.3, 0.1]} for _ in texts]

    out = HybridScorer(NLIScorer(pipe=fake_pipe, cache_file=tmp_path / "c.jsonl")).score(["삼성전자 매수 상승"])
    assert abs(out[0]["sentiment"] - (0.5 * 1.0 + 0.5 * -0.5)) < 1e-9 and out[0]["direction"] == "bullish"


def test_evaluation_script_runs_on_the_labelled_set():
    from sentiment_agent.evaluate_sentiment import EVAL_FILE, relevance_metrics, scorer_metrics

    ev = pd.read_csv(EVAL_FILE, dtype={"ticker": str})
    assert len(ev) == 80 and relevance_metrics(ev)["recall"] > 0.9
    assert set(scorer_metrics(ev)["scorer"]) == {"always_bearish", "lexicon", "nli", "hybrid"}


def test_bake_off_skips_unavailable_models_and_picks_a_winner(monkeypatch, tmp_path):
    from sentiment_agent import evaluate_sentiment as es
    from sentiment_agent.nlp import sentiment
    from sentiment_agent.nlp.sentiment import ModelSpec

    working = ModelSpec("fake-working", "classifier", "fake/working")
    missing = ModelSpec("fake-missing", "classifier", "fake/missing")
    monkeypatch.setattr(es, "CANDIDATES", (working, missing))
    monkeypatch.setattr(sentiment, "_append_jsonl", lambda *a: None)  # keep the real cache clean
    monkeypatch.setattr(sentiment, "_load_jsonl_cache", lambda path: {})

    def fake_pipe(self):
        if self.spec.model == "fake/missing":
            raise OSError("not on the hub")
        return lambda texts, batch_size, truncation: [[{"label": "negative", "score": 0.9}] for _ in texts]

    monkeypatch.setattr(sentiment.ModelScorer, "pipe", property(fake_pipe))
    table, best = es.bake_off()
    assert set(table["scorer"]) == {"lexicon", "fake-working", "hybrid(fake-working)"}
    assert best is not None and table["balanced_accuracy"].is_monotonic_decreasing
    # The always-negative fake model must not win just because most labels are bearish.
    assert table.iloc[0]["scorer"] != "fake-working"


def test_apify_prices_parse_times_skip_events_and_cross_check(monkeypatch, tmp_path):
    from sentiment_agent.ingest import apify_runner, prices

    now = pd.Timestamp.now(tz="UTC").floor("h")
    t1, t2 = int((now - pd.Timedelta("2h")).timestamp()), int((now - pd.Timedelta("1h")).timestamp())
    items = [
        {"symbol": "0700.HK", "timestamp": t1, "open": 1, "high": 2, "low": 1, "close": 1.5, "volume": 10},
        {"symbol": "0700.HK", "timestamp": t2 * 1000, "open": 1.5, "high": 2, "low": 1, "close": 1.6, "volume": 5},
        {"symbol": "0700.HK", "eventType": "dividend", "amount": 0.1, "timestamp": t2},  # no close: skipped
    ]
    monkeypatch.setattr(apify_runner, "run_actor", lambda actor, inp: items)
    bars = prices.fetch_prices_apify(HKEX)
    assert list(bars["bar_start_utc"]) == [pd.Timestamp(t1, unit="s", tz="UTC"), pd.Timestamp(t2, unit="s", tz="UTC")]

    monkeypatch.setattr(prices, "REPORTS_DIR", tmp_path)
    yahoo = bars.assign(close=bars["close"] * 1.001)
    summary = prices.cross_check(bars, yahoo, "HKEX")
    assert summary.loc["0700", "bars_matched"] == 2 and summary.loc["0700", "median_gap_pct"] < 0.2


def test_readme_verdict_is_derived_from_the_numbers():
    from sentiment_agent.report.readme_results import verdict

    m = pd.DataFrame(
        {
            "model": ["naive", "momentum", "price_only", "price_sent"],
            "mape_pct": [1.0, 1.2, 0.9, 0.8],
            "dir_acc_ci_low": [None, 0.39, 0.52, 0.45],
            "dir_acc_ci_high": [None, 0.48, 0.60, 0.55],
        }
    )
    line = verdict({"KRX": m})[0]
    assert "beating the naive price error: price_only, price_sent" in line
    assert "better than chance: price_only" in line and "worse than chance: momentum" in line
    assert "sentiment lowered" in line
