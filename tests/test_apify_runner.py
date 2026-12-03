"""Apify runner: works with old (dict) and new (model) client shapes, and reuses paid runs."""

from datetime import UTC, datetime
from types import SimpleNamespace as NS

import pytest

from sentiment_agent.ingest import apify_runner


class FakeClient:
    """Minimal stand-in for ApifyClient. `models=True` mimics apify-client 2.x/3.x objects."""

    def __init__(self, previous_runs, models: bool):
        self.previous_runs = previous_runs  # list of (run_id, status, input)
        self.models = models
        self.started = []

    def _wrap(self, d):
        return NS(**d) if self.models else d

    def actor(self, actor_id):
        client = self

        class Actor:
            def runs(self):
                return NS(
                    list=lambda **kw: client._wrap(
                        {
                            "items": [
                                client._wrap(
                                    {
                                        "id": rid,
                                        "status": st,
                                        "started_at": datetime.now(UTC).isoformat(),
                                        "startedAt": datetime.now(UTC).isoformat(),
                                    }
                                )
                                for rid, st, _ in client.previous_runs
                            ]
                        }
                    )
                )

            def call(self, run_input=None, max_total_charge_usd=None, wait_duration=None):
                client.started.append(run_input)
                return client._wrap({"id": "new-run", "status": "SUCCEEDED"})

        return Actor()

    def run(self, run_id):
        inputs = {rid: inp for rid, _, inp in self.previous_runs}
        return NS(
            key_value_store=lambda: NS(get_record=lambda key: {"value": inputs.get(run_id)}),
            dataset=lambda: NS(iterate_items=lambda: iter([{"from": run_id}])),
        )


@pytest.fixture
def no_disk_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(apify_runner, "RAW_DIR", tmp_path)
    monkeypatch.setenv("APIFY_TOKEN", "test")


@pytest.mark.parametrize("models", [False, True])
def test_reuses_matching_run_ignoring_dates(no_disk_cache, monkeypatch, models):
    paid = ("old-run", "SUCCEEDED", {"stocks": ["005930"], "dateFrom": "2026-11-21", "maxResults": 150})
    fake = FakeClient([paid], models)
    monkeypatch.setattr("apify_client.ApifyClient", lambda token: fake)
    items = apify_runner.run_actor("x/naver", {"stocks": ["005930"], "dateFrom": "2026-11-22", "maxResults": 150})
    assert items == [{"from": "old-run"}] and fake.started == []  # no new charge


@pytest.mark.parametrize("models", [False, True])
def test_starts_new_run_when_input_differs(no_disk_cache, monkeypatch, models):
    fake = FakeClient([("old-run", "SUCCEEDED", {"stocks": ["000660"], "maxResults": 150})], models)
    monkeypatch.setattr("apify_client.ApifyClient", lambda token: fake)
    items = apify_runner.run_actor("x/naver", {"stocks": ["005930"], "maxResults": 150})
    assert items == [{"from": "new-run"}] and len(fake.started) == 1


def test_failed_runs_are_never_reused(no_disk_cache, monkeypatch):
    fake = FakeClient([("bad-run", "FAILED", {"q": 1})], models=True)
    monkeypatch.setattr("apify_client.ApifyClient", lambda token: fake)
    assert apify_runner.run_actor("x/y", {"q": 1}) == [{"from": "new-run"}]


def test_disk_cache_ignores_date_change(no_disk_cache, monkeypatch):
    """A run just after midnight moves `afterDate` by a day; it must not pay for the same data again."""
    fake = FakeClient([], models=True)
    monkeypatch.setattr("apify_client.ApifyClient", lambda token: fake)
    apify_runner.run_actor("x/tg", {"keywords": ["騰訊"], "afterDate": "2026-11-22"})
    apify_runner.run_actor("x/tg", {"keywords": ["騰訊"], "afterDate": "2026-11-23"})
    assert len(fake.started) == 1


def test_reuse_accepts_input_record_as_json_text(no_disk_cache, monkeypatch):
    fake = FakeClient([("old-run", "SUCCEEDED", '{"q": 1}')], models=False)
    monkeypatch.setattr("apify_client.ApifyClient", lambda token: fake)
    assert apify_runner.run_actor("x/y", {"q": 1}) == [{"from": "old-run"}]


def test_reuse_ignores_defaults_apify_adds_to_stored_input(no_disk_cache, monkeypatch):
    """Regression for live run #5: stored INPUT carried schema defaults we never sent."""
    stored = {"mode": "keyword", "keywords": ["騰訊"], "proxyConfiguration": {"useApifyProxy": True}}
    fake = FakeClient([("old-run", "SUCCEEDED", stored)], models=True)
    monkeypatch.setattr("apify_client.ApifyClient", lambda token: fake)
    assert apify_runner.run_actor("x/tg", {"mode": "keyword", "keywords": ["騰訊"]}) == [{"from": "old-run"}]
