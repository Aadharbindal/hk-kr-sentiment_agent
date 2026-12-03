"""Run Apify actors and cache their raw output.

Docs: https://docs.apify.com/api/client/python

Three layers keep credit spend low:
1. Local disk cache: data/raw/apify/<actor>/<hash>.json, keyed by actor + input (dates
   ignored), valid for REUSE_HOURS.
2. Run reuse: before starting a new run, look for a SUCCEEDED run of the same actor
   from the last REUSE_HOURS with the same input (date fields ignored) and read its
   dataset instead of paying again. This also works on a fresh CI machine.
3. A per-run spending cap (max_total_charge_usd) for pay-per-event actors.

Works with apify-client 1.x (dicts) and 2.x/3.x (pydantic models).
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from sentiment_agent.cache import cache_key
from sentiment_agent.config import RAW_DIR

log = logging.getLogger(__name__)

REUSE_HOURS = int(os.getenv("APIFY_REUSE_HOURS", "24"))
MAX_CHARGE_PER_RUN_USD = float(os.getenv("APIFY_MAX_CHARGE_PER_RUN_USD", "2.0"))
MAX_WAIT_MINUTES = int(os.getenv("APIFY_MAX_WAIT_MINUTES", "15"))  # never wait forever on a stuck run
DATE_KEYS = {"dateFrom", "afterDate", "since", "beforeDate"}  # change daily; ignored when matching runs


def _get(obj, snake: str, camel: str | None = None):
    """Read a field from a dict (client 1.x) or a model object (client 2.x+)."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(camel or snake, obj.get(snake))
    return getattr(obj, snake, None)


def _status(obj) -> str:
    status = _get(obj, "status")
    return str(getattr(status, "value", status))


def _without_dates(run_input: dict) -> dict:
    return {k: v for k, v in run_input.items() if k not in DATE_KEYS}


def _same_input(stored: dict, sent: dict) -> bool:
    """True if every field we send (dates ignored) has the same value in the stored INPUT.

    Apify stores INPUT with the actor's schema defaults filled in (proxy settings, flags
    we never set), so an exact comparison never matched in live run #5 and runs were paid
    for twice. Comparing only the fields we send fixes that.
    """
    return all(stored.get(key) == value for key, value in _without_dates(sent).items())


def _find_reusable_run(client, actor_id: str, run_input: dict) -> str | None:
    """ID of a recent SUCCEEDED run with the same input, or None."""
    try:
        page = client.actor(actor_id).runs().list(limit=25, desc=True)
    except Exception as exc:  # listing runs is an optimisation; never fail the pipeline on it
        log.warning("Could not list runs of %s: %s", actor_id, exc)
        return None
    cutoff = datetime.now(UTC) - timedelta(hours=REUSE_HOURS)
    for run in _get(page, "items") or []:
        if _status(run) != "SUCCEEDED":
            continue
        started = _get(run, "started_at", "startedAt")
        started = datetime.fromisoformat(str(started).replace("Z", "+00:00")) if started else None
        if started and started < cutoff:
            break  # runs are newest first
        run_id = _get(run, "id")
        record = client.run(run_id).key_value_store().get_record("INPUT")
        previous = _get(record, "value")
        if isinstance(previous, bytes | str):  # some client versions return the raw JSON
            try:
                previous = json.loads(previous)
            except ValueError:
                continue
        if isinstance(previous, dict) and _same_input(previous, run_input):
            return run_id
    log.info("No reusable run of %s with this input in the last %d h", actor_id, REUSE_HOURS)
    return None


def _start_run(client, actor_id: str, run_input: dict) -> str:
    """Start a new run (with a spending cap when supported) and return its ID."""
    actor = client.actor(actor_id)
    kwargs = {"run_input": run_input}
    params = inspect.signature(actor.call).parameters
    if "max_total_charge_usd" in params:
        kwargs["max_total_charge_usd"] = Decimal(str(MAX_CHARGE_PER_RUN_USD))
    if "wait_duration" in params:  # client 3.x
        kwargs["wait_duration"] = timedelta(minutes=MAX_WAIT_MINUTES)
    elif "wait_secs" in params:  # client 1.x
        kwargs["wait_secs"] = MAX_WAIT_MINUTES * 60
    log.info("Running Apify actor %s", actor_id)
    run = actor.call(**kwargs)
    if run is None:
        raise RuntimeError(f"Actor {actor_id} returned no run object")
    log.info("Run %s finished with status %s", _get(run, "id"), _status(run))
    return _get(run, "id")


def run_actor(actor_id: str, run_input: dict, refresh: bool = False) -> list[dict]:
    """Return the dataset items of `actor_id` for `run_input`, paying at most once."""

    def _call() -> list[dict]:
        from apify_client import ApifyClient  # imported lazily: demo mode needs no key

        token = os.getenv("APIFY_TOKEN")
        if not token:
            raise RuntimeError("APIFY_TOKEN is not set. Copy .env.example to .env and fill it in.")
        client = ApifyClient(token)
        run_id = None if refresh else _find_reusable_run(client, actor_id, run_input)
        if run_id:
            log.info("Reusing earlier run %s of %s (no new charge)", run_id, actor_id)
        else:
            run_id = _start_run(client, actor_id, run_input)
        items = list(client.run(run_id).dataset().iterate_items())
        log.info("Actor %s: %d items (run %s)", actor_id, len(items), run_id)
        return items

    # Disk cache: keyed WITHOUT date fields and valid for REUSE_HOURS, so a run just
    # after midnight (when "since" moves by a day) does not pay for the same data again.
    safe_name = actor_id.replace("/", "__").replace("~", "__")
    path = RAW_DIR / "apify" / safe_name / f"{cache_key(actor_id, _without_dates(run_input))}.json"
    if path.exists() and not refresh:
        cached = json.loads(path.read_text(encoding="utf-8"))
        fetched = datetime.fromisoformat(cached["fetched_at"]) if isinstance(cached, dict) else None
        if fetched and datetime.now(UTC) - fetched < timedelta(hours=REUSE_HOURS):
            return cached["items"]
    items = _call()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"fetched_at": datetime.now(UTC).isoformat(), "input": run_input, "items": items}
    path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    return items
