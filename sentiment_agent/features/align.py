"""Attach each post (or news article) to the price bar it may influence.

THE RULE (no look-ahead): an item written at time T belongs to the first bar
whose close is strictly after T, i.e. the earliest bar for which the item was
already public when the bar closed. Features of bar t therefore only use items
with ts_utc < bar_end_utc[t]. Items written outside trading hours roll into the
next session's first bar. Items after the last available bar are kept with a
missing bar (they feed the live n+1 prediction only through the latest bar).
"""

from __future__ import annotations

import pandas as pd


def align_to_bars(items: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Add `bar_end_utc` to every row of `items`, matched per ticker."""
    if items.empty:
        return items.assign(bar_end_utc=pd.Series(dtype="datetime64[ns, UTC]"))

    # Normalise both time keys to one dtype. Concatenating an empty frame with real posts
    # can leave `ts_utc` as object dtype, which merge_asof rejects (seen in live run #4).
    keys = bars[["ticker", "bar_end_utc"]].drop_duplicates().copy()
    keys["bar_end_utc"] = pd.to_datetime(keys["bar_end_utc"], utc=True).astype("datetime64[ns, UTC]")
    keys["ticker"] = keys["ticker"].astype("string")
    keys = keys.sort_values("bar_end_utc")
    left = items.copy()
    left["ticker"] = left["ticker"].astype("string")
    left["ts_utc"] = pd.to_datetime(left["ts_utc"], utc=True).astype("datetime64[ns, UTC]")
    left = left.dropna(subset=["ts_utc"]).sort_values("ts_utc")
    aligned = pd.merge_asof(
        left,
        keys,
        left_on="ts_utc",
        right_on="bar_end_utc",
        by="ticker",
        direction="forward",  # the next bar end at or after the post...
        allow_exact_matches=False,  # ...but strictly after, never the same instant
    )
    aligned["ticker"] = aligned["ticker"].astype(object)  # plain strings for later joins
    return aligned
