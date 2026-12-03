"""Support and resistance levels from price action.

Two methods, combined:
1. Classic floor-trader pivots from the previous session (P, S1, S2, R1, R2).
2. Swing points: local highs/lows, clustered so nearby touches merge into one
   level. A level touched several times is stronger.
The nearest level below the current price is support; above it, resistance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pivot_points(high: float, low: float, close: float) -> dict[str, float]:
    p = (high + low + close) / 3
    return {"P": p, "R1": 2 * p - low, "S1": 2 * p - high, "R2": p + (high - low), "S2": p - (high - low)}


def swing_levels(bars: pd.DataFrame, window: int = 3, tolerance: float = 0.005) -> list[tuple[float, int]]:
    """Clustered swing highs and lows as (price, touches), strongest first."""
    highs, lows = bars["high"].to_numpy(), bars["low"].to_numpy()
    points = []
    for i in range(window, len(bars) - window):
        if highs[i] == highs[i - window : i + window + 1].max():
            points.append(highs[i])
        if lows[i] == lows[i - window : i + window + 1].min():
            points.append(lows[i])

    clusters: list[list[float]] = []
    for price in sorted(points):
        if clusters and abs(price - np.mean(clusters[-1])) / price <= tolerance:
            clusters[-1].append(price)
        else:
            clusters.append([price])
    levels = [(float(np.mean(c)), len(c)) for c in clusters]
    return sorted(levels, key=lambda lv: -lv[1])


def support_resistance(bars: pd.DataFrame, session_tz: str) -> dict[str, float | None]:
    """Nearest support and resistance for one ticker's bars (sorted by time)."""
    bars = bars.sort_values("bar_end_utc")
    current = float(bars["close"].iloc[-1])

    local_day = bars["bar_end_utc"].dt.tz_convert(session_tz).dt.date
    days = sorted(local_day.unique())
    prev = bars[local_day == days[-2]] if len(days) >= 2 else bars
    pivots = pivot_points(prev["high"].max(), prev["low"].min(), prev["close"].iloc[-1])

    # Pivots from the latest session too, so a stock breaking to a new low/high
    # still gets a projected level instead of none.
    today = bars[local_day == days[-1]]
    pivots_today = pivot_points(today["high"].max(), today["low"].min(), today["close"].iloc[-1])

    candidates = [*pivots.values(), *pivots_today.values(), *(price for price, _ in swing_levels(bars))]
    below = [c for c in candidates if c < current]
    above = [c for c in candidates if c > current]
    support = max(below) if below else None
    resistance = min(above) if above else None
    return {
        "current_price": current,
        "support": support,
        "resistance": resistance,
        "support_dist_pct": None if support is None else (current / support - 1) * 100,
        "resistance_dist_pct": None if resistance is None else (resistance / current - 1) * 100,
        "pivot": pivots["P"],
    }
