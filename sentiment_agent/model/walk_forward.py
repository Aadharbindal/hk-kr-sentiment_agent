"""Out-of-sample evaluation by walk-forward (expanding window).

For each test bar time t, the model is trained ONLY on rows whose target was
already known at t (`target_known_at <= t`). That is the embargo: a training
row's label is the next bar's close, so it must be in the past too. The model
predicts the next-bar return; the implied price is close * (1 + return).

Compared side by side, on exactly the same test rows:
  naive        : next price = last close (return 0). The bar to beat.
  momentum     : next return = last return.
  price_only   : ridge regression on price features.
  price_sent   : ridge regression on price + sentiment features.
The gap between price_only and price_sent is the honest value of sentiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sentiment_agent.features.build import PRICE_FEATURES, SENTIMENT_FEATURES

MODELS = {"price_only": PRICE_FEATURES, "price_sent": PRICE_FEATURES + SENTIMENT_FEATURES}


def make_model() -> object:
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame  # one row per test sample, a column per model
    metrics: pd.DataFrame  # one row per model


def walk_forward(table: pd.DataFrame, min_train_rows: int = 60, step: int = 1) -> WalkForwardResult:
    """Run walk-forward evaluation over one exchange's pooled feature table."""
    data = table.dropna(subset=PRICE_FEATURES + ["target_return"]).sort_values("bar_end_utc")
    data = data.fillna({c: 0 for c in SENTIMENT_FEATURES})
    test_times = sorted(data["bar_end_utc"].unique())

    rows = []
    for t in test_times[::step]:
        train = data[data["target_known_at"] <= t]
        test = data[data["bar_end_utc"] == t]
        if len(train) < min_train_rows or test.empty:
            continue
        preds = {
            "naive": np.zeros(len(test)),
            "momentum": test["ret_1"].to_numpy(),
        }
        for name, cols in MODELS.items():
            model = make_model().fit(train[cols], train["target_return"])
            preds[name] = model.predict(test[cols])
        for i, (_, r) in enumerate(test.iterrows()):
            row = {
                "ticker": r["ticker"],
                "bar_end_utc": t,
                "close": r["close"],
                "actual_return": r["target_return"],
                "actual_price": r["next_close"],
            }
            for name, p in preds.items():
                row[f"pred_return_{name}"] = p[i]
            rows.append(row)

    predictions = pd.DataFrame(rows)
    return WalkForwardResult(predictions, score(predictions))


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a hit rate (handles small n better than +-2se)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def score(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE/RMSE on price, MAPE, and directional accuracy with a 95% CI."""
    if predictions.empty:
        return pd.DataFrame()
    out = []
    actual_ret = predictions["actual_return"].to_numpy()
    actual_px = predictions["actual_price"].to_numpy()
    for name in ["naive", "momentum", *MODELS]:
        pred_ret = predictions[f"pred_return_{name}"].to_numpy()
        pred_px = predictions["close"].to_numpy() * (1 + pred_ret)
        err = pred_px - actual_px
        moved = actual_ret != 0
        if name == "naive":
            hits, n = 0, 0  # "no change" has no direction to score
        else:
            hits = int((np.sign(pred_ret[moved]) == np.sign(actual_ret[moved])).sum())
            n = int(moved.sum())
        lo, hi = wilson_interval(hits, n)
        out.append(
            {
                "model": name,
                "n_test": len(predictions),
                "mae_price": np.abs(err).mean(),
                "rmse_price": np.sqrt((err**2).mean()),
                "mape_pct": (np.abs(err) / actual_px).mean() * 100,
                "mae_return_bps": np.abs(pred_ret - actual_ret).mean() * 1e4,
                "directional_acc": hits / n if n else np.nan,
                "dir_acc_ci_low": lo,
                "dir_acc_ci_high": hi,
            }
        )
    return pd.DataFrame(out)


def fit_and_predict_next(table: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Train on every labelled row, then predict n+1 from each ticker's latest bar."""
    labelled = table.dropna(subset=features + ["target_return"])
    model = make_model().fit(labelled[features], labelled["target_return"])
    latest = table.sort_values("bar_end_utc").groupby("ticker").tail(1).dropna(subset=features)
    latest = latest.assign(pred_return=model.predict(latest[features]))
    latest["pred_price_next"] = latest["close"] * (1 + latest["pred_return"])
    return latest[["ticker", "bar_end_utc", "close", "pred_return", "pred_price_next"]]
