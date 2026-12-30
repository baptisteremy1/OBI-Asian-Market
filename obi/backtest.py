"""
Step 7 — Economic test: does the predictive power survive costs?

Deliberately simple strategy (we test the signal, not an optimized strategy):
  * at each snapshot t, if |OBI| ≥ threshold and we are flat,
    we take a position in the direction of the signal;
  * execution at snapshot t + lag (latency: we cannot trade on the
    snapshot we have just read);
  * exit after `hold` snapshots; a single position at a time;
  * never hold a position across the lunch break or overnight.

Three measures of the P&L per trade (bps):
  * gross_mid: mid -> mid, no cost. Upper bound = pure "value" of the signal.
  * net_taker: buy at the ask and sell at the bid (pay the spread on both
    legs) + commission. This is the realistic cost of an aggressive strategy.
  * net_maker_ideal: entry and exit at the mid + commission. Not achievable in
    practice (non-execution risk, adverse selection), used as a bound.

⚠️ Unrealistic assumption, on purpose: intraday long AND short. In practice the
510300 settles T+1 (you cannot sell on the same day what you bought) and shorting
goes through securities lending. The test answers "is the signal worth more than
the cost of crossing the spread?", not "here is a deployable strategy".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def run(df: pd.DataFrame, signal: str, theta: float, hold: int, lag: int = 1,
        commission_bps: float = C.COMMISSION_BPS) -> pd.DataFrame:
    """Simulates the threshold strategy. Returns a DataFrame with one trade per row."""
    s = df[signal].to_numpy()
    mid, bid, ask = (df[c].to_numpy() for c in ("mid", "bid_px1", "ask_px1"))
    seg, ts = df["seg"].to_numpy(), df["ts"].to_numpy()
    # end (exclusive) of each row's half-session
    bounds = np.flatnonzero(np.r_[seg[1:] != seg[:-1], True]) + 1
    seg_end = np.repeat(bounds, np.diff(np.r_[0, bounds]))

    trades = []
    i, n = 0, len(df)
    while i < n:
        si = s[i]
        if np.isfinite(si) and abs(si) >= theta and i + lag + hold < seg_end[i]:
            d = 1.0 if si > 0 else -1.0
            e, x = i + lag, i + lag + hold
            gross = d * (mid[x] / mid[e] - 1) * 1e4
            if d > 0:   # buy at the ask, sell at the bid
                taker = (bid[x] / ask[e] - 1) * 1e4
            else:       # sell at the bid, buy back at the ask
                taker = (bid[e] / ask[x] - 1) * 1e4
            trades.append((ts[e], seg[i] // 10, d, gross,
                           taker - 2 * commission_bps, gross - 2 * commission_bps))
            i = x       # non-overlapping positions
        else:
            i += 1
    return pd.DataFrame(trades, columns=["ts", "date", "dir", "gross_mid", "net_taker", "net_maker_ideal"])


def summarize(trades: pd.DataFrame, n_days: int) -> dict:
    """Statistics of a simulation: number of trades, mean P&L, hit rate, Sharpe."""
    if trades.empty:
        return {"trades": 0}
    out = {"trades": len(trades), "trades/day": len(trades) / n_days}
    for c in ("gross_mid", "net_taker", "net_maker_ideal"):
        daily = trades.groupby("date")[c].sum()
        out[f"{c}_bps/trade"] = trades[c].mean()
        # Annualized Sharpe of the daily P&L (242 trading days in China)
        out[f"{c}_sharpe"] = daily.mean() / daily.std(ddof=1) * np.sqrt(242) if len(daily) > 1 else np.nan
    out["hit_rate_gross_%"] = (trades["gross_mid"] > 0).mean() * 100
    out["flat_%"] = (trades["gross_mid"] == 0).mean() * 100
    return out


def grid(df: pd.DataFrame, signal: str, thetas, holds, lag: int = 1) -> pd.DataFrame:
    """Sweeps thresholds × holding periods."""
    n_days = df["date"].nunique()
    rows = [{"threshold": th, "hold": h, **summarize(run(df, signal, th, h, lag), n_days)}
            for th in thetas for h in holds]
    return pd.DataFrame(rows)
