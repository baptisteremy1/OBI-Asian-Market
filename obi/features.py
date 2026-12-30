"""
Steps 2 to 4 — Cleaning, features (OBI & co.) and targets (future moves).

Conventions:
  * one row = one order book snapshot (3 s step);
  * a "segment" = a half-session (date x morning/afternoon). No feature and
    no target crosses the lunch break or the night: every lag (shift) is
    computed inside a segment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------- #
# Step 2 — Cleaning
# --------------------------------------------------------------------------- #
def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cleans the raw snapshots. Returns (clean_df, daily_quality_report).

    Rules applied (in order):
      1. continuous trading only (see config.SESSIONS);
      2. prices converted to CNY (÷ 10,000);
      3. aberrant sizes (> 1e12: negatives stored as unsigned) -> 0;
         a level without a price (px = 0) also gets size 0;
      4. valid book: bid1 > 0, ask1 > 0 and bid1 < ask1 (neither crossed nor locked);
      5. duplicate timestamps: keep the last snapshot.
    """
    df = raw.copy()
    df["time"] = df["time"].astype("int64")
    df["date"] = df["date"].astype("int64")
    n0 = df.groupby("date").size().rename("raw")

    # 1. sessions
    t = df["time"]
    seg = np.full(len(df), -1)
    for k, (a, b) in enumerate(C.SESSIONS):
        seg[(t >= a) & (t < b)] = k
    df["session"] = seg
    df = df[df["session"] >= 0]
    n1 = df.groupby("date").size().rename("in_session")

    # 2. prices
    for c in C.BID_PX + C.ASK_PX + ["price"]:
        df[c] = df[c] / C.PRICE_SCALE

    # 3. sizes
    for px, vol in zip(C.BID_PX + C.ASK_PX, C.BID_VOL + C.ASK_VOL):
        v = df[vol]
        df[vol] = v.where((v >= 0) & (v < 1e12) & (df[px] > 0), 0.0)

    # 4. valid book
    ok = (df["bid_px1"] > 0) & (df["ask_px1"] > 0) & (df["bid_px1"] < df["ask_px1"]) \
        & (df["bid_vol1"] > 0) & (df["ask_vol1"] > 0)
    df = df[ok]
    n2 = df.groupby("date").size().rename("valid_book")

    # 5. duplicates + timestamp
    df = df.drop_duplicates(["date", "time"], keep="last")
    h, m = df["time"] // 10_000_000, (df["time"] // 100_000) % 100
    s, ms = (df["time"] // 1000) % 100, df["time"] % 1000
    df["ts"] = (pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
                + pd.to_timedelta(h * 3600 + m * 60 + s, unit="s")
                + pd.to_timedelta(ms, unit="ms"))
    df = df.sort_values("ts").reset_index(drop=True)
    df["seg"] = df["date"] * 10 + df["session"]   # half-session id

    # Quality report: number of rows at each step + largest gap (s) per day
    gap = df.groupby("seg")["ts"].diff().dt.total_seconds()
    qc = pd.concat([n0, n1, n2, df.groupby("date").size().rename("final"),
                    gap.groupby(df["date"]).max().rename("max_gap_s")], axis=1)
    return df, qc


# --------------------------------------------------------------------------- #
# Step 3 — Features
# --------------------------------------------------------------------------- #
def obi(df: pd.DataFrame, k: int) -> pd.Series:
    """
    Order Book Imbalance over the k best levels:

        OBI_k = (Σ_{i≤k} bid_vol_i − Σ_{i≤k} ask_vol_i) / (Σ bid_vol_i + Σ ask_vol_i)

    ∈ [−1, 1]. +1 = all the liquidity is on the buy side (upward pressure),
    −1 = all the liquidity is on the sell side.
    """
    b = df[C.BID_VOL[:k]].sum(axis=1)
    a = df[C.ASK_VOL[:k]].sum(axis=1)
    return (b - a) / (b + a)


def ofi(df: pd.DataFrame) -> pd.Series:
    """
    Level-1 Order Flow Imbalance (Cont, Kukanov & Stoikov, 2014) — *benchmark*.

    Where the OBI is a photo (the stock of liquidity), the OFI is a movie: it
    measures the net flow of orders arriving at the best level between two snapshots.
        e_t =  bid_vol_t·1[bid_t ≥ bid_{t−1}] − bid_vol_{t−1}·1[bid_t ≤ bid_{t−1}]
             − ask_vol_t·1[ask_t ≤ ask_{t−1}] + ask_vol_{t−1}·1[ask_t ≥ ask_{t−1}]
    Computed inside each half-session (NaN at the first snapshot).
    """
    g = df.groupby("seg")
    bp, ap, bv, av = df["bid_px1"], df["ask_px1"], df["bid_vol1"], df["ask_vol1"]
    bp0, ap0 = g["bid_px1"].shift(1), g["ask_px1"].shift(1)
    bv0, av0 = g["bid_vol1"].shift(1), g["ask_vol1"].shift(1)
    e = (bv * (bp >= bp0) - bv0 * (bp <= bp0)
         - av * (ap <= ap0) + av0 * (ap >= ap0))
    return e.where(bp0.notna())


def add_features(df: pd.DataFrame, obi_levels=(1, 2, 3, 5, 10)) -> pd.DataFrame:
    """Adds every feature computable at time t (no information from the future)."""
    df = df.copy()
    df["mid"] = (df["bid_px1"] + df["ask_px1"]) / 2
    df["spread_ticks"] = ((df["ask_px1"] - df["bid_px1"]) / C.TICK).round().astype(int)
    df["spread_bps"] = (df["ask_px1"] - df["bid_px1"]) / df["mid"] * 1e4

    # --- The studied signal: simple OBI at several depths
    for k in obi_levels:
        df[f"obi{k}"] = obi(df, k)

    # Microprice (Stoikov): mid "corrected" by OBI1. With a 1-tick spread,
    # microprice − mid = OBI1 × spread/2: it is the OBI translated into a price.
    w = df["bid_vol1"] / (df["bid_vol1"] + df["ask_vol1"])
    df["microprice"] = w * df["ask_px1"] + (1 - w) * df["bid_px1"]

    # --- Benchmarks to judge whether "the simple OBI is enough"
    g = df.groupby("seg")
    # OFI normalized by the day's average depth at the best level
    depth = ((df["bid_vol1"] + df["ask_vol1"]) / 2).groupby(df["date"]).transform("mean")
    df["ofi1"] = ofi(df) / depth
    # OFI summed over the last 10 snapshots (= 30 s)
    df[f"ofi1_{horizon_label(10)}"] = df["ofi1"].groupby(df["seg"]).transform(
        lambda x: x.rolling(10, min_periods=10).sum())
    # Past mid return over 10 snapshots (= 30 s): captures momentum / mean reversion
    df[f"ret_past_{horizon_label(10)}"] = (df["mid"] / g["mid"].shift(10) - 1) * 1e4
    # Time in the session (minutes since the segment's open) — intraday control
    df["minute"] = g["ts"].transform(lambda x: (x - x.iloc[0]).dt.total_seconds() / 60)
    return df


# --------------------------------------------------------------------------- #
# Step 4 — Targets (the future we try to predict)
# --------------------------------------------------------------------------- #
def horizon_label(n_snapshots: int) -> str:
    """
    Converts a number of snapshots into a readable duration, used in column names.
    E.g. (3 s snapshots): 1 -> "3s", 10 -> "30s", 20 -> "1min", 100 -> "5min".
    """
    s = n_snapshots * C.SNAPSHOT_SEC
    return f"{s // 60}min" if s >= 60 and s % 60 == 0 else f"{s}s"


def add_targets(df: pd.DataFrame, horizons=(1, 3, 10, 20, 100)) -> pd.DataFrame:
    """
    Two families of targets. `horizons` is expressed in number of snapshots (1 = 3 s),
    but the columns are named after their real duration (see horizon_label):

    * fwd_ret_<duration>: mid change between t and t + h snapshots, in bps
      (fwd_tick_<duration>: the same in ticks). Columns created by default:
      fwd_ret_3s, fwd_ret_9s, fwd_ret_30s, fwd_ret_1min, fwd_ret_5min.
      NaN if t + h falls outside the half-session.
    * next_dir: sign of the *next change* of the mid (+1 up / −1 down),
      however long it takes to arrive. This is the natural target for a
      "tick-constrained" asset: the mid stays frozen most of the time, the real
      question is "which way will it go?".
      next_wait = number of snapshots before that change.
    """
    df = df.copy()
    g = df.groupby("seg")["mid"]
    for h in horizons:
        fut = g.shift(-h)                    # mid h snapshots later (same half-session)
        lab = horizon_label(h)
        df[f"fwd_ret_{lab}"] = (fut / df["mid"] - 1) * 1e4
        df[f"fwd_tick_{lab}"] = (fut - df["mid"]) / C.TICK

    # Next mid change: split into "runs" of constant mid
    m, seg = df["mid"].to_numpy(), df["seg"].to_numpy()
    new_run = np.r_[True, (m[1:] != m[:-1]) | (seg[1:] != seg[:-1])]
    run = np.cumsum(new_run) - 1
    start_idx = np.flatnonzero(new_run)            # first row of each run
    run_mid, run_seg = m[start_idx], seg[start_idx]
    nxt_mid = np.r_[run_mid[1:], np.nan]
    same = np.r_[run_seg[1:] == run_seg[:-1], False]   # is the next run in the same half-session?
    nxt_mid = np.where(same, nxt_mid, np.nan)
    nxt_start = np.r_[start_idx[1:], -1]
    df["next_dir"] = np.sign(nxt_mid[run] - m)
    df["next_wait"] = np.where(same[run], nxt_start[run] - np.arange(len(df)), np.nan)
    return df


def build(raw: pd.DataFrame, horizons=(1, 3, 10, 20, 100)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shortcut: cleaning -> features -> targets. Returns (df, quality_report)."""
    df, qc = clean(raw)
    df = add_targets(add_features(df), horizons)
    return df, qc
