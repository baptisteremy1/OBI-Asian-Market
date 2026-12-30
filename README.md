# Does Order Book Imbalance predict price moves? Evidence from a Chinese ETF

**Instrument:** 510300, Huatai-PineBridge CSI 300 ETF (Shanghai), the most liquid ETF on the CSI 300
**Data:** Level-2 order book, 10 levels, one snapshot every 3 s, plus tick-by-tick orders and trades, April to October 2026 (139 trading days, ~663k snapshots)
**Question:** does the *simple* Order Book Imbalance (OBI) predict short-term price moves, and is that predictive power still exploitable once trading costs are paid?

## TL;DR

> **Yes, OBI predicts the direction of the next price move very reliably. No, it does not pay for the spread on its own.**
> It is an **execution signal**, not a standalone directional strategy.

| | Result |
|---|---|
| Direction of the next mid-price move | P(up) goes from **25 %** (OBI₁ ≤ −0.8) to **72 %** (OBI₁ ≥ 0.8) |
| Out-of-sample (walk-forward, 119 test days) | Accuracy **65 %**, AUC **0.69** with OBI₁ alone, **0.71** with the full model |
| Information coefficient, 3 s horizon | **0.38**, positive on **100 %** of days |
| Signal decay | IC halves within 30 s and is down ~6× at 5 min |
| Naive threshold strategy, taker | **≈ −3 bps per trade** in every configuration tested |
| Real use: execution timing | **~1 bp saved per order** by choosing passive vs aggressive execution with OBI₁ |

## Why this asset is interesting

The 510300 trades around 4.5 CNY with a 0.001 CNY tick, i.e. **~2.2 bps per tick**. It is a **large-tick asset**: the spread is 1 tick 92 % of the time, queues at the best prices are very long (median ~1.8M CNY at the best bid), and the mid only moves when a queue is fully consumed. This is exactly where OBI should matter: the shorter queue is the one most likely to be depleted first.

## Key results

**1. Strong, monotonic relationship between OBI and the next move**

![OBI buckets](figures/03_obi_buckets.png)

The top-of-book imbalance (OBI₁) is the most predictive for the next tick. Deeper OBI (5 or 10 levels) is flatter at short horizons but more persistent. Note the amplitude on the right: even in the extreme buckets, the expected move stays **below half a spread** (red line), the cost of one aggressive leg.

**2. OBI alone captures most of the information in the book**

| Out-of-sample | OBI₁ only | + multi-level OBI | + order flow (OFI) and past return |
|---|---|---|---|
| AUC, next move | 0.69 | 0.70 | 0.71 |
| R²_oos, 3 s return | 12 % | 13 % | 14 % |
| R²_oos, 30 s return | 3 % | 4 % | 5 % |

For the next tick, OBI₁ does 85 to 90 % of the job of the full model. Beyond 30 s, depth and order flow add complementary information. Order flow alone (OFI, Cont–Kukanov–Stoikov) is clearly weaker (AUC 0.62): on a large-tick asset, **the queue stock is more informative than the flow**.

**3. Predictability is not profitability**

![Cumulative P&L](figures/06_pnl.png)

Naive strategy: trade when |OBI₁| ≥ 0.8, hold 30 s, 3 s execution latency. The gross mid-to-mid edge is positive, but **+0.35 bp per trade against a ≈ 3.3 bps round-trip taker cost** (1 tick of spread plus commissions). Even an idealised passive execution at mid does not cover the commission.

**4. Latency kills the edge (tick-by-tick study)**

![Latency](figures/T4_latence.png)

Rebuilding the order book message by message (10 ms resolution) shows that the official 3 s snapshots *lag* the real book. In real time, the AUC of OBI₁ rises to **≈ 0.74**, but the advantage is very perishable: half of it is gone after ~1 s. Even at zero latency, the gross edge (~1.2 bps per trade) stays far below the cost of crossing the spread. **The conclusion holds.**

## Methodology

1. **Data extraction:** Hugging Face dataset filtered on the 510300 using parquet row-group statistics, so only a few MB are downloaded per day instead of several GB.
2. **Cleaning:** continuous trading only (opening and closing auctions removed, including a closing auction introduced on 6 July 2026), price scaling, invalid books, duplicate timestamps. All lags stay within a half-session (no look-across lunch or overnight).
3. **Features:** OBI at 1, 2, 3, 5 and 10 levels, microprice, OFI, past return.
4. **Targets:** forward mid returns from 3 s to 5 min, plus the direction of the next mid move (the natural target for a large-tick asset).
5. **Signal analysis:** OBI buckets, daily Spearman IC with t-stats computed **across days**. A naive pooled t-stat would make a useless signal look highly significant (t ≈ 12 vs 1.7 for past return).
6. **Walk-forward models:** linear and logistic regressions trained on the previous 20 days and tested on the next day, never seen before.
7. **Economic test:** threshold strategy with execution lag, taker and idealised maker costs.
8. **Tick-by-tick:** order book reconstruction from orders and trades, validated against the official snapshots, then real-time features and an event-driven backtest.

## Limitations

- The backtest ignores market impact and queue position (crucial for a maker strategy), and allows intraday shorting: in reality the 510300 is **T+1** and shorting requires securities lending. It answers "is the signal worth more than the spread?", not "here is a deployable strategy".
- One instrument over 7 months.
- Data issues in the tick-by-tick feed: order/trade sequence numbers missing on 115 days (ordering rebuilt and validated) and missing messages on 18 days (excluded).

## Next steps

- **Maker strategy:** quote passively and use OBI to *cancel* before adverse selection. This is where the literature finds value for OBI on large-tick assets.
- **Cross-section:** repeat on other Chinese ETFs (159919, 510500, 588000) to compare large-tick and small-tick assets.
- **Non-linear model** (gradient boosting) on OBI, OFI and depth at 30 s to 1 min horizons, where the complementary features help most.

## Repository

```
obi/
  config.py       parameters: instrument, period, sessions, tick size, costs, paths
  data.py         filtered Hugging Face extraction + local cache
  features.py     cleaning, OBI 1/2/3/5/10, OFI, microprice, forward targets
  analysis.py     daily IC, OBI buckets, walk-forward models
  backtest.py     threshold strategy (latency, taker / maker costs)
  ticks.py        tick-by-tick: order book reconstruction, validation, event-driven backtest
  tick_study.py   tick-by-tick: day-by-day statistics, walk-forward
  plots.py        plotting style
pipeline_510300.ipynb         main study (3 s snapshots), fully commented
pipeline_510300_ticks.ipynb   tick-by-tick reconstruction and comparison
figures/                      exported charts
```

The notebook walks through each step and discusses the results; the code is in `obi/`.

## Reproduce

```bash
pip install -r requirements.txt
hf auth login        # access to the dataset must be granted on its Hugging Face page
```

Then run `pipeline_510300.ipynb`, followed by `pipeline_510300_ticks.ipynb`. Raw data is not included in this repository.

**Data:** [`venvoo/china-a-share-l2-level2-limit-order-book-tick-data`](https://huggingface.co/datasets/venvoo/china-a-share-l2-level2-limit-order-book-tick-data), academic / non-commercial use.

---
Baptiste Remy · [LinkedIn]((https://www.linkedin.com/in/baptiste-remy-809b45231/)) <!-- TODO: add your LinkedIn URL -->
