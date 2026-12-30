"""
Steps 5 and 6 — Statistical analysis of the signal and walk-forward predictive models.

Anti-bias principle: every "significance" statistic is computed day by day and
then aggregated (mean ± t-stat across days). 3 s observations are strongly
autocorrelated and horizon-h targets overlap: a t-stat computed on 600,000 rows
as if they were independent would be massively overstated. One day = one
independent observation (a reasonable approximation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Information Coefficient (rank correlation signal / future)
# --------------------------------------------------------------------------- #
def daily_ic(df: pd.DataFrame, feat: str, target: str) -> pd.Series:
    """Spearman IC computed separately for each day."""
    d = df[["date", feat, target]].dropna()
    return d.groupby("date").apply(lambda x: stats.spearmanr(x[feat], x[target])[0])


def ic_summary(df: pd.DataFrame, feats: list[str], targets: list[str]) -> pd.DataFrame:
    """
    For each (feature, target): mean daily IC, t-stat (mean / std
    × √n_days) and % of days with a positive IC (sign stability).
    """
    rows = []
    for f in feats:
        for t in targets:
            ic = daily_ic(df, f, t).dropna()
            rows.append({"feature": f, "target": t, "mean_IC": ic.mean(),
                         "t_stat": ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)),
                         "%_days_IC>0": (ic > 0).mean() * 100, "n_days": len(ic)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Conditional analysis by signal bucket
# --------------------------------------------------------------------------- #
def bucket_table(df: pd.DataFrame, feat: str, targets: list[str], bins=None) -> pd.DataFrame:
    """
    Splits the signal into buckets and gives, per bucket: the frequency, the mean
    of each target, and P(next mid move = up).
    Default: 10 buckets of width 0.2 over [−1, 1].
    """
    bins = np.linspace(-1, 1, 11) if bins is None else bins
    b = pd.cut(df[feat], bins, include_lowest=True)
    g = df.groupby(b, observed=True)
    out = g[targets].mean()
    out.insert(0, "share_%", g.size() / len(df) * 100)
    nd = df["next_dir"].where(df["next_dir"] != 0)
    out["P(up)_%"] = (nd == 1).groupby(b, observed=True).sum() / nd.notna().groupby(b, observed=True).sum() * 100
    return out


# --------------------------------------------------------------------------- #
# Walk-forward models
# --------------------------------------------------------------------------- #
def _fit_ols(X, y):
    X1 = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return lambda Z: np.c_[np.ones(len(Z)), Z] @ beta


def _fit_logit(X, y):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


def walk_forward(df: pd.DataFrame, feature_sets: dict[str, list[str]], target: str,
                 kind: str = "reg", train_days: int = 20) -> pd.DataFrame:
    """
    Rolling walk-forward validation: for each day D, the model is fitted on the
    previous `train_days` days and then applied to day D (never seen).
    No information from day D or from the future enters the fit.

    kind = "reg": linear regression of `target` (future return, bps).
    kind = "clf": logistic regression of P(target = +1) (target ∈ {−1, +1}).

    Returns a DataFrame (index = test rows) with the target and one prediction
    column per feature set.
    """
    cols = sorted({c for fs in feature_sets.values() for c in fs})
    d = df[["date", target] + cols].dropna()
    if kind == "clf":
        d = d[d[target] != 0]
        d[target] = (d[target] > 0).astype(int)
    days = np.sort(d["date"].unique())
    fit = _fit_ols if kind == "reg" else _fit_logit
    out = []
    for i in range(train_days, len(days)):
        tr = d[d["date"].isin(days[i - train_days:i])]
        te = d[d["date"] == days[i]]
        res = te[["date", target]].copy()
        for name, fs in feature_sets.items():
            res[name] = fit(tr[fs].to_numpy(), tr[target].to_numpy())(te[fs].to_numpy())
        out.append(res)
    return pd.concat(out)


def score_reg(pred: pd.DataFrame, target: str, names: list[str]) -> pd.DataFrame:
    """
    Out-of-sample R² vs a zero forecast (Gu, Kelly & Xiu 2020 convention):
        R²_oos = 1 − Σ(y − ŷ)² / Σ y²
    + forecast/realized correlation, and t-stat of the daily correlation.
    """
    y = pred[target]
    rows = []
    for n in names:
        daily = pred.groupby("date").apply(lambda x: np.corrcoef(x[n], x[target])[0, 1])
        rows.append({"model": n,
                     "R2_oos_%": (1 - ((y - pred[n]) ** 2).sum() / (y ** 2).sum()) * 100,
                     "corr": np.corrcoef(pred[n], y)[0, 1],
                     "t_stat_daily_corr": daily.mean() / daily.std(ddof=1) * np.sqrt(len(daily))})
    return pd.DataFrame(rows).set_index("model")


def score_clf(pred: pd.DataFrame, target: str, names: list[str]) -> pd.DataFrame:
    """
    Accuracy, AUC and log-loss gain vs the base rate (a constant forecast equal
    to the frequency of up moves): > 0 = genuine information.
    """
    from sklearn.metrics import roc_auc_score, log_loss
    y = pred[target].to_numpy()
    base = np.full(len(y), y.mean())
    ll0 = log_loss(y, base)
    rows = []
    for n in names:
        p = pred[n].to_numpy()
        rows.append({"model": n, "accuracy_%": ((p > 0.5) == y).mean() * 100,
                     "AUC": roc_auc_score(y, p),
                     "logloss_gain_%": (1 - log_loss(y, p) / ll0) * 100})
    return pd.DataFrame(rows).set_index("model")
