"""Exploratory data analysis.

Class balance, "unknown" (missing) values, subscription rate by category,
numeric distributions per class, correlations, and the time trend (the file is
ordered chronologically, May 2008 - Nov 2010).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config, data, plotting
from ..reporting import save_table

ORDERS = {
    "month": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "education": ["illiterate", "basic.4y", "basic.6y", "basic.9y", "high.school",
                  "professional.course", "university.degree", "unknown"],
}


def run(df: pd.DataFrame | None = None, quick: bool = False) -> dict:
    plotting.apply_style()
    raw = data.load_raw()
    df = data.clean(raw) if df is None else df
    return {
        "overview": _overview(raw, df),
        "class_balance": _class_balance(df),
        "unknown_values": _unknown_values(df),
        "rates_by_category": _rates_by_category(df),
        "numeric_by_class": _numeric_distributions(df),
        "correlations": _correlations(df),
        "time_trend": _time_trend(df),
    }


# --------------------------------------------------------------------------- #
def _overview(raw: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    inputs = raw.drop(columns=config.TARGET)
    table = pd.DataFrame([
        ("Rows in bank-additional-full.csv", f"{len(raw):,}"),
        ("Exact duplicate rows (dropped)", f"{int(raw.duplicated().sum()):,}"),
        ("Rows after cleaning", f"{len(df):,}"),
        ("Published input features", inputs.shape[1]),
        ("  numeric", inputs.select_dtypes("number").shape[1]),
        ("  categorical", inputs.shape[1] - inputs.select_dtypes("number").shape[1]),
        ("Subscribed (y = yes)", f"{int(df[config.TARGET].sum()):,}"),
        ("Did not subscribe (y = no)", f"{int((df[config.TARGET] == 0).sum()):,}"),
        ("Subscription rate", f"{df[config.TARGET].mean():.2%}"),
        ("Previously contacted (pdays != 999)", f"{df['prev_contacted'].mean():.2%}"),
        ("Rows with at least one 'unknown'",
         f"{(df[config.CATEGORICAL_FEATURES] == 'unknown').any(axis=1).mean():.2%}"),
    ], columns=["item", "value"])
    save_table(table, "eda_overview")
    return table


def _class_balance(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[config.TARGET].value_counts().sort_index()
    table = pd.DataFrame({
        "class": [plotting.CLASS_NAMES[k] for k in counts.index],
        "count": counts.values,
        "share_pct": counts.values / counts.sum() * 100,
    })
    save_table(table, "eda_class_balance")

    fig, ax = plt.subplots(figsize=(7, 2.1))
    y = np.arange(len(table))[::-1]
    ax.barh(y, table["count"], height=0.55, color=[plotting.CLASS_COLORS[k] for k in counts.index])
    ax.set_yticks(y, table["class"])
    ax.tick_params(axis="y", length=0, labelcolor=plotting.INK_2)
    ax.grid(axis="y", visible=False)
    for yi, (c, s) in zip(y, zip(table["count"], table["share_pct"])):
        ax.text(c + counts.max() * 0.01, yi, f"{c:,}  ({s:.1f}%)", va="center", fontsize=8.5,
                color=plotting.INK_2)
    ax.set_xlim(0, counts.max() * 1.22)
    ax.set_xlabel("Number of customers")
    ax.set_title("Only about 1 in 9 contacted customers subscribed")
    plotting.save(fig, "eda_class_balance")
    return table


def _unknown_values(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in config.CATEGORICAL_FEATURES:
        mask = df[col] == "unknown"
        if mask.any():
            rows.append({
                "feature": col,
                "unknown_count": int(mask.sum()),
                "unknown_pct": mask.mean() * 100,
                "subscription_rate_unknown_pct": df.loc[mask, config.TARGET].mean() * 100,
                "subscription_rate_known_pct": df.loc[~mask, config.TARGET].mean() * 100,
            })
    table = pd.DataFrame(rows).sort_values("unknown_pct", ascending=False).reset_index(drop=True)
    save_table(table, "eda_unknown_values")

    fig, ax = plt.subplots(figsize=(7, 2.8))
    plotting.hbar(ax, table["feature"], table["unknown_pct"].to_numpy(), fmt="{:.1f}%")
    ax.set_xlim(0, table["unknown_pct"].max() * 1.15)
    ax.set_xlabel("Rows with value 'unknown' (%)")
    ax.set_title("Missing values are coded as 'unknown' and kept as their own category")
    plotting.save(fig, "eda_unknown_values")
    return table


def _category_rates(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = (df.groupby(col)[config.TARGET].agg(count="size", rate="mean").reset_index()
         .rename(columns={col: "category"}))
    g["rate"] = g["rate"] * 100
    if col in ORDERS:
        order = {c: i for i, c in enumerate(ORDERS[col])}
        g = g.sort_values("category", key=lambda s: s.map(order))
    else:
        g = g.sort_values("rate", ascending=False)
    g.insert(0, "feature", col)
    return g.reset_index(drop=True)


def _rates_by_category(df: pd.DataFrame) -> pd.DataFrame:
    tables = {c: _category_rates(df, c) for c in config.CATEGORICAL_FEATURES}
    table = pd.concat(tables.values(), ignore_index=True).rename(columns={"rate": "subscription_rate_pct"})
    save_table(table, "eda_subscription_rate_by_category")

    overall = df[config.TARGET].mean() * 100
    panels = ["job", "month", "education", "poutcome", "contact", "marital"]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    for ax, col in zip(axes.flat, panels):
        t = tables[col]
        plotting.hbar(ax, t["category"], t["rate"].to_numpy(), fmt="{:.0f}%")
        n = len(t)
        if n < 6:                       # keep bars thin in panels with few categories
            ax.set_ylim(-0.5 - (6 - n) / 2, n - 0.5 + (6 - n) / 2)
        ax.set_xlim(0, max(t["rate"].max() * 1.2, overall * 1.5))
        plotting.reference_line(ax, overall, f"overall {overall:.1f}%")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("Subscription rate (%)")
    fig.tight_layout()
    plotting.suptitle(fig, "Subscription rate varies strongly by month, previous outcome and contact type",
                      "Share of customers in each category who subscribed; the line marks the overall rate")
    plotting.save(fig, "eda_subscription_rate_by_category")
    return table


def _numeric_distributions(df: pd.DataFrame) -> pd.DataFrame:
    panels = [("age", "Age (years)"), ("campaign", "Contacts in this campaign"),
              ("euribor3m", "Euribor 3-month rate (%)"), ("nr_employed", "Number employed (thousands)"),
              ("cons_conf_idx", "Consumer confidence index"), ("duration", "Call duration (s) - leakage!")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    for ax, (col, label) in zip(axes.flat, panels):
        values = df[col]
        hi = values.quantile(0.99)
        if col == "campaign":
            bins = np.arange(0.5, hi + 1.5, 1)
        else:
            bins = np.linspace(values.min(), hi, 40)
        for cls in (0, 1):
            v = values[df[config.TARGET] == cls].clip(upper=hi)
            color = plotting.CLASS_COLORS[cls]
            ax.hist(v, bins=bins, density=True, histtype="stepfilled", color=color, alpha=0.12)
            ax.hist(v, bins=bins, density=True, histtype="step", color=color, linewidth=1.4,
                    label=plotting.CLASS_NAMES[cls])
        ax.set_title(label, fontsize=10)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    axes.flat[0].legend(loc="upper right")
    fig.tight_layout()
    plotting.suptitle(fig, "Economic indicators separate the classes more clearly than age or contact count",
                      "Density of each feature per class (values above the 99th percentile are clipped)")
    plotting.save(fig, "eda_numeric_distributions")

    numeric = [c for c in config.NUMERIC_FEATURES if c in df.columns]
    summary = df.groupby(config.TARGET)[numeric].agg(["mean", "median"]).T.reset_index()
    summary.columns = ["feature", "statistic", "did_not_subscribe", "subscribed"]
    save_table(summary, "eda_numeric_by_class")
    return summary


def _correlations(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in config.NUMERIC_FEATURES if c in df.columns] + [config.TARGET]
    corr = df[cols].corr()
    save_table(corr.reset_index().rename(columns={"index": "feature"}), "eda_correlations")

    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    norm = plt.Normalize(-1, 1)
    im = ax.imshow(corr.to_numpy(), cmap=plotting.DIVERGING, norm=norm)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.tick_params(length=0, labelcolor=plotting.INK_2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    plotting.annotate_heatmap(ax, corr.to_numpy(), "{:.2f}", plotting.DIVERGING, norm)
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelcolor=plotting.MUTED, color=plotting.AXIS)
    ax.set_title("emp_var_rate, euribor3m and nr_employed are almost collinear (r >= 0.91)")
    plotting.save(fig, "eda_correlations")
    return corr


def _time_trend(df: pd.DataFrame, window: int = 1000) -> pd.DataFrame:
    idx = np.arange(len(df))
    rolling = df[config.TARGET].rolling(window, center=True, min_periods=window // 2).mean() * 100
    cut = int(round(len(df) * (1 - config.TEST_SIZE)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    ax1.plot(idx, rolling, color=plotting.SERIES[0])
    ax1.set_ylabel("Subscription rate (%)")
    ax1.set_title(f"Subscription rate (rolling mean over {window:,} consecutive calls)", fontsize=10)
    ax2.plot(idx, df["euribor3m"], color=plotting.SERIES[0])
    ax2.set_ylabel("Euribor 3m (%)")
    ax2.set_title("Euribor 3-month interest rate at the time of the call", fontsize=10)
    ax2.set_xlabel("Call index (file is in chronological order, May 2008 → Nov 2010)")
    plotting.thousands(ax2)
    for ax in (ax1, ax2):
        ax.axvline(cut, color=plotting.MUTED, linewidth=1.0)
    ax1.text(cut, 1.0, "  last 20% = temporal test set", transform=ax1.get_xaxis_transform(),
             va="bottom", fontsize=7.5, color=plotting.MUTED)
    fig.tight_layout()
    plotting.suptitle(fig, "Success rates jump after interest rates collapse: the data is not stationary")
    plotting.save(fig, "eda_time_trend")

    blocks = pd.qcut(idx, 5, labels=[f"{i * 20}-{(i + 1) * 20}%" for i in range(5)])
    table = (df.assign(block=blocks).groupby("block", observed=True)
             .agg(rows=(config.TARGET, "size"), subscription_rate=(config.TARGET, "mean"),
                  euribor3m_mean=("euribor3m", "mean"), nr_employed_mean=("nr_employed", "mean"))
             .reset_index().rename(columns={"block": "chronological_block"}))
    table["subscription_rate"] *= 100
    table["chronological_block"] = table["chronological_block"].astype(str)
    save_table(table, "eda_time_trend")
    return table
